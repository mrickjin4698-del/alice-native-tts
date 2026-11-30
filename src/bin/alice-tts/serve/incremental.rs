use super::{
    close_session, finish_close, pcm_bytes, read_request, send, send_json, ApiError, Expression,
    Fragment, Input, Output, Segment, ServerState, MAX_REQUEST_BYTES, SOCKET_TIMEOUT,
};
use axum::extract::{
    ws::{Message, WebSocket, WebSocketUpgrade},
    State,
};
use axum::http::StatusCode;
use axum::response::Response;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::time::{sleep_until, timeout, Instant};

const QUEUED_FRAGMENTS: usize = 16;
const IDLE_TIMEOUT: Duration = Duration::from_secs(60);

// A soft word boundary can shorten each queued fragment by at most half.
fn manual_buffer_limit(fragment_limit: usize) -> usize {
    (fragment_limit / 2).max(1) * (QUEUED_FRAGMENTS - 1)
}

#[derive(Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Boundary {
    #[default]
    Clause,
    Manual,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Command {
    Start {
        model: Option<String>,
        #[serde(alias = "voice_profile")]
        voice: Option<String>,
        language: Option<String>,
        request_id: Option<String>,
        expression: Option<Expression>,
        #[serde(default)]
        boundary: Boundary,
    },
    Append {
        text: String,
        expression: Option<Expression>,
    },
    Flush,
    Finish,
    Cancel,
}

#[derive(Default)]
struct Pending {
    text: String,
    expression: Option<Expression>,
}

fn terminal_punctuation(ch: char) -> bool {
    matches!(ch, '.' | '?' | '!' | '。' | '？' | '！' | '\n')
}

impl Pending {
    fn push(
        &mut self,
        text: &str,
        expression: Option<Expression>,
        limit: usize,
        boundary: Boundary,
    ) -> Result<Vec<Fragment>, ApiError> {
        if matches!(boundary, Boundary::Manual)
            && self.text.chars().count() + text.chars().count() > manual_buffer_limit(limit)
        {
            return Err(ApiError::invalid(
                "pending text exceeds the manual session limit",
            ));
        }
        if let Some(expression) = expression {
            if !self.text.trim().is_empty() {
                return Err(ApiError::invalid(
                    "finish or flush the pending clause before changing its expression",
                ));
            }
            self.expression = Some(expression);
        }
        self.text.push_str(text);
        Ok(match boundary {
            Boundary::Clause => self.drain(limit, false, boundary),
            Boundary::Manual => Vec::new(),
        })
    }

    fn drain(&mut self, limit: usize, flush: bool, boundary: Boundary) -> Vec<Fragment> {
        let mut fragments = Vec::new();
        let mut start = 0;
        while start < self.text.len() {
            let rest = &self.text[start..];
            let mut chars = rest.char_indices().peekable();
            let mut last_space = None;
            let mut previous = None;
            let mut end = None;
            let mut seen = 0;
            while let Some((index, ch)) = chars.next() {
                seen += 1;
                let after = index + ch.len_utf8();
                if ch.is_whitespace() && seen >= limit / 2 {
                    last_space = Some(after);
                }
                let trailing_number = ch == '.'
                    && !flush
                    && chars.peek().is_none()
                    && previous.is_some_and(|prev: char| prev.is_ascii_digit());
                if matches!(boundary, Boundary::Clause)
                    && terminal_punctuation(ch)
                    && !trailing_number
                    && (ch != '.'
                        || !chars
                            .peek()
                            .is_some_and(|(_, next)| next.is_ascii_alphanumeric()))
                {
                    let mut boundary = after;
                    while seen < limit
                        && chars.peek().is_some_and(|(_, next)| {
                            terminal_punctuation(*next)
                                || matches!(next, '"' | '”' | '’' | '」' | '』' | '）' | ')')
                        })
                    {
                        let (index, next) = chars.next().expect("peeked punctuation");
                        seen += 1;
                        boundary = index + next.len_utf8();
                    }
                    end = Some(boundary);
                    break;
                }
                previous = Some(ch);
                if seen == limit {
                    end = Some(last_space.unwrap_or(after));
                    break;
                }
            }
            let Some(end) = end.or(flush.then_some(rest.len())) else {
                break;
            };
            let text = rest[..end].trim();
            if !text.is_empty() {
                fragments.push(Fragment::Text(Segment {
                    text: text.to_owned(),
                    expression: self.expression.clone(),
                }));
            }
            start += end;
        }
        self.text.drain(..start);
        if self.text.trim().is_empty() {
            self.expression = None;
        }
        fragments
    }
}

fn queue(sender: &mpsc::Sender<Fragment>, fragments: Vec<Fragment>) -> Result<(), ApiError> {
    let permits = sender
        .try_reserve_many(fragments.len())
        .map_err(|error| match error {
            mpsc::error::TrySendError::Full(_) => ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "session_queue_full",
                "session is receiving text faster than it can synthesize",
            ),
            mpsc::error::TrySendError::Closed(_) => ApiError::unavailable(),
        })?;
    for (permit, item) in permits.zip(fragments) {
        permit.send(item);
    }
    Ok(())
}

pub(super) async fn upgrade(State(state): State<ServerState>, ws: WebSocketUpgrade) -> Response {
    ws.max_message_size(MAX_REQUEST_BYTES)
        .max_frame_size(MAX_REQUEST_BYTES)
        .on_upgrade(move |mut socket| async move {
            let terminal = session(&mut socket, &state).await;
            close_session(&mut socket, terminal).await;
        })
}

async fn session(socket: &mut WebSocket, state: &ServerState) -> Result<Option<Value>, ApiError> {
    let start = match timeout(SOCKET_TIMEOUT, read_request(socket)).await {
        Ok(Some(start)) => start?,
        Ok(None) => return Ok(None),
        Err(_) => return Err(ApiError::invalid("timed out waiting for start")),
    };
    let Command::Start {
        model,
        voice,
        language,
        request_id,
        expression,
        boundary,
    } = start
    else {
        return Err(ApiError::invalid(
            "send start as the first session operation",
        ));
    };
    let (sender, receiver) = mpsc::channel(QUEUED_FRAGMENTS);
    let mut sender = Some(sender);
    let mut synthesis = state.start(
        Input::Fragments(receiver),
        language,
        model.as_deref(),
        voice.as_deref(),
        request_id,
        expression,
    )?;
    let limit = synthesis.active.max_text_chars();
    let mut metadata = synthesis.metadata();
    metadata["max_text_chars"] = json!(limit);
    metadata["boundary"] = json!(boundary);
    if matches!(boundary, Boundary::Manual) {
        metadata["max_pending_chars"] = json!(manual_buffer_limit(limit));
    }
    if !send_json(socket, &metadata).await {
        return Ok(None);
    }

    let cancelled = synthesis.cancelled.clone();
    let mut deadline = Instant::now() + IDLE_TIMEOUT;
    let mut pending = Pending::default();
    loop {
        tokio::select! {
            biased;
            _ = cancelled.wait() => return Ok(Some(json!({"type": "cancelled", "request_id": synthesis.id}))),
            _ = sleep_until(deadline) => return Err(ApiError::invalid("speech session expired after 60 seconds of inactivity")),
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Text(text))) => {
                        let command = serde_json::from_str(text.as_str()).map_err(|error| ApiError::invalid(error.to_string()))?;
                        if matches!(command, Command::Cancel) {
                            return Ok(Some(json!({"type": "cancelled", "request_id": synthesis.id})));
                        }
                        let open = sender.as_ref().ok_or_else(|| ApiError::invalid("text input already finished"))?;
                        match command {
                            Command::Append { text, expression } => {
                                synthesis.active.validate_expression(expression.as_ref())?;
                                queue(open, pending.push(&text, expression, limit, boundary)?)?;
                            }
                            Command::Flush => {
                                let mut items = pending.drain(limit, true, boundary);
                                items.push(Fragment::Flush);
                                queue(open, items)?;
                            }
                            Command::Finish => {
                                queue(open, pending.drain(limit, true, boundary))?;
                                sender = None;
                            }
                            Command::Start { .. } => return Err(ApiError::invalid("session already started")),
                            Command::Cancel => unreachable!("cancel handled above"),
                        }
                        deadline = Instant::now() + IDLE_TIMEOUT;
                    }
                    Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                    Some(Ok(Message::Binary(_))) => return Err(ApiError::invalid("expected JSON text")),
                    Some(Ok(Message::Close(_))) => {
                        drop(sender);
                        drop(synthesis);
                        finish_close(socket).await;
                        return Ok(None);
                    }
                    Some(Err(_)) | None => return Ok(None),
                }
            }
            output = synthesis.audio.recv() => {
                let sent = match output {
                    Some(Output::Audio(pcm)) => send(socket, Message::Binary(pcm_bytes(pcm).into())).await,
                    Some(Output::Flushed(samples)) => send_json(socket, &json!({"type": "flushed", "samples": samples})).await,
                    None => {
                        let samples = synthesis.finish().await?;
                        return Ok(Some(json!({"type": "done", "request_id": synthesis.id, "samples": samples})));
                    }
                };
                if !sent {
                    return Ok(None);
                }
                deadline = Instant::now() + IDLE_TIMEOUT;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(parts: Vec<Fragment>) -> Vec<String> {
        parts
            .into_iter()
            .map(|item| match item {
                Fragment::Text(segment) => segment.text,
                Fragment::Flush => panic!("unexpected flush marker"),
            })
            .collect()
    }

    #[test]
    fn keeps_a_reference_override_until_its_pending_clause_is_drained() {
        let mut pending = Pending::default();
        let calm = || Expression {
            profile: Some("calm".into()),
            ..Expression::default()
        };
        assert!(pending
            .push("Please", Some(calm()), 50, Boundary::Clause)
            .unwrap()
            .is_empty());
        assert!(pending
            .push(" wait.", Some(calm()), 50, Boundary::Clause)
            .is_err());
        let mut parts = pending.push(" wait.", None, 50, Boundary::Clause).unwrap();
        let Some(Fragment::Text(part)) = parts.pop() else {
            panic!("expected one clause");
        };
        assert_eq!(part.text, "Please wait.");
        assert_eq!(part.expression.unwrap().profile.as_deref(), Some("calm"));
        let mut parts = pending.push("Ready.", None, 50, Boundary::Clause).unwrap();
        let Some(Fragment::Text(part)) = parts.pop() else {
            panic!("expected one clause");
        };
        assert!(part.expression.is_none());
    }

    #[test]
    fn incrementally_splits_complete_clauses_and_flushes_tail() {
        let mut pending = Pending {
            text: "你好".into(),
            ..Pending::default()
        };
        assert!(pending.drain(50, false, Boundary::Clause).is_empty());
        pending.text.push_str("？！今天是 3.14 吗？ Ready");
        assert_eq!(
            text(pending.drain(50, false, Boundary::Clause)),
            ["你好？！", "今天是 3.14 吗？"]
        );
        assert_eq!(text(pending.drain(50, true, Boundary::Clause)), ["Ready"]);
        assert!(pending.text.is_empty());
    }

    #[test]
    fn buffers_manual_clauses_and_decimal_points_at_append_boundaries() {
        let mut pending = Pending::default();
        assert!(pending
            .push("Testing 3.", None, 50, Boundary::Clause)
            .unwrap()
            .is_empty());
        assert_eq!(
            text(
                pending
                    .push("14 is fine.", None, 50, Boundary::Clause)
                    .unwrap()
            ),
            ["Testing 3.14 is fine."]
        );
        assert!(pending
            .push("Hello! Then continue.", None, 50, Boundary::Manual)
            .unwrap()
            .is_empty());
        assert_eq!(
            text(pending.drain(50, true, Boundary::Manual)),
            ["Hello! Then continue."]
        );
    }

    #[test]
    fn bounds_punctuation_free_text_without_splitting_utf8() {
        let mut pending = Pending {
            text: "一二三四五六七".into(),
            ..Pending::default()
        };
        assert_eq!(
            text(pending.drain(3, false, Boundary::Clause)),
            ["一二三", "四五六"]
        );
        assert_eq!(text(pending.drain(3, true, Boundary::Clause)), ["七"]);
    }
}
