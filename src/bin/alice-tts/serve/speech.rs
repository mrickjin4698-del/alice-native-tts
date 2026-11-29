use super::{
    pcm_bytes, synthesis_error, ApiError, Expression, Input, Output, Segment, ServerState,
    SpeechRequest, Synthesis, MAX_TEXT_CHARS,
};
use crate::wav_spec;
use axum::body::{Body, Bytes};
use axum::extract::{rejection::JsonRejection, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use axum::Json;
use futures_util::stream;
use serde::Deserialize;
use std::io::{self, Cursor};

const MAX_WAV_SAMPLES: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Format {
    Wav,
    Pcm,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SpeechInput {
    #[serde(alias = "text")]
    input: Option<String>,
    segments: Option<Vec<SegmentInput>>,
    expression: Option<Expression>,
    model: Option<String>,
    #[serde(alias = "voice_profile")]
    voice: Option<String>,
    language: Option<String>,
    request_id: Option<String>,
    response_format: Option<Format>,
    #[serde(default)]
    stream: bool,
    speed: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SegmentInput {
    text: String,
    expression: Option<Expression>,
}

fn speech_input(
    text: Option<String>,
    segments: Option<Vec<SegmentInput>>,
) -> Result<Input, ApiError> {
    match (text, segments) {
        (Some(text), None) => Ok(Input::Text(text)),
        (None, Some(segments)) if !segments.is_empty() && segments.len() <= 16 => {
            if segments
                .iter()
                .map(|p| p.text.chars().count())
                .sum::<usize>()
                > MAX_TEXT_CHARS
            {
                return Err(ApiError::invalid(
                    "combined segment text exceeds the request limit",
                ));
            }
            if segments[..segments.len() - 1].iter().any(|segment| {
                !segment
                    .text
                    .trim_end()
                    .ends_with(['.', '?', '!', ',', ';', '。', '？', '！', '，', '；', '、'])
            }) {
                return Err(ApiError::invalid(
                    "segments before a boundary must end in punctuation",
                ));
            }
            Ok(Input::Segments(
                segments
                    .into_iter()
                    .map(|segment| Segment {
                        text: segment.text,
                        expression: segment.expression.map(Expression::id),
                    })
                    .collect(),
            ))
        }
        _ => Err(ApiError::invalid("provide input or 1–16 segments")),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CancelInput {
    request_id: String,
}

pub(super) async fn cancel(
    State(state): State<ServerState>,
    input: Result<Json<CancelInput>, JsonRejection>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let Json(input) = input?;
    if state.cancel(&input.request_id) {
        Ok(Json(
            serde_json::json!({"cancelled": true, "request_id": input.request_id}),
        ))
    } else {
        Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "request_not_found",
            "request is no longer active",
        ))
    }
}

pub(super) async fn legacy_wav(
    State(state): State<ServerState>,
    input: Result<Json<SpeechRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) = input?;
    wav(state.start_text(request)?).await
}

pub(super) async fn synthesize(
    State(state): State<ServerState>,
    input: Result<Json<SpeechInput>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) = input?;
    if request.speed.is_some_and(|speed| speed != 1.0) {
        return Err(ApiError::invalid("only speed 1.0 is supported"));
    }
    let format = match (request.stream, request.response_format) {
        (true, None | Some(Format::Pcm)) | (false, Some(Format::Pcm)) => Format::Pcm,
        (false, None | Some(Format::Wav)) => Format::Wav,
        (true, Some(Format::Wav)) => return Err(ApiError::invalid("streaming requires PCM")),
    };
    let synthesis = state.start(
        speech_input(request.input, request.segments)?,
        request.language,
        request.model.as_deref(),
        request.voice.as_deref(),
        request.request_id,
        request.expression.map(Expression::id),
    )?;
    match format {
        Format::Wav => wav(synthesis).await,
        Format::Pcm => Ok(pcm(synthesis)),
    }
}

fn audio_response(content_type: &'static str, synthesis: &Synthesis, body: Body) -> Response {
    let mut response = Response::new(body);
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        "x-request-id",
        HeaderValue::from_str(&synthesis.id).expect("valid request ID"),
    );
    headers.insert(
        "x-sample-rate",
        HeaderValue::from(synthesis.active.sample_rate()),
    );
    headers.insert("x-audio-channels", HeaderValue::from_static("1"));
    response
}

async fn wav(mut synthesis: Synthesis) -> Result<Response, ApiError> {
    let mut bytes = Cursor::new(Vec::new());
    let mut wav = hound::WavWriter::new(&mut bytes, wav_spec(synthesis.active.sample_rate()))
        .map_err(synthesis_error)?;
    let mut samples = 0;
    let cancelled = synthesis.cancelled.clone();
    loop {
        let next = tokio::select! {
            biased;
            _ = cancelled.wait() => return Err(ApiError::cancelled()),
            next = synthesis.audio.recv() => next,
        };
        let Some(Output::Audio(pcm)) = next else {
            break;
        };
        samples += pcm.len();
        if samples > MAX_WAV_SAMPLES {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "audio_too_large",
                "result exceeds the WAV size limit; request a PCM stream",
            ));
        }
        let mut writer = wav.get_i16_writer(pcm.len() as u32);
        for sample in pcm {
            writer.write_sample(sample);
        }
        writer.flush().map_err(synthesis_error)?;
    }
    synthesis.finish().await?;
    wav.finalize().map_err(synthesis_error)?;
    Ok(audio_response(
        "audio/wav",
        &synthesis,
        Body::from(bytes.into_inner()),
    ))
}

fn pcm(synthesis: Synthesis) -> Response {
    let mut response = audio_response("audio/pcm", &synthesis, Body::empty());
    response
        .headers_mut()
        .insert("x-pcm-format", HeaderValue::from_static("s16le"));
    *response.body_mut() = Body::from_stream(stream::unfold(Some(synthesis), |state| async move {
        let mut synthesis = state?;
        let cancelled = synthesis.cancelled.clone();
        let next = tokio::select! {
            biased;
            _ = cancelled.wait() => {
                return Some((Err(io::Error::new(io::ErrorKind::Interrupted, "synthesis cancelled")), None));
            }
            next = synthesis.audio.recv() => next,
        };
        match next {
            Some(Output::Audio(pcm)) => Some((Ok(Bytes::from(pcm_bytes(pcm))), Some(synthesis))),
            Some(Output::Flushed(_)) => unreachable!("speech requests cannot flush"),
            None => match synthesis.finish().await {
                Ok(_) => None,
                Err(error) => Some((Err(io::Error::other(error.message)), None)),
            },
        }
    }));
    response
}
