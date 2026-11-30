use super::{
    pcm_bytes, ApiError, Expression, Input, Output, Segment, ServerState, SpeechRequest, Synthesis,
    MAX_TEXT_CHARS,
};
use axum::body::{Body, Bytes};
use axum::extract::{
    rejection::{JsonRejection, QueryRejection},
    Query, State,
};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use axum::Json;
use futures_util::stream;
use serde::Deserialize;
use std::io;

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
                        expression: segment.expression,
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CompatInput {
    text: String,
    text_lang: Option<String>,
    #[serde(alias = "ref_audio_path")]
    reference_id: Option<String>,
    media_type: Option<CompatFormat>,
    streaming_mode: Option<StreamingMode>,
    speed_factor: Option<f64>,
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum CompatFormat {
    #[default]
    Wav,
    #[serde(alias = "pcm")]
    Raw,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StreamingMode {
    Bool(bool),
    Number(u8),
    Text(String),
}

impl StreamingMode {
    fn enabled(self) -> Result<bool, ApiError> {
        match self {
            Self::Bool(value) => Ok(value),
            Self::Number(mode @ (0 | 1)) => Ok(mode == 1),
            Self::Text(value) if matches!(value.as_str(), "true" | "1") => Ok(true),
            Self::Text(value) if matches!(value.as_str(), "false" | "0") => Ok(false),
            _ => Err(ApiError::invalid(
                "streaming_mode must be false, true, 0, or 1",
            )),
        }
    }
}

pub(super) async fn compat_get(
    State(state): State<ServerState>,
    input: Result<Query<CompatInput>, QueryRejection>,
) -> Result<Response, ApiError> {
    let Query(input) = input
        .map_err(|error| ApiError::new(error.status(), "invalid_request", error.body_text()))?;
    compat(&state, input).await
}

pub(super) async fn compat_post(
    State(state): State<ServerState>,
    input: Result<Json<CompatInput>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(input) = input?;
    compat(&state, input).await
}

async fn compat(state: &ServerState, input: CompatInput) -> Result<Response, ApiError> {
    if input.speed_factor.is_some_and(|speed| speed != 1.0) {
        return Err(ApiError::invalid("only speed_factor 1.0 is supported"));
    }
    let stream = input
        .streaming_mode
        .map(StreamingMode::enabled)
        .transpose()?
        .unwrap_or(false);
    let expression = input
        .reference_id
        .filter(|id| !id.is_empty())
        .map(|profile| Expression {
            profile: Some(profile),
            ..Expression::default()
        });
    let language = input
        .text_lang
        .map(|lang| lang.strip_prefix("all_").unwrap_or(&lang).to_owned());
    let synthesis = state.start(
        Input::Text(input.text),
        language,
        None,
        None,
        None,
        expression,
    )?;
    match (input.media_type.unwrap_or_default(), stream) {
        (CompatFormat::Wav, false) => wav(synthesis).await,
        (CompatFormat::Raw, false) => buffered(synthesis, "audio/raw", false).await,
        (CompatFormat::Wav, true) => Ok(stream_pcm(synthesis, "audio/wav", true)),
        (CompatFormat::Raw, true) => Ok(stream_pcm(synthesis, "audio/raw", false)),
    }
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
        request.expression,
    )?;
    match format {
        Format::Wav => wav(synthesis).await,
        Format::Pcm => Ok(stream_pcm(synthesis, "audio/pcm", false)),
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
    headers.insert(
        "x-reference-profiles",
        HeaderValue::from_str(&synthesis.reference_profiles.join(","))
            .expect("valid reference IDs"),
    );
    response
}

// RIFF uses an all-ones length for a live stream with no known sample count.
fn wav_header(rate: u32, data_bytes: Option<u32>) -> Vec<u8> {
    let mut header = Vec::with_capacity(44);
    header.extend_from_slice(b"RIFF");
    header.extend_from_slice(&data_bytes.map_or(u32::MAX, |size| size + 36).to_le_bytes());
    header.extend_from_slice(b"WAVEfmt ");
    header.extend_from_slice(&16u32.to_le_bytes());
    header.extend_from_slice(&1u16.to_le_bytes()); // PCM
    header.extend_from_slice(&1u16.to_le_bytes()); // mono
    header.extend_from_slice(&rate.to_le_bytes());
    header.extend_from_slice(&(rate * 2).to_le_bytes());
    header.extend_from_slice(&2u16.to_le_bytes());
    header.extend_from_slice(&16u16.to_le_bytes());
    header.extend_from_slice(b"data");
    header.extend_from_slice(&data_bytes.unwrap_or(u32::MAX).to_le_bytes());
    header
}

async fn wav(synthesis: Synthesis) -> Result<Response, ApiError> {
    buffered(synthesis, "audio/wav", true).await
}

async fn buffered(
    mut synthesis: Synthesis,
    content_type: &'static str,
    wav: bool,
) -> Result<Response, ApiError> {
    let mut bytes = if wav {
        wav_header(synthesis.active.sample_rate(), None)
    } else {
        Vec::new()
    };
    let header_bytes = bytes.len();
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
        if (bytes.len() - header_bytes) / 2 + pcm.len() > MAX_WAV_SAMPLES {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "audio_too_large",
                "result exceeds the WAV size limit; request a PCM stream",
            ));
        }
        bytes.extend(pcm.into_iter().flat_map(i16::to_le_bytes));
    }
    synthesis.finish().await?;
    if wav {
        let header = wav_header(
            synthesis.active.sample_rate(),
            Some((bytes.len() - header_bytes) as u32),
        );
        bytes[..header_bytes].copy_from_slice(&header);
    }
    Ok(audio_response(content_type, &synthesis, Body::from(bytes)))
}

fn stream_pcm(synthesis: Synthesis, content_type: &'static str, wav: bool) -> Response {
    let mut response = audio_response(content_type, &synthesis, Body::empty());
    let prefix = wav.then(|| wav_header(synthesis.active.sample_rate(), None));
    response
        .headers_mut()
        .insert("x-pcm-format", HeaderValue::from_static("s16le"));
    *response.body_mut() = Body::from_stream(stream::unfold(
        Some((synthesis, prefix)),
        |state| async move {
            let (mut synthesis, prefix) = state?;
            let cancelled = synthesis.cancelled.clone();
            let next = tokio::select! {
                biased;
                _ = cancelled.wait() => {
                    return Some((Err(io::Error::new(io::ErrorKind::Interrupted, "synthesis cancelled")), None));
                }
                next = synthesis.audio.recv() => next,
            };
            match next {
                Some(Output::Audio(pcm)) => {
                    let pcm = pcm_bytes(pcm);
                    let bytes = match prefix {
                        Some(mut header) => {
                            header.extend(pcm);
                            header
                        }
                        None => pcm,
                    };
                    Some((Ok(Bytes::from(bytes)), Some((synthesis, None))))
                }
                Some(Output::Flushed(_)) => unreachable!("speech requests cannot flush"),
                None => match synthesis.finish().await {
                    Ok(_) => None,
                    Err(error) => Some((Err(io::Error::other(error.message)), None)),
                },
            }
        },
    ));
    response
}
