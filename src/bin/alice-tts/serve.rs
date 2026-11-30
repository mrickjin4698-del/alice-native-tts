#[path = "serve/catalog.rs"]
mod catalog;
#[path = "serve/incremental.rs"]
mod incremental;
#[path = "serve/references.rs"]
mod references;
#[path = "serve/speech.rs"]
mod speech;
#[path = "serve/ui.rs"]
mod ui;

use super::invalid;
use alice_native_tts::session::{
    Device, Model, ModelInfo, ReferenceBank, ReferenceExpression as Expression, Session,
    SessionError, SessionOptions, SessionResult,
};
use axum::extract::{
    rejection::JsonRejection,
    ws::{close_code, CloseFrame, Message, WebSocket, WebSocketUpgrade},
    DefaultBodyLimit, State,
};
use axum::handler::Handler;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use catalog::{Catalog, Selection};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::future::IntoFuture;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex, RwLock, Weak,
};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot, Notify, OwnedSemaphorePermit, Semaphore};
use tokio::time::timeout;

const MAX_REQUEST_BYTES: usize = 16 * 1024;
const MAX_TEXT_CHARS: usize = 4096;
const SOCKET_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpeechRequest {
    text: String,
    language: Option<String>,
    expression: Option<Expression>,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Control {
    Cancel,
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    code: &'static str,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }

    fn invalid(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request", message)
    }

    fn unavailable() -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable",
            "no model is available",
        )
    }

    fn cancelled() -> Self {
        Self::new(StatusCode::CONFLICT, "cancelled", "synthesis cancelled")
    }
}

impl From<JsonRejection> for ApiError {
    fn from(rejection: JsonRejection) -> Self {
        Self::new(rejection.status(), "invalid_request", rejection.body_text())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(json!({
                "error": {"code": self.code, "message": self.message, "type": self.code},
            })),
        )
            .into_response()
    }
}

fn synthesis_error(error: impl std::fmt::Display) -> ApiError {
    eprintln!("alice-tts serve: {error}");
    ApiError::new(
        StatusCode::INTERNAL_SERVER_ERROR,
        "synthesis_failed",
        "synthesis failed",
    )
}

#[derive(Default)]
struct Cancellation {
    stopped: AtomicBool,
    changed: Notify,
}

impl Cancellation {
    fn cancel(&self) {
        self.stopped.store(true, Ordering::Relaxed);
        self.changed.notify_waiters();
    }

    fn is_cancelled(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }

    async fn wait(&self) {
        let changed = self.changed.notified();
        if !self.is_cancelled() {
            changed.await;
        }
    }
}

struct Segment {
    text: String,
    expression: Option<Expression>,
}

enum Input {
    Text(String),
    Segments(Vec<Segment>),
    Fragments(mpsc::Receiver<Fragment>),
}

enum Fragment {
    Text(Segment),
    Flush,
}

enum Output {
    Audio(Vec<i16>),
    Flushed(u64),
}

struct Job {
    input: Input,
    language: Option<String>,
    expression: Option<Expression>,
    cancelled: Arc<Cancellation>,
    audio: mpsc::Sender<Output>,
    done: oneshot::Sender<SessionResult<u64>>,
    _permit: Arc<OwnedSemaphorePermit>,
}

enum Work {
    Synthesis(Job),
    Reference {
        action: references::Action,
        done: oneshot::Sender<Result<Option<references::Reference>, ApiError>>,
        _permit: OwnedSemaphorePermit,
    },
    Activate {
        selection: Selection,
        done: oneshot::Sender<SessionResult<ActiveModel>>,
        _permit: OwnedSemaphorePermit,
    },
}

struct Synthesis {
    cancelled: Arc<Cancellation>,
    audio: mpsc::Receiver<Output>,
    done: oneshot::Receiver<SessionResult<u64>>,
    active: ActiveModel,
    reference_profiles: Vec<String>,
    id: String,
    _permit: Arc<OwnedSemaphorePermit>,
}

impl Synthesis {
    async fn finish(&mut self) -> Result<u64, ApiError> {
        match (&mut self.done).await.map_err(synthesis_error)? {
            Ok(samples) => Ok(samples),
            Err(SessionError::Cancelled) => Err(ApiError::cancelled()),
            Err(error) => Err(synthesis_error(error)),
        }
    }

    fn metadata(&self) -> Value {
        let mut metadata = json!({
            "type": "start",
            "request_id": self.id,
            "model": self.active.selection.model,
            "voice": self.active.selection.voice,
            "sample_rate": self.active.sample_rate(),
            "channels": 1,
            "pcm_format": "s16le",
            "streaming": self.active.info.streaming,
        });
        if !self.reference_profiles.is_empty() {
            metadata["reference_profiles"] = json!(self.reference_profiles);
        }
        metadata
    }
}

impl Drop for Synthesis {
    fn drop(&mut self) {
        self.cancelled.cancel();
    }
}

#[derive(Clone, Serialize)]
struct ActiveModel {
    #[serde(flatten)]
    selection: Selection,
    device: Device,
    info: ModelInfo,
    expressions: Vec<String>,
    accepts_reference_wav: bool,
    #[serde(skip)]
    references: Vec<references::Reference>,
    #[serde(skip)]
    reference_bank: ReferenceBank,
}

impl ActiveModel {
    fn validate_expression(&self, expression: Option<&Expression>) -> Result<(), ApiError> {
        expression.map_or(Ok(()), |expression| {
            expression
                .validate(&self.expressions)
                .map_err(|error| ApiError::invalid(error.to_string()))
        })
    }

    fn sample_rate(&self) -> u32 {
        self.info.sample_rate.expect("loaded model sample rate")
    }

    fn max_text_chars(&self) -> usize {
        self.info
            .max_text_chars()
            .unwrap_or(MAX_TEXT_CHARS)
            .min(MAX_TEXT_CHARS)
    }
}

struct RunningRequest {
    id: String,
    cancel: Weak<Cancellation>,
}

#[derive(Clone)]
struct ServerState {
    catalog: Arc<Catalog>,
    active: Arc<RwLock<Option<ActiveModel>>>,
    work: mpsc::Sender<Work>,
    available: Arc<Semaphore>,
    ids: Arc<AtomicU64>,
    running: Arc<Mutex<Option<RunningRequest>>>,
}

impl ServerState {
    fn active(&self) -> Option<ActiveModel> {
        self.active.read().expect("active model lock").clone()
    }

    fn reserve(&self) -> Result<OwnedSemaphorePermit, ApiError> {
        self.available
            .clone()
            .try_acquire_owned()
            .map_err(|_| ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "busy", "model is busy"))
    }

    fn start(
        &self,
        input: Input,
        language: Option<String>,
        model: Option<&str>,
        voice: Option<&str>,
        request_id: Option<String>,
        expression: Option<Expression>,
    ) -> Result<Synthesis, ApiError> {
        let permit = Arc::new(self.reserve()?);
        let active = self.active().ok_or_else(ApiError::unavailable)?;
        if model.is_some_and(|model| {
            model != active.selection.model && !matches!(model, "tts-1" | "tts-1-hd")
        }) || voice.is_some_and(|voice| voice != active.selection.voice)
        {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "selection_inactive",
                "activate this model and voice first",
            ));
        }
        if language
            .as_ref()
            .is_some_and(|language| !active.info.languages.contains(language))
        {
            return Err(ApiError::invalid("language is unsupported by this model"));
        }
        let limit = active.max_text_chars();
        let validate_text = |text: &str| {
            if text.trim().is_empty() || text.chars().count() > limit {
                Err(ApiError::invalid(format!(
                    "text must be non-empty and at most {limit} characters"
                )))
            } else {
                Ok(())
            }
        };
        active.validate_expression(expression.as_ref())?;
        let resolve = |text: &str, expression: Option<&Expression>| {
            active
                .reference_bank
                .select(expression, language.as_deref(), text)
                .0
                .to_owned()
        };
        let reference_profiles = match &input {
            Input::Text(text) => {
                validate_text(text)?;
                vec![resolve(text, expression.as_ref())]
            }
            Input::Segments(parts) => {
                let mut profiles = Vec::with_capacity(parts.len());
                for segment in parts {
                    validate_text(&segment.text)?;
                    active.validate_expression(segment.expression.as_ref())?;
                    profiles.push(resolve(
                        &segment.text,
                        segment.expression.as_ref().or(expression.as_ref()),
                    ));
                }
                profiles
            }
            Input::Fragments(_) => Vec::new(),
        };

        let id = match request_id {
            Some(id)
                if id.len() <= 64
                    && !id.is_empty()
                    && id
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')) =>
            {
                id
            }
            Some(_) => {
                return Err(ApiError::invalid(
                    "request_id must contain 1–64 letters, numbers, hyphens, or underscores",
                ))
            }
            None => format!("alice-{}", self.ids.fetch_add(1, Ordering::Relaxed)),
        };
        let cancelled = Arc::new(Cancellation::default());
        let (audio, pcm) = mpsc::channel(2);
        let (done, completion) = oneshot::channel();
        self.work
            .try_send(Work::Synthesis(Job {
                input,
                language,
                expression,
                cancelled: cancelled.clone(),
                audio,
                done,
                _permit: permit.clone(),
            }))
            .map_err(|_| ApiError::unavailable())?;
        *self.running.lock().expect("running request lock") = Some(RunningRequest {
            id: id.clone(),
            cancel: Arc::downgrade(&cancelled),
        });
        Ok(Synthesis {
            active,
            reference_profiles,
            cancelled,
            audio: pcm,
            done: completion,
            id,
            _permit: permit,
        })
    }

    fn start_text(&self, request: SpeechRequest) -> Result<Synthesis, ApiError> {
        self.start(
            Input::Text(request.text),
            request.language,
            None,
            None,
            None,
            request.expression,
        )
    }

    fn cancel(&self, id: &str) -> bool {
        let running = self.running.lock().expect("running request lock");
        if let Some(cancel) = running
            .as_ref()
            .filter(|request| request.id == id)
            .and_then(|request| request.cancel.upgrade())
        {
            cancel.cancel();
            true
        } else {
            false
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ActivateRequest {
    model: String,
    #[serde(alias = "voice_profile")]
    voice: Option<String>,
}

async fn activate(
    State(state): State<ServerState>,
    input: Result<Json<ActivateRequest>, JsonRejection>,
) -> Result<Json<ActiveModel>, ApiError> {
    let Json(request) = input?;
    let selection = state.catalog.select(request.model, request.voice)?;
    let permit = state.reserve()?;
    if let Some(active) = state
        .active()
        .filter(|active| active.selection == selection)
    {
        return Ok(Json(active));
    }
    let (done, result) = oneshot::channel();
    state
        .work
        .try_send(Work::Activate {
            selection,
            done,
            _permit: permit,
        })
        .map_err(|_| ApiError::unavailable())?;
    match result.await.map_err(|_| ApiError::unavailable())? {
        Ok(active) => Ok(Json(active)),
        Err(error) => {
            eprintln!("alice-tts serve: activation failed: {error}");
            Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "activation_failed",
                "failed to load the selected voice",
            ))
        }
    }
}

async fn health(State(state): State<ServerState>) -> Response {
    match state.active() {
        Some(active) => Json(json!({
            "status": "ready",
            "protocol_version": 1,
            "max_text_chars": active.max_text_chars(),
            "device": active.device,
            "model": active.info,
            "active": active.selection,
            "expressions": active.expressions,
        }))
        .into_response(),
        None => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "unavailable"})),
        )
            .into_response(),
    }
}

async fn capabilities(State(state): State<ServerState>) -> Json<Value> {
    let active = state.active();
    Json(json!({
        "protocol_version": 1,
        "speech": "/v1/audio/speech",
        "pcm_streaming": true,
        "response_formats": ["wav", "pcm"],
        "speech_session": {
            "url": "/v1/audio/sessions/ws",
            "operations": ["start", "append", "flush", "finish", "cancel"],
            "boundaries": ["clause", "manual"],
        },
        "model_activation": "/v1/models/activate",
        "expressions": "/v1/expressions",
        "expression_intensity": [0.0, 1.0],
        "automatic_reference": active.as_ref().is_some_and(|active| !active.reference_bank.profiles().is_empty()),
        "references": "/v1/references",
        "gpt_sovits_tts": "/tts",
        "cancellation": "/v1/audio/cancel",
        "max_text_chars": active.as_ref().map(ActiveModel::max_text_chars),
        "active": active,
    }))
}

async fn models(State(state): State<ServerState>) -> Json<Value> {
    let active = state.active();
    let data: Vec<_> = state
        .catalog
        .models
        .iter()
        .map(|(id, entry)| {
            json!({
                "id": id,
                "object": "model",
                "owned_by": "local",
                "active": active.as_ref().is_some_and(|active| active.selection.model == *id),
                "default_voice": entry.default_voice,
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data}))
}

async fn expressions(State(state): State<ServerState>) -> Json<Value> {
    let active = state.active();
    let data: Vec<_> = active
        .iter()
        .flat_map(|active| {
            active.expressions.iter().map(|id| {
                let mut entry = json!({"id": id, "mode": "reference"});
                if let Some(metadata) = active.reference_bank.profiles().get(id) {
                    entry["language"] = json!(metadata.language);
                    entry["tags"] = json!(metadata.tags);
                }
                entry
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data}))
}

async fn voices(State(state): State<ServerState>) -> Json<Value> {
    let active = state.active();
    let mut data = Vec::new();
    for (id, entry) in &state.catalog.models {
        for voice in entry.voices.keys() {
            data.push(json!({
                "id": voice, "model": id,
                "active": active.as_ref().is_some_and(|a| a.selection.model == *id && a.selection.voice == *voice),
            }));
        }
    }
    Json(json!({"object": "list", "data": data}))
}

async fn send(socket: &mut WebSocket, message: Message) -> bool {
    matches!(
        timeout(SOCKET_TIMEOUT, socket.send(message)).await,
        Ok(Ok(()))
    )
}

async fn send_json(socket: &mut WebSocket, value: &Value) -> bool {
    send(socket, Message::Text(value.to_string().into())).await
}

async fn finish_close(socket: &mut WebSocket) {
    // Polling the socket flushes tungstenite's queued close reply.
    let _ = timeout(SOCKET_TIMEOUT, async {
        while matches!(socket.recv().await, Some(Ok(_))) {}
    })
    .await;
}

async fn close_session(socket: &mut WebSocket, terminal: Result<Option<Value>, ApiError>) {
    let terminal = match terminal {
        Ok(Some(event)) => event,
        Ok(None) => return,
        Err(error) => json!({"type": "error", "code": error.code, "message": error.message}),
    };
    let close = CloseFrame {
        code: close_code::NORMAL,
        reason: "".into(),
    };
    if send_json(socket, &terminal).await && send(socket, Message::Close(Some(close))).await {
        finish_close(socket).await;
    }
}

async fn read_request<T: serde::de::DeserializeOwned>(
    socket: &mut WebSocket,
) -> Option<Result<T, ApiError>> {
    loop {
        match socket.recv().await? {
            Ok(Message::Text(text)) => {
                return Some(
                    serde_json::from_str(text.as_str())
                        .map_err(|error| ApiError::invalid(error.to_string())),
                );
            }
            Ok(Message::Ping(_) | Message::Pong(_)) => {}
            Ok(Message::Close(_)) => {
                finish_close(socket).await;
                return None;
            }
            Err(_) => return None,
            Ok(Message::Binary(_)) => return Some(Err(ApiError::invalid("expected JSON text"))),
        }
    }
}

fn pcm_bytes(pcm: Vec<i16>) -> Vec<u8> {
    pcm.into_iter().flat_map(i16::to_le_bytes).collect()
}

async fn upgrade(State(state): State<ServerState>, ws: WebSocketUpgrade) -> Response {
    ws.max_message_size(MAX_REQUEST_BYTES)
        .max_frame_size(MAX_REQUEST_BYTES)
        .on_upgrade(move |mut socket| async move {
            let terminal = legacy_stream(&mut socket, &state).await;
            close_session(&mut socket, terminal).await;
        })
}

async fn legacy_stream(
    socket: &mut WebSocket,
    state: &ServerState,
) -> Result<Option<Value>, ApiError> {
    let request = match timeout(SOCKET_TIMEOUT, read_request(socket)).await {
        Ok(Some(request)) => request?,
        Ok(None) => return Ok(None),
        Err(_) => {
            return Err(ApiError::invalid(
                "timed out waiting for a synthesis request",
            ))
        }
    };
    let mut synthesis = state.start_text(request)?;
    if !send_json(socket, &synthesis.metadata()).await {
        return Ok(None);
    }
    let cancel = synthesis.cancelled.clone();
    loop {
        tokio::select! {
            biased;
            _ = cancel.wait() => return Ok(Some(json!({"type": "cancelled"}))),
            incoming = socket.recv() => match incoming {
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                Some(Ok(Message::Text(text))) if matches!(
                    serde_json::from_str(text.as_str()), Ok(Control::Cancel)
                ) => return Ok(Some(json!({"type": "cancelled"}))),
                Some(Ok(Message::Text(_) | Message::Binary(_))) => {
                    return Err(ApiError::invalid("send only a cancel operation during synthesis"));
                }
                Some(Ok(Message::Close(_))) => {
                    drop(synthesis);
                    finish_close(socket).await;
                    return Ok(None);
                }
                Some(Err(_)) | None => return Ok(None),
            },
            audio = synthesis.audio.recv() => match audio {
                Some(Output::Audio(pcm)) => {
                    if !send(socket, Message::Binary(pcm_bytes(pcm).into())).await {
                        return Ok(None);
                    }
                }
                Some(Output::Flushed(_)) => unreachable!("legacy requests cannot flush"),
                None => return Ok(Some(json!({"type": "done", "samples": synthesis.finish().await?}))),
            }
        }
    }
}

fn run_job(session: &mut Session, mut job: Job, stopping: &AtomicBool, trace: bool) {
    let started = trace.then(std::time::Instant::now);
    let mut first_pcm = started;
    if trace {
        eprintln!("[alice-tts http] first_request event=begin");
    }
    let cancelled = || job.cancelled.is_cancelled() || stopping.load(Ordering::Relaxed);
    let mut synthesize = |text: &str, expression: Option<&Expression>| {
        session.synthesize_with_reference(
            text,
            job.language.as_deref(),
            expression.or(job.expression.as_ref()),
            &cancelled,
            |pcm| {
                if let Some(started) = first_pcm.take() {
                    eprintln!("[alice-tts http] first_request event=first_pcm elapsed_ms={:.3} samples={}",
                        started.elapsed().as_secs_f64() * 1000.0, pcm.len());
                }
                job.audio
                    .blocking_send(Output::Audio(pcm.to_vec()))
                    .map_err(|_| SessionError::Cancelled)
            },
        )
    };
    let result = match &mut job.input {
        Input::Text(text) => synthesize(text, None),
        Input::Segments(segments) => segments.iter().try_fold(0, |samples, segment| {
            Ok(samples + synthesize(&segment.text, segment.expression.as_ref())?)
        }),
        Input::Fragments(fragments) => (|| {
            let mut samples = 0;
            while let Some(fragment) = fragments.blocking_recv() {
                if cancelled() {
                    return Err(SessionError::Cancelled);
                }
                match fragment {
                    Fragment::Text(segment) => {
                        samples += synthesize(&segment.text, segment.expression.as_ref())?;
                    }
                    Fragment::Flush => job
                        .audio
                        .blocking_send(Output::Flushed(samples))
                        .map_err(|_| SessionError::Cancelled)?,
                }
            }
            Ok(samples)
        })(),
    };
    if let Some(started) = started {
        eprintln!(
            "[alice-tts http] first_request event=end elapsed_ms={:.3} samples={} ok={}",
            started.elapsed().as_secs_f64() * 1000.0,
            result.as_ref().copied().unwrap_or(0),
            result.is_ok()
        );
    }
    let _ = job.done.send(result);
}

struct Loader {
    catalog: Arc<Catalog>,
    reference_store: Option<references::Store>,
    options: SessionOptions,
    warmup: Option<String>,
    stopping: Arc<AtomicBool>,
}

impl Loader {
    fn load(&self, model: Model, selection: &Selection) -> SessionResult<(ActiveModel, Session)> {
        let device = self.catalog.device(selection, self.options.device);
        let options = SessionOptions {
            device,
            ..self.options.clone()
        };
        let cancelled = || self.stopping.load(Ordering::Relaxed);
        let mut session = Session::load_with_reference_management(
            model,
            &options,
            self.reference_store.is_some(),
            &cancelled,
        )?;
        let accepts_reference_wav = session.accepts_reference_wav();
        let mut references = Vec::new();
        if let Some(store) = self
            .reference_store
            .as_ref()
            .filter(|_| accepts_reference_wav)
        {
            references = store.load(
                selection,
                self.catalog.path(selection),
                &mut session,
                &cancelled,
            )?;
        }
        if let Some(text) = &self.warmup {
            session.synthesize(text, None, &cancelled, |_| Ok(()))?;
        }
        let info = session.info().clone();
        let expressions = session.expressions();
        Ok((
            ActiveModel {
                selection: selection.clone(),
                device,
                info,
                expressions,
                accepts_reference_wav,
                references,
                reference_bank: session.reference_bank().clone(),
            },
            session,
        ))
    }

    fn change_reference(
        &self,
        session: &mut Option<Session>,
        active: &RwLock<Option<ActiveModel>>,
        action: references::Action,
    ) -> Result<Option<references::Reference>, ApiError> {
        let mut current = active
            .read()
            .expect("active model lock")
            .clone()
            .ok_or_else(ApiError::unavailable)?;
        let store = self
            .reference_store
            .as_ref()
            .ok_or_else(ApiError::unavailable)?;
        let session = session.as_mut().ok_or_else(ApiError::unavailable)?;
        let result = store.change(
            &current.selection,
            self.catalog.path(&current.selection),
            &mut current.references,
            session,
            action,
            &|| self.stopping.load(Ordering::Relaxed),
        )?;
        current.expressions = session.expressions();
        current.reference_bank = session.reference_bank().clone();
        *active.write().expect("active model lock") = Some(current);
        Ok(result)
    }

    fn activate(
        &self,
        target: Selection,
        current: &mut Option<Session>,
        active: &RwLock<Option<ActiveModel>>,
    ) -> SessionResult<ActiveModel> {
        let model = Model::open(self.catalog.path(&target))?;
        let previous = active.write().expect("active model lock").take();
        drop(current.take());
        match self.load(model, &target) {
            Ok((model, session)) => {
                *current = Some(session);
                *active.write().expect("active model lock") = Some(model.clone());
                Ok(model)
            }
            Err(error) => {
                if let Some(previous) = previous {
                    let selection = previous.selection;
                    match Model::open(self.catalog.path(&selection))
                        .and_then(|model| self.load(model, &selection))
                    {
                        Ok((restored, session)) => {
                            *current = Some(session);
                            *active.write().expect("active model lock") = Some(restored);
                        }
                        Err(rollback) => eprintln!(
                            "alice-tts serve: restoring previous model failed: {rollback}"
                        ),
                    }
                }
                Err(error)
            }
        }
    }
}

pub(super) fn run(
    path: PathBuf,
    use_catalog: bool,
    options: SessionOptions,
    warmup: Option<String>,
    reference_store: Option<PathBuf>,
    bind: SocketAddr,
) -> SessionResult<()> {
    let catalog = Arc::new(if use_catalog {
        Catalog::open(&path)?
    } else {
        Catalog::single(path)
    });
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let listener = runtime.block_on(TcpListener::bind(bind))?;
    let address = listener.local_addr()?;
    let (work, mut pending) = mpsc::channel(1);
    let (ready, startup) = std::sync::mpsc::sync_channel::<SessionResult<()>>(1);
    let stopping = Arc::new(AtomicBool::new(false));
    let active = Arc::new(RwLock::new(None));
    let worker_active = active.clone();
    let loader = Loader {
        catalog: catalog.clone(),
        reference_store: reference_store.map(references::Store::open).transpose()?,
        options,
        warmup,
        stopping: stopping.clone(),
    };
    // Model creation, inference, and teardown stay on one thread.
    let worker = std::thread::Builder::new()
        .name("alice-tts-inference".into())
        .spawn(move || {
            let mut session = None;
            let result = loader
                .activate(loader.catalog.initial(), &mut session, &worker_active)
                .map(|_| ());
            let loaded = result.is_ok();
            if ready.send(result).is_err() || !loaded {
                return;
            }
            let mut trace = std::env::var_os("ALICE_NATIVE_TTS_TRT_TRACE_STAGES")
                .is_some_and(|value| value == "1");
            while let Some(work) = pending.blocking_recv() {
                match work {
                    Work::Synthesis(job) => {
                        if let Some(session) = &mut session {
                            run_job(session, job, &loader.stopping, std::mem::take(&mut trace));
                        } else {
                            let _ = job.done.send(Err(invalid("no model is available")));
                        }
                    }
                    Work::Reference {
                        action,
                        done,
                        _permit,
                    } => {
                        let _ = done.send(loader.change_reference(
                            &mut session,
                            &worker_active,
                            action,
                        ));
                    }
                    Work::Activate {
                        selection,
                        done,
                        _permit,
                    } => {
                        let _ = done.send(loader.activate(selection, &mut session, &worker_active));
                    }
                }
            }
        })?;
    startup
        .recv()
        .map_err(|_| invalid("model worker stopped during startup"))??;
    let state = ServerState {
        catalog,
        active,
        work,
        available: Arc::new(Semaphore::new(1)),
        ids: Arc::new(AtomicU64::new(1)),
        running: Arc::new(Mutex::new(None)),
    };
    let app = Router::new()
        .route("/", get(ui::index))
        .route("/ui/style.css", get(ui::style))
        .route("/ui/app.js", get(ui::script))
        .route("/healthz", get(health))
        .route("/health", get(health))
        .route("/v1/capabilities", get(capabilities))
        .route("/v1/models", get(models))
        .route("/v1/models/activate", post(activate))
        .route("/v1/voices", get(voices))
        .route("/v1/expressions", get(expressions))
        .route(
            "/v1/references",
            get(references::list)
                .post(references::add.layer(DefaultBodyLimit::max(references::MAX_REQUEST_BYTES))),
        )
        .route("/v1/references/{id}", delete(references::delete))
        .route("/tts", get(speech::compat_get).post(speech::compat_post))
        .route("/v1/tts", post(speech::legacy_wav))
        .route("/v1/tts/ws", get(upgrade))
        .route("/v1/audio/speech", post(speech::synthesize))
        .route("/v1/audio/cancel", post(speech::cancel))
        .route("/v1/audio/sessions/ws", get(incremental::upgrade))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
        .with_state(state);
    eprintln!("alice-tts listening on http://{address}");
    let result = runtime.block_on(async move {
        tokio::select! {
            result = axum::serve(listener, app).into_future() => result,
            signal = tokio::signal::ctrl_c() => signal,
        }
    });
    stopping.store(true, Ordering::Relaxed);
    drop(runtime);
    worker
        .join()
        .map_err(|_| invalid("model worker panicked"))?;
    Ok(result?)
}
