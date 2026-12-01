//! Local-only data preparation and GPT-SoVITS fine-tuning control panel.

#[path = "train/process.rs"]
mod process;

use super::{invalid, string, SessionResult};
use axum::extract::{DefaultBodyLimit, Path as RoutePath, Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

const HELP: &str = "\
alice-tts train-ui --gpt-sovits-root DIR --training-root DIR
                   [--python PATH] [--bind 127.0.0.1:8091]
";
const JOBS_SHOWN: usize = 50;
const LOG_TAIL_BYTES: u64 = 32 * 1024;
const MAX_CLIP_BYTES: u64 = 8 * 1024 * 1024;

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "UPPERCASE")]
enum Language {
    Auto,
    Zh,
    En,
    Ja,
    Ko,
    Yue,
}

#[derive(Deserialize, Serialize)]
enum Family {
    #[serde(rename = "v2Pro")]
    V2Pro,
    #[serde(rename = "v2ProPlus")]
    V2ProPlus,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Stages {
    Both,
    Sovits,
    Gpt,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Precision {
    Mixed,
    Fp32,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TrainOptions {
    name: String,
    stages: Stages,
    precision: Precision,
    sovits_epochs: u16,
    gpt_epochs: u16,
    sovits_batch: u16,
    gpt_batch: u16,
    save_interval: u16,
    dpo: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
enum JobSpec {
    Slice {
        source: PathBuf,
        language: Language,
        threshold: i8,
        min_length: u16,
    },
    Transcribe {
        audio_dir: PathBuf,
        language: Language,
    },
    Prepare {
        audio_dir: PathBuf,
        labels: String,
        family: Family,
        gpu: u8,
    },
    Train {
        dataset_id: String,
        gpu: u8,
        options: TrainOptions,
    },
}

impl JobSpec {
    fn action(&self) -> &'static str {
        match self {
            Self::Slice { .. } => "slice",
            Self::Transcribe { .. } => "transcribe",
            Self::Prepare { .. } => "prepare",
            Self::Train { .. } => "train",
        }
    }

    fn validate(&self, app: &App) -> ApiResult<()> {
        let problem = match self {
            Self::Slice {
                source,
                language,
                threshold,
                min_length,
            } if !source.is_absolute()
                || !(-65..=-15).contains(threshold)
                || !(1000..=15_000).contains(min_length)
                || matches!(language, Language::Auto) =>
            {
                "Use an absolute audio path, a label language, a threshold of -65 to -15 dB and a minimum clip length of 1000 to 15000 ms"
            }
            Self::Transcribe { audio_dir, .. } | Self::Prepare { audio_dir, .. }
                if !audio_dir.is_absolute() =>
            {
                "Use an absolute path to the WAV directory"
            }
            Self::Prepare { labels, .. } if labels.trim().is_empty() => "Enter the WAV labels",
            Self::Train {
                dataset_id,
                options,
                ..
            } => {
                let dataset = app.job_path(dataset_id)?;
                let descriptor = read_json(&dataset.join("job.json"));
                let outcome = read_json(&dataset.join("result.json"));
                if descriptor["action"] != "prepare" || outcome["status"] != "completed" {
                    return Err(ApiError::bad("Select a successfully prepared dataset"));
                }
                let name = options.name.as_bytes();
                if name.is_empty()
                    || name.len() > 48
                    || !name[0].is_ascii_alphanumeric()
                    || !name
                        .iter()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
                {
                    "Use a model name of 1 to 48 letters, digits, underscores or hyphens, starting with a letter or digit"
                } else if !(1..=300).contains(&options.sovits_epochs)
                    || !(1..=300).contains(&options.gpt_epochs)
                    || !(1..=64).contains(&options.sovits_batch)
                    || !(1..=64).contains(&options.gpt_batch)
                    || options.save_interval == 0
                    || (!matches!(options.stages, Stages::Gpt)
                        && options.sovits_epochs < options.save_interval)
                    || (!matches!(options.stages, Stages::Sovits)
                        && options.gpt_epochs < options.save_interval)
                {
                    "Set epochs to 1–300, batch sizes to 1–64, and a save interval within the selected epoch count"
                } else {
                    return Ok(());
                }
            }
            _ => return Ok(()),
        };
        Err(ApiError::bad(problem))
    }
}

struct Active {
    id: String,
    cancel: Arc<AtomicBool>,
}

struct App {
    root: PathBuf,
    upstream: PathBuf,
    python: PathBuf,
    runner: PathBuf,
    bind: SocketAddr,
    active: Mutex<Option<Active>>,
    _lock: File,
}

impl App {
    fn job_path(&self, id: &str) -> ApiResult<PathBuf> {
        if id.len() > 32
            || !id
                .strip_prefix("run-")
                .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric()))
        {
            return Err(ApiError(StatusCode::NOT_FOUND, "Unknown job".into()));
        }
        let path = self.root.join(id);
        if !path.join("job.json").is_file() {
            return Err(ApiError(StatusCode::NOT_FOUND, "Unknown job".into()));
        }
        Ok(path)
    }
}

struct ApiError(StatusCode, String);
type ApiResult<T> = std::result::Result<T, ApiError>;

impl ApiError {
    fn bad(message: &str) -> Self {
        Self(StatusCode::BAD_REQUEST, message.into())
    }

    fn internal(error: impl std::fmt::Display) -> Self {
        Self(StatusCode::INTERNAL_SERVER_ERROR, error.to_string())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": self.1}))).into_response()
    }
}

fn read_json(path: &Path) -> Value {
    fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or(Value::Null)
}

fn write_json(path: &Path, value: &impl Serialize) -> SessionResult<()> {
    let mut file = tempfile::NamedTempFile::new_in(path.parent().expect("job path has a parent"))?;
    serde_json::to_writer(&mut file, value)?;
    file.persist(path).map_err(|error| error.error)?;
    Ok(())
}

fn snapshot(path: &Path, active: Option<&str>) -> Value {
    let descriptor = read_json(&path.join("job.json"));
    let id = descriptor["id"].as_str().unwrap_or_default();
    let outcome = read_json(&path.join("result.json"));
    let status = outcome["status"].as_str().unwrap_or(if active == Some(id) {
        "running"
    } else {
        "interrupted"
    });
    let family = match (descriptor["family"].as_str(), descriptor["action"].as_str()) {
        (None, Some("prepare" | "train")) => read_json(&path.join("report.json"))["family"].clone(),
        _ => descriptor["family"].clone(),
    };
    json!({
        "id": id, "action": descriptor["action"], "created": descriptor["created"],
        "status": status, "message": outcome["message"], "family": family
    })
}

fn tail(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let start = file.metadata()?.len().saturating_sub(LOG_TAIL_BYTES);
    file.seek(SeekFrom::Start(start))?;
    let mut data = Vec::new();
    file.take(LOG_TAIL_BYTES).read_to_end(&mut data)?;
    Ok(String::from_utf8_lossy(&data).into_owned())
}

fn supervise(app: &App, job: &Path, cancel: &AtomicBool) {
    let outcome = match process::run(&app.python, &app.runner, &app.upstream, job, cancel) {
        Ok(process::Outcome::Completed) => json!({"status": "completed"}),
        Ok(process::Outcome::Cancelled) => json!({"status": "cancelled"}),
        Err(error) => json!({"status": "failed", "message": error.to_string()}),
    };
    if let Err(error) = write_json(&job.join("result.json"), &outcome) {
        eprintln!(
            "alice-tts train-ui: unable to record outcome for {}: {error}",
            job.display()
        );
    }
    *app.active.lock().unwrap() = None;
}

async fn create_job(
    State(app): State<Arc<App>>,
    Json(spec): Json<JobSpec>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    spec.validate(&app)?;
    let mut active = app.active.lock().unwrap();
    if active.is_some() {
        return Err(ApiError(
            StatusCode::CONFLICT,
            "A job is already running".into(),
        ));
    }
    let directory = tempfile::Builder::new()
        .prefix("run-")
        .tempdir_in(&app.root)
        .map_err(ApiError::internal)?;
    let id = directory
        .path()
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let family = match &spec {
        JobSpec::Prepare { family, .. } => Some(family),
        _ => None,
    };
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    write_json(&directory.path().join("request.json"), &spec).map_err(ApiError::internal)?;
    write_json(
        &directory.path().join("job.json"),
        &json!({"id": id, "action": spec.action(), "created": created, "family": family}),
    )
    .map_err(ApiError::internal)?;
    let job = directory.keep();
    let cancel = Arc::new(AtomicBool::new(false));
    *active = Some(Active {
        id: id.clone(),
        cancel: cancel.clone(),
    });
    drop(active);
    tokio::task::spawn_blocking(move || supervise(&app, &job, &cancel));
    Ok((StatusCode::ACCEPTED, Json(json!({"id": id}))))
}

async fn list_jobs(State(app): State<Arc<App>>) -> ApiResult<Json<Value>> {
    let active = app
        .active
        .lock()
        .unwrap()
        .as_ref()
        .map(|job| job.id.clone());
    let mut jobs: Vec<_> = fs::read_dir(&app.root)
        .map_err(ApiError::internal)?
        .filter_map(std::result::Result::ok)
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .map(|entry| snapshot(&entry.path(), active.as_deref()))
        .filter(|row| row["id"].as_str().is_some_and(|id| !id.is_empty()))
        .collect();
    jobs.sort_unstable_by_key(|row| std::cmp::Reverse(row["created"].as_u64().unwrap_or(0)));
    jobs.truncate(JOBS_SHOWN);
    Ok(Json(json!({"jobs": jobs, "active": active})))
}

async fn show_job(
    State(app): State<Arc<App>>,
    RoutePath(id): RoutePath<String>,
) -> ApiResult<Json<Value>> {
    let job = app.job_path(&id)?;
    let active = app
        .active
        .lock()
        .unwrap()
        .as_ref()
        .map(|job| job.id.clone());
    let mut record = snapshot(&job, active.as_deref());
    record["progress"] = read_json(&job.join("progress.json"));
    record["report"] = read_json(&job.join("report.json"));
    record["log"] = json!(tail(&job.join("job.log")).unwrap_or_default());
    Ok(Json(record))
}

async fn cancel_job(
    State(app): State<Arc<App>>,
    RoutePath(id): RoutePath<String>,
) -> ApiResult<StatusCode> {
    let active = app.active.lock().unwrap();
    let job = active.as_ref().filter(|job| job.id == id).ok_or_else(|| {
        ApiError(
            StatusCode::CONFLICT,
            "The requested job is no longer running".into(),
        )
    })?;
    job.cancel.store(true, Ordering::Relaxed);
    Ok(StatusCode::ACCEPTED)
}

async fn play_clip(
    State(app): State<Arc<App>>,
    RoutePath((id, index)): RoutePath<(String, u32)>,
) -> ApiResult<impl IntoResponse> {
    let job = app.job_path(&id)?;
    if read_json(&job.join("job.json"))["action"] != "slice" {
        return Err(ApiError(StatusCode::NOT_FOUND, "Unknown clip".into()));
    }
    let clip = job.join("clips").join(format!("clip-{index:06}.wav"));
    let data =
        File::open(clip).map_err(|_| ApiError(StatusCode::NOT_FOUND, "Unknown clip".into()))?;
    let mut bytes = Vec::new();
    data.take(MAX_CLIP_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(ApiError::internal)?;
    if bytes.len() as u64 > MAX_CLIP_BYTES {
        return Err(ApiError(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Clip too large to preview".into(),
        ));
    }
    Ok(([(header::CONTENT_TYPE, "audio/wav")], bytes))
}

async fn local_only(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    let port = app.bind.port();
    let address = app.bind.to_string();
    let localhost = format!("localhost:{port}");
    let host = request
        .headers()
        .get(header::HOST)
        .and_then(|value| value.to_str().ok());
    let origin = request.headers().get(header::ORIGIN);
    if !host.is_some_and(|value| value == address || value == localhost)
        || origin
            .is_some_and(|value| host.is_none_or(|host| value != format!("http://{host}").as_str()))
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut response = next.run(request).await;
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
    response
}

async fn index() -> impl IntoResponse {
    (
        [(header::CONTENT_SECURITY_POLICY, "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")],
        Html(include_str!("train/index.html")),
    )
}

async fn style() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
        include_str!("train/style.css"),
    )
}

async fn script() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
        include_str!("train/app.js"),
    )
}

pub(super) fn run(args: impl IntoIterator<Item = OsString>) -> SessionResult<()> {
    let mut root = None;
    let mut upstream = None;
    let mut python = None;
    let mut bind = SocketAddr::from(([127, 0, 0, 1], 8091));
    let mut args = args.into_iter();
    while let Some(flag) = args.next() {
        let flag = string(flag, "flag")?;
        if matches!(flag.as_str(), "--help" | "-h") {
            print!("{HELP}");
            return Ok(());
        }
        let value = args
            .next()
            .ok_or_else(|| invalid(format!("{flag} requires a value")))?;
        match flag.as_str() {
            "--training-root" => root = Some(std::path::absolute(value)?),
            "--gpt-sovits-root" => upstream = Some(std::path::absolute(value)?),
            "--python" => python = Some(std::path::absolute(value)?),
            "--bind" => {
                bind = string(value, "bind address")?.parse().map_err(|_| {
                    invalid("Use a loopback IP address and port, for example 127.0.0.1:8091")
                })?
            }
            _ => return Err(invalid(format!("unknown training option {flag}"))),
        }
    }
    if !bind.ip().is_loopback() {
        return Err(invalid("train-ui must bind to a loopback IP address"));
    }
    let root = root.ok_or_else(|| invalid("train-ui requires --training-root"))?;
    let upstream = upstream.ok_or_else(|| invalid("train-ui requires --gpt-sovits-root"))?;
    if !upstream.join("GPT_SoVITS/s2_train.py").is_file()
        || !upstream.join("GPT_SoVITS/s1_train.py").is_file()
    {
        return Err(invalid(
            "The training entry points are missing from the GPT-SoVITS installation",
        ));
    }
    let python = python.unwrap_or_else(|| upstream.join("runtime/python.exe"));
    if !python.is_file() {
        return Err(invalid("Set --python to the GPT-SoVITS Python interpreter"));
    }
    fs::create_dir_all(&root)?;
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(root.join(".alice-training.lock"))?;
    lock.try_lock()
        .map_err(|error| invalid(format!("Cannot lock the training directory: {error}")))?;
    let runner = tempfile::Builder::new().suffix(".py").tempfile_in(&root)?;
    fs::write(runner.path(), include_bytes!("train/pipeline.py"))?;

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(async move {
            let listener = tokio::net::TcpListener::bind(bind).await?;
            let app = Arc::new(App {
                root,
                upstream,
                python,
                runner: runner.path().to_owned(),
                bind: listener.local_addr()?,
                active: Mutex::new(None),
                _lock: lock,
            });
            let router = Router::new()
                .route("/", get(index))
                .route("/style.css", get(style))
                .route("/app.js", get(script))
                .route("/api/jobs", get(list_jobs).post(create_job))
                .route("/api/jobs/{id}", get(show_job))
                .route("/api/jobs/{id}/cancel", post(cancel_job))
                .route("/api/jobs/{id}/clips/{index}", get(play_clip))
                .layer(DefaultBodyLimit::max(4 * 1024 * 1024))
                .layer(middleware::from_fn_with_state(app.clone(), local_only))
                .with_state(app.clone());

            println!("Alice training UI http://{}", app.bind);
            axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    let _ = tokio::signal::ctrl_c().await;
                    if let Some(job) = app.active.lock().unwrap().as_ref() {
                        job.cancel.store(true, Ordering::Relaxed);
                    }
                })
                .await?;
            Ok(())
        })
}
