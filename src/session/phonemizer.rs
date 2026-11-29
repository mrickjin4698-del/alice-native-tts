use super::{
    check, existing_file, invalid,
    python_worker::{select_python, Launch, Process},
    SessionError, SessionOptions, SessionResult,
};
use serde::Deserialize;
use serde_json::json;

pub(crate) const LANGUAGES: &[&str] = &["auto", "zh", "en", "yue", "ja", "ko"];

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Event {
    Ready,
    Phonemes { phones: Vec<String> },
    Error { message: String },
}

pub(crate) struct Phonemizer {
    launch: Launch,
    worker: Option<Process<Event>>,
}

impl Phonemizer {
    pub(super) fn load(
        options: &SessionOptions,
        cancelled: &impl Fn() -> bool,
    ) -> SessionResult<Self> {
        let root = options
            .gpt_sovits_root
            .as_ref()
            .ok_or_else(|| invalid("the multilingual phonemizer requires --gpt-sovits-root"))?;
        let runtime_root = std::path::absolute(root)?;
        existing_file(
            runtime_root.join("GPT_SoVITS/text/cleaner.py"),
            "GPT-SoVITS text cleaner",
        )?;
        let bundled = runtime_root.join(if cfg!(windows) {
            "runtime/python.exe"
        } else {
            "runtime/bin/python"
        });
        let launch = Launch {
            name: "GPT-SoVITS phonemizer",
            script: include_str!("../../tools/gpt-sovits-phonemizer.py"),
            python: select_python(options.python.as_deref(), bundled)?,
            runtime_root,
        };
        let worker = Some(Self::open(&launch, cancelled)?);
        Ok(Self { launch, worker })
    }

    fn open(launch: &Launch, cancelled: &impl Fn() -> bool) -> SessionResult<Process<Event>> {
        check(cancelled)?;
        let process = Process::spawn(launch, &json!({}))?;
        match process.receive(cancelled)? {
            Event::Ready => Ok(process),
            Event::Error { message } => Err(invalid(format!("GPT-SoVITS phonemizer: {message}"))),
            Event::Phonemes { .. } => Err(invalid("invalid phonemizer startup response")),
        }
    }

    pub(crate) fn phones(
        &mut self,
        text: &str,
        language: &str,
        cancelled: &impl Fn() -> bool,
    ) -> crate::Result<Vec<String>> {
        let mut generate = || -> SessionResult<_> {
            check(cancelled)?;
            let mut worker = match self.worker.take() {
                Some(worker) => worker,
                None => Self::open(&self.launch, cancelled)?,
            };
            worker.send(&json!({"text": text, "language": language}))?;
            let event = worker.receive(cancelled)?;
            self.worker = Some(worker);
            match event {
                Event::Phonemes { phones } if !phones.is_empty() && phones.len() <= 4096 => {
                    Ok(phones)
                }
                Event::Error { message } => {
                    Err(invalid(format!("GPT-SoVITS phonemizer: {message}")))
                }
                _ => Err(invalid("phonemizer returned an invalid phone sequence")),
            }
        };
        generate().map_err(|error| match error {
            SessionError::Cancelled => crate::Error::Cancelled,
            other => crate::invalid(other.to_string()),
        })
    }
}
