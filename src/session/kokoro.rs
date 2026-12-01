//! Native CPU synthesis with the sherpa-onnx Kokoro frontend and model.

use super::{
    check, existing_directory, existing_file, invalid, Device, ModelFamily, ModelInfo, Runtime,
    SessionOptions, SessionResult, Streaming,
};
use serde::Deserialize;
use sherpa_onnx::{
    GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsKokoroModelConfig,
    OfflineTtsModelConfig,
};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    mpsc::{self, RecvTimeoutError},
    Arc,
};
use std::thread;
use std::time::Duration;

const SAMPLE_RATE: u32 = 24_000;
const MAX_TEXT_CHARS: usize = 4096;
const LEXICONS: &[&str] = &["lexicon-us-en.txt", "lexicon-zh.txt"];
const TEXT_RULES: &[&str] = &["phone-zh.fst", "date-zh.fst", "number-zh.fst"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Manifest {
    schema_version: u32,
    family: ModelFamily,
    model_dir: PathBuf,
    #[serde(default = "default_model")]
    model_file: PathBuf,
    #[serde(default)]
    speaker: i32,
    #[serde(default = "default_threads")]
    threads: i32,
    #[serde(default = "one_f32")]
    speed: f32,
    #[serde(default = "one")]
    sentences_per_chunk: i32,
}

fn default_model() -> PathBuf {
    "model.onnx".into()
}

fn default_threads() -> i32 {
    std::thread::available_parallelism().map_or(2, |cores| cores.get().min(8) as i32)
}

fn one() -> i32 {
    1
}

fn one_f32() -> f32 {
    1.0
}

impl Manifest {
    pub(super) fn open(parent: &Path, source: &[u8]) -> SessionResult<Self> {
        let mut config: Self = serde_json::from_slice(source)?;
        if config.schema_version != 1 || config.family != ModelFamily::Kokoro {
            return Err(invalid("unsupported Kokoro model manifest"));
        }
        if config.speaker < 0 || !(1..=32).contains(&config.threads) {
            return Err(invalid(
                "Kokoro requires a nonnegative speaker and 1–32 threads",
            ));
        }
        if !(0.5..=2.0).contains(&config.speed) || !(1..=8).contains(&config.sentences_per_chunk) {
            return Err(invalid(
                "Kokoro speed must be 0.5–2.0 and sentences_per_chunk must be 1–8",
            ));
        }
        config.model_dir = existing_directory(parent.join(&config.model_dir), "Kokoro model")?;
        config.model_file =
            existing_file(config.model_dir.join(&config.model_file), "Kokoro ONNX")?;
        for name in ["voices.bin", "tokens.txt"]
            .iter()
            .chain(LEXICONS)
            .chain(TEXT_RULES)
        {
            existing_file(config.model_dir.join(name), name)?;
        }
        Ok(config)
    }

    pub(super) fn info(&self) -> ModelInfo {
        ModelInfo {
            family: self.family,
            runtime: Runtime::Kokoro,
            streaming: Streaming::TextFragments,
            sample_rate: Some(SAMPLE_RATE),
            languages: ["auto", "zh", "en"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
        }
    }

    pub(super) fn load(
        self,
        options: &SessionOptions,
        cancelled: &impl Fn() -> bool,
    ) -> SessionResult<Session> {
        check(cancelled)?;
        if options.device != Device::Cpu {
            return Err(invalid("the Kokoro backend currently uses CPU"));
        }
        let config = OfflineTtsConfig {
            model: OfflineTtsModelConfig {
                kokoro: OfflineTtsKokoroModelConfig {
                    model: Some(utf8_path(&self.model_file)?.to_owned()),
                    tokens: Some(utf8_path(&self.model_dir.join("tokens.txt"))?.to_owned()),
                    voices: Some(utf8_path(&self.model_dir.join("voices.bin"))?.to_owned()),
                    lexicon: Some(join_paths(&self.model_dir, LEXICONS)?),
                    ..Default::default()
                },
                num_threads: self.threads,
                provider: Some("cpu".into()),
                ..Default::default()
            },
            rule_fsts: Some(join_paths(&self.model_dir, TEXT_RULES)?),
            max_num_sentences: self.sentences_per_chunk,
            ..Default::default()
        };
        let engine = OfflineTts::create(&config).ok_or_else(|| invalid("Kokoro load failed"))?;
        check(cancelled)?;
        if engine.sample_rate() != SAMPLE_RATE as i32 {
            return Err(invalid("incompatible Kokoro sample rate"));
        }
        if self.speaker >= engine.num_speakers() {
            return Err(invalid(format!(
                "Kokoro speaker is out of range for the {} presets in this model",
                engine.num_speakers()
            )));
        }
        let generation = GenerationConfig {
            sid: self.speaker,
            speed: self.speed,
            ..Default::default()
        };
        Ok(Session { engine, generation })
    }
}

fn utf8_path(path: &Path) -> SessionResult<&str> {
    path.to_str()
        .ok_or_else(|| invalid("Kokoro requires UTF-8 asset paths"))
}

fn join_paths(folder: &Path, files: &[&str]) -> SessionResult<String> {
    if utf8_path(folder)?.contains(',') {
        return Err(invalid(
            "the Kokoro model directory must not contain a comma",
        ));
    }
    let paths = files
        .iter()
        .map(|filename| Ok(utf8_path(&folder.join(filename))?.to_owned()))
        .collect::<SessionResult<Vec<_>>>()?;
    Ok(paths.join(","))
}

pub(super) struct Session {
    engine: OfflineTts,
    generation: GenerationConfig,
}

impl Session {
    pub(super) fn synthesize(
        &self,
        text: &str,
        cancel: &impl Fn() -> bool,
        mut emit: impl FnMut(&[f32]),
    ) -> crate::Result<()> {
        crate::check(cancel)?;
        if text.chars().count() > MAX_TEXT_CHARS || text.contains('\0') {
            return Err(crate::invalid(
                "Kokoro input must be at most 4096 characters without NUL",
            ));
        }
        thread::scope(|scope| {
            let (sender, receiver) = mpsc::sync_channel(1);
            let generated = scope.spawn(move || {
                // The sherpa callback owns its sender. Dropping the receiver
                // ends delivery at the next sentence and releases a blocked sender.
                let sent_samples = Arc::new(AtomicUsize::new(0));
                let callback = {
                    let sender = sender.clone();
                    let sent_samples = sent_samples.clone();
                    move |samples: &[f32], _progress: f32| {
                        if sender.send(samples.to_vec()).is_err() {
                            return false;
                        }
                        sent_samples.fetch_add(samples.len(), Ordering::Relaxed);
                        true
                    }
                };
                let audio = self
                    .engine
                    .generate_with_config(text, &self.generation, Some(callback))
                    .ok_or_else(|| crate::invalid("Kokoro synthesis failed"))?;
                let remaining = audio
                    .samples()
                    .get(sent_samples.load(Ordering::Relaxed)..)
                    .ok_or_else(|| {
                        crate::invalid("Kokoro returned an inconsistent sample count")
                    })?;
                if !remaining.is_empty() {
                    let _ = sender.send(remaining.to_vec());
                }
                Ok::<_, crate::Error>(())
            });
            let delivery = loop {
                if cancel() {
                    break Err(crate::Error::Cancelled);
                }
                match receiver.recv_timeout(Duration::from_millis(10)) {
                    Ok(samples) => emit(&samples),
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => break Ok(()),
                }
            };
            drop(receiver);
            let result = generated
                .join()
                .map_err(|_| crate::invalid("Kokoro synthesis thread failed"))?;
            delivery?;
            result
        })
    }
}
