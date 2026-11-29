//! Model discovery and local synthesis sessions for standalone applications.

mod checkpoint;
mod diffusion;
mod drama3;
mod irodori;
pub(crate) mod phonemizer;
mod python_worker;

use crate::{validate_pack, validate_streaming_pack, Backend, Config, Error, NativeTts, Pack};
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error("synthesis cancelled")]
    Cancelled,
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Native(#[from] Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

pub type SessionResult<T> = Result<T, SessionError>;

fn invalid(message: impl Into<String>) -> SessionError {
    SessionError::Invalid(message.into())
}

fn check(cancelled: &impl Fn() -> bool) -> SessionResult<()> {
    if cancelled() {
        Err(SessionError::Cancelled)
    } else {
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub enum ModelFamily {
    #[serde(rename = "v1")]
    V1,
    #[serde(rename = "v2")]
    V2,
    #[serde(rename = "v2Pro")]
    V2Pro,
    #[serde(rename = "v2ProPlus")]
    V2ProPlus,
    #[serde(rename = "v3")]
    V3,
    #[serde(rename = "v4")]
    V4,
    #[serde(rename = "v5turbo")]
    V5Turbo,
    #[serde(rename = "v5dev")]
    V5Dev,
    #[serde(rename = "irodori")]
    Irodori,
    #[serde(rename = "drama3")]
    Drama3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Runtime {
    NativeOnnx,
    #[cfg(feature = "raw-checkpoint")]
    NativeCheckpoint,
    GptSovitsCheckpoint,
    IrodoriTts,
    IrodoriTensorRt,
    AudioCpp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Streaming {
    Utterance,
    SemanticTokens,
    TextFragments,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub family: ModelFamily,
    pub runtime: Runtime,
    pub streaming: Streaming,
    pub sample_rate: Option<u32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub languages: Vec<String>,
}

impl ModelInfo {
    /// Return the model-specific input length limit in Unicode characters, if any.
    pub fn max_text_chars(&self) -> Option<usize> {
        let native = match self.runtime {
            Runtime::NativeOnnx => true,
            #[cfg(feature = "raw-checkpoint")]
            Runtime::NativeCheckpoint => true,
            Runtime::GptSovitsCheckpoint
            | Runtime::IrodoriTts
            | Runtime::IrodoriTensorRt
            | Runtime::AudioCpp => false,
        };
        (native && matches!(self.family, ModelFamily::V2Pro | ModelFamily::V2ProPlus))
            .then_some(NativeTts::MAX_TEXT_CHARS)
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Device {
    #[default]
    Cpu,
    Cuda,
    Directml,
    TensorRt,
    TensorRtNative,
}

#[derive(Debug, Default, Clone)]
pub struct SessionOptions {
    pub device: Device,
    pub gpt_sovits_root: Option<PathBuf>,
    pub python: Option<PathBuf>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum NativePrecision {
    #[default]
    Fp32,
    Fp16,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointManifest {
    schema_version: u32,
    family: ModelFamily,
    gpt: PathBuf,
    sovits: PathBuf,
    reference_audio: PathBuf,
    reference_text: String,
    reference_language: String,
    #[serde(default = "automatic_language")]
    default_language: String,
    bert: Option<PathBuf>,
    hubert: Option<PathBuf>,
    native_assets: Option<PathBuf>,
    #[serde(default)]
    reference_profiles: BTreeMap<String, ReferenceProfile>,
    native_precision: Option<NativePrecision>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ReferenceProfile {
    pub(crate) audio: PathBuf,
    pub(crate) text: String,
}

#[derive(Deserialize)]
struct ManifestFamily {
    family: ModelFamily,
}

fn automatic_language() -> String {
    "auto".into()
}

fn existing_file(path: PathBuf, name: &str) -> SessionResult<PathBuf> {
    if !path.is_file() {
        return Err(invalid(format!(
            "{name} file is missing at {}",
            path.display()
        )));
    }
    Ok(path)
}

fn existing_directory(path: PathBuf, name: &str) -> SessionResult<PathBuf> {
    if !path.is_dir() {
        return Err(invalid(format!(
            "{name} directory is missing at {}",
            path.display()
        )));
    }
    Ok(path)
}

enum ModelSource {
    Native(PathBuf),
    Diffusion(PathBuf, Box<diffusion::Pack>),
    #[cfg(feature = "raw-checkpoint")]
    NativeCheckpoint(PathBuf, Box<CheckpointManifest>),
    Checkpoint(Box<CheckpointManifest>),
    Irodori(Box<irodori::Manifest>),
    Drama3(Box<drama3::Manifest>),
}

/// A validated native pack directory or a schema-versioned model manifest.
pub struct Model {
    source: ModelSource,
    info: ModelInfo,
}

impl Model {
    pub fn open(path: impl AsRef<Path>) -> SessionResult<Self> {
        let path = std::path::absolute(path)?;
        if path.is_dir() {
            let manifest: serde_json::Value =
                serde_json::from_slice(&fs::read(path.join("pack.json"))?)?;
            if manifest["abi"].as_u64() == Some(2) {
                let pack = diffusion::Pack::open(&path, manifest).map_err(native_error)?;
                let info = ModelInfo {
                    family: pack.family,
                    runtime: Runtime::NativeOnnx,
                    streaming: Streaming::TextFragments,
                    sample_rate: Some(pack.sample_rate),
                    languages: vec![automatic_language()],
                };
                return Ok(Self {
                    source: ModelSource::Diffusion(path, Box::new(pack)),
                    info,
                });
            }
            validate_pack(&path)?;
            let pack: Pack = serde_json::from_value(manifest)?;
            let streaming = if pack.streaming.is_some() {
                validate_streaming_pack(&path)?;
                Streaming::SemanticTokens
            } else {
                Streaming::Utterance
            };
            return Ok(Self {
                source: ModelSource::Native(path),
                info: ModelInfo {
                    family: ModelFamily::V2Pro,
                    runtime: Runtime::NativeOnnx,
                    streaming,
                    sample_rate: Some(pack.sample_rate),
                    languages: vec![automatic_language()],
                },
            });
        }

        let parent = path
            .parent()
            .ok_or_else(|| invalid("model manifest has no parent"))?;
        let source = fs::read(&path)?;
        let header: ManifestFamily = serde_json::from_slice(&source)?;
        if header.family == ModelFamily::Irodori {
            let manifest = irodori::Manifest::open(parent, &source)?;
            return Ok(Self {
                info: manifest.info(),
                source: ModelSource::Irodori(Box::new(manifest)),
            });
        }
        if header.family == ModelFamily::Drama3 {
            let manifest = drama3::Manifest::open(parent, &source)?;
            return Ok(Self {
                info: manifest.info(),
                source: ModelSource::Drama3(Box::new(manifest)),
            });
        }
        let mut manifest: CheckpointManifest = serde_json::from_slice(&source)?;
        if manifest.schema_version != 1 {
            return Err(invalid("unsupported checkpoint manifest schema_version"));
        }
        if manifest.reference_text.trim().is_empty()
            || manifest.reference_language.trim().is_empty()
            || manifest.default_language.trim().is_empty()
        {
            return Err(invalid(
                "checkpoint manifest requires a reference transcript and language",
            ));
        }
        manifest.gpt = existing_file(parent.join(manifest.gpt), "GPT checkpoint")?;
        manifest.sovits = existing_file(parent.join(manifest.sovits), "SoVITS checkpoint")?;
        manifest.reference_audio =
            existing_file(parent.join(manifest.reference_audio), "reference audio")?;
        if manifest.native_precision.is_some() && manifest.native_assets.is_none() {
            return Err(invalid("native_precision requires native_assets"));
        }
        if !manifest.reference_profiles.is_empty() && manifest.native_assets.is_none() {
            return Err(invalid("reference_profiles requires native_assets"));
        }
        if let Some(assets) = manifest.native_assets.take() {
            #[cfg(not(feature = "raw-checkpoint"))]
            {
                let _ = assets;
                return Err(invalid(
                    "native_assets requires a build with --features raw-checkpoint",
                ));
            }
            #[cfg(feature = "raw-checkpoint")]
            {
                if !matches!(manifest.family, ModelFamily::V2Pro | ModelFamily::V2ProPlus) {
                    return Err(invalid(
                        "direct checkpoint inference supports v2Pro and v2ProPlus",
                    ));
                }
                if manifest.bert.is_some() || manifest.hubert.is_some() {
                    return Err(invalid("native_assets supplies the BERT and HuBERT assets"));
                }
                if !matches!(manifest.reference_language.as_str(), "zh" | "en" | "auto")
                    || !matches!(manifest.default_language.as_str(), "zh" | "en" | "auto")
                {
                    return Err(invalid(
                        "direct checkpoint inference supports Mandarin and English",
                    ));
                }
                if manifest.reference_profiles.len() > 8 {
                    return Err(invalid("at most eight reference profiles are supported"));
                }
                for (id, profile) in &mut manifest.reference_profiles {
                    if id.is_empty()
                        || id == "default"
                        || id.len() > 64
                        || !id
                            .bytes()
                            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
                        || profile.text.trim().is_empty()
                    {
                        return Err(invalid(format!("invalid reference profile {id}")));
                    }
                    profile.audio =
                        existing_file(parent.join(&profile.audio), "profile reference audio")?;
                }
                let assets = parent.join(assets);
                crate::checkpoint_native::validate_assets(&assets).map_err(native_error)?;
                return Ok(Self {
                    info: ModelInfo {
                        family: manifest.family,
                        runtime: Runtime::NativeCheckpoint,
                        streaming: Streaming::SemanticTokens,
                        sample_rate: Some(32_000),
                        languages: vec![automatic_language()],
                    },
                    source: ModelSource::NativeCheckpoint(assets, Box::new(manifest)),
                });
            }
        }
        manifest.bert = manifest
            .bert
            .map(|path| existing_directory(parent.join(path), "BERT"))
            .transpose()?;
        manifest.hubert = manifest
            .hubert
            .map(|path| existing_directory(parent.join(path), "HuBERT"))
            .transpose()?;
        let streaming = match manifest.family {
            ModelFamily::V3 | ModelFamily::V4 | ModelFamily::V5Turbo | ModelFamily::V5Dev => {
                Streaming::TextFragments
            }
            _ => Streaming::SemanticTokens,
        };
        Ok(Self {
            info: ModelInfo {
                family: manifest.family,
                runtime: Runtime::GptSovitsCheckpoint,
                streaming,
                sample_rate: None,
                languages: Vec::new(),
            },
            source: ModelSource::Checkpoint(Box::new(manifest)),
        })
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }
}

enum Engine {
    Native(Box<NativeTts>),
    Diffusion(Box<diffusion::Session>),
    Python(Box<python_worker::Session>),
    Drama3(Box<drama3::Session>),
}

fn native_backend(device: Device) -> SessionResult<Backend> {
    serde_json::from_value(serde_json::to_value(device)?).map_err(|_| {
        invalid(format!(
            "native device {device:?} is unavailable in this build"
        ))
    })
}

/// A loaded model that owns its runtime and accepts one synthesis at a time.
impl Engine {
    fn frontend(&mut self) -> Option<&mut crate::frontend::Frontend> {
        match self {
            Self::Native(native) => Some(native.frontend()),
            Self::Diffusion(diffusion) => Some(diffusion.frontend()),
            Self::Python(_) | Self::Drama3(_) => None,
        }
    }
}

pub struct Session {
    engine: Engine,
    info: ModelInfo,
}

impl Session {
    pub fn load(
        model: Model,
        options: &SessionOptions,
        cancelled: &impl Fn() -> bool,
    ) -> SessionResult<Self> {
        check(cancelled)?;
        let mut info = model.info;
        let mut engine = match model.source {
            ModelSource::Native(model_dir) => {
                let config = Config {
                    model_dir,
                    reference_audio: None,
                    reference_text: None,
                    backend: native_backend(options.device)?,
                    streaming: info.streaming == Streaming::SemanticTokens,
                };
                Engine::Native(Box::new(
                    NativeTts::load(&config, cancelled).map_err(native_error)?,
                ))
            }
            ModelSource::Diffusion(dir, pack) => Engine::Diffusion(Box::new(
                diffusion::Session::load(&dir, *pack, native_backend(options.device)?, cancelled)
                    .map_err(native_error)?,
            )),
            #[cfg(feature = "raw-checkpoint")]
            ModelSource::NativeCheckpoint(assets, manifest) => {
                if !matches!(
                    options.device,
                    Device::Cpu | Device::Cuda | Device::TensorRtNative
                ) {
                    return Err(invalid(
                        "direct checkpoint inference supports CPU, CUDA or native TensorRT",
                    ));
                }
                if options.device == Device::TensorRtNative && info.family != ModelFamily::V2ProPlus
                {
                    return Err(invalid(
                        "full TensorRT direct checkpoint inference requires v2ProPlus",
                    ));
                }
                let CheckpointManifest {
                    gpt,
                    sovits,
                    reference_audio,
                    reference_text,
                    native_precision,
                    reference_profiles,
                    ..
                } = *manifest;
                let precision = native_precision.unwrap_or_default();
                if precision == NativePrecision::Fp16
                    && !matches!(options.device, Device::Cuda | Device::TensorRtNative)
                {
                    return Err(invalid(
                        "native_precision fp16 requires CUDA or native TensorRT",
                    ));
                }
                let config = Config {
                    model_dir: assets,
                    reference_audio: Some(reference_audio),
                    reference_text: Some(reference_text),
                    backend: native_backend(options.device)?,
                    streaming: true,
                };
                Engine::Native(Box::new(
                    NativeTts::load_checkpoint(
                        &config,
                        &gpt,
                        &sovits,
                        info.family,
                        precision,
                        &reference_profiles,
                        cancelled,
                    )
                    .map_err(native_error)?,
                ))
            }
            ModelSource::Checkpoint(manifest) => {
                Engine::Python(Box::new(checkpoint::load(*manifest, options, cancelled)?))
            }
            ModelSource::Irodori(manifest) => {
                Engine::Python(Box::new(manifest.load(options, cancelled)?))
            }
            ModelSource::Drama3(manifest) => {
                Engine::Drama3(Box::new(manifest.load(options, cancelled)?))
            }
        };
        if std::env::var("ALICE_NATIVE_TTS_MULTILINGUAL_FRONTEND").as_deref() == Ok("1") {
            if let Some(frontend) = engine.frontend() {
                frontend.set_phonemizer(phonemizer::Phonemizer::load(options, cancelled)?);
                info.languages = phonemizer::LANGUAGES
                    .iter()
                    .map(|language| language.to_string())
                    .collect();
            }
        }
        if let Engine::Python(session) = &engine {
            info.sample_rate = Some(session.sample_rate());
            info.languages = session.languages().to_vec();
        }
        Ok(Self { engine, info })
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    /// Emit mono PCM chunks at the session's sample rate and return the sample count.
    pub fn synthesize(
        &mut self,
        text: &str,
        language: Option<&str>,
        cancelled: &impl Fn() -> bool,
        emit: impl FnMut(&[i16]) -> SessionResult<()>,
    ) -> SessionResult<u64> {
        self.synthesize_with_expression(text, language, None, cancelled, emit)
    }

    /// List additional reference profiles preloaded by this model.
    pub fn expressions(&self) -> Vec<String> {
        match &self.engine {
            Engine::Native(native) => native.reference_profiles(),
            _ => Vec::new(),
        }
    }

    /// Use a preloaded reference profile for this utterance.
    pub fn synthesize_with_expression(
        &mut self,
        text: &str,
        language: Option<&str>,
        expression: Option<&str>,
        cancelled: &impl Fn() -> bool,
        mut emit: impl FnMut(&[i16]) -> SessionResult<()>,
    ) -> SessionResult<u64> {
        check(cancelled)?;
        if let Engine::Native(native) = &mut self.engine {
            native
                .select_reference(expression.unwrap_or("default"))
                .map_err(native_error)?;
        } else if expression.is_some_and(|id| id != "default") {
            return Err(invalid("this model has no reference profiles"));
        }
        if text.trim().is_empty() {
            return Err(invalid("synthesis text is empty"));
        }
        if let Some(language) = language {
            if !self
                .info
                .languages
                .iter()
                .any(|supported| supported == language)
            {
                return Err(invalid(format!(
                    "this model does not support language {language}"
                )));
            }
        }
        if let Some(frontend) = self.engine.frontend() {
            frontend.set_language(language);
        }
        if let Engine::Python(session) = &mut self.engine {
            return session.synthesize(text, language, cancelled, emit);
        }
        if let Engine::Drama3(session) = &mut self.engine {
            return session.synthesize(text, language, cancelled, emit);
        }
        let mut samples = 0;
        let mut error = None;
        let failed = Cell::new(false);
        let mut forward = |audio: &[f32]| {
            if failed.get() || cancelled() || audio.is_empty() {
                return;
            }
            let result = if audio.iter().all(|sample| sample.is_finite()) {
                let pcm: Vec<_> = audio
                    .iter()
                    .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                    .collect();
                samples += pcm.len() as u64;
                emit(&pcm)
            } else {
                Err(invalid("native model returned non-finite PCM"))
            };
            if let Err(fail) = result {
                error = Some(fail);
                failed.set(true);
            }
        };
        let stop = || cancelled() || failed.get();
        let result = match &mut self.engine {
            Engine::Native(native) if self.info.streaming == Streaming::SemanticTokens => native
                .synthesize_streaming(text, &stop, |audio, _| forward(audio))
                .map(|_| ()),
            Engine::Native(native) => native.synthesize(text, &stop).map(|audio| forward(&audio)),
            Engine::Diffusion(session) => session.synthesize(text, &stop, forward),
            Engine::Python(_) | Engine::Drama3(_) => unreachable!("PCM synthesis returns above"),
        };
        if let Some(error) = error {
            return Err(error);
        }
        result.map_err(native_error)?;
        check(cancelled)?;
        if samples == 0 {
            return Err(invalid("native model returned no PCM samples"));
        }
        Ok(samples)
    }
}

fn native_error(error: Error) -> SessionError {
    match error {
        Error::Cancelled => SessionError::Cancelled,
        error => error.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn inspect_irodori_manifest_reports_the_selected_inference_runtime() {
        let fixture = tempfile::tempdir().unwrap();
        let dir = fixture.path();
        fs::create_dir_all(dir.join("runtime/irodori_tts")).unwrap();
        fs::write(dir.join("runtime/irodori_tts/inference_runtime.py"), []).unwrap();
        fs::write(dir.join("model.safetensors"), []).unwrap();
        let path = dir.join("irodori.json");
        let mut manifest = json!({
            "schema_version": 1,
            "family": "irodori",
            "runtime_root": "runtime",
            "checkpoint": "model.safetensors",
        });
        fs::write(&path, manifest.to_string()).unwrap();
        let model = Model::open(&path).unwrap();
        assert_eq!(model.info().runtime, Runtime::IrodoriTts);
        assert_eq!(model.info().family, ModelFamily::Irodori);
        assert_eq!(model.info().streaming, Streaming::Utterance);
        assert_eq!(model.info().languages, ["ja", "auto"]);

        manifest["denoiser_plan"] = json!("denoiser.plan");
        fs::write(&path, manifest.to_string()).unwrap();
        fs::write(dir.join("denoiser.plan"), []).unwrap();
        assert!(Model::open(&path).is_err());
        fs::write(dir.join("denoiser.json"), []).unwrap();
        let model = Model::open(&path).unwrap();
        assert_eq!(model.info().runtime, Runtime::IrodoriTensorRt);
        assert_eq!(model.info().streaming, Streaming::Utterance);
    }
}
