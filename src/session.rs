//! Model discovery and local synthesis sessions for standalone applications.

mod checkpoint;
mod delivery;
mod diffusion;
mod drama3;
mod irodori;
#[cfg(feature = "kokoro")]
mod kokoro;
pub(crate) mod phonemizer;
mod python_worker;
mod reference;

pub use delivery::{
    AppliedDelivery, Delivery, DeliveryCapabilities, DeliveryError, DeliveryMode, DeliveryProfile,
};
pub use reference::{ReferenceBank, ReferenceExpression, ReferenceMetadata, ReferenceTags};

use crate::{validate_pack, validate_streaming_pack, Backend, Config, Error, NativeTts, Pack};
use reference::ReferenceSelection;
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
    #[serde(rename = "kokoro")]
    Kokoro,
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
    Kokoro,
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
            | Runtime::AudioCpp
            | Runtime::Kokoro => false,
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
    #[serde(default = "automatic_language")]
    pub(crate) language: String,
    #[cfg_attr(not(feature = "raw-checkpoint"), allow(dead_code))]
    pub(crate) tags: Option<ReferenceTags>,
}

pub const MAX_REFERENCE_PROFILES: usize = 8;
pub const MAX_REFERENCE_WAV_BYTES: usize = crate::audio::MAX_REFERENCE_WAV_BYTES;

pub fn valid_reference_id(id: &str) -> bool {
    !id.is_empty()
        && id != "default"
        && id.len() <= 64
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
}

#[cfg(feature = "raw-checkpoint")]
fn valid_reference_language(language: &str) -> bool {
    matches!(language, "auto" | "zh" | "en" | "ja" | "ko" | "yue")
}

#[derive(Deserialize)]
struct ManifestFamily {
    family: ModelFamily,
}

fn automatic_language() -> String {
    "auto".into()
}

fn native_languages() -> Vec<String> {
    let mut languages: Vec<_> = ["auto", "zh", "en", "yue"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    if crate::frontend::native_japanese_enabled() {
        languages.push("ja".into());
    }
    languages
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
    #[cfg(feature = "kokoro")]
    Kokoro(Box<kokoro::Manifest>),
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
                    languages: native_languages(),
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
                    languages: native_languages(),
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
        if header.family == ModelFamily::Kokoro {
            #[cfg(feature = "kokoro")]
            {
                let manifest = kokoro::Manifest::open(parent, &source)?;
                return Ok(Self {
                    info: manifest.info(),
                    source: ModelSource::Kokoro(Box::new(manifest)),
                });
            }
            #[cfg(not(feature = "kokoro"))]
            return Err(invalid("Kokoro requires a build with --features kokoro"));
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
                if !valid_reference_language(&manifest.reference_language)
                    || !valid_reference_language(&manifest.default_language)
                {
                    return Err(invalid("unsupported checkpoint language"));
                }
                if manifest.reference_profiles.len() > MAX_REFERENCE_PROFILES {
                    return Err(invalid("at most eight reference profiles are supported"));
                }
                for (id, profile) in &mut manifest.reference_profiles {
                    if !valid_reference_id(id)
                        || !valid_reference_language(&profile.language)
                        || profile.text.trim().is_empty()
                    {
                        return Err(invalid(format!("invalid reference profile {id}")));
                    }
                    if let Some(tags) = &profile.tags {
                        tags.validate()?;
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
                        languages: native_languages(),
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
    #[cfg(feature = "kokoro")]
    Kokoro(Box<kokoro::Session>),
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
            #[cfg(feature = "kokoro")]
            Self::Kokoro(_) => None,
        }
    }
}

pub struct Session {
    engine: Engine,
    info: ModelInfo,
    default_language: Option<String>,
    reference_bank: ReferenceBank,
}

impl Session {
    pub fn load(
        model: Model,
        options: &SessionOptions,
        cancelled: &impl Fn() -> bool,
    ) -> SessionResult<Self> {
        Self::load_with_reference_management(model, options, false, cancelled)
    }

    /// Keep the conditioning graphs of a direct checkpoint available for reference uploads.
    pub fn load_with_reference_management(
        model: Model,
        options: &SessionOptions,
        reference_management: bool,
        cancelled: &impl Fn() -> bool,
    ) -> SessionResult<Self> {
        check(cancelled)?;
        let mut info = model.info;
        let default_language = match &model.source {
            #[cfg(feature = "raw-checkpoint")]
            ModelSource::NativeCheckpoint(_, manifest) => Some(manifest.default_language.clone()),
            _ => None,
        };
        let reference_bank = ReferenceBank {
            default_language: default_language.clone(),
            profiles: match &model.source {
                #[cfg(feature = "raw-checkpoint")]
                ModelSource::NativeCheckpoint(_, manifest) => manifest
                    .reference_profiles
                    .iter()
                    .filter_map(|(id, profile)| {
                        Some((
                            id.clone(),
                            ReferenceMetadata {
                                language: profile.language.clone(),
                                tags: profile.tags.clone()?,
                            },
                        ))
                    })
                    .collect(),
                ModelSource::Diffusion(_, pack) => pack.reference_tags.clone(),
                _ => BTreeMap::new(),
            },
        };
        let multilingual =
            std::env::var("ALICE_NATIVE_TTS_MULTILINGUAL_FRONTEND").as_deref() == Ok("1");
        #[cfg(not(feature = "raw-checkpoint"))]
        let _ = reference_management;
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
                    reference_language,
                    default_language,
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
                if !multilingual
                    && std::iter::once(reference_language.as_str())
                        .chain(std::iter::once(default_language.as_str()))
                        .chain(
                            reference_profiles
                                .values()
                                .map(|profile| profile.language.as_str()),
                        )
                        .any(|language| {
                            language == "ko"
                                || (language == "ja" && !crate::frontend::native_japanese_enabled())
                        })
                {
                    return Err(invalid(
                        "configure the Japanese dictionary or enable the multilingual frontend for ja and ko transcripts",
                    ));
                }
                let phonemizer = multilingual
                    .then(|| phonemizer::Phonemizer::load(options, cancelled))
                    .transpose()?;
                Engine::Native(Box::new(
                    NativeTts::load_checkpoint(
                        &config,
                        &gpt,
                        &sovits,
                        info.family,
                        precision,
                        crate::inference::ReferenceOptions {
                            language: Some(&reference_language),
                            profiles: &reference_profiles,
                            phonemizer,
                            online: reference_management,
                        },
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
            #[cfg(feature = "kokoro")]
            ModelSource::Kokoro(manifest) => {
                Engine::Kokoro(Box::new(manifest.load(options, cancelled)?))
            }
        };
        if multilingual {
            if let Some(frontend) = engine.frontend() {
                if !frontend.has_phonemizer() {
                    frontend.set_phonemizer(phonemizer::Phonemizer::load(options, cancelled)?);
                }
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
        Ok(Self {
            engine,
            info,
            default_language,
            reference_bank,
        })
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
            Engine::Diffusion(diffusion) => diffusion.expressions(),
            _ => Vec::new(),
        }
    }

    pub fn reference_bank(&self) -> &ReferenceBank {
        &self.reference_bank
    }

    pub fn accepts_reference_wav(&self) -> bool {
        matches!(&self.engine, Engine::Native(native) if native.accepts_reference_wav())
    }

    pub fn add_reference_wav(
        &mut self,
        id: &str,
        wav: &[u8],
        text: &str,
        language: &str,
        cancelled: &impl Fn() -> bool,
    ) -> SessionResult<()> {
        self.add_tagged_reference_wav(id, wav, text, language, None, cancelled)
    }

    pub fn add_tagged_reference_wav(
        &mut self,
        id: &str,
        wav: &[u8],
        text: &str,
        language: &str,
        tags: Option<ReferenceTags>,
        cancelled: &impl Fn() -> bool,
    ) -> SessionResult<()> {
        if !valid_reference_id(id) || text.trim().is_empty() || text.chars().count() > 512 {
            return Err(invalid("invalid reference id or transcript"));
        }
        if !self
            .info
            .languages
            .iter()
            .any(|supported| supported == language)
        {
            return Err(invalid("unsupported reference transcript language"));
        }
        let Engine::Native(native) = &mut self.engine else {
            return Err(invalid("this model does not accept WAV references"));
        };
        if let Some(tags) = &tags {
            tags.validate()?;
        }
        native
            .add_reference_wav(id, wav, text, language, cancelled)
            .map_err(native_error)?;
        if let Some(tags) = tags {
            self.reference_bank.profiles.insert(
                id.into(),
                ReferenceMetadata {
                    language: language.into(),
                    tags,
                },
            );
        }
        Ok(())
    }

    pub fn remove_reference(&mut self, id: &str) -> SessionResult<()> {
        let Engine::Native(native) = &mut self.engine else {
            return Err(invalid("this model does not accept WAV references"));
        };
        native.remove_reference(id).map_err(native_error)?;
        self.reference_bank.profiles.remove(id);
        Ok(())
    }

    /// Expose the controls supported by the active voice and its prepared references.
    pub fn delivery_capabilities(&self) -> DeliveryCapabilities {
        self.reference_bank
            .delivery_capabilities(self.expressions())
    }

    /// Apply an optional utterance direction through the model's conditioning.
    ///
    /// A requested control that cannot be mapped returns `DeliveryError::Unsupported`
    /// before synthesis. The result reports the effective reference and intensity.
    pub fn synthesize_with_delivery(
        &mut self,
        text: &str,
        language: Option<&str>,
        delivery: &Delivery,
        cancelled: &impl Fn() -> bool,
        emit: impl FnMut(&[i16]) -> SessionResult<()>,
    ) -> Result<(u64, AppliedDelivery), DeliveryError> {
        check(cancelled)?;
        let applied =
            self.reference_bank
                .resolve_delivery(delivery, &self.expressions(), language, text)?;
        let samples = self.synthesize_with_strength(
            text,
            language,
            Some(&applied.reference),
            applied.intensity,
            cancelled,
            emit,
        )?;
        Ok((samples, applied))
    }

    /// Select a reference for this utterance from explicit or automatic expression settings.
    pub fn synthesize_with_reference(
        &mut self,
        text: &str,
        language: Option<&str>,
        expression: Option<&ReferenceExpression>,
        cancelled: &impl Fn() -> bool,
        emit: impl FnMut(&[i16]) -> SessionResult<()>,
    ) -> SessionResult<u64> {
        let Some(expression) = expression else {
            return self.synthesize(text, language, cancelled, emit);
        };
        let profiles = if expression.profile.is_some() || expression.acoustic_profile.is_some() {
            self.expressions()
        } else {
            Vec::new()
        };
        expression.validate(&profiles)?;
        let (profile, intensity) = self.reference_bank.select(Some(expression), language, text);
        let profile = profile.to_owned();
        let acoustic_profile = expression
            .acoustic_profile
            .as_deref()
            .filter(|_| expression.enabled != Some(false) && intensity > 0.0);
        self.synthesize_conditioned(
            text,
            language,
            ReferenceSelection {
                profile: &profile,
                intensity,
                acoustic_profile,
            },
            cancelled,
            emit,
        )
    }

    /// Use a preloaded reference profile for this utterance.
    pub fn synthesize_with_expression(
        &mut self,
        text: &str,
        language: Option<&str>,
        expression: Option<&str>,
        cancelled: &impl Fn() -> bool,
        emit: impl FnMut(&[i16]) -> SessionResult<()>,
    ) -> SessionResult<u64> {
        self.synthesize_with_strength(text, language, expression, 1.0, cancelled, emit)
    }

    /// Mix acoustic conditioning for a selected profile at an intensity from 0 to 1.
    pub fn synthesize_with_strength(
        &mut self,
        text: &str,
        language: Option<&str>,
        expression: Option<&str>,
        intensity: f32,
        cancelled: &impl Fn() -> bool,
        emit: impl FnMut(&[i16]) -> SessionResult<()>,
    ) -> SessionResult<u64> {
        self.synthesize_conditioned(
            text,
            language,
            ReferenceSelection {
                profile: expression.unwrap_or("default"),
                intensity,
                acoustic_profile: None,
            },
            cancelled,
            emit,
        )
    }

    fn synthesize_conditioned(
        &mut self,
        text: &str,
        language: Option<&str>,
        reference: ReferenceSelection<'_>,
        cancelled: &impl Fn() -> bool,
        mut emit: impl FnMut(&[i16]) -> SessionResult<()>,
    ) -> SessionResult<u64> {
        check(cancelled)?;
        if !(0.0..=1.0).contains(&reference.intensity) {
            return Err(invalid("expression intensity must be between 0 and 1"));
        }
        if let Engine::Native(native) = &mut self.engine {
            native
                .select_reference(
                    reference.profile,
                    reference.intensity,
                    reference.acoustic_profile,
                )
                .map_err(native_error)?;
        } else if !matches!(&self.engine, Engine::Diffusion(_))
            && (reference.profile != "default"
                || reference.acoustic_profile.is_some_and(|id| id != "default"))
        {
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
            frontend.set_language(language.or(self.default_language.as_deref()));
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
            Engine::Diffusion(session) => session.synthesize(text, reference, &stop, forward),
            #[cfg(feature = "kokoro")]
            Engine::Kokoro(session) => session.synthesize(text, &stop, forward),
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
