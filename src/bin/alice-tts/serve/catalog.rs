use super::{invalid, ApiError};
use alice_native_tts::session::{Device, SessionResult};
use axum::http::StatusCode;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

const SINGLE_MODEL_ID: &str = "alice-tts";
const DEFAULT_VOICE_ID: &str = "default";

fn default_voice() -> String {
    DEFAULT_VOICE_ID.into()
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(super) struct Selection {
    pub model: String,
    pub voice: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Entry {
    #[serde(default = "default_voice")]
    pub default_voice: String,
    pub device: Option<Device>,
    pub voices: BTreeMap<String, PathBuf>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::serve) struct Catalog {
    pub default_model: String,
    pub models: BTreeMap<String, Entry>,
}

impl Catalog {
    pub fn single(path: PathBuf) -> Self {
        Self {
            default_model: SINGLE_MODEL_ID.into(),
            models: BTreeMap::from([(
                SINGLE_MODEL_ID.into(),
                Entry {
                    default_voice: default_voice(),
                    device: None,
                    voices: BTreeMap::from([(default_voice(), path)]),
                },
            )]),
        }
    }

    pub fn open(path: &Path) -> SessionResult<Self> {
        let mut catalog: Self = serde_json::from_slice(&fs::read(path)?)?;
        if !catalog.models.contains_key(&catalog.default_model) {
            return Err(invalid(
                "catalog default_model must name an installed model",
            ));
        }
        let base = path.parent().unwrap_or(Path::new("."));
        for (model, entry) in &mut catalog.models {
            if !valid_id(model)
                || matches!(model.as_str(), "tts-1" | "tts-1-hd")
                || !entry.voices.contains_key(&entry.default_voice)
            {
                return Err(invalid(format!(
                    "invalid model ID or default voice for {model}"
                )));
            }
            for (voice, path) in &mut entry.voices {
                if !valid_id(voice) || path.as_os_str().is_empty() {
                    return Err(invalid(format!(
                        "invalid voice ID or path for {model}/{voice}"
                    )));
                }
                *path = base.join(&*path);
            }
        }
        Ok(catalog)
    }

    pub fn initial(&self) -> Selection {
        Selection {
            model: self.default_model.clone(),
            voice: self.models[&self.default_model].default_voice.clone(),
        }
    }

    pub fn select(&self, model: String, voice: Option<String>) -> Result<Selection, ApiError> {
        let entry = self.models.get(&model).ok_or_else(|| {
            ApiError::new(
                StatusCode::NOT_FOUND,
                "model_not_found",
                "unknown local model",
            )
        })?;
        let voice = voice.unwrap_or_else(|| entry.default_voice.clone());
        if !entry.voices.contains_key(&voice) {
            return Err(ApiError::new(
                StatusCode::NOT_FOUND,
                "voice_not_found",
                "unknown voice for this model",
            ));
        }
        Ok(Selection { model, voice })
    }

    pub fn path(&self, selection: &Selection) -> &Path {
        &self.models[&selection.model].voices[&selection.voice]
    }

    pub fn device(&self, selection: &Selection, fallback: Device) -> Device {
        self.models[&selection.model].device.unwrap_or(fallback)
    }
}
