use super::{invalid, ApiError, Selection, ServerState, Work};
use alice_native_tts::session::{
    valid_reference_id, ReferenceTags, Session, SessionError, SessionResult,
    MAX_REFERENCE_PROFILES, MAX_REFERENCE_WAV_BYTES,
};
use axum::extract::{rejection::JsonRejection, Path, State};
use axum::http::StatusCode;
use axum::{response::IntoResponse, Json};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path as FsPath, PathBuf};
use tokio::sync::oneshot;

// An 8 MiB WAV in base64 plus the reference metadata.
pub(super) const MAX_REQUEST_BYTES: usize = MAX_REFERENCE_WAV_BYTES.div_ceil(3) * 4 + 8 * 1024;

#[derive(Clone, Serialize)]
pub(super) struct Reference {
    id: String,
    language: String,
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    tags: Option<ReferenceTags>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Record {
    id: String,
    #[serde(default = "automatic_language")]
    language: String,
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    tags: Option<ReferenceTags>,
    wav_base64: String,
}

impl Record {
    fn metadata(&self) -> Reference {
        Reference {
            id: self.id.clone(),
            language: self.language.clone(),
            text: self.text.clone(),
            tags: self.tags.clone(),
        }
    }

    fn prepare(&self, session: &mut Session, cancelled: &impl Fn() -> bool) -> SessionResult<()> {
        if !valid_reference_id(&self.id)
            || self.wav_base64.len() > MAX_REFERENCE_WAV_BYTES.div_ceil(3) * 4
        {
            return Err(invalid("invalid reference id or WAV size"));
        }
        let wav = STANDARD
            .decode(&self.wav_base64)
            .map_err(|_| invalid("wav_base64 is not valid base64"))?;
        session.add_tagged_reference_wav(
            &self.id,
            &wav,
            &self.text,
            &self.language,
            self.tags.clone(),
            cancelled,
        )
    }
}

fn automatic_language() -> String {
    "auto".into()
}

// Encode identifiers losslessly, including case, in a Windows-safe filename.
fn filename(id: &str) -> String {
    let mut name = String::from("id-");
    for byte in id.bytes() {
        write!(&mut name, "{byte:02x}").expect("write to String");
    }
    name
}

pub(super) struct Store(PathBuf);

impl Store {
    pub(super) fn open(path: PathBuf) -> SessionResult<Self> {
        fs::create_dir_all(&path)?;
        Ok(Self(path))
    }

    fn directory(&self, selection: &Selection, manifest: &FsPath) -> SessionResult<PathBuf> {
        let path = fs::canonicalize(manifest)?;
        let digest = Sha256::digest(path.as_os_str().as_encoded_bytes());
        Ok(self
            .0
            .join(filename(&selection.model))
            .join(filename(&selection.voice))
            .join(format!("{digest:x}")))
    }

    fn path(dir: &FsPath, id: &str) -> PathBuf {
        dir.join(filename(id)).with_extension("json")
    }

    pub(super) fn load(
        &self,
        selection: &Selection,
        manifest: &FsPath,
        session: &mut Session,
        cancelled: &impl Fn() -> bool,
    ) -> SessionResult<Vec<Reference>> {
        let dir = self.directory(selection, manifest)?;
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => return Err(err.into()),
        };
        let mut references = Vec::new();
        for entry in entries {
            let entry = entry?;
            if !entry.file_type()?.is_file()
                || !entry.file_name().to_string_lossy().starts_with("id-")
                || entry.path().extension().and_then(|ext| ext.to_str()) != Some("json")
            {
                continue;
            }
            if references.len() >= MAX_REFERENCE_PROFILES {
                return Err(invalid("reference store contains too many records"));
            }
            let mut bytes = Vec::new();
            File::open(entry.path())?
                .take(MAX_REQUEST_BYTES as u64 + 1)
                .read_to_end(&mut bytes)?;
            if bytes.len() > MAX_REQUEST_BYTES {
                return Err(invalid("stored reference is too large"));
            }
            let record: Record = serde_json::from_slice(&bytes)?;
            if Self::path(&dir, &record.id) != entry.path() {
                return Err(invalid("stored reference id does not match its filename"));
            }
            record.prepare(session, cancelled)?;
            references.push(record.metadata());
        }
        references.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(references)
    }

    pub(super) fn change(
        &self,
        selection: &Selection,
        manifest: &FsPath,
        references: &mut Vec<Reference>,
        session: &mut Session,
        action: Action,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Option<Reference>, ApiError> {
        let dir = self
            .directory(selection, manifest)
            .map_err(super::synthesis_error)?;
        match action {
            Action::Add(record) => {
                if session.expressions().contains(&record.id) {
                    return Err(ApiError::new(
                        StatusCode::CONFLICT,
                        "reference_exists",
                        "reference id already exists",
                    ));
                }
                record.prepare(session, cancelled).map_err(api_error)?;
                if let Err(err) = Self::save(&dir, &record) {
                    session.remove_reference(&record.id).map_err(api_error)?;
                    return Err(super::synthesis_error(err));
                }
                let metadata = record.metadata();
                references.push(metadata.clone());
                references.sort_by(|a, b| a.id.cmp(&b.id));
                Ok(Some(metadata))
            }
            Action::Delete(id) => {
                let position = references
                    .iter()
                    .position(|reference| reference.id == id)
                    .ok_or_else(|| {
                        ApiError::new(
                            StatusCode::NOT_FOUND,
                            "reference_missing",
                            "uploaded reference id was not found",
                        )
                    })?;
                fs::remove_file(Self::path(&dir, &id)).map_err(super::synthesis_error)?;
                session.remove_reference(&id).map_err(api_error)?;
                references.remove(position);
                Ok(None)
            }
        }
    }

    fn save(dir: &FsPath, record: &Record) -> SessionResult<()> {
        fs::create_dir_all(dir)?;
        let mut file = tempfile::NamedTempFile::new_in(dir)?;
        serde_json::to_writer(&mut file, record)?;
        file.flush()?;
        file.as_file().sync_all()?;
        file.persist_noclobber(Self::path(dir, &record.id))
            .map_err(|err| err.error)?;
        Ok(())
    }
}

fn api_error(err: SessionError) -> ApiError {
    match err {
        SessionError::Cancelled => ApiError::cancelled(),
        SessionError::Invalid(message) => ApiError::invalid(message),
        SessionError::Native(alice_native_tts::Error::Invalid(message)) => {
            ApiError::invalid(message)
        }
        SessionError::Native(alice_native_tts::Error::Wav(_)) => {
            ApiError::invalid("invalid reference WAV")
        }
        error => super::synthesis_error(error),
    }
}

pub(super) enum Action {
    Add(Record),
    Delete(String),
}

pub(super) async fn list(State(state): State<ServerState>) -> Result<Json<Value>, ApiError> {
    let active = state.active().ok_or_else(ApiError::unavailable)?;
    Ok(Json(json!({
        "object": "list",
        "model": active.selection.model,
        "voice": active.selection.voice,
        "accepts_wav": active.accepts_reference_wav,
        "data": active.references,
    })))
}

async fn change(state: &ServerState, action: Action) -> Result<Option<Reference>, ApiError> {
    let permit = state.reserve()?;
    let active = state.active().ok_or_else(ApiError::unavailable)?;
    if !active.accepts_reference_wav {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "references_unavailable",
            "WAV reference uploads are unavailable for this model and server configuration",
        ));
    }
    let (done, result) = oneshot::channel();
    state
        .work
        .try_send(Work::Reference {
            action,
            done,
            _permit: permit,
        })
        .map_err(super::synthesis_error)?;
    result.await.map_err(super::synthesis_error)?
}

pub(super) async fn add(
    State(state): State<ServerState>,
    request: Result<Json<Record>, JsonRejection>,
) -> Result<impl IntoResponse, ApiError> {
    let Json(record) = request.map_err(ApiError::from)?;
    let created = change(&state, Action::Add(record)).await?;
    Ok((StatusCode::CREATED, Json(created)))
}

pub(super) async fn delete(
    State(state): State<ServerState>,
    Path(id): Path<String>,
) -> Result<StatusCode, ApiError> {
    change(&state, Action::Delete(id)).await?;
    Ok(StatusCode::NO_CONTENT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_store_uses_case_safe_filenames_and_never_replaces_a_record() {
        let dir = tempfile::tempdir().unwrap();
        let mut record = Record {
            id: "Voice".into(),
            language: "en".into(),
            text: "First".into(),
            tags: None,
            wav_base64: "".into(),
        };
        Store::save(dir.path(), &record).unwrap();
        record.text = "Second".into();
        assert!(Store::save(dir.path(), &record).is_err());
        let original: Record =
            serde_json::from_reader(File::open(Store::path(dir.path(), "Voice")).unwrap()).unwrap();
        assert_eq!(original.text, "First");
        assert_ne!(
            Store::path(dir.path(), "Voice"),
            Store::path(dir.path(), "voice")
        );
        assert_eq!(
            Store::path(dir.path(), "../escape").parent().unwrap(),
            dir.path()
        );
    }
}
