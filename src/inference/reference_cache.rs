use super::{tf, ti, AcousticReference, Conditioning};
use crate::{check, invalid, Result};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Cursor, Read, Write},
    path::{Path, PathBuf},
};

type Key = [u8; 32];
const SCHEMA: &[u8] = b"alice-reference-features-v1";
const BERT_CHANNELS: usize = 1024;
const SPEC_CHANNELS: usize = 1025;
const SPEAKER_CHANNELS: usize = 20480;
const MAX_ENTRY_BYTES: usize = 6 * 1024 * 1024;

pub(super) struct Cache {
    directory: PathBuf,
    model: Key,
    japanese: Option<Key>,
}

impl Cache {
    pub(super) fn open(
        directory: PathBuf,
        checkpoints: [&Path; 2],
        assets: &Path,
        execution: &str,
        cancel: &impl Fn() -> bool,
    ) -> Result<Self> {
        // Keep feature files out of the asset fingerprint, even when the
        // operator puts the cache in the model directory.
        let directory = directory.join("reference-features-v1");
        fs::create_dir_all(&directory)?;
        let directory = directory.canonicalize()?;
        let _trace = super::LoadTrace::begin("reference_cache_fingerprint");
        let mut hash = Sha256::new();
        // Bump the schema when native preprocessing or tensor layout changes.
        for part in [
            SCHEMA,
            execution.as_bytes(),
            ort::info().as_bytes(),
            include_bytes!("../checkpoint_native/graphs/vq_encoder.onnx"),
        ] {
            add_part(&mut hash, part);
        }
        for name in [
            "ALICE_NATIVE_TTS_CUDA_FRONTEND",
            "ALICE_NATIVE_TTS_FRONTEND_CUDA_DIAGNOSTIC_ALLOW_CPU",
            "ALICE_NATIVE_TTS_FRONTEND_G2PW_BACKEND",
            "ALICE_NATIVE_TTS_FRONTEND_BERT_BACKEND",
            "ALICE_NATIVE_TTS_G2PW_BATCH_SIZE",
        ] {
            let value = std::env::var_os(name);
            add_part(
                &mut hash,
                value
                    .as_deref()
                    .map_or(&[], |value| value.as_encoded_bytes()),
            );
        }
        for path in checkpoints {
            hash.update(file_digest(path, cancel)?);
        }
        // Include companion files in case an ONNX graph keeps its weights
        // in external data files in the assets directory.
        hash.update(tree_digest(assets, &directory, cancel)?);
        let japanese = if crate::frontend::native_japanese_enabled() {
            std::env::var_os("ALICE_NATIVE_TTS_JA_DICTIONARY")
                .map(|path| tree_digest(Path::new(&path), &directory, cancel))
                .transpose()?
        } else {
            None
        };
        Ok(Self {
            directory,
            model: hash.finalize().into(),
            japanese,
        })
    }

    pub(super) fn key(
        &self,
        wav: &[u8],
        text: &str,
        language: Option<&str>,
        python_phonemizer: bool,
    ) -> Option<Key> {
        let language = language.unwrap_or("auto");
        let mut hash = Sha256::new();
        hash.update(self.model);
        match language {
            "ja" => hash.update(self.japanese?),
            "ko" => return None,
            "yue" if python_phonemizer => return None,
            _ => {}
        }
        for part in [language.as_bytes(), text.as_bytes(), wav] {
            add_part(&mut hash, part);
        }
        Some(hash.finalize().into())
    }

    fn path(&self, key: &Key) -> PathBuf {
        let name: String = key.iter().map(|byte| format!("{byte:02x}")).collect();
        self.directory.join(name).with_extension("bin")
    }

    pub(super) fn read(&self, key: &Key) -> Result<Option<Conditioning>> {
        let file = match File::open(self.path(key)) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let mut bytes = Vec::new();
        file.take(MAX_ENTRY_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > MAX_ENTRY_BYTES || bytes.len() < 32 {
            return Err(invalid("invalid reference cache entry length"));
        }
        let (checksum, payload) = bytes.split_at(32);
        if checksum != entry_digest(key, payload) {
            return Err(invalid("reference cache checksum mismatch"));
        }
        decode(payload).map(Some)
    }

    pub(super) fn write(&self, key: &Key, reference: &Conditioning) -> Result<()> {
        let payload = encode(reference)?;
        let mut file = tempfile::NamedTempFile::new_in(&self.directory)?;
        file.write_all(&entry_digest(key, &payload))?;
        file.write_all(&payload)?;
        file.flush()?;
        file.persist(self.path(key)).map_err(|error| error.error)?;
        Ok(())
    }
}

fn entry_digest(key: &Key, payload: &[u8]) -> Key {
    let mut hash = Sha256::new();
    hash.update(key);
    hash.update(payload);
    hash.finalize().into()
}

fn add_part(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

fn file_digest(path: &Path, cancel: &impl Fn() -> bool) -> Result<Key> {
    let mut file = File::open(path)?;
    let mut block = vec![0; 1024 * 1024];
    let mut hash = Sha256::new();
    loop {
        check(cancel)?;
        let len = file.read(&mut block)?;
        if len == 0 {
            return Ok(hash.finalize().into());
        }
        hash.update(&block[..len]);
    }
}

fn tree_digest(dir: &Path, cache: &Path, cancel: &impl Fn() -> bool) -> Result<Key> {
    let mut hash = Sha256::new();
    let root = dir.canonicalize()?;
    let mut directories = vec![root.clone()];
    while let Some(directory) = directories.pop() {
        let mut entries = fs::read_dir(directory)?.collect::<io::Result<Vec<_>>>()?;
        entries.sort_unstable_by_key(|entry| entry.file_name());
        for entry in entries {
            check(cancel)?;
            let path = entry.path();
            let kind = entry.file_type()?;
            if kind.is_dir() {
                if path != cache {
                    directories.push(path);
                }
            } else if path.is_file() {
                let relative = path.strip_prefix(&root).expect("entry is within root");
                add_part(&mut hash, relative.as_os_str().as_encoded_bytes());
                hash.update(file_digest(&path, cancel)?);
            } else if kind.is_symlink() {
                return Err(invalid(
                    "reference cache cannot fingerprint a linked asset directory",
                ));
            }
        }
    }
    Ok(hash.finalize().into())
}

fn encode(reference: &Conditioning) -> Result<Vec<u8>> {
    let (_, prompts) = reference.prompts.try_extract_tensor::<i64>()?;
    let (shape, spec) = reference.acoustics.spec.try_extract_tensor::<f32>()?;
    let (speaker_shape, speaker) = reference.acoustics.sv.try_extract_tensor::<f32>()?;
    let [1, channels, frames @ 1..=1024] = shape[..] else {
        return Err(invalid("unsupported cached reference spectrogram shape"));
    };
    if channels != SPEC_CHANNELS as i64 || speaker_shape[..] != [1, SPEAKER_CHANNELS as i64] {
        return Err(invalid("unsupported cached acoustic reference shape"));
    }
    let phones = &reference.reference_phones;
    let bert = &reference.reference_features;
    let mut payload = Vec::with_capacity(
        12 + (phones.len() + prompts.len()) * 8 + (bert.len() + spec.len() + speaker.len()) * 4,
    );
    for len in [phones.len(), prompts.len(), frames as usize] {
        payload.extend_from_slice(&(len as u32).to_le_bytes());
    }
    for value in phones.iter().chain(prompts) {
        payload.extend_from_slice(&value.to_le_bytes());
    }
    for value in bert.iter().chain(spec).chain(speaker) {
        payload.extend_from_slice(&value.to_le_bytes());
    }
    Ok(payload)
}

fn decode(payload: &[u8]) -> Result<Conditioning> {
    fn word<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
        let mut bytes = [0; N];
        input.read_exact(&mut bytes)?;
        Ok(bytes)
    }
    let mut input = Cursor::new(payload);
    let phones = u32::from_le_bytes(word(&mut input)?) as usize;
    let prompts = u32::from_le_bytes(word(&mut input)?) as usize;
    let frames = u32::from_le_bytes(word(&mut input)?) as usize;
    if !(1..512).contains(&phones)
        || !(1..512).contains(&prompts)
        || phones + prompts + 32 >= 512
        || !(1..=1024).contains(&frames)
        || payload.len()
            != 12
                + 8 * (phones + prompts)
                + 4 * (BERT_CHANNELS * phones + SPEC_CHANNELS * frames + SPEAKER_CHANNELS)
    {
        return Err(invalid("invalid reference cache tensor dimensions"));
    }
    let mut read_ids = |len| -> Result<Vec<i64>> {
        (0..len)
            .map(|_| Ok(i64::from_le_bytes(word(&mut input)?)))
            .collect()
    };
    let reference_phones = read_ids(phones)?;
    let prompt_ids = read_ids(prompts)?;
    if reference_phones.iter().any(|&phone| phone < 0)
        || prompt_ids.iter().any(|id| !(0..1024).contains(id))
    {
        return Err(invalid("invalid cached phone or prompt ID"));
    }
    let mut read_floats = |len| -> Result<Vec<f32>> {
        (0..len)
            .map(|_| {
                let value = f32::from_le_bytes(word(&mut input)?);
                if !value.is_finite() {
                    return Err(invalid("non-finite reference cache tensor"));
                }
                Ok(value)
            })
            .collect()
    };
    let reference_features = read_floats(BERT_CHANNELS * phones)?;
    let spec = tf(
        vec![1, SPEC_CHANNELS, frames],
        read_floats(SPEC_CHANNELS * frames)?,
    )?;
    let sv = tf(vec![1, SPEAKER_CHANNELS], read_floats(SPEAKER_CHANNELS)?)?;
    Ok(Conditioning {
        prompts: ti(vec![1, prompts], prompt_ids.clone())?,
        #[cfg(feature = "r2-trt-native")]
        prompt_ids,
        acoustics: AcousticReference {
            spec: spec.into_dyn(),
            sv: sv.into_dyn(),
        },
        reference_phones,
        reference_features,
        prompt_tokens: prompts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_use_checkpoint_and_asset_content_and_reference_inputs() {
        let root = tempfile::tempdir().unwrap();
        let gpt = root.path().join("gpt");
        let vits = root.path().join("vits");
        let assets = root.path().join("assets");
        fs::create_dir(&assets).unwrap();
        let asset = assets.join("config.json");
        fs::write(&gpt, b"gpt").unwrap();
        fs::write(&vits, b"so-vits").unwrap();
        fs::write(&asset, b"abc").unwrap();
        let open = |config| {
            Cache::open(
                assets.join("cache"),
                [&gpt, &vits],
                &assets,
                config,
                &|| false,
            )
            .unwrap()
        };
        let key = |cache: &Cache| cache.key(b"wav", "Hello.", Some("en"), false).unwrap();
        let original = open("v2ProPlus FP32 CPU");
        assert_eq!(key(&original), key(&open("v2ProPlus FP32 CPU")));
        assert_ne!(key(&original), key(&open("v2ProPlus FP16 CPU")));
        assert_ne!(
            key(&original),
            original.key(b"WAV", "Hello.", Some("en"), false).unwrap()
        );
        assert_ne!(
            key(&original),
            original.key(b"wav", "Hello?", Some("en"), false).unwrap()
        );
        assert_ne!(
            key(&original),
            original.key(b"wav", "Hello.", Some("auto"), false).unwrap()
        );
        assert!(original.key(b"wav", "Hello.", Some("ko"), true).is_none());
        fs::write(&vits, b"SO-VITS").unwrap();
        assert_ne!(key(&original), key(&open("v2ProPlus FP32 CPU")));
        fs::write(&vits, b"so-vits").unwrap();
        fs::write(&asset, b"ABC").unwrap();
        assert_ne!(key(&original), key(&open("v2ProPlus FP32 CPU")));
    }
}
