use std::{
    fs::{self, File, Metadata},
    io::{self, Cursor, Read},
    os::unix::fs::MetadataExt,
    path::Path,
};

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use rustix::fs::{open, openat, Mode, OFlags};
use serde::Deserialize;

use super::{legacy_id, Error, Store, MAX_VOICES};

const MAX_METADATA: u64 = 16 * 1024;
const MAX_WAV: u64 = 48 * 1024 * 1024;
const MAX_CHANNELS: u16 = 8;
const MIN_RATE: u32 = 8_000;
const MAX_RATE: u32 = 48_000;
const MIN_SECONDS: u32 = 1;
pub(super) const MAX_SOURCE_SECONDS: u32 = 30;
const MAX_IMPORT_SECONDS: u32 = vox_runtime::cuda::reference::MAX_REFERENCE_SECONDS as u32;
const MIN_REFERENCE_RMS: f64 = 0.001;
const CLIP_THRESHOLD: f32 = 0.99;
const MAX_CLIPPED_FRACTION: f64 = 0.01;
const PREPARED_PEAK_CEILING: f32 = 0.98;

#[derive(Deserialize)]
struct LegacyMetadata {
    id: String,
    name: String,
    language: Option<String>,
    gender: Option<String>,
    description: Option<String>,
    reference_text: Option<String>,
    #[serde(default)]
    created_at: i64,
}

pub async fn import_python_voices(
    source: &Path,
    destination: &Path,
    consent_attested: bool,
) -> io::Result<usize> {
    if !consent_attested {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Consent for every imported voice must be attested",
        ));
    }
    let source = source.to_owned();
    let destination = destination.to_owned();
    tokio::task::spawn_blocking(move || import(&source, &destination))
        .await
        .map_err(io::Error::other)?
}

fn import(source: &Path, destination: &Path) -> io::Result<usize> {
    if !fs::symlink_metadata(source)?.is_dir() {
        return Err(invalid(
            "Expected a Python voices snapshot directory, not a symlink",
        ));
    }
    let source_dir = File::from(open(source, directory_flags(), Mode::empty())?);
    let source_root = source.canonicalize()?;
    let opened = source_dir.metadata()?;
    let resolved = fs::metadata(&source_root)?;
    if (opened.dev(), opened.ino()) != (resolved.dev(), resolved.ino()) {
        return Err(invalid("Snapshot changed while being opened"));
    }
    let directories = snapshot_directories(&source_root)?;
    let target = match fs::symlink_metadata(destination) {
        Ok(metadata) if metadata.is_dir() => destination.canonicalize()?,
        Ok(_) => return Err(invalid("Expected a destination directory, not a symlink")),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            let parent = destination
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            parent.canonicalize()?.join(
                destination
                    .file_name()
                    .ok_or_else(|| invalid("Expected a separate destination directory"))?,
            )
        }
        Err(error) => return Err(error),
    };
    if target.starts_with(&source_root) || source_root.starts_with(&target) {
        return Err(invalid(
            "The destination must be separate from the Python snapshot",
        ));
    }
    let store = Store::open(&target)?;
    let mut connection = store
        .0
        .connection
        .lock()
        .map_err(|_| io::Error::other("Voice store is unavailable"))?;
    let transaction = connection
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(io::Error::other)?;
    let mut imported = 0;
    for id in directories {
        if import_voice(&transaction, &id, &source_dir)
            .map_err(|error| io::Error::new(error.kind(), format!("Python voice {id}: {error}")))?
        {
            imported += 1;
        }
    }
    transaction.commit().map_err(io::Error::other)?;
    Ok(imported)
}

fn directory_flags() -> OFlags {
    OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC
}

fn snapshot_directories(source: &Path) -> io::Result<Vec<String>> {
    let mut directories = Vec::new();
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_file() {
            continue;
        }
        let name = entry.file_name();
        let id = name
            .to_str()
            .filter(|name| legacy_id(name))
            .ok_or_else(|| invalid("Snapshot contains a directory without a Python voice ID"))?;
        if !kind.is_dir() {
            return Err(invalid("Snapshot voice directories must not be symlinks"));
        }
        if directories.len() >= MAX_VOICES as usize {
            return Err(invalid("Python snapshot contains more than 128 voices"));
        }
        directories.push(id.to_owned());
    }
    directories.sort_unstable();
    Ok(directories)
}

fn import_voice(connection: &rusqlite::Connection, id: &str, source: &File) -> io::Result<bool> {
    let directory = File::from(openat(source, id, directory_flags(), Mode::empty())?);
    let metadata: LegacyMetadata =
        serde_json::from_slice(&read_regular(&directory, "metadata.json", MAX_METADATA)?)
            .map_err(|_| invalid("Invalid Python voice metadata"))?;
    if metadata.id != id
        || metadata.name.trim().is_empty()
        || metadata.name.chars().any(char::is_control)
        || metadata.created_at < 0
    {
        return Err(invalid("Invalid Python voice ID, name, or creation time"));
    }
    let wav = read_regular(&directory, "reference.wav", MAX_WAV)?;
    let same = connection.query_row(
        "SELECT name, wav, created_at, language, gender, description, reference_text FROM voices WHERE id = ?1",
        [id],
        |row| Ok(row.get::<_, String>(0)? == metadata.name
            && matches!(row.get_ref(1)?, rusqlite::types::ValueRef::Blob(blob) if blob == wav.as_slice())
            && row.get::<_, i64>(2)? == metadata.created_at
            && row.get::<_, Option<String>>(3)? == metadata.language
            && row.get::<_, Option<String>>(4)? == metadata.gender
            && row.get::<_, Option<String>>(5)? == metadata.description
            && row.get::<_, Option<String>>(6)? == metadata.reference_text),
    );
    match same {
        Ok(true) => return Ok(false),
        Ok(false) => {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "Voice ID conflicts with the destination store",
            ))
        }
        Err(rusqlite::Error::QueryReturnedNoRows) => (),
        Err(error) => return Err(io::Error::other(error)),
    }
    let prepared = prepare_reference(&wav)?;
    super::require_capacity(connection, (wav.len() + prepared.len()) as u64).map_err(|error| {
        match error {
            Error::Full => invalid("The destination voice store is full"),
            _ => io::Error::other("The destination voice store is unavailable"),
        }
    })?;
    connection.execute(
        "INSERT INTO voices (id, name, created_at, wav, language, gender, description, reference_text, prepared_wav)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        rusqlite::params![id, metadata.name, metadata.created_at, wav, metadata.language, metadata.gender,
            metadata.description, metadata.reference_text, prepared],
    ).map_err(io::Error::other)?;
    Ok(true)
}

fn read_regular(directory: &File, filename: &str, limit: u64) -> io::Result<Vec<u8>> {
    let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK;
    let file = File::from(openat(directory, filename, flags, Mode::empty())?);
    let opened = file.metadata()?;
    validate_file(&opened, limit)?;
    let mut data = Vec::new();
    file.take(limit + 1).read_to_end(&mut data)?;
    if data.len() as u64 != opened.len() {
        return Err(invalid("Snapshot changed while being read"));
    }
    Ok(data)
}

fn validate_file(metadata: &Metadata, limit: u64) -> io::Result<()> {
    if !metadata.is_file() || metadata.nlink() != 1 || !(1..=limit).contains(&metadata.len()) {
        return Err(invalid(
            "Snapshot files must be nonempty regular files within the import limits",
        ));
    }
    Ok(())
}

pub(super) fn prepare_reference(wav: &[u8]) -> io::Result<Vec<u8>> {
    let mut reader =
        WavReader::new(Cursor::new(wav)).map_err(|_| invalid("Invalid reference WAV"))?;
    let spec = reader.spec();
    if !(1..=MAX_CHANNELS).contains(&spec.channels)
        || !(MIN_RATE..=MAX_RATE).contains(&spec.sample_rate)
        || !(spec.sample_rate * MIN_SECONDS..=spec.sample_rate * MAX_SOURCE_SECONDS)
            .contains(&reader.duration())
    {
        return Err(invalid(
            "Expected 1–30 seconds of WAV at 8–48 kHz, with at most eight channels",
        ));
    }
    let samples = match spec.sample_format {
        SampleFormat::Float => mono_samples(reader.samples::<f32>(), spec, |sample| sample)?,
        SampleFormat::Int => {
            let scale = 2.0_f32.powi(i32::from(spec.bits_per_sample) - 1);
            mono_samples(reader.samples::<i32>(), spec, |sample| {
                sample as f32 / scale
            })?
        }
    };
    prepare_samples(&samples, spec.sample_rate)
}

pub(super) fn prepare_samples(samples: &[f32], rate: u32) -> io::Result<Vec<u8>> {
    if !(MIN_RATE..=MAX_RATE).contains(&rate)
        || !(rate as usize..=rate as usize * MAX_SOURCE_SECONDS as usize).contains(&samples.len())
        || samples.iter().any(|sample| !sample.is_finite())
    {
        return Err(invalid(
            "Expected 1–30 seconds of finite reference audio at 8–48 kHz",
        ));
    }
    validate_source_levels(samples)?;
    let clip = reference_excerpt(samples, rate)?;
    encode_pcm16(clip, rate)
}

fn validate_source_levels(samples: &[f32]) -> io::Result<()> {
    let power = samples
        .iter()
        .map(|sample| f64::from(*sample).powi(2))
        .sum::<f64>();
    let clipped = samples
        .iter()
        .filter(|sample| sample.abs() >= CLIP_THRESHOLD)
        .count();
    if samples.is_empty() || power < MIN_REFERENCE_RMS.powi(2) * samples.len() as f64 {
        return Err(invalid("Reference audio is effectively silent"));
    }
    if clipped as f64 > MAX_CLIPPED_FRACTION * samples.len() as f64 {
        return Err(invalid("Reference audio is heavily clipped"));
    }
    Ok(())
}

fn mono_samples<T>(
    samples: impl Iterator<Item = hound::Result<T>>,
    spec: WavSpec,
    convert: impl Fn(T) -> f32,
) -> io::Result<Vec<f32>> {
    let mut mono = Vec::new();
    let mut sum = 0.0_f64;
    let channels = usize::from(spec.channels);
    let mut pending = 0;
    for sample in samples {
        let sample = convert(sample.map_err(|_| invalid("Invalid or truncated reference WAV"))?);
        if !sample.is_finite() {
            return Err(invalid("Reference WAV has non-finite samples"));
        }
        sum += f64::from(sample);
        pending += 1;
        if pending == channels {
            mono.push((sum / channels as f64) as f32);
            sum = 0.0;
            pending = 0;
        }
    }
    if pending != 0 {
        return Err(invalid("Reference WAV contains an incomplete frame"));
    }
    Ok(mono)
}

fn reference_excerpt(samples: &[f32], rate: u32) -> io::Result<&[f32]> {
    let width = samples
        .len()
        .min(rate as usize * MAX_IMPORT_SECONDS as usize);
    if width == 0 {
        return Err(invalid("Reference WAV is empty"));
    }
    let energy = |sample: f32| f64::from(sample).powi(2);
    let mut power: f64 = samples[..width].iter().copied().map(energy).sum();
    let mut best = (0, power);
    for index in width..samples.len() {
        power += energy(samples[index]) - energy(samples[index - width]);
        if power > best.1 {
            best = (index + 1 - width, power);
        }
    }
    Ok(&samples[best.0..best.0 + width])
}

fn encode_pcm16(samples: &[f32], sample_rate: u32) -> io::Result<Vec<u8>> {
    let wav = encode_wave(samples, sample_rate)?;
    vox_tts::decode_reference_wav(&wav)
        .map_err(|_| invalid("Prepared reference is not audible in PCM16"))?;
    Ok(wav)
}

pub(super) fn encode_wave(samples: &[f32], sample_rate: u32) -> io::Result<Vec<u8>> {
    let mut wav = Cursor::new(Vec::new());
    let mut writer = WavWriter::new(
        &mut wav,
        WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        },
    )
    .map_err(io::Error::other)?;
    let peak = samples
        .iter()
        .fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
    let gain = if peak >= CLIP_THRESHOLD {
        PREPARED_PEAK_CEILING / peak
    } else {
        1.0
    };
    for sample in samples {
        writer
            .write_sample((sample * gain * 32768.0).clamp(-32768.0, 32767.0) as i16)
            .map_err(io::Error::other)?;
    }
    writer.finalize().map_err(io::Error::other)?;
    Ok(wav.into_inner())
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_source_levels_reject_single_impulses_and_clipped_audio() {
        let mut samples = vec![0.0; 16_000];
        samples[0] = 0.05;
        assert!(validate_source_levels(&samples).is_err());
        assert!(validate_source_levels(&[1.0; 160]).is_err());
        assert!(validate_source_levels(&[0.01; 160]).is_ok());
    }

    #[test]
    fn a_valid_float_overshoot_is_attenuated_only_in_the_prepared_reference() {
        let mut samples = vec![0.05; 16_000 * 4];
        samples[0] = 1.1;
        validate_source_levels(&samples).unwrap();
        let clip = reference_excerpt(&samples, 16_000).unwrap();
        let wav = encode_pcm16(clip, 16_000).unwrap();
        let reference = vox_tts::decode_reference_wav(&wav).unwrap();
        assert_eq!(samples[0], 1.1);
        assert!(reference.samples[0] < CLIP_THRESHOLD && reference.samples[0] > 0.95);
    }

    fn snapshot_voice(source: &Path, id: &str, name: &str, sample: f32) -> Vec<u8> {
        let directory = source.join(id);
        fs::create_dir_all(&directory).unwrap();
        let metadata = serde_json::json!({
            "id": id, "name": name, "language": "en-gb", "gender": "female",
            "description": "Custom cloned voice", "reference_text": "A private fixture.",
            "created_at": 1760000000
        });
        fs::write(
            directory.join("metadata.json"),
            serde_json::to_vec(&metadata).unwrap(),
        )
        .unwrap();
        let mut wav = Cursor::new(Vec::new());
        let mut writer = WavWriter::new(
            &mut wav,
            WavSpec {
                channels: 2,
                sample_rate: 16_000,
                bits_per_sample: 32,
                sample_format: SampleFormat::Float,
            },
        )
        .unwrap();
        for value in (0..15 * 16_000).map(|index| {
            if (3 * 16_000..13 * 16_000).contains(&index) {
                sample
            } else {
                0.0
            }
        }) {
            writer.write_sample(value).unwrap();
            writer.write_sample(value).unwrap();
        }
        writer.finalize().unwrap();
        let wav = wav.into_inner();
        fs::write(directory.join("reference.wav"), &wav).unwrap();
        wav
    }

    #[tokio::test]
    async fn python_import_preserves_ids_metadata_and_original_reference_and_prepares_an_excerpt() {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("python-voices");
        let target = root.path().join("rust-voices");
        let wav = snapshot_voice(&source, "a123b456", "Imported voice", 0.25);
        assert!(import_python_voices(&source, &target, false).await.is_err());
        assert!(!target.exists());
        assert_eq!(
            import_python_voices(&source, &target, true).await.unwrap(),
            1
        );
        assert_eq!(
            import_python_voices(&source, &target, true).await.unwrap(),
            0
        );
        let store = Store::open(&target).unwrap();
        let listed = store.list().await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, "a123b456");
        assert_eq!(listed[0].name, "Imported voice");
        assert_eq!(listed[0].language.as_deref(), Some("en-gb"));
        assert_eq!(listed[0].gender.as_deref(), Some("female"));
        assert_eq!(
            listed[0].description.as_deref(),
            Some("Custom cloned voice")
        );
        assert_eq!(store.reference_wav("a123b456").await.unwrap(), wav);
        let reference = store.reference("a123b456").await.unwrap();
        assert_eq!(reference.samples.len(), 10 * 16_000);
        assert!(reference.samples.iter().all(|sample| *sample == 0.25));
        store.delete("a123b456").await.unwrap();
        assert!(matches!(
            store.reference("a123b456").await,
            Err(Error::Missing)
        ));
        assert_eq!(
            fs::read(source.join("a123b456/reference.wav")).unwrap(),
            wav
        );
    }

    #[tokio::test]
    async fn a_bad_or_conflicting_voice_rolls_back_every_new_row() {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("python-voices");
        let target = root.path().join("rust-voices");
        snapshot_voice(&source, "b123b456", "Original", 0.25);
        import_python_voices(&source, &target, true).await.unwrap();
        snapshot_voice(&source, "a123b456", "Would be inserted", 0.25);
        snapshot_voice(&source, "b123b456", "Conflict", 0.4);
        let conflict = import_python_voices(&source, &target, true)
            .await
            .unwrap_err();
        assert_eq!(conflict.kind(), io::ErrorKind::AlreadyExists);
        let store = Store::open(&target).unwrap();
        let listed = store.list().await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "Original");
        snapshot_voice(&source, "b123b456", "Original", 0.25);
        snapshot_voice(&source, "c123b456", "Silent", 0.0);
        let invalid = import_python_voices(&source, &target, true)
            .await
            .unwrap_err();
        assert_eq!(invalid.kind(), io::ErrorKind::InvalidData);
        assert_eq!(store.list().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn import_refuses_overlapping_stores_and_symbolic_reference_files() {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("python-voices");
        snapshot_voice(&source, "a123b456", "Source", 0.25);
        assert!(import_python_voices(&source, &source.join("child"), true)
            .await
            .is_err());
        let voice = source.join("a123b456");
        fs::rename(voice.join("reference.wav"), voice.join("sample.wav")).unwrap();
        std::os::unix::fs::symlink(voice.join("sample.wav"), voice.join("reference.wav")).unwrap();
        let target = root.path().join("rust-voices");
        assert!(import_python_voices(&source, &target, true).await.is_err());
        assert!(Store::open(&target)
            .unwrap()
            .list()
            .await
            .unwrap()
            .is_empty());
    }
}
