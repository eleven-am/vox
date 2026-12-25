//! Speech fixtures decoded to 16 kHz PCM and silent recordings of a known length.

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use vox_stt::SAMPLE_RATE;

pub(crate) fn recording() -> File {
    let length = 20 * SAMPLE_RATE * 2;
    let mut wav = tempfile::tempfile().unwrap();
    wav.write_all(b"RIFF").unwrap();
    wav.write_all(&(length + 36).to_le_bytes()).unwrap();
    wav.write_all(b"WAVEfmt ").unwrap();
    wav.write_all(&[16, 0, 0, 0, 1, 0, 1, 0]).unwrap();
    wav.write_all(&SAMPLE_RATE.to_le_bytes()).unwrap();
    wav.write_all(&(SAMPLE_RATE * 2).to_le_bytes()).unwrap();
    wav.write_all(&[2, 0, 16, 0]).unwrap();
    wav.write_all(b"data").unwrap();
    wav.write_all(&length.to_le_bytes()).unwrap();
    wav.set_len(u64::from(length) + 44).unwrap();
    wav
}

pub(crate) fn to_pcm(speech: &PathBuf) -> Vec<i16> {
    let result = std::process::Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(speech)
        .args(["-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"])
        .output()
        .unwrap();
    assert!(result.status.success());
    assert!(!result.stdout.is_empty());
    result
        .stdout
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| i16::from_le_bytes(*pair))
        .collect()
}
