//! The Kokoro text frontend: eSpeak NG phonemization and splitting IPA into
//! pieces the model accepts.

use std::{process::Stdio, time::Duration};

use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::Command,
    time::timeout,
};

use super::{presets::PRESETS, KokoroPiece, MAX_IPA};
use crate::{Error, Result};

const MAX_IPA_BYTES: u64 = 8192;
const PHONEMIZE_DEADLINE: Duration = Duration::from_secs(3);
const STARTUP_PHONEMIZE_DEADLINE: Duration = Duration::from_secs(30);

/// Proves eSpeak NG phonemizes every dialect the presets use, allowing each
/// dialect the start-up deadline rather than the live request deadline.
pub(super) async fn validate_frontend() -> Result<()> {
    let mut dialects: Vec<_> = PRESETS.iter().map(|preset| preset.espeak).collect();
    dialects.sort_unstable();
    dialects.dedup();
    for dialect in dialects {
        let sample = "Kokoro reads July 4, 2026 at 3:15 p.m.";
        if pieces_within(STARTUP_PHONEMIZE_DEADLINE, sample, 3, dialect, 1.0)
            .await
            .map_err(|error| match error {
                Error::Model(reason) => Error::Model(format!("{reason} for {dialect}")),
                other => other,
            })?
            .is_empty()
        {
            return Err(Error::Model(format!(
                "eSpeak NG did not produce phonemes for {dialect}"
            )));
        }
    }
    Ok(())
}

/// Phonemizes `text` for `language` within the live request deadline and
/// splits it into pieces for `speaker`, keeping the text's terminal
/// punctuation on the last piece.
pub(super) async fn pieces(
    text: &str,
    speaker: i32,
    language: &str,
    speed: f32,
) -> Result<Vec<KokoroPiece>> {
    pieces_within(PHONEMIZE_DEADLINE, text, speaker, language, speed).await
}

async fn pieces_within(
    deadline: Duration,
    text: &str,
    speaker: i32,
    language: &str,
    speed: f32,
) -> Result<Vec<KokoroPiece>> {
    let ipa = timeout(deadline, phonemize(text, language))
        .await
        .map_err(|_| Error::Model("eSpeak NG exceeded its deadline".into()))??;
    let mut pieces = split_ipa(&ipa, speaker, speed)?;
    if let Some((last, terminal)) = pieces.last_mut().zip(terminal_punctuation(text)) {
        if last.phonemes.chars().count() < MAX_IPA {
            last.phonemes.push(terminal);
        }
    }
    Ok(pieces)
}

fn terminal_punctuation(text: &str) -> Option<char> {
    text.trim_end()
        .trim_end_matches(['"', '”', '’', ')', ']'])
        .chars()
        .last()
        .filter(|symbol| matches!(symbol, '.' | '?' | '!' | ',' | ':' | ';' | '…'))
}

/// Splits IPA into pieces of at most 220 codepoints at word boundaries.
pub(super) fn split_ipa(ipa: &str, speaker: i32, speed: f32) -> Result<Vec<KokoroPiece>> {
    let mut pieces = Vec::new();
    for line in ipa.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let mut piece = String::new();
        let mut size = 0;
        for word in line.split_whitespace() {
            let length = word.chars().count();
            if length > MAX_IPA {
                return Err(Error::Invalid(
                    "one spoken token exceeds Kokoro's input limit",
                ));
            }
            if size > 0 && size + 1 + length > MAX_IPA {
                pieces.push(KokoroPiece {
                    speaker,
                    speed,
                    phonemes: std::mem::take(&mut piece),
                });
                size = 0;
            }
            if size > 0 {
                piece.push(' ');
                size += 1;
            }
            piece.push_str(word);
            size += length;
        }
        if !piece.is_empty() {
            pieces.push(KokoroPiece {
                speaker,
                speed,
                phonemes: piece,
            });
        }
    }
    Ok(pieces)
}

async fn phonemize(text: &str, language: &str) -> Result<String> {
    let mut child = Command::new("espeak-ng")
        .args(["-q", "--ipa", "-v", language, "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()?;
    let mut input = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap().take(MAX_IPA_BYTES + 1);
    let mut output = String::new();
    let input_bytes = text.as_bytes();
    tokio::try_join!(
        async move { input.write_all(input_bytes).await },
        stdout.read_to_string(&mut output)
    )?;
    if output.len() as u64 > MAX_IPA_BYTES {
        return Err(Error::Invalid("phoneme expansion exceeds its buffer limit"));
    }
    if !child.wait().await?.success() {
        return Err(Error::Model("eSpeak NG failed to phonemize input".into()));
    }
    Ok(output)
}
