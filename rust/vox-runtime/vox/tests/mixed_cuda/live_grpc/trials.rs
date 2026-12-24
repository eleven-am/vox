//! Pinned replay fixtures: the trial manifest and the audio each trial plays.

use crate::audio_fixture::to_pcm;
use crate::transcript_text::words;
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Deserialize)]
pub(crate) struct Trial {
    pub(crate) id: String,
    pub(crate) cohort: String,
    pub(crate) expected: String,
    pub(crate) last_word: usize,
    pub(crate) resume_sample: Option<usize>,
    #[serde(default)]
    pub(crate) pause_ms: u32,
}

pub(crate) fn load_trials(root: &Path, manifest: &str) -> Vec<Trial> {
    fs::read_to_string(root.join(manifest))
        .expect("read pinned live fixtures")
        .lines()
        .map(|line| serde_json::from_str(line).expect("parse fixture"))
        .collect()
}

pub(crate) fn fixture_pcm(root: &Path, trial: &Trial) -> Vec<i16> {
    let pcm = to_pcm(&root.join(format!("{}.wav", trial.id)));
    assert_eq!(
        trial.last_word,
        pcm.len(),
        "fixture sample clock: {}",
        trial.id
    );
    assert!(
        pcm.iter().any(|sample| sample.unsigned_abs() >= 32),
        "fixture contains no usable speech: {}",
        trial.id
    );
    pcm
}

pub(crate) fn is_confirmation_trial(trial: &Trial) -> bool {
    if trial.cohort != "short_reply" {
        return false;
    }
    match words(&trial.expected).as_slice() {
        [word] => word == "correct",
        [first, second] => first == "yes" && second == "correct",
        _ => false,
    }
}
