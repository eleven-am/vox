use crate::replay::{self, word_errors, words, FixtureAudio};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::BTreeMap, fs, path::Path};

#[derive(Deserialize, Serialize)]
pub struct FinalDecode {
    pub id: String,
    pub pass: usize,
    pub samples: usize,
    pub decode_ms: f64,
    pub text: String,
}

pub fn report(fixtures: &Path, nemo: &Path, onnx: &Path) -> Result<(), String> {
    let clips = replay::load_fixture_audio(fixtures)?;
    let pass_count = read_pass_count(fixtures)?;
    let nemo = read_decodes(nemo, &clips, pass_count)?;
    let onnx = read_decodes(onnx, &clips, pass_count)?;
    for (backend, decodes) in [("nemo", &nemo), ("rust_onnx", &onnx)] {
        let score = score_backend(&clips, decodes);
        println!(
            "final_summary={}",
            json!({"backend": backend, "score": score})
        );
    }
    for clip in &clips {
        let nemo_text = &nemo[clip.id.as_str()][0].text;
        let onnx_text = &onnx[clip.id.as_str()][0].text;
        if words(nemo_text) != words(onnx_text) {
            println!(
                "final_disagreement={}",
                json!({"id": clip.id, "reference": clip.reference.join(" "), "nemo": nemo_text, "rust_onnx": onnx_text})
            );
        }
    }
    Ok(())
}

pub fn read_pass_count(fixtures: &Path) -> Result<usize, String> {
    let input =
        fs::read_to_string(fixtures.join("final-passes")).map_err(|error| error.to_string())?;
    let count = input
        .trim()
        .parse::<usize>()
        .map_err(|error| error.to_string())?;
    if count == 0 {
        return Err("final comparison requires at least one measured pass".into());
    }
    Ok(count)
}

type ClipDecodes = BTreeMap<String, Vec<FinalDecode>>;

fn read_decodes(
    path: &Path,
    clips: &[FixtureAudio],
    pass_count: usize,
) -> Result<ClipDecodes, String> {
    let output =
        fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let expected = clips
        .iter()
        .map(|clip| (clip.id.as_str(), clip.wave.samples().len()))
        .collect();
    parse_decodes(&output, &expected, pass_count)
        .map_err(|error| format!("{}: {error}", path.display()))
}

fn parse_decodes(
    output: &str,
    expected: &BTreeMap<&str, usize>,
    pass_count: usize,
) -> Result<ClipDecodes, String> {
    let mut decodes = ClipDecodes::new();
    for line in output
        .lines()
        .filter_map(|line| line.strip_prefix("final_decode="))
    {
        let row: FinalDecode = serde_json::from_str(line).map_err(|error| error.to_string())?;
        if expected.get(row.id.as_str()) != Some(&row.samples) {
            return Err(format!("unexpected clip or sample count: {}", row.id));
        }
        let passes = decodes.entry(row.id.clone()).or_default();
        if row.pass != passes.len() + 1 || row.pass > pass_count || row.decode_ms <= 0.0 {
            return Err(format!("invalid decode pass {} for {}", row.pass, row.id));
        }
        passes.push(row);
    }
    if decodes.len() != expected.len() || decodes.values().any(|passes| passes.len() != pass_count)
    {
        return Err("results do not cover every clip and pass".into());
    }
    Ok(decodes)
}

#[derive(Serialize)]
struct BackendScore {
    reference_words: usize,
    word_errors: usize,
    word_error_rate: f64,
    exact_clips: usize,
    clips: usize,
    varied_clips: usize,
    measured_decodes: usize,
    median_decode_ms: f64,
    p90_decode_ms: f64,
}

fn score_backend(clips: &[FixtureAudio], decodes: &ClipDecodes) -> BackendScore {
    let mut reference_words = 0;
    let mut errors = 0;
    let mut exact_clips = 0;
    let mut varied_clips = 0;
    let mut timings = Vec::new();
    for clip in clips {
        let passes = &decodes[clip.id.as_str()];
        let first = words(&passes[0].text);
        let clip_errors = word_errors(&clip.reference, &first);
        reference_words += clip.reference.len();
        errors += clip_errors;
        exact_clips += usize::from(clip_errors == 0);
        varied_clips += usize::from(passes[1..].iter().any(|row| words(&row.text) != first));
        timings.extend(passes.iter().map(|row| row.decode_ms));
    }
    timings.sort_by(f64::total_cmp);
    BackendScore {
        reference_words,
        word_errors: errors,
        word_error_rate: errors as f64 / reference_words as f64,
        exact_clips,
        clips: clips.len(),
        varied_clips,
        measured_decodes: timings.len(),
        median_decode_ms: percentile(&timings, 0.5),
        p90_decode_ms: percentile(&timings, 0.9),
    }
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    let index = (sorted.len() - 1) as f64 * fraction;
    let lower = index.floor() as usize;
    let upper = index.ceil() as usize;
    sorted[lower] + (sorted[upper] - sorted[lower]) * index.fract()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn output(passes: impl IntoIterator<Item = usize>, samples: usize) -> String {
        passes
            .into_iter()
            .map(|pass| {
                let row = FinalDecode {
                    id: "clip".into(),
                    pass,
                    samples,
                    decode_ms: 10.0,
                    text: "hello".into(),
                };
                format!("final_decode={}\n", serde_json::to_string(&row).unwrap())
            })
            .collect()
    }

    #[test]
    fn incomplete_duplicate_and_unmatched_audio_reports_are_rejected() {
        let expected = BTreeMap::from([("clip", 1600)]);
        assert!(parse_decodes(&output(1..=2, 1600), &expected, 2).is_ok());
        assert!(parse_decodes(&output([1], 1600), &expected, 2).is_err());
        assert!(parse_decodes(&output([1, 1], 1600), &expected, 2).is_err());
        assert!(parse_decodes(&output(1..=2, 1601), &expected, 2).is_err());
    }

    #[test]
    fn warm_percentiles_interpolate_between_measurements() {
        let timings = [10.0, 20.0, 30.0, 40.0];
        assert_eq!(percentile(&timings, 0.5), 25.0);
        assert!((percentile(&timings, 0.9) - 37.0).abs() < 1e-8);
    }
}
