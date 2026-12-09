use std::{env, error::Error, io, path::Path, process::Command, time::Duration};

pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub const SAMPLE_RATE: u32 = 24_000;
pub const WARM_RUNS: usize = 10;
const CASES: [(&str, &str); 3] = [
    ("short", "Hello. Can you hear me?"),
    (
        "sentences",
        "The rain has finally stopped. Want to grab a coffee?",
    ),
    (
        "names",
        "Roy, did you say Parakeet version three costs twelve dollars and fifty cents?",
    ),
];

pub fn require_gpu() -> Result<()> {
    let device = env::var("CUDA_VISIBLE_DEVICES").unwrap_or_else(|_| "0".into());
    let result = Command::new("nvidia-smi")
        .args(["-i", &device, "--query-gpu=name", "--format=csv,noheader"])
        .output()
        .map_err(|error| io::Error::other(format!("an NVIDIA GPU is required: {error}")))?;
    if !result.status.success() || result.stdout.iter().all(u8::is_ascii_whitespace) {
        return Err("an NVIDIA GPU is required: no visible device".into());
    }
    Ok(())
}

pub fn cases() -> impl Iterator<Item = (usize, &'static str, &'static str)> {
    std::iter::once((0, CASES[0].0, CASES[0].1))
        .chain((1..=WARM_RUNS).flat_map(|run| CASES.map(|(name, text)| (run, name, text))))
}

pub fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

pub fn audible(samples: &[f32]) -> bool {
    samples.iter().any(|sample| sample.abs() > 0.0001)
}

pub fn record(
    arm: &str,
    output: &Path,
    run: usize,
    case: &str,
    first: Duration,
    full: Duration,
    samples: &[f32],
) -> Result<()> {
    if !audible(samples) || samples.iter().any(|sample| !sample.is_finite()) {
        return Err(format!("{arm} produced empty, silent or nonfinite audio for {case}").into());
    }
    println!(
        "{}",
        serde_json::json!({
            "arm": arm, "case": case, "run": run, "cold": run == 0,
            "first_audio_ms": ms(first), "complete_ms": ms(full),
            "audio_seconds": samples.len() as f64 / f64::from(SAMPLE_RATE),
        })
    );
    if run <= 1 {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer =
            hound::WavWriter::create(output.join(format!("{arm}-{case}-{run}.wav")), spec)?;
        for sample in samples {
            writer.write_sample((sample.clamp(-1.0, 32767.0 / 32768.0) * 32768.0).round() as i16)?;
        }
        writer.finalize()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn cases_include_one_cold_call_and_ten_warm_calls_per_text() {
        let cases: Vec<_> = super::cases().collect();
        assert_eq!(cases.iter().filter(|(run, _, _)| *run == 0).count(), 1);
        for (name, _) in super::CASES {
            assert_eq!(
                cases
                    .iter()
                    .filter(|(run, case, _)| *run > 0 && *case == name)
                    .count(),
                10
            );
        }
    }
}
