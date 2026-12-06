use crate::probe::{self, CudaRun};
use sherpa_onnx::{
    OfflineRecognizer, OfflineRecognizerConfig, OfflineRecognizerResult,
    OfflineTransducerModelConfig, Wave,
};
use std::path::Path;

const EXPECTED: &str =
    "ask not what your country can do for you ask what you can do for your country";
const SAMPLE_RATE: i32 = 16000;
const STAGES: &[&str] = &["encoder", "decoder", "joiner"];

pub fn run(directory: &Path) -> Result<(), String> {
    let cuda = CudaRun::new(1664)?;
    let wave = Wave::read(&probe::model_file(directory, "speech.wav")?)
        .ok_or("could not read Parakeet fixture WAV")?;
    if wave.sample_rate() != SAMPLE_RATE || wave.samples().is_empty() {
        return Err("Parakeet fixture must contain audio at 16 kHz".into());
    }
    let duration = wave.samples().len() as f64 / f64::from(SAMPLE_RATE);

    let mut config = parakeet_config(directory)?;
    config.model_config.provider = Some(cuda.provider(false)?);
    let (recognition, measurement) = probe::measure(
        || load(&config),
        |engine| transcribe(engine, &wave),
        |result| validate_result(result, duration),
    )?;
    measurement.report(duration);
    println!("transcript={}", recognition.text.trim());
    println!(
        "token_timestamps={:?}",
        recognition.timestamps.unwrap_or_default()
    );

    config.model_config.provider = Some(cuda.provider(true)?);
    {
        let engine = load(&config)?;
        validate_result(&transcribe(&engine, &wave)?, duration)?;
    }
    cuda.verify(STAGES)
}

fn parakeet_config(directory: &Path) -> Result<OfflineRecognizerConfig, String> {
    let mut config = OfflineRecognizerConfig::default();
    config.model_config.transducer = OfflineTransducerModelConfig {
        encoder: Some(probe::model_file(directory, "encoder.onnx")?),
        decoder: Some(probe::model_file(directory, "decoder.onnx")?),
        joiner: Some(probe::model_file(directory, "joiner.onnx")?),
    };
    config.model_config.tokens = Some(probe::model_file(directory, "tokens.txt")?);
    config.model_config.model_type = Some("nemo_transducer".into());
    config.model_config.num_threads = 2;
    Ok(config)
}

fn load(config: &OfflineRecognizerConfig) -> Result<OfflineRecognizer, String> {
    OfflineRecognizer::create(config).ok_or_else(|| "could not load Parakeet".into())
}

fn transcribe(engine: &OfflineRecognizer, wave: &Wave) -> Result<OfflineRecognizerResult, String> {
    let stream = engine.create_stream();
    stream.accept_waveform(wave.sample_rate(), wave.samples());
    engine.decode(&stream);
    stream
        .get_result()
        .ok_or_else(|| "Parakeet returned no result".into())
}

fn validate_result(result: &OfflineRecognizerResult, audio_seconds: f64) -> Result<(), String> {
    if normalize(&result.text) != EXPECTED {
        return Err(format!("unexpected Parakeet transcript: {:?}", result.text));
    }
    let timestamps = result
        .timestamps
        .as_deref()
        .ok_or("missing token timestamps")?;
    if !valid_timestamps(timestamps, result.tokens.len(), audio_seconds) {
        return Err("invalid Parakeet token timestamps".into());
    }
    Ok(())
}

fn normalize(text: &str) -> String {
    text.split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>()
        .join(" ")
}

fn valid_timestamps(timestamps: &[f32], tokens: usize, duration: f64) -> bool {
    !timestamps.is_empty()
        && timestamps.len() == tokens
        && timestamps
            .iter()
            .all(|&stamp| (0.0..=duration + 0.08).contains(&f64::from(stamp)))
        && timestamps.windows(2).all(|pair| pair[0] <= pair[1])
}

#[cfg(test)]
mod tests {
    use super::{normalize, valid_timestamps, EXPECTED};

    #[test]
    fn normalizes_case_and_punctuation_without_ignoring_words() {
        let reference =
            "Ask not what your country can do for you, ask what you can do for your country.";
        assert_eq!(normalize(reference), EXPECTED);
        assert_ne!(normalize("Ask what your country can do for you"), EXPECTED);
    }

    #[test]
    fn requires_bounded_ordered_timestamps_for_each_token() {
        assert!(valid_timestamps(&[0.0, 0.4, 0.4], 3, 1.0));
        assert!(!valid_timestamps(&[0.4, 0.0], 2, 1.0));
        assert!(!valid_timestamps(&[0.0, 1.9], 2, 1.0));
        assert!(!valid_timestamps(&[0.0], 2, 1.0));
    }
}
