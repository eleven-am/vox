use crate::probe::{self, CudaRun};
use serde_json::json;
use sherpa_onnx::{
    GeneratedAudio, GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsModelConfig,
    OfflineTtsPocketModelConfig, Wave,
};
use std::{collections::HashMap, path::Path};

const SENTENCE: &str = "The quick brown fox jumps over the lazy dog.";
pub(crate) const STAGES: &[&str] = &[
    "flow",
    "language_model",
    "reference_encoder",
    "audio_decoder",
    "text_conditioner",
];

pub fn run(directory: &Path) -> Result<(), String> {
    let cuda = CudaRun::new(768)?;
    let generation = generation(directory, 2)?;

    let mut config = pocket_config(directory)?;
    config.model.provider = Some(cuda.provider(false)?);
    let (audio, measurement) = probe::measure(
        || load(&config),
        |engine| synthesize(engine, &generation),
        validate_audio,
    )?;
    measurement.report(audio.samples().len() as f64 / f64::from(audio.sample_rate()));
    if !audio.save("pocket.wav") {
        return Err("could not save pocket.wav".into());
    }

    config.model.provider = Some(cuda.provider(true)?);
    {
        let engine = load(&config)?;
        validate_audio(&synthesize(&engine, &generation)?)?;
    }
    cuda.verify(STAGES)
}

pub(crate) fn generation(directory: &Path, num_steps: i32) -> Result<GenerationConfig, String> {
    let path = probe::model_file(directory, "bria.wav")?;
    let reference = Wave::read(&path).ok_or("could not read Bria reference WAV")?;
    Ok(generation_with_reference(&reference, num_steps))
}

pub(crate) fn generation_with_reference(reference: &Wave, num_steps: i32) -> GenerationConfig {
    GenerationConfig {
        speed: 1.0,
        num_steps,
        reference_audio: Some(reference.samples().to_vec()),
        reference_sample_rate: reference.sample_rate(),
        extra: Some(HashMap::from([
            ("max_reference_audio_len".into(), json!(3.0)),
            ("seed".into(), json!(42)),
        ])),
        ..Default::default()
    }
}

pub(crate) fn pocket_config(directory: &Path) -> Result<OfflineTtsConfig, String> {
    Ok(OfflineTtsConfig {
        model: OfflineTtsModelConfig {
            pocket: OfflineTtsPocketModelConfig {
                lm_flow: Some(probe::model_file(directory, "lm_flow.onnx")?),
                lm_main: Some(probe::model_file(directory, "lm_main.onnx")?),
                encoder: Some(probe::model_file(directory, "encoder.onnx")?),
                decoder: Some(probe::model_file(directory, "decoder.onnx")?),
                text_conditioner: Some(probe::model_file(directory, "text_conditioner.onnx")?),
                vocab_json: Some(probe::model_file(directory, "vocab.json")?),
                token_scores_json: Some(probe::model_file(directory, "token_scores.json")?),
                voice_embedding_cache_capacity: 1,
            },
            num_threads: 2,
            ..Default::default()
        },
        ..Default::default()
    })
}

fn load(config: &OfflineTtsConfig) -> Result<OfflineTts, String> {
    OfflineTts::create(config).ok_or_else(|| "could not load Pocket TTS".into())
}

fn synthesize(
    engine: &OfflineTts,
    generation: &GenerationConfig,
) -> Result<GeneratedAudio, String> {
    engine
        .generate_with_config(SENTENCE, generation, None::<fn(&[f32], f32) -> bool>)
        .ok_or_else(|| "Pocket returned no audio".into())
}

pub(crate) fn validate_audio(audio: &GeneratedAudio) -> Result<(), String> {
    if audio.sample_rate() <= 0
        || !audio.samples().iter().all(|sample| sample.is_finite())
        || !audio.samples().iter().any(|sample| sample.abs() > 0.0001)
    {
        return Err("Pocket returned silent or invalid samples".into());
    }
    Ok(())
}
