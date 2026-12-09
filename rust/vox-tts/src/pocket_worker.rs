use std::{
    collections::HashMap,
    env,
    fs::{self, File},
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
};

use serde_json::Value;
use sherpa_onnx::{
    GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsModelConfig,
    OfflineTtsPocketModelConfig,
};
use vox_runtime::cuda::{
    checked_asset, provider, require_gpu, verify_placement, write_reply, Reply, STARTUP_MARKER,
};

use crate::text::{valid_chunk, MAX_CHUNK_BYTES};
use crate::{worker_support::model_error, worker_support::valid_pcm, Error, Result};

use super::{PocketCommand, MAX_PCM_SAMPLES, MAX_REFERENCE_SECONDS, SAMPLE_RATE};

const CUDA_ARENA_BYTES: u64 = 768 * 1024 * 1024;
const MAX_COMMAND_BYTES: u64 = MAX_CHUNK_BYTES as u64 + 2048;
const FLOW_STEPS: i32 = 2;
const POCKET_STAGES: usize = 5;
const TEXT_CONDITIONER_STAGE: usize = 4;
const HEAVY_STAGES: usize = POCKET_STAGES - 1;

pub fn run_pocket_worker() -> Result<()> {
    let mut output = io::stdout().lock();
    let result = run(&mut io::stdin().lock(), &mut output);
    if let Err(error) = &result {
        let _ = write_reply(
            &mut output,
            &Reply::<usize>::Failed {
                reason: error.to_string(),
            },
        );
    }
    result
}

fn run(input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [directory, device, startup] = args.as_slice() else {
        return Err(Error::Invalid(
            "expected Pocket directory, CUDA device, and a private startup directory",
        ));
    };
    let device = device
        .to_str()
        .and_then(|value| value.parse::<u32>().ok())
        .ok_or(Error::Invalid("expected a nonnegative CUDA device ordinal"))?;
    let mut runtime = PocketRuntime::load(Path::new(directory), device, Path::new(startup))?;
    eprintln!("{STARTUP_MARKER}");
    write_reply(output, &Reply::<usize>::Ready).map_err(model_error)?;
    let mut header = Vec::new();
    let mut reference = Vec::new();
    let mut reply = Vec::new();
    loop {
        header.clear();
        let count = Read::take(&mut *input, MAX_COMMAND_BYTES + 1)
            .read_until(b'\n', &mut header)
            .map_err(model_error)?;
        if count == 0 {
            return Ok(());
        }
        if count as u64 > MAX_COMMAND_BYTES || header.last() != Some(&b'\n') {
            return Err(Error::Invalid(
                "incomplete or oversized Pocket worker request",
            ));
        }
        let command: PocketCommand =
            serde_json::from_slice(&header).map_err(|error| Error::Model(error.to_string()))?;
        validate_command(&command)?;
        reference.resize(command.reference_samples * 4, 0);
        input.read_exact(&mut reference).map_err(model_error)?;
        let samples = reference
            .chunks_exact(4)
            .map(|sample| f32::from_le_bytes(sample.try_into().unwrap()))
            .collect::<Vec<_>>();
        if samples
            .iter()
            .any(|sample| !sample.is_finite() || sample.abs() > 1.0)
            || !samples.iter().any(|sample| sample.abs() > 0.0001)
        {
            return Err(Error::Invalid("invalid Pocket reference PCM"));
        }
        let audio = runtime.synthesize(&command, samples)?;
        write_reply(
            output,
            &Reply::Output {
                output: audio.samples().len(),
            },
        )
        .map_err(model_error)?;
        reply.clear();
        reply.extend(
            audio
                .samples()
                .iter()
                .flat_map(|sample| sample.to_le_bytes()),
        );
        output.write_all(&reply).map_err(model_error)?;
        output.flush().map_err(model_error)?;
    }
}

struct PocketRuntime {
    directory: PathBuf,
    device: u32,
    startup: PathBuf,
    engine: Option<OfflineTts>,
}

impl PocketRuntime {
    fn load(directory: &Path, device: u32, startup: &Path) -> Result<Self> {
        require_gpu().map_err(model_error)?;
        Ok(Self {
            directory: directory.into(),
            device,
            startup: startup.into(),
            engine: None,
        })
    }

    fn synthesize(
        &mut self,
        command: &PocketCommand,
        reference: Vec<f32>,
    ) -> Result<sherpa_onnx::GeneratedAudio> {
        let generation = GenerationConfig {
            speed: command.speed,
            num_steps: FLOW_STEPS,
            reference_audio: Some(reference),
            reference_sample_rate: command.reference_sample_rate as i32,
            extra: Some(HashMap::from([
                ("max_reference_audio_len".into(), serde_json::json!(3.0)),
                ("seed".into(), serde_json::json!(42)),
            ])),
            ..Default::default()
        };
        if self.engine.is_none() {
            let profiled = config(&self.directory, self.device, &self.startup, true)?;
            let engine = create(&profiled)?;
            generate(&engine, command, &generation)?;
            drop(engine);
            verify_pocket_placement(&self.startup).map_err(model_error)?;
            let serving = config(&self.directory, self.device, &self.startup, false)?;
            self.engine = Some(create(&serving)?);
        }
        generate(self.engine.as_ref().unwrap(), command, &generation)
    }
}

fn verify_pocket_placement(directory: &Path) -> io::Result<()> {
    let mut traces = fs::read_dir(directory)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<io::Result<Vec<_>>>()?;
    traces.retain(|path| {
        path.extension()
            .is_some_and(|extension| extension == "json")
    });
    traces.sort_unstable();
    if traces.len() != POCKET_STAGES {
        return Err(io::Error::other(format!(
            "expected {POCKET_STAGES} Pocket CUDA stage traces, found {}",
            traces.len()
        )));
    }
    let text_conditioner = traces.remove(TEXT_CONDITIONER_STAGE);
    let events: Vec<Value> =
        serde_json::from_reader(File::open(&text_conditioner)?).map_err(io::Error::other)?;
    let text_conditioner_profile = text_conditioner.with_extension("pocket-text-conditioner");
    fs::rename(&text_conditioner, &text_conditioner_profile)?;
    verify_placement(directory, HEAVY_STAGES)?;
    verify_text_conditioner(events)?;
    for profile in traces
        .into_iter()
        .chain(std::iter::once(text_conditioner_profile))
    {
        fs::remove_file(profile)?;
    }
    Ok(())
}

fn verify_text_conditioner(events: Vec<Value>) -> io::Result<()> {
    let mut cuda_gather = false;
    for event in events.iter().filter(|event| event["cat"] == "Node") {
        if event["args"]["op_name"] != "Gather" {
            continue;
        }
        if event["args"]["provider"] != "CUDAExecutionProvider" {
            return Err(io::Error::other(
                "Pocket text conditioner Gather fell back from CUDA",
            ));
        }
        cuda_gather = true;
    }
    if !cuda_gather {
        return Err(io::Error::other(
            "Pocket text conditioner did not run Gather on CUDA",
        ));
    }
    Ok(())
}

fn validate_command(command: &PocketCommand) -> Result<()> {
    if !(8_000..=48_000).contains(&command.reference_sample_rate) {
        return Err(Error::Invalid("invalid Pocket inference request"));
    }
    let minimum = command.reference_sample_rate as usize;
    let maximum = minimum * MAX_REFERENCE_SECONDS;
    if !valid_chunk(&command.text)
        || !(0.5..=2.0).contains(&command.speed)
        || !(minimum..=maximum).contains(&command.reference_samples)
    {
        return Err(Error::Invalid("invalid Pocket inference request"));
    }
    Ok(())
}

fn config(
    directory: &Path,
    device: u32,
    startup: &Path,
    profile: bool,
) -> Result<OfflineTtsConfig> {
    let pocket = OfflineTtsPocketModelConfig {
        lm_flow: Some(asset(
            directory,
            "lm_flow.onnx",
            "79c013a554a54e63319c33c0cc8830cbbedc9b7e448ae7e26f7923ae11f9873e",
        )?),
        lm_main: Some(asset(
            directory,
            "lm_main.onnx",
            "255d1a9263c5abdf36034abfc19c11d21cc5f40f0f87d8361288e972cbd5c578",
        )?),
        encoder: Some(asset(
            directory,
            "encoder.onnx",
            "e8f2f6d301ffb96e398b138a7dc6d3038622d236044636b73d920bab85890260",
        )?),
        decoder: Some(asset(
            directory,
            "decoder.onnx",
            "f267880fde6c58b17b0a8f3647eaf8dcfad321f833f32d583ebc2fb2d1a15f10",
        )?),
        text_conditioner: Some(asset(
            directory,
            "text_conditioner.onnx",
            "0b84e837d7bfaf2c896627b03e3f080320309f37f4fc7df7698c644f7ba5e6b1",
        )?),
        vocab_json: Some(asset(
            directory,
            "vocab.json",
            "6fb646346cf931016f70c4921aab0900ce7a304b893cb02135c74e294abfea01",
        )?),
        token_scores_json: Some(asset(
            directory,
            "token_scores.json",
            "5be2f278caf9b9800741f0fd82bff677f4943ec764c356f907213434b622d958",
        )?),
        voice_embedding_cache_capacity: 1,
    };
    Ok(OfflineTtsConfig {
        model: OfflineTtsModelConfig {
            pocket,
            num_threads: 2,
            provider: Some(
                provider(startup, device, CUDA_ARENA_BYTES, profile).map_err(model_error)?,
            ),
            ..Default::default()
        },
        ..Default::default()
    })
}

fn asset(directory: &Path, name: &str, digest: &str) -> Result<String> {
    checked_asset(&directory.join(name), digest).map_err(model_error)
}

fn create(config: &OfflineTtsConfig) -> Result<OfflineTts> {
    let tts = OfflineTts::create(config)
        .ok_or_else(|| Error::Model("could not load Pocket TTS".into()))?;
    if tts.sample_rate() != SAMPLE_RATE as i32 {
        return Err(Error::Model("unexpected Pocket sample rate".into()));
    }
    Ok(tts)
}

fn generate(
    engine: &OfflineTts,
    command: &PocketCommand,
    generation: &GenerationConfig,
) -> Result<sherpa_onnx::GeneratedAudio> {
    let audio = engine
        .generate_with_config(&command.text, generation, None::<fn(&[f32], f32) -> bool>)
        .ok_or_else(|| Error::Model("Pocket returned no audio".into()))?;
    if audio.sample_rate() != SAMPLE_RATE as i32
        || audio.samples().len() > MAX_PCM_SAMPLES
        || !valid_pcm(audio.samples(), MAX_PCM_SAMPLES)
    {
        return Err(Error::Model(
            "Pocket returned silent or invalid audio".into(),
        ));
    }
    Ok(audio)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_conditioner_requires_cuda_gather() {
        let cuda = vec![serde_json::json!({
            "cat": "Node",
            "args": {"op_name": "Gather", "provider": "CUDAExecutionProvider"}
        })];
        assert!(verify_text_conditioner(cuda).is_ok());
        let cpu = vec![serde_json::json!({
            "cat": "Node",
            "args": {"op_name": "Gather", "provider": "CPUExecutionProvider"}
        })];
        assert!(verify_text_conditioner(cpu).is_err());
        assert!(verify_text_conditioner(Vec::new()).is_err());
    }
}
