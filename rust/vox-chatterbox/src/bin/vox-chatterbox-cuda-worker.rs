use std::{
    env,
    io::{self, Cursor, Read, Write},
    path::Path,
    process::{Command, ExitCode, Stdio},
};

use chatterbox_rs::{GenerateOptions, VoiceConditioning};
use hound::{SampleFormat, WavSpec, WavWriter};
use vox_chatterbox_worker::{CudaChatterbox, Result, SAMPLE_RATE, load_cuda};
use vox_runtime::cuda::{
    MAX_SYNTHESIS_SECONDS, Reply, STARTUP_MARKER,
    model_assets::{CHATTERBOX_MANIFEST, manifest_assets},
    reference::{GenerationParams, ReferenceRequest, read_reference_request},
    require_gpu, write_reply,
};
use vox_runtime::pcm::f32_to_i16_lossless;

const MAX_SAMPLES: usize = (MAX_SYNTHESIS_SECONDS * SAMPLE_RATE) as usize;

fn main() -> ExitCode {
    let mut output = io::stdout().lock();
    match run(&mut output) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let _ = write_reply(
                &mut output,
                &Reply::<usize>::Failed {
                    reason: error.to_string(),
                },
            );
            ExitCode::FAILURE
        }
    }
}

fn run(output: &mut impl Write) -> Result<()> {
    require_gpu()?;
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [directory, device, _] = args.as_slice() else {
        return Err(
            "expected Chatterbox directory, CUDA device, and a private startup directory".into(),
        );
    };
    let ordinal = device
        .to_str()
        .ok_or("invalid CUDA ordinal")?
        .parse::<u32>()?;
    let directory = Path::new(directory);
    verify_assets(directory)?;
    let mut engine = load_cuda(directory, ordinal.try_into()?, false)?;
    eprintln!("{STARTUP_MARKER}");
    write_reply(output, &Reply::<usize>::Ready)?;
    let mut input = io::stdin().lock();
    let mut voice = None;
    while let Some(request) = read_reference_request(&mut input)? {
        let pcm = match synthesize(&mut engine, &mut voice, request)? {
            Phrase::Audio(pcm) => pcm,
            Phrase::Rejected(reason) => {
                write_reply(
                    output,
                    &Reply::<usize>::Rejected {
                        reason: reason.into(),
                    },
                )?;
                continue;
            }
        };
        write_reply(
            output,
            &Reply::Output {
                output: pcm.len() / 4,
            },
        )?;
        output.write_all(&pcm)?;
        output.flush()?;
    }
    Ok(())
}

/// Applies the request's generation overrides to the engine defaults.
fn generate_options(generation: GenerationParams) -> Result<GenerateOptions> {
    let mut options = GenerateOptions::default();
    if let Some(tokens) = generation.max_new_tokens {
        options.max_new_tokens = tokens.try_into()?;
    }
    if let Some(penalty) = generation.repetition_penalty {
        options.repetition_penalty = (penalty as f32).try_into()?;
    }
    Ok(options)
}

fn verify_assets(directory: &Path) -> Result<()> {
    for asset in manifest_assets(CHATTERBOX_MANIFEST) {
        asset.verify(directory)?;
    }
    Ok(())
}

/// The result of one phrase the worker can keep serving after.
enum Phrase {
    /// Little-endian f32 PCM at the model rate.
    Audio(Vec<u8>),
    /// The phrase produced no usable speech; the reason is sent to Vox.
    Rejected(&'static str),
}

const OVER_LIMIT: &str = "Chatterbox exceeded the phrase audio limit";

struct CachedVoice {
    rate: u32,
    samples: Vec<f32>,
    conditioning: VoiceConditioning,
}

fn synthesize(
    engine: &mut CudaChatterbox,
    voice: &mut Option<CachedVoice>,
    request: ReferenceRequest,
) -> Result<Phrase> {
    let ReferenceRequest {
        text,
        speed,
        sample_rate,
        samples,
        generation,
    } = request;
    let options = generate_options(generation)?;
    let conditioning = voice_conditioning(engine, voice, sample_rate, samples)?;
    let audio = engine.generate_with_voice(&text, conditioning, options)?;
    if audio.is_empty()
        || audio.iter().any(|sample| !sample.is_finite())
        || !audio.iter().any(|sample| sample.abs() > 0.0001)
    {
        return Ok(Phrase::Rejected(
            "Chatterbox produced empty, silent, or nonfinite PCM",
        ));
    }
    if audio.len() > MAX_SAMPLES {
        return Ok(Phrase::Rejected(OVER_LIMIT));
    }
    let pcm = audio
        .into_iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect::<Vec<_>>();
    if speed == 1.0 {
        return Ok(Phrase::Audio(pcm));
    }
    Ok(adjust_tempo(&pcm, speed)?.map_or(Phrase::Rejected(OVER_LIMIT), Phrase::Audio))
}

fn voice_conditioning<'a>(
    engine: &mut CudaChatterbox,
    cache: &'a mut Option<CachedVoice>,
    rate: u32,
    samples: Vec<f32>,
) -> Result<&'a VoiceConditioning> {
    if cache
        .as_ref()
        .is_none_or(|voice| voice.rate != rate || voice.samples != samples)
    {
        let conditioning = engine.prepare_voice(reference_wav(rate, &samples)?)?;
        *cache = Some(CachedVoice {
            rate,
            samples,
            conditioning,
        });
    }
    Ok(&cache.as_ref().unwrap().conditioning)
}

fn reference_wav(sample_rate: u32, samples: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = Cursor::new(Vec::new());
    let mut writer = WavWriter::new(
        &mut bytes,
        WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        },
    )?;
    for sample in samples {
        writer.write_sample(f32_to_i16_lossless(*sample))?;
    }
    writer.finalize()?;
    Ok(bytes.into_inner())
}

fn adjust_tempo(pcm: &[u8], speed: f32) -> Result<Option<Vec<u8>>> {
    let mut process = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-af",
            &format!("atempo={speed}"),
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()?;
    let mut input = process.stdin.take().ok_or("could not open tempo input")?;
    let mut output = process.stdout.take().ok_or("could not open tempo output")?;
    let maximum = (MAX_SAMPLES * 4) as u64;
    let mut exceeded = false;
    let result: io::Result<Vec<u8>> = std::thread::scope(|scope| {
        let feed = scope.spawn(move || input.write_all(pcm));
        let mut audio = Vec::new();
        let read = (&mut output).take(maximum + 1).read_to_end(&mut audio);
        exceeded = audio.len() as u64 > maximum;
        drop(output);
        feed.join()
            .map_err(|_| io::Error::other("tempo input failed"))??;
        read?;
        Ok(audio)
    });
    let status = process.wait()?;
    if exceeded {
        return Ok(None);
    }
    let audio = result?;
    if !status.success() || audio.is_empty() || audio.len() % 4 != 0 {
        return Err("FFmpeg did not return valid tempo-adjusted speech".into());
    }
    Ok(Some(audio))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_wav_encodes_the_input_rate_and_mono_pcm() {
        let wav = reference_wav(16_000, &[-1.0, -0.5, 0.0, 0.5, 1.0]).unwrap();
        let mut reader = hound::WavReader::new(Cursor::new(wav)).unwrap();
        assert_eq!(reader.spec().sample_rate, 16_000);
        assert_eq!(reader.spec().channels, 1);
        let samples = reader
            .samples::<i16>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(samples, [-32768, -16384, 0, 16384, 32767]);
    }

    #[test]
    #[ignore = "requires FFmpeg"]
    fn tempo_changes_duration_without_changing_the_output_format() {
        let pcm: Vec<_> = (0..SAMPLE_RATE)
            .flat_map(|frame| (frame as f32 * 0.11).sin().to_le_bytes())
            .collect();
        let faster = adjust_tempo(&pcm, 2.0).unwrap().unwrap();
        let slower = adjust_tempo(&pcm, 0.5).unwrap().unwrap();
        assert!(faster.len() < pcm.len() * 3 / 4);
        assert!(slower.len() > pcm.len() * 3 / 2);
        assert_eq!(faster.len() % 4, 0);
        assert_eq!(slower.len() % 4, 0);
    }

    #[test]
    #[ignore = "requires FFmpeg"]
    fn stretched_audio_over_the_shared_limit_is_rejected() {
        let pcm: Vec<_> = (0..20 * SAMPLE_RATE)
            .flat_map(|frame| (frame as f32 * 0.11).sin().to_le_bytes())
            .collect();
        assert!(adjust_tempo(&pcm, 0.5).unwrap().is_none());
    }
}
