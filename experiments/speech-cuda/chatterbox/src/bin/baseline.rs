use std::{
    env,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use vox_chatterbox_worker::{Result, SAMPLE_RATE, audible, cases, ms, record, require_gpu};
use vox_runtime::Gpu;
use vox_tts::{
    Event, KokoroConfig, Pocket, PocketConfig, Request, Synthesis, Synthesizer, Tts, Usage, Voice,
};

#[tokio::main]
async fn main() -> Result<()> {
    require_gpu()?;
    let args: Vec<_> = env::args_os().skip(1).map(PathBuf::from).collect();
    let [arm, models, reference, output] = args.as_slice() else {
        return Err(
            "usage: baseline <kokoro|pocket> <model-dir> <reference-wav> <output-dir>".into(),
        );
    };
    std::fs::create_dir_all(output)?;
    let gpu = Gpu::start()?;
    let start = Instant::now();
    match arm.to_str() {
        Some("kokoro") => {
            let tts = Tts::start_on(
                gpu,
                KokoroConfig {
                    model_directory: models.clone(),
                    cuda_device: 0,
                    cuda_worker: "/usr/local/bin/vox-kokoro-cuda-worker".into(),
                },
            )?;
            benchmark(
                tts,
                "kokoro",
                Voice::Preset("af_heart".into()),
                output,
                start,
            )
            .await
        }
        Some("pocket") => {
            let voice = Voice::Reference(Pocket::read_reference(reference)?);
            let tts = Tts::new(
                gpu,
                Pocket::new(PocketConfig {
                    model_directory: models.clone(),
                    cuda_device: 0,
                    cuda_worker: "/usr/local/bin/vox-pocket-cuda-worker".into(),
                })?,
            )?;
            benchmark(tts, "pocket", voice, output, start).await
        }
        _ => Err("expected kokoro or pocket".into()),
    }
}

async fn benchmark<A: Synthesizer>(
    tts: Tts<A>,
    arm: &str,
    voice: Voice,
    output: &Path,
    loaded: Instant,
) -> Result<()> {
    println!(
        "{}",
        serde_json::json!({"arm": arm, "adapter_ready_ms": ms(loaded.elapsed())})
    );
    for (run, case, text) in cases() {
        let start = Instant::now();
        let request = Request {
            voice: voice.clone(),
            usage: Usage::Reply,
            speed: 1.0,
            language: Some("en".into()),
        };
        let output_audio = tts.from_text(request, text.into())?;
        let (first, full, samples) =
            tokio::time::timeout(Duration::from_secs(120), collect(output_audio, start)).await??;
        record(arm, output, run, case, first, full, &samples)?;
    }
    tts.shutdown();
    Ok(())
}

async fn collect(
    mut synthesis: Synthesis,
    start: Instant,
) -> Result<(Duration, Duration, Vec<f32>)> {
    let mut samples = Vec::new();
    let mut first = None;
    while let Some(event) = synthesis.next_event().await? {
        match event {
            Event::Audio(pcm) if pcm.sample_rate == SAMPLE_RATE => {
                if audible(&pcm.samples) {
                    first.get_or_insert_with(|| start.elapsed());
                }
                samples.extend(pcm.samples);
            }
            Event::Completed { samples: count } if count == samples.len() as u64 => {
                return Ok((first.ok_or("no playable audio")?, start.elapsed(), samples));
            }
            Event::SpanStarted { .. } | Event::SpanSized { .. } => {}
            _ => return Err("invalid baseline audio output".into()),
        }
    }
    Err("baseline audio ended without completion".into())
}
