use std::{
    env, fs,
    path::{Path, PathBuf},
    time::Instant,
};

use chatterbox_rs::GenerateOptions;
use vox_chatterbox_worker::{Result, cases, load_cuda, ms, record, require_gpu};

fn main() -> Result<()> {
    require_gpu()?;
    let args: Vec<_> = env::args_os().skip(1).map(PathBuf::from).collect();
    let [models, reference, output] = args.as_slice() else {
        return Err("usage: chatterbox <model-dir> <reference-wav> <output-dir>".into());
    };
    fs::create_dir_all(output)?;
    let placement = env::var_os("VOX_CHATTERBOX_PLACEMENT").is_some();
    let started = Instant::now();
    let mut model = load_cuda(models, 0, placement)?;
    println!(
        "{}",
        serde_json::json!({"arm": "chatterbox", "model_load_ms": ms(started.elapsed())})
    );
    let reference = read_reference(reference)?;
    for (run, case, text) in cases() {
        let started = Instant::now();
        let audio = model.generate(text, reference.clone(), GenerateOptions::default())?;
        let elapsed = started.elapsed();
        record("chatterbox", output, run, case, elapsed, elapsed, &audio)?;
        if placement {
            break;
        }
    }
    Ok(())
}

fn read_reference(path: &Path) -> Result<Vec<u8>> {
    if fs::metadata(path)?.len() > 512 * 1024 {
        return Err("probe requires a reference WAV no larger than 512 KiB".into());
    }
    Ok(fs::read(path)?)
}
