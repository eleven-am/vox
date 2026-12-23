//! The `vox` command line, run as its own process so that environment
//! variables reach only the child and never race other tests.

use std::process::Command;

fn serve_on_cpu(preload_vad: &str) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_vox"))
        .args(["serve", "--device", "cpu"])
        .env_remove("VOX_DEVICE")
        .env("VOX_PRELOAD_VAD", preload_vad)
        .output()
        .unwrap();
    assert!(!output.status.success());
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn preload_vad_accepts_the_values_python_reads_as_true_or_false() {
    for value in ["1", "true", "YES", "on", "0", "False", "no", "off"] {
        let stderr = serve_on_cpu(value);
        assert!(stderr.contains("runs on CUDA only"), "{value}: {stderr}");
    }
}
