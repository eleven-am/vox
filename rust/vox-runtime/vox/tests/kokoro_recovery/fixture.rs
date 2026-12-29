//! A gated process that exits partway through an article PCM payload.

use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    os::unix::fs::PermissionsExt,
    process::Command,
};

use vox_runtime::Gpu;
use vox_tts::{Kokoro, KokoroConfig, Synthesis, Tts};

use super::{article_request, wait_until, ARTICLE};

const WORKER: &str = r#"#!/bin/sh
set -eu
ready() {
    printf 'vox: cuda startup complete\n' >&2
    printf '{"status":"ready"}\n'
}
request() {
    IFS= read -r payload || exit 0
    printf '%s\n' "$payload" >> "$1/requests"
}
partial_pcm() {
    printf '{"status":"output","output":4096}\n'
    sample=0
    while [ "$sample" -lt 2048 ]; do
        printf '\000\000\200\077'
        sample=$((sample + 1))
    done
    exit 23
}
if [ ! -f "$1/initial" ]; then
    touch "$1/initial"
    ready
    request "$1"
    printf '{"status":"output","output":2}\n'
    printf '\000\000\200\076\000\000\200\076'
    request "$1"
    partial_pcm
fi
printf 'waiting\n' >> "$1/restarts"
IFS= read -r first_response < "$1/restart-gate"
[ "$first_response" != startup_failure ] || exit 23
ready
request "$1"
if [ "$first_response" = interrupt ]; then
    partial_pcm
fi
printf '{"status":"output","output":2}\n'
printf '\000\000\000\077\000\000\000\077'
request "$1"
printf '{"status":"output","output":2}\n'
printf '\000\000\100\077\000\000\100\077'
IFS= read -r unused || exit 0
exit 24
"#;

pub(super) struct FakeWorker {
    pub(super) tts: Tts<Kokoro>,
    restart_gate: File,
    directory: tempfile::TempDir,
}

impl FakeWorker {
    pub(super) fn start() -> Self {
        let directory = tempfile::tempdir().expect("create worker directory");
        let executable = directory.path().join("worker");
        fs::write(&executable, WORKER).expect("write fixture worker");
        fs::set_permissions(&executable, fs::Permissions::from_mode(0o700))
            .expect("set fixture worker mode");
        let gate_path = directory.path().join("restart-gate");
        let status = Command::new("mkfifo")
            .arg(&gate_path)
            .status()
            .expect("run mkfifo");
        assert!(
            status.success(),
            "mkfifo {gate_path:?} got {status}, want success"
        );
        let restart_gate = OpenOptions::new()
            .read(true)
            .write(true)
            .open(gate_path)
            .expect("open restart gate");
        let gpu = Gpu::start().expect("start GPU lane");
        let tts = Tts::start_on(
            gpu,
            KokoroConfig {
                cuda_worker: executable,
                model_directory: directory.path().to_path_buf(),
                cuda_device: 0,
            },
        )
        .expect("start Kokoro fixture");
        Self {
            tts,
            restart_gate,
            directory,
        }
    }

    pub(super) fn article(&self) -> Synthesis {
        self.tts
            .synthesize_article(article_request(), ARTICLE.into())
            .expect("admit article")
    }

    pub(super) async fn wait_for_restart(&self) {
        wait_until(|| self.directory.path().join("restarts").exists()).await;
        assert!(
            !self.tts.is_ready(),
            "Kokoro reported ready before restart gate opened"
        );
    }

    pub(super) fn release_restart(&mut self, response: &str) {
        writeln!(self.restart_gate, "{response}").expect("release restart gate");
    }

    pub(super) fn requests(&self) -> Vec<String> {
        fs::read_to_string(self.directory.path().join("requests"))
            .expect("read worker requests")
            .lines()
            .map(str::to_owned)
            .collect()
    }

    pub(super) fn assert_one_restart(&self) {
        let restarts =
            fs::read_to_string(self.directory.path().join("restarts")).expect("read restart log");
        assert_eq!(restarts, "waiting\n", "{ARTICLE}: expected one restart");
    }
}
