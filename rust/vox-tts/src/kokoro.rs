use std::{
    io,
    path::PathBuf,
    process::Stdio,
    sync::{Arc, LazyLock},
    time::Duration,
};

use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::Command,
    sync::{watch, Mutex},
    time::timeout,
};
use vox_runtime::{
    cuda::{
        recovery::{Failure, RestartBudget},
        ResidentWorker, Worker, WorkerPresence, MAX_SYNTHESIS_SECONDS,
    },
    Engine, Gpu,
};

use crate::worker_support::{model_error, valid_pcm};
use crate::{Capabilities, Error, Pcm, Request, Result, Synthesizer, Tts, Voice, VoiceInfo};

pub(crate) const SAMPLE_RATE: u32 = 24_000;
pub(crate) const MAX_PCM_SAMPLES: usize = (MAX_SYNTHESIS_SECONDS * SAMPLE_RATE) as usize;
const MAX_IPA: usize = 220;
const MAX_IPA_BYTES: u64 = 8192;
const PHONEMIZE_DEADLINE: Duration = Duration::from_secs(3);
const SYNTHESIS_DEADLINE: Duration = Duration::from_secs(10);
const DEFAULT: &str = "af_heart";
pub const KOKORO_MODEL: &str = "kokoro-tts:v1.0";

/// A Kokoro preset: its sherpa-onnx speaker ID, the voice it is listed as,
/// and the eSpeak NG voice that phonemizes its text.
struct Preset {
    speaker: i32,
    espeak: &'static str,
    info: VoiceInfo,
}

const fn preset(
    speaker: i32,
    id: &'static str,
    language: &'static str,
    espeak: &'static str,
    gender: &'static str,
) -> Preset {
    Preset {
        speaker,
        espeak,
        info: VoiceInfo {
            id,
            language,
            gender: Some(gender),
        },
    }
}

/// Kokoro v1.0 presets for the languages Vox serves, by their speaker IDs in
/// the bundled kokoro-multi-lang-v1_0 voice table.
const PRESETS: &[Preset] = &[
    preset(0, "af_alloy", "en-us", "en-us", "female"),
    preset(1, "af_aoede", "en-us", "en-us", "female"),
    preset(2, "af_bella", "en-us", "en-us", "female"),
    preset(3, "af_heart", "en-us", "en-us", "female"),
    preset(4, "af_jessica", "en-us", "en-us", "female"),
    preset(5, "af_kore", "en-us", "en-us", "female"),
    preset(6, "af_nicole", "en-us", "en-us", "female"),
    preset(7, "af_nova", "en-us", "en-us", "female"),
    preset(8, "af_river", "en-us", "en-us", "female"),
    preset(9, "af_sarah", "en-us", "en-us", "female"),
    preset(10, "af_sky", "en-us", "en-us", "female"),
    preset(11, "am_adam", "en-us", "en-us", "male"),
    preset(12, "am_echo", "en-us", "en-us", "male"),
    preset(13, "am_eric", "en-us", "en-us", "male"),
    preset(14, "am_fenrir", "en-us", "en-us", "male"),
    preset(15, "am_liam", "en-us", "en-us", "male"),
    preset(16, "am_michael", "en-us", "en-us", "male"),
    preset(17, "am_onyx", "en-us", "en-us", "male"),
    preset(18, "am_puck", "en-us", "en-us", "male"),
    preset(19, "am_santa", "en-us", "en-us", "male"),
    preset(20, "bf_alice", "en-gb", "en-gb", "female"),
    preset(21, "bf_emma", "en-gb", "en-gb", "female"),
    preset(22, "bf_isabella", "en-gb", "en-gb", "female"),
    preset(23, "bf_lily", "en-gb", "en-gb", "female"),
    preset(24, "bm_daniel", "en-gb", "en-gb", "male"),
    preset(25, "bm_fable", "en-gb", "en-gb", "male"),
    preset(26, "bm_george", "en-gb", "en-gb", "male"),
    preset(27, "bm_lewis", "en-gb", "en-gb", "male"),
    preset(28, "ef_dora", "es", "es", "female"),
    preset(29, "em_alex", "es", "es", "male"),
    preset(30, "ff_siwis", "fr", "fr-fr", "female"),
    preset(31, "hf_alpha", "hi", "hi", "female"),
    preset(32, "hf_beta", "hi", "hi", "female"),
    preset(33, "hm_omega", "hi", "hi", "male"),
    preset(34, "hm_psi", "hi", "hi", "male"),
    preset(35, "if_sara", "it", "it", "female"),
    preset(36, "im_nicola", "it", "it", "male"),
    preset(42, "pf_dora", "pt", "pt-br", "female"),
    preset(43, "pm_alex", "pt", "pt-br", "male"),
    preset(44, "pm_santa", "pt", "pt-br", "male"),
];

static VOICES: LazyLock<Vec<VoiceInfo>> =
    LazyLock::new(|| PRESETS.iter().map(|preset| preset.info.clone()).collect());

#[derive(Clone)]
pub struct KokoroConfig {
    pub cuda_worker: PathBuf,
    pub model_directory: PathBuf,
    pub cuda_device: u32,
}

pub struct Kokoro {
    worker: Mutex<KokoroWorker>,
    ready: watch::Sender<bool>,
    presence: WorkerPresence,
}

struct KokoroWorker {
    config: KokoroConfig,
    process: Option<Worker>,
    recovery: RestartBudget,
    restart: Option<tokio::task::JoinHandle<Result<Worker>>>,
}

impl Drop for KokoroWorker {
    fn drop(&mut self) {
        if let Some(restart) = self.restart.take() {
            restart.abort();
        }
    }
}

impl Tts<Kokoro> {
    pub fn start_on(gpu: Gpu, config: KokoroConfig) -> Result<Self> {
        let kokoro =
            gpu.prepare(Engine::Synthesis, async move { Kokoro::load(config).await })??;
        Self::new(gpu, kokoro)
    }

    pub fn is_ready(&self) -> bool {
        self.load().gpu.available
            && self
                .adapter()
                .is_some_and(|adapter| *adapter.ready.borrow())
    }

    pub fn resident_worker(&self, include_rss: bool) -> Option<ResidentWorker> {
        self.adapter()?.presence.snapshot(include_rss)
    }
}

impl Kokoro {
    async fn load(config: KokoroConfig) -> Result<Self> {
        validate_frontend().await?;
        let presence = WorkerPresence::default();
        let process = start_worker(&config, &presence).await?;
        Ok(Self {
            ready: watch::channel(true).0,
            presence,
            worker: Mutex::new(KokoroWorker {
                config,
                process: Some(process),
                recovery: RestartBudget::default(),
                restart: None,
            }),
        })
    }
}

async fn start_worker(config: &KokoroConfig, presence: &WorkerPresence) -> Result<Worker> {
    Worker::start_tracked(
        &config.cuda_worker,
        vec![
            config.model_directory.clone().into_os_string(),
            config.cuda_device.to_string().into(),
        ],
        presence,
    )
    .await
    .map_err(model_error)
}

async fn validate_frontend() -> Result<()> {
    let mut dialects: Vec<_> = PRESETS.iter().map(|preset| preset.espeak).collect();
    dialects.sort_unstable();
    dialects.dedup();
    for dialect in dialects {
        if pieces("Kokoro reads July 4, 2026 at 3:15 p.m.", 3, dialect, 1.0)
            .await?
            .is_empty()
        {
            return Err(Error::Model(format!(
                "eSpeak NG did not produce phonemes for {dialect}"
            )));
        }
    }
    Ok(())
}

#[derive(Deserialize, Serialize)]
pub struct KokoroPiece {
    speaker: i32,
    speed: f32,
    phonemes: String,
}

impl Synthesizer for Kokoro {
    type Prepared = KokoroPiece;

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            model: KOKORO_MODEL,
            sample_rate: SAMPLE_RATE,
            presets: VOICES.as_slice(),
            default_voice: Some(DEFAULT),
            reference_voice: false,
        }
    }

    fn validate(&self, request: &Request) -> Result<()> {
        if !request.generation.is_default() {
            return Err(Error::Unsupported(
                "Kokoro does not accept synthesis parameters",
            ));
        }
        speaker(request).map(|_| ())
    }

    async fn prepare(&self, text: String, request: Arc<Request>) -> Result<Vec<Self::Prepared>> {
        {
            let mut state = self.worker.lock().await;
            if let Some(restart) = state
                .restart
                .take_if(|restart| restart.is_finished() || *self.ready.borrow())
            {
                let process = restart
                    .await
                    .map_err(|error| {
                        Error::WorkerUnavailable(format!("Kokoro restart stopped: {error}"))
                    })?
                    .map_err(|error| {
                        Error::WorkerUnavailable(format!("Kokoro could not restart: {error}"))
                    })?;
                state.process = Some(process);
            }
            if state.restart.is_some() {
                return Err(Error::WorkerInterrupted(
                    "Kokoro is restarting; retry after recovery".into(),
                ));
            }
            if state.process.is_none() {
                return Err(Error::Closed);
            }
        }
        let (speaker, language) = speaker(&request)?;
        pieces(&text, speaker, language, request.speed).await
    }

    async fn synthesize(&self, chunk: Self::Prepared) -> Result<Pcm> {
        let piece = SynthesisPiece::from(&chunk);
        let mut payload =
            serde_json::to_vec(&chunk).map_err(|error| Error::Model(error.to_string()))?;
        payload.push(b'\n');
        let mut state = self.worker.lock().await;
        let Some(worker) = state.process.as_mut() else {
            return Err(if state.restart.is_some() {
                Error::WorkerInterrupted("Kokoro recovery is pending".into())
            } else {
                Error::Closed
            });
        };
        let output = timeout(
            SYNTHESIS_DEADLINE,
            worker.request_audio(&payload, MAX_PCM_SAMPLES),
        )
        .await;
        let failure = match output {
            Ok(Ok(samples)) if valid_pcm(&samples, MAX_PCM_SAMPLES) => {
                state.recovery.succeeded();
                return Ok(Pcm {
                    samples: samples
                        .into_iter()
                        .map(|sample| sample.clamp(-1.0, 1.0))
                        .collect(),
                    sample_rate: SAMPLE_RATE,
                });
            }
            Ok(Ok(_)) => Failure::Broken(io::Error::other("returned invalid audio")),
            Ok(Err(error)) => Failure::classify(error),
            Err(_) => Failure::Interrupted(io::Error::new(
                io::ErrorKind::TimedOut,
                "exceeded the synthesis deadline",
            )),
        };
        let error = match &failure {
            Failure::Rejected(reason) => return Err(Error::Rejected(reason.clone())),
            Failure::Interrupted(error) | Failure::Broken(error) => error.to_string(),
        };
        self.ready.send_replace(false);
        let reaped = match state.process.take() {
            Some(mut worker) => worker.stop_and_reap().await,
            None => false,
        };
        let reason = format!("{piece}: {error}");
        if state.recovery.allows_restart(&failure, reaped) {
            let config = state.config.clone();
            let ready = self.ready.clone();
            let presence = self.presence.clone();
            state.restart = Some(tokio::spawn(async move {
                let worker = start_worker(&config, &presence).await?;
                ready.send_replace(true);
                Ok(worker)
            }));
            Err(Error::WorkerInterrupted(reason))
        } else if !reaped {
            Err(Error::Model(format!(
                "{reason}; worker termination was not confirmed"
            )))
        } else {
            Err(Error::Model(reason))
        }
    }
}

struct SynthesisPiece {
    codepoints: usize,
    speaker: i32,
    speed: f32,
}

impl From<&KokoroPiece> for SynthesisPiece {
    fn from(piece: &KokoroPiece) -> Self {
        Self {
            codepoints: piece.phonemes.chars().count(),
            speaker: piece.speaker,
            speed: piece.speed,
        }
    }
}

impl std::fmt::Display for SynthesisPiece {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            out,
            "Kokoro piece ({} codepoints, speaker {}, speed {})",
            self.codepoints, self.speaker, self.speed
        )
    }
}

fn speaker(request: &Request) -> Result<(i32, &'static str)> {
    let id = match &request.voice {
        Voice::Default => DEFAULT,
        Voice::Preset(id) => id,
        Voice::Reference(_) => return Err(Error::Unsupported("Kokoro does not clone voices")),
    };
    let preset = PRESETS
        .iter()
        .find(|preset| preset.info.id == id)
        .ok_or(Error::Unsupported("unknown Kokoro preset voice"))?;
    let requested = request.language.as_deref().unwrap_or_default();
    if preset.info.language_for(requested).is_none() {
        return Err(Error::Unsupported(
            "requested language does not match the Kokoro voice",
        ));
    }
    Ok((preset.speaker, preset.espeak))
}

async fn pieces(text: &str, speaker: i32, language: &str, speed: f32) -> Result<Vec<KokoroPiece>> {
    let ipa = timeout(PHONEMIZE_DEADLINE, phonemize(text, language))
        .await
        .map_err(|_| Error::Model("eSpeak NG exceeded its deadline".into()))??;
    let mut pieces = split_ipa(&ipa, speaker, speed)?;
    if let Some((last, terminal)) = pieces.last_mut().zip(terminal_punctuation(text)) {
        if last.phonemes.chars().count() < MAX_IPA {
            last.phonemes.push(terminal);
        }
    }
    Ok(pieces)
}

fn terminal_punctuation(text: &str) -> Option<char> {
    text.trim_end()
        .trim_end_matches(['"', '”', '’', ')', ']'])
        .chars()
        .last()
        .filter(|symbol| matches!(symbol, '.' | '?' | '!' | ',' | ':' | ';' | '…'))
}

fn split_ipa(ipa: &str, speaker: i32, speed: f32) -> Result<Vec<KokoroPiece>> {
    let mut pieces = Vec::new();
    for line in ipa.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let mut piece = String::new();
        let mut size = 0;
        for word in line.split_whitespace() {
            let length = word.chars().count();
            if length > MAX_IPA {
                return Err(Error::Invalid(
                    "one spoken token exceeds Kokoro's input limit",
                ));
            }
            if size > 0 && size + 1 + length > MAX_IPA {
                pieces.push(KokoroPiece {
                    speaker,
                    speed,
                    phonemes: std::mem::take(&mut piece),
                });
                size = 0;
            }
            if size > 0 {
                piece.push(' ');
                size += 1;
            }
            piece.push_str(word);
            size += length;
        }
        if !piece.is_empty() {
            pieces.push(KokoroPiece {
                speaker,
                speed,
                phonemes: piece,
            });
        }
    }
    Ok(pieces)
}

async fn phonemize(text: &str, language: &str) -> Result<String> {
    let mut child = Command::new("espeak-ng")
        .args(["-q", "--ipa", "-v", language, "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(model_error)?;
    let mut input = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap().take(MAX_IPA_BYTES + 1);
    let mut output = String::new();
    let input_bytes = text.as_bytes();
    tokio::try_join!(
        async move { input.write_all(input_bytes).await },
        stdout.read_to_string(&mut output)
    )
    .map_err(model_error)?;
    if output.len() as u64 > MAX_IPA_BYTES {
        return Err(Error::Invalid("phoneme expansion exceeds its buffer limit"));
    }
    if !child.wait().await.map_err(model_error)?.success() {
        return Err(Error::Model("eSpeak NG failed to phonemize input".into()));
    }
    Ok(output)
}

#[path = "kokoro_worker.rs"]
mod worker;

#[doc(hidden)]
pub use worker::run_kokoro_worker;

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn packaged_frontend_handles_both_dialects() {
        validate_frontend().await.unwrap();
        let question = pieces("Can Kokoro say 3.14?", 3, "en-us", 1.0)
            .await
            .unwrap();
        assert!(question.last().unwrap().phonemes.ends_with('?'));
    }

    #[tokio::test]
    async fn a_rejection_carries_the_worker_reason_unchanged() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().unwrap();
        let worker = directory.path().join("worker");
        std::fs::write(
            &worker,
            r#"#!/bin/sh
printf 'vox: cuda startup complete\n' >&2
printf '{"status":"ready"}\n'
while IFS= read -r request; do
    printf '{"status":"rejected","reason":"Kokoro returned no audio"}\n'
done
"#,
        )
        .unwrap();
        std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o700)).unwrap();
        let kokoro = Kokoro::load(KokoroConfig {
            cuda_worker: worker,
            model_directory: directory.path().into(),
            cuda_device: 0,
        })
        .await
        .unwrap();
        let piece = KokoroPiece {
            speaker: 3,
            speed: 1.0,
            phonemes: "həlˈoʊ".into(),
        };
        let Err(Error::Rejected(reason)) = kokoro.synthesize(piece).await else {
            panic!("expected a rejection");
        };
        assert_eq!(reason, "Kokoro returned no audio");
    }

    #[test]
    fn default_and_named_voices_use_pinned_speaker_ids() {
        let mut request = Request {
            usage: crate::Usage::Reply,
            voice: Voice::Default,
            speed: 1.0,
            language: None,
            generation: Default::default(),
        };
        assert_eq!(speaker(&request).unwrap(), (3, "en-us"));
        request.voice = Voice::Preset("bf_emma".into());
        assert_eq!(speaker(&request).unwrap(), (21, "en-gb"));
        request.language = Some("fr".into());
        assert!(matches!(speaker(&request), Err(Error::Unsupported(_))));
        request.voice = Voice::Preset("ff_siwis".into());
        assert_eq!(speaker(&request).unwrap(), (30, "fr-fr"));
        request.voice = Voice::Preset("pm_santa".into());
        request.language = Some("pt".into());
        assert_eq!(speaker(&request).unwrap(), (44, "pt-br"));
        request.language = Some("en".into());
        assert!(matches!(speaker(&request), Err(Error::Unsupported(_))));
    }

    #[test]
    fn regional_tags_of_a_voice_language_are_accepted() {
        let request = Request {
            usage: crate::Usage::Reply,
            voice: Voice::Preset("pm_santa".into()),
            speed: 1.0,
            language: Some("pt-BR".into()),
            generation: Default::default(),
        };
        assert_eq!(speaker(&request).unwrap(), (44, "pt-br"));
    }

    #[test]
    fn non_english_presets_are_listed_with_python_language_codes() {
        let listed = |language: &str| {
            VOICES
                .iter()
                .filter(|voice| voice.language == language)
                .count()
        };
        assert_eq!(["es", "fr", "hi", "it", "pt"].map(listed), [2, 1, 4, 2, 3]);
        assert_eq!(VOICES.len(), 40);
    }
}
