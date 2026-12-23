use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::Duration,
};

use serde::{de::DeserializeOwned, Deserialize, Serialize};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::{oneshot, watch, Mutex, Semaphore},
    time::{timeout, Instant},
};
use vox_stt::{ContextAudio, RecordingContextAudio, SAMPLE_RATE};

const STARTUP_DEADLINE: Duration = Duration::from_secs(30);
const REQUEST_DEADLINE: Duration = Duration::from_secs(12);
const RECORDING_DEADLINE: Duration = Duration::from_secs(50);
const MAX_REPLY_BYTES: u64 = 128 * 1024;
const MAX_LABEL_BYTES: usize = 96;

pub(crate) struct Analyzer {
    python: PathBuf,
    script: PathBuf,
    process: Mutex<Option<Bridge>>,
    slot: Arc<Semaphore>,
    closed: watch::Sender<bool>,
    request_deadline: Duration,
}

impl Analyzer {
    pub(crate) async fn start(python: PathBuf, script: PathBuf) -> io::Result<Arc<Self>> {
        Self::start_with_deadline(python, script, REQUEST_DEADLINE).await
    }

    async fn start_with_deadline(
        python: PathBuf,
        script: PathBuf,
        request_deadline: Duration,
    ) -> io::Result<Arc<Self>> {
        let process = Bridge::start(&python, &script).await?;
        Ok(Arc::new(Self {
            python,
            script,
            process: Mutex::new(Some(process)),
            slot: Arc::new(Semaphore::new(1)),
            closed: watch::channel(false).0,
            request_deadline,
        }))
    }

    pub(crate) async fn shutdown(&self) {
        self.slot.close();
        self.closed.send_replace(true);
        if let Some(mut bridge) = self.process.lock().await.take() {
            bridge.stop().await;
        }
    }

    pub(crate) fn submit_live(self: &Arc<Self>, audio: Option<ContextAudio>) -> Pending {
        self.submit(audio, crate::speech::LIVE_METADATA_BUDGET)
    }

    pub(crate) async fn analyze_recording(
        self: &Arc<Self>,
        audio: Option<RecordingContextAudio>,
    ) -> Context {
        let mut pending = self.submit_analysis(
            audio.map(AnalysisAudio::Recording),
            RECORDING_DEADLINE,
            RECORDING_DEADLINE,
        );
        Pending::ready(Some(&mut pending)).await
    }

    fn submit(self: &Arc<Self>, audio: Option<ContextAudio>, budget: Duration) -> Pending {
        self.submit_analysis(
            audio.map(AnalysisAudio::Live),
            budget,
            self.request_deadline,
        )
    }

    fn submit_analysis(
        self: &Arc<Self>,
        audio: Option<AnalysisAudio>,
        budget: Duration,
        request_deadline: Duration,
    ) -> Pending {
        let (sender, receiver) = oneshot::channel();
        if let (Some(audio), Ok(slot)) = (audio, self.slot.clone().try_acquire_owned()) {
            let analyzer = Arc::clone(self);
            tokio::spawn(async move {
                let context = analyzer.analyze(audio, request_deadline).await;
                drop(slot);
                let _ = sender.send(context);
            });
        }
        Pending {
            receiver,
            deadline: Instant::now() + budget,
        }
    }

    async fn analyze(&self, audio: AnalysisAudio, request_deadline: Duration) -> Context {
        let mut closed = self.closed.subscribe();
        let result = tokio::select! {
            biased;
            _ = closed.wait_for(|closed| *closed) => return Context::failed(),
            result = self.request(audio, request_deadline) => result,
        };
        result.unwrap_or_else(|_| Context::failed())
    }

    async fn request(
        &self,
        audio: AnalysisAudio,
        request_deadline: Duration,
    ) -> io::Result<Context> {
        let recording_deadline = matches!(&audio, AnalysisAudio::Recording(_))
            .then(|| Instant::now() + request_deadline);
        let (start, samples) = audio.sample_span();
        let offset_ms = start.saturating_mul(1000) / u64::from(SAMPLE_RATE);
        let end_ms = start
            .saturating_add(samples)
            .saturating_mul(1000)
            .div_ceil(u64::from(SAMPLE_RATE));
        let file = audio.prepare().await?;
        let mut process = self.process.lock().await;
        if *self.closed.borrow() {
            return Err(io::Error::other("speech context analyzer is closed"));
        }
        if process.is_none() {
            let start = Bridge::start(&self.python, &self.script);
            let bridge = if let Some(deadline) = recording_deadline {
                tokio::time::timeout_at(deadline, start)
                    .await
                    .map_err(io::Error::other)??
            } else {
                start.await?
            };
            *process = Some(bridge);
        }
        let bridge = process.as_mut().unwrap();
        let remaining = recording_deadline.map_or(request_deadline, |deadline| {
            deadline.saturating_duration_since(Instant::now())
        });
        let result = timeout(
            remaining,
            bridge.analyze(file.path(), offset_ms, file.is_recording()),
        )
        .await;
        match result {
            Ok(Ok(context)) if context.valid(offset_ms, end_ms) => Ok(context),
            _ => {
                bridge.stop().await;
                *process = None;
                Err(io::Error::other(
                    "speech context worker did not return valid results",
                ))
            }
        }
    }
}

enum AnalysisAudio {
    Live(ContextAudio),
    Recording(RecordingContextAudio),
}

enum AnalysisFile {
    Live(tempfile::NamedTempFile),
    Recording(RecordingContextAudio),
}

impl AnalysisAudio {
    fn sample_span(&self) -> (u64, u64) {
        match self {
            Self::Live(audio) => (audio.start_sample, audio.pcm.len() as u64),
            Self::Recording(audio) => (0, audio.samples()),
        }
    }

    async fn prepare(self) -> io::Result<AnalysisFile> {
        match self {
            Self::Live(audio) => tokio::task::spawn_blocking(move || write_audio(&audio.pcm))
                .await
                .map_err(io::Error::other)?
                .map(AnalysisFile::Live),
            Self::Recording(audio) => Ok(AnalysisFile::Recording(audio)),
        }
    }
}

impl AnalysisFile {
    fn path(&self) -> &Path {
        match self {
            Self::Live(file) => file.path(),
            Self::Recording(file) => file.path(),
        }
    }

    fn is_recording(&self) -> bool {
        matches!(self, Self::Recording(_))
    }
}

fn write_audio(pcm: &[i16]) -> io::Result<tempfile::NamedTempFile> {
    let mut file = tempfile::Builder::new().suffix(".wav").tempfile()?;
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(file.as_file_mut(), spec).map_err(io::Error::other)?;
    for &sample in pcm {
        writer.write_sample(sample).map_err(io::Error::other)?;
    }
    writer.finalize().map_err(io::Error::other)?;
    file.as_file_mut().flush()?;
    Ok(file)
}

pub(crate) struct Bridge {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Bridge {
    pub(crate) async fn start(python: &Path, script: &Path) -> io::Result<Self> {
        let root = script
            .parent()
            .ok_or_else(|| io::Error::other("invalid analysis worker path"))?;
        let mut child = Command::new(python)
            .arg(script)
            .env_clear()
            .env("PATH", "/usr/local/bin:/usr/bin:/bin")
            .env("PYTHONPATH", root.join("src"))
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .env("VOX_HOME", root)
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("VOX_WORKER_PARENT_PID", std::process::id().to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;
        let mut bridge = Self {
            input: child
                .stdin
                .take()
                .ok_or_else(|| io::Error::other("missing worker stdin"))?,
            output: BufReader::new(
                child
                    .stdout
                    .take()
                    .ok_or_else(|| io::Error::other("missing worker stdout"))?,
            ),
            child,
        };
        #[derive(Deserialize)]
        struct Ready {
            ready: bool,
        }
        match timeout(STARTUP_DEADLINE, bridge.receive::<Ready>()).await {
            Ok(Ok(Ready { ready: true })) => Ok(bridge),
            _ => {
                bridge.stop().await;
                Err(io::Error::other("analysis worker did not become ready"))
            }
        }
    }

    async fn analyze(
        &mut self,
        path: &Path,
        offset_ms: u64,
        recording: bool,
    ) -> io::Result<Context> {
        self.request(
            &serde_json::json!({"path": path, "offset_ms": offset_ms, "recording": recording}),
        )
        .await
    }

    pub(crate) async fn request<T: DeserializeOwned>(
        &mut self,
        request: &impl Serialize,
    ) -> io::Result<T> {
        let mut request = serde_json::to_vec(request).map_err(io::Error::other)?;
        request.push(b'\n');
        self.input.write_all(&request).await?;
        self.receive().await
    }

    async fn receive<T: DeserializeOwned>(&mut self) -> io::Result<T> {
        let mut line = Vec::new();
        (&mut self.output)
            .take(MAX_REPLY_BYTES + 1)
            .read_until(b'\n', &mut line)
            .await?;
        if line.len() as u64 > MAX_REPLY_BYTES || line.last() != Some(&b'\n') {
            return Err(io::Error::other(
                "analysis worker reply is incomplete or too large",
            ));
        }
        serde_json::from_slice(&line).map_err(io::Error::other)
    }

    pub(crate) async fn stop(&mut self) {
        let _ = self.child.start_kill();
        let _ = timeout(Duration::from_secs(2), self.child.wait()).await;
    }
}

pub(crate) struct Pending {
    receiver: oneshot::Receiver<Context>,
    deadline: Instant,
}

impl Pending {
    pub(crate) async fn ready(pending: Option<&mut Self>) -> Context {
        let Some(pending) = pending else {
            return std::future::pending().await;
        };
        match tokio::time::timeout_at(pending.deadline, &mut pending.receiver).await {
            Ok(Ok(context)) => context,
            _ => Context::failed(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Context {
    schema_version: u32,
    status: Status,
    emotions: Option<Vec<Span>>,
    vocal: Option<Vec<Span>>,
    sounds: Option<Vec<Span>>,
    #[serde(default)]
    unavailable: Vec<Track>,
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Status {
    Complete,
    Partial,
    Failed,
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Track {
    Speaker,
    Sounds,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Span {
    label: String,
    start_ms: u64,
    end_ms: u64,
    score: Option<f32>,
}

impl Context {
    pub(crate) fn failed() -> Self {
        Self {
            schema_version: 2,
            status: Status::Failed,
            emotions: None,
            vocal: None,
            sounds: None,
            unavailable: vec![Track::Speaker, Track::Sounds],
        }
    }

    fn valid(&self, start_ms: u64, end_ms: u64) -> bool {
        let speaker = !self.unavailable.contains(&Track::Speaker);
        let sounds = !self.unavailable.contains(&Track::Sounds);
        let expected = match (speaker, sounds) {
            (true, true) => Status::Complete,
            (false, false) => Status::Failed,
            _ => Status::Partial,
        };
        self.schema_version == 2
            && self.status == expected
            && self.unavailable.len() == usize::from(!speaker) + usize::from(!sounds)
            && self.emotions.is_some() == speaker
            && self.vocal.is_some() == speaker
            && self.sounds.is_some() == sounds
            && [
                (&self.emotions, false),
                (&self.vocal, false),
                (&self.sounds, true),
            ]
            .into_iter()
            .all(|(track, scores)| {
                track
                    .iter()
                    .flatten()
                    .all(|span| span.valid(start_ms, end_ms, scores))
            })
    }

    pub(crate) fn into_wire(self) -> prost_types::Struct {
        let mut fields = prost_types::Struct::default();
        fields
            .fields
            .insert("schema_version".into(), number(self.schema_version as f64));
        fields.fields.insert(
            "status".into(),
            string(match self.status {
                Status::Complete => "complete",
                Status::Partial => "partial",
                Status::Failed => "failed",
            }),
        );
        for (name, spans) in [
            ("emotions", self.emotions),
            ("vocal", self.vocal),
            ("sounds", self.sounds),
        ] {
            if let Some(spans) = spans {
                fields
                    .fields
                    .insert(name.into(), list(spans.into_iter().map(Span::into_wire)));
            }
        }
        if !self.unavailable.is_empty() {
            fields.fields.insert(
                "unavailable".into(),
                list(self.unavailable.into_iter().map(|track| {
                    string(match track {
                        Track::Speaker => "speaker",
                        Track::Sounds => "sounds",
                    })
                })),
            );
        }
        fields
    }
}

impl Span {
    fn valid(&self, start_ms: u64, end_ms: u64, scores: bool) -> bool {
        !self.label.trim().is_empty()
            && self.label.len() <= MAX_LABEL_BYTES
            && self.start_ms >= start_ms
            && self.end_ms > self.start_ms
            && self.end_ms <= end_ms
            && if scores {
                self.score.is_some_and(|score| (0.0..=1.0).contains(&score))
            } else {
                self.score.is_none()
            }
    }

    fn into_wire(self) -> prost_types::Value {
        let mut fields = prost_types::Struct::default();
        fields.fields.insert("label".into(), string(self.label));
        fields
            .fields
            .insert("start_ms".into(), number(self.start_ms as f64));
        fields
            .fields
            .insert("end_ms".into(), number(self.end_ms as f64));
        if let Some(score) = self.score {
            fields
                .fields
                .insert("score".into(), number(f64::from(score)));
        }
        value(prost_types::value::Kind::StructValue(fields))
    }
}

fn value(kind: prost_types::value::Kind) -> prost_types::Value {
    prost_types::Value { kind: Some(kind) }
}

fn string(s: impl Into<String>) -> prost_types::Value {
    value(prost_types::value::Kind::StringValue(s.into()))
}

fn number(n: f64) -> prost_types::Value {
    value(prost_types::value::Kind::NumberValue(n))
}

fn list(values: impl Iterator<Item = prost_types::Value>) -> prost_types::Value {
    value(prost_types::value::Kind::ListValue(
        prost_types::ListValue {
            values: values.collect(),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grpc::struct_json;
    use serde_json::json;

    #[cfg(target_os = "linux")]
    #[tokio::test]
    #[ignore = "requires locally staged SenseVoice and YAMNet assets"]
    async fn staged_analyzers_return_a_context_through_the_rust_bridge() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("speech.wav");
        assert!(Command::new("espeak-ng")
            .arg("-w")
            .arg(&source)
            .arg("This recording checks the Vox speech context pipeline.")
            .status()
            .await
            .unwrap()
            .success());
        let audio = Command::new("ffmpeg")
            .args(["-nostdin", "-v", "error", "-i"])
            .arg(&source)
            .args(["-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"])
            .output()
            .await
            .unwrap();
        assert!(audio.status.success());
        let pcm: Vec<_> = audio
            .stdout
            .chunks_exact(2)
            .map(|pair| i16::from_le_bytes(pair.try_into().unwrap()))
            .collect();
        assert!(pcm.len() > SAMPLE_RATE as usize);
        let analyzer = Analyzer::start(
            std::env::var_os("VOX_SPEECH_CONTEXT_PYTHON")
                .unwrap()
                .into(),
            std::env::var_os("VOX_SPEECH_CONTEXT_BRIDGE")
                .unwrap()
                .into(),
        )
        .await
        .unwrap();
        let mut pending = analyzer.submit(
            Some(ContextAudio {
                start_sample: u64::from(SAMPLE_RATE),
                pcm,
            }),
            REQUEST_DEADLINE,
        );
        let context = Pending::ready(Some(&mut pending)).await;
        let payload = struct_json(context.into_wire());
        assert_eq!(payload["status"], "complete", "{payload}");
        assert_eq!(payload["schema_version"], 2);
        for field in ["emotions", "vocal", "sounds"] {
            assert!(payload[field].is_array(), "{payload}");
        }
        analyzer.shutdown().await;
    }

    #[test]
    fn preserves_real_partial_context_and_rejects_mismatched_metadata() {
        let payload = json!({
            "schema_version": 2, "status": "partial", "unavailable": ["sounds"],
            "emotions": [{"label": "happy", "start_ms": 1050, "end_ms": 1400}],
            "vocal": []
        });
        let context: Context = serde_json::from_value(payload.clone()).unwrap();
        assert!(context.valid(1000, 1500));
        assert!(!context.valid(1100, 1500));
        assert_eq!(struct_json(context.into_wire()), payload);
        let mut malformed = payload;
        malformed["status"] = json!("complete");
        let context: Context = serde_json::from_value(malformed).unwrap();
        assert!(!context.valid(1000, 1500));
    }

    #[tokio::test]
    async fn an_expired_analysis_delivers_failure_without_waiting_for_the_worker() {
        let (sender, receiver) = oneshot::channel();
        let mut pending = Pending {
            receiver,
            deadline: Instant::now(),
        };
        let delivered = tokio::time::timeout(
            Duration::from_millis(100),
            Pending::ready(Some(&mut pending)),
        )
        .await
        .unwrap();
        assert_eq!(
            struct_json(delivered.into_wire()),
            json!({
                "schema_version": 2, "status": "failed", "unavailable": ["speaker", "sounds"]
            })
        );
        drop(sender);
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn context_bridge_has_one_in_flight_job_and_reuses_the_worker() {
        let directory = tempfile::tempdir().unwrap();
        let script = directory.path().join("bridge");
        std::fs::write(
            &script,
            r#"
printf '{"ready":true}\n'
while IFS= read -r line; do
    printf '{"schema_version":2,"status":"complete","emotions":[],"vocal":[],"sounds":[]}\n'
done
"#,
        )
        .unwrap();
        let analyzer = Analyzer::start("/bin/sh".into(), script).await.unwrap();
        let audio = || {
            Some(ContextAudio {
                start_sample: 16_000,
                pcm: vec![0; 320],
            })
        };
        let mut first = analyzer.submit_live(audio());
        let mut second = analyzer.submit_live(audio());
        assert!(matches!(
            Pending::ready(Some(&mut second)).await.status,
            Status::Failed
        ));
        assert!(matches!(
            Pending::ready(Some(&mut first)).await.status,
            Status::Complete
        ));
        let mut next = analyzer.submit_live(audio());
        assert!(matches!(
            Pending::ready(Some(&mut next)).await.status,
            Status::Complete
        ));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn shutdown_reaps_the_bridge_while_waiting_for_a_reply() {
        let directory = tempfile::tempdir().unwrap();
        let script = directory.path().join("bridge");
        std::fs::write(
            &script,
            r#"
printf '{"ready":true}\n'
IFS= read -r line
IFS= read -r line
"#,
        )
        .unwrap();
        let analyzer = Analyzer::start("/bin/sh".into(), script).await.unwrap();
        let audio = || {
            Some(ContextAudio {
                start_sample: 0,
                pcm: vec![0; 320],
            })
        };
        let mut pending = analyzer.submit(audio(), Duration::ZERO);
        assert!(matches!(
            Pending::ready(Some(&mut pending)).await.status,
            Status::Failed
        ));
        assert_eq!(analyzer.slot.available_permits(), 0);
        let mut skipped = analyzer.submit_live(audio());
        assert!(matches!(
            Pending::ready(Some(&mut skipped)).await.status,
            Status::Failed
        ));
        timeout(Duration::from_secs(3), analyzer.shutdown())
            .await
            .unwrap();
        assert!(analyzer.process.lock().await.is_none());
        assert!(matches!(
            Pending::ready(Some(&mut pending)).await.status,
            Status::Failed
        ));
        assert!(matches!(
            analyzer.analyze_recording(None).await.status,
            Status::Failed
        ));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_worker_request_timeout_reaps_the_bridge_and_allows_the_next_analysis() {
        let directory = tempfile::tempdir().unwrap();
        let script = directory.path().join("bridge");
        std::fs::write(
            &script,
            r#"
if [ ! -e "$0.started" ]; then
    : > "$0.started"
    printf '{"ready":true}\n'
    IFS= read -r line
    IFS= read -r line
else
    printf '{"ready":true}\n'
    IFS= read -r line
    printf '{"schema_version":2,"status":"complete","emotions":[],"vocal":[],"sounds":[]}\n'
fi
"#,
        )
        .unwrap();
        let analyzer =
            Analyzer::start_with_deadline("/bin/sh".into(), script, Duration::from_millis(100))
                .await
                .unwrap();
        let audio = || {
            Some(ContextAudio {
                start_sample: 0,
                pcm: vec![0; 320],
            })
        };
        let budget = Duration::from_secs(3);
        let mut first = analyzer.submit(audio(), budget);
        assert!(matches!(
            Pending::ready(Some(&mut first)).await.status,
            Status::Failed
        ));
        assert!(analyzer.process.lock().await.is_none());
        let mut next = analyzer.submit(audio(), budget);
        assert!(matches!(
            Pending::ready(Some(&mut next)).await.status,
            Status::Complete
        ));
        analyzer.shutdown().await;
    }
}
