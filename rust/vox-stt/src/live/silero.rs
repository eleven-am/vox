//! The verified Silero voice activity model shared by live sessions and recordings.

use std::path::Path;

use sherpa_onnx::{SileroVadModelConfig, VadModelConfig, VoiceActivityDetector};
use vox_runtime::cuda::checked_asset;

use super::{
    mode::LiveMode,
    segmenter::{Segmenter, SegmenterEvent},
    MIN_SPEECH_SECONDS, VAD_PAUSE_MS,
};
use crate::{Error, Result, MAX_WINDOW_SAMPLES, SAMPLE_RATE};

const SILERO_SHA256: &str = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3";

/// The Silero detector configuration; each session builds its own detector from it.
#[derive(Clone)]
pub(crate) struct Silero(VadModelConfig);

impl Silero {
    /// Samples per detector frame at the recognition rate.
    pub(crate) const FRAME_SAMPLES: usize = 512;

    /// Loads the model after checking its SHA-256, and proves a detector can be built.
    ///
    /// `ort` retains the shared runtime environment until process exit, so
    /// dropping the last Sherpa detector cannot race with a new detector
    /// recreating ONNX Runtime's default logger.
    ///
    /// Fails with [`Error::Model`] for a missing, altered or unloadable model.
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let model =
            checked_asset(path, SILERO_SHA256).map_err(|error| Error::Model(error.to_string()))?;
        ort::environment::current()
            .map_err(|error| Error::Model(format!("Silero ONNX environment: {error}")))?;
        let silero = Self(VadModelConfig {
            silero_vad: SileroVadModelConfig {
                model: Some(model),
                threshold: 0.5,
                min_silence_duration: VAD_PAUSE_MS as f32 / 1_000.0,
                min_speech_duration: MIN_SPEECH_SECONDS,
                window_size: Self::FRAME_SAMPLES as i32,
                max_speech_duration: MAX_WINDOW_SAMPLES as f32 / SAMPLE_RATE as f32 + 1.0,
            },
            sample_rate: SAMPLE_RATE as i32,
            num_threads: 1,
            provider: Some("cpu".into()),
            ..Default::default()
        });
        silero.segmenter(LiveMode::default())?;
        Ok(silero)
    }

    /// Returns the last detected speech end relative to this recording window.
    /// No detection gives no reliable boundary for trimming its transcript.
    pub(crate) fn last_speech_end(&self, audio: Vec<f32>) -> Result<Option<u64>> {
        let events = self.segmenter(LiveMode::default())?.accept(audio, true)?;
        Ok(events.into_iter().rev().find_map(|event| match event {
            SegmenterEvent::Candidate(window) | SegmenterEvent::Rollover(window) => {
                Some(window.end_sample)
            }
            _ => None,
        }))
    }

    /// Builds a fresh segmenter with its own detector for a session in `mode`.
    pub(super) fn segmenter(&self, mode: LiveMode) -> Result<Segmenter> {
        let detector =
            VoiceActivityDetector::create(&self.0, self.0.silero_vad.max_speech_duration + 1.0)
                .ok_or_else(|| Error::Model("could not initialize Silero".into()))?;
        Ok(Segmenter::new(detector, mode))
    }
}

#[cfg(test)]
mod tests {
    use std::{env, process::Command, sync::Barrier, thread};

    use super::{super::test_support, LiveMode};

    /// Uses a fresh process so another test cannot initialize ONNX first.
    #[test]
    fn detectors_can_be_created_and_dropped_by_concurrent_sessions() {
        const CHILD: &str = "VOX_SILERO_ENVIRONMENT_TEST_CHILD";
        if env::var_os(CHILD).is_none() {
            let current = thread::current();
            let test = current.name().expect("named Silero test thread");
            let output = Command::new(env::current_exe().unwrap())
                .args(["--exact", test])
                .env(CHILD, "1")
                .output()
                .expect("run Silero with a fresh process-wide ONNX environment");
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "isolated Silero test did not pass:\n{stdout}{stderr}"
            );
            return;
        }

        const REPEATS: usize = 40;
        let silero = test_support::silero();
        let start = Barrier::new(2);
        let finished = Barrier::new(2);
        thread::scope(|scope| {
            let dropping = scope.spawn(|| {
                let mut failure = None;
                for _ in 0..REPEATS {
                    let old = silero.segmenter(LiveMode::default());
                    start.wait();
                    failure = failure.or(old.err());
                    finished.wait();
                }
                failure
            });
            let mut failure = None;
            for _ in 0..REPEATS {
                start.wait();
                failure = failure.or(silero.segmenter(LiveMode::default()).err());
                finished.wait();
            }
            let previous_failure = dropping.join().unwrap();
            assert!(
                previous_failure.is_none(),
                "opening previous detector: {previous_failure:?}"
            );
            assert!(failure.is_none(), "opening following detector: {failure:?}");
        });
        assert!(
            !ort::init().commit(),
            "Silero must initialize the shared ONNX environment before opening detectors"
        );
    }
}
