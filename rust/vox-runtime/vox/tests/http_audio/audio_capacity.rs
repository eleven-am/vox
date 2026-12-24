//! Waiting until the engines have released all audio capacity.

use std::time::Duration;
use tokio::time::timeout;

pub(crate) async fn wait_for_audio_capacity(engine: &vox::Vox) {
    timeout(Duration::from_secs(5), async {
        loop {
            let stt = engine.stt.load();
            let tts = engine.kokoro().load();
            if stt.live_sessions == 0
                && stt.recordings == 0
                && stt.spoken_prefixes == 0
                && stt.pending_windows == 0
                && stt.decoding_samples == 0
                && tts.replies == 0
                && tts.articles == 0
                && tts.gpu.pending_jobs == 0
                && tts.gpu.running_units == 0
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap_or_else(|_| {
        panic!(
            "audio capacity was not released: STT {:?}, TTS {:?}",
            engine.stt.load(),
            engine.kokoro().load(),
        )
    });
}
