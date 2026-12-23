//! The worker that feeds a reply's text to synthesis and forwards its audio.

use tokio::sync::mpsc;
use vox_tts::{Event, Pcm, Synthesis, TextInput};

use super::{Identity, Output, ResponseEvent};

/// Feeds queued reply text to `text` and forwards synthesis events to `sink`
/// in 20 ms audio frames, ending with [`Output::Done`] or [`Output::Failed`].
pub(super) async fn pump_response(
    id: Identity,
    text: TextInput,
    mut synthesis: Synthesis,
    mut commands: mpsc::UnboundedReceiver<String>,
    sink: mpsc::Sender<ResponseEvent>,
) {
    let feed = async move {
        let mut text = text;
        while let Some(delta) = commands.recv().await {
            text.send(&delta).await?;
        }
        text.finish().await
    };
    let drain = async {
        while let Some(event) = synthesis.next_event().await? {
            match event {
                Event::SpanStarted { text } => {
                    sink.send(ResponseEvent {
                        id: id.clone(),
                        output: Output::SpanStarted(text),
                    })
                    .await
                    .map_err(|_| vox_tts::Error::Cancelled)?;
                }
                Event::Audio(pcm) => {
                    if pcm.sample_rate == 0 {
                        return Err(vox_tts::Error::Model(
                            "invalid synthesis sample rate".into(),
                        ));
                    }
                    for samples in pcm.samples.chunks((pcm.sample_rate / 50).max(1) as usize) {
                        let frame = Pcm {
                            samples: samples.to_vec(),
                            sample_rate: pcm.sample_rate,
                        };
                        sink.send(ResponseEvent {
                            id: id.clone(),
                            output: Output::Audio(frame),
                        })
                        .await
                        .map_err(|_| vox_tts::Error::Cancelled)?;
                    }
                }
                Event::SpanSized { through_sample } => {
                    sink.send(ResponseEvent {
                        id: id.clone(),
                        output: Output::SpanSized(through_sample),
                    })
                    .await
                    .map_err(|_| vox_tts::Error::Cancelled)?;
                }
                Event::Completed { .. } => return Ok(()),
            }
        }
        Err(vox_tts::Error::Closed)
    };
    let output = match tokio::try_join!(feed, drain) {
        Ok(_) => Output::Done,
        Err(error) => Output::Failed(error.to_string()),
    };
    let _ = sink.send(ResponseEvent { id, output }).await;
}
