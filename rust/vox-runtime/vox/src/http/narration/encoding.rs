//! Encoding narrated PCM as PCM16, Opus packets or MP3.

use std::io;

use axum::body::Bytes;
use tokio::{sync::mpsc, time::timeout};
use tokio_stream::{wrappers::ReceiverStream, StreamExt};

use super::{
    protocol::{emit, Frame},
    OUTPUT_RATE, OUTPUT_TIMEOUT,
};
use crate::speech::{encoder::Codec, pcm::pcm16_bytes, Error};

const OPUS_FRAME_SAMPLES: usize = OUTPUT_RATE as usize / 50;

/// Where synthesized PCM goes for the requested encoding.
pub(super) enum Audio {
    /// Sent as PCM16 frames.
    Pcm,
    /// Handed to the MP3 encoder task.
    Mp3(mpsc::Sender<Bytes>),
    /// Packed into 20 ms Opus packets.
    Opus(Box<Opus>),
}

impl Audio {
    /// Encodes `pcm` and queues what is ready to send.
    pub(super) async fn write(
        &mut self,
        pcm: impl Iterator<Item = i16> + Send,
        frames: &mpsc::Sender<Frame>,
    ) -> Result<(), Error> {
        match self {
            Self::Pcm => emit(frames, Frame::Audio(pcm16_bytes(pcm))).await,
            Self::Mp3(packets) => packets
                .send(pcm16_bytes(pcm))
                .await
                .map_err(|_| Error::Unavailable),
            Self::Opus(opus) => {
                for sample in pcm {
                    opus.samples.push(sample);
                    if opus.samples.len() == OPUS_FRAME_SAMPLES {
                        opus.emit(frames).await?;
                    }
                }
                Ok(())
            }
        }
    }

    /// Sends the last partial Opus packet, padded with silence.
    pub(super) async fn finish(self, frames: &mpsc::Sender<Frame>) -> Result<(), Error> {
        if let Self::Opus(mut opus) = self {
            if !opus.samples.is_empty() {
                opus.samples.resize(OPUS_FRAME_SAMPLES, 0);
                opus.emit(frames).await?;
            }
        }
        Ok(())
    }
}

/// A mono Opus encoder and the samples of its unfinished packet.
pub(super) struct Opus {
    encoder: opus::Encoder,
    samples: Vec<i16>,
}

impl Opus {
    /// A 24 kHz mono encoder. Fails when Opus cannot be initialized.
    pub(super) fn new() -> Result<Self, Error> {
        let encoder =
            opus::Encoder::new(OUTPUT_RATE, opus::Channels::Mono, opus::Application::Audio)
                .map_err(|_| Error::Unavailable)?;
        Ok(Self {
            encoder,
            samples: Vec::with_capacity(OPUS_FRAME_SAMPLES),
        })
    }

    async fn emit(&mut self, frames: &mpsc::Sender<Frame>) -> Result<(), Error> {
        let mut packet = [0; 1275];
        let length = self
            .encoder
            .encode(&self.samples, &mut packet)
            .map_err(|_| Error::Unavailable)?;
        self.samples.clear();
        emit(
            frames,
            Frame::Audio(Bytes::copy_from_slice(&packet[..length])),
        )
        .await
    }
}

/// Encodes the PCM from `pcm` as MP3 and queues each packet.
pub(super) async fn stream_mp3(
    frames: &mpsc::Sender<Frame>,
    pcm: mpsc::Receiver<Bytes>,
) -> Result<(), Error> {
    let packets = Codec::Mp3
        .encode(ReceiverStream::new(pcm).map(Ok::<_, io::Error>))
        .map_err(|_| Error::Unavailable)?;
    tokio::pin!(packets);
    while let Some(packet) = timeout(OUTPUT_TIMEOUT, packets.next())
        .await
        .map_err(|_| Error::Unavailable)?
    {
        emit(
            frames,
            Frame::Audio(packet.map_err(|_| Error::Unavailable)?),
        )
        .await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn opus_sends_unframed_twenty_ms_packets_including_the_final_tail() {
        let (sender, mut frames) = mpsc::channel(4);
        let mut audio = Audio::Opus(Box::new(Opus::new().unwrap()));
        audio
            .write(std::iter::repeat_n(1000, OPUS_FRAME_SAMPLES + 4), &sender)
            .await
            .unwrap();
        audio.finish(&sender).await.unwrap();
        drop(sender);
        let mut decoder = opus::Decoder::new(48_000, opus::Channels::Mono).unwrap();
        let mut pcm = [0i16; 960];
        for _ in 0..2 {
            let Some(Frame::Audio(packet)) = frames.recv().await else {
                panic!("missing Opus packet");
            };
            assert_eq!(decoder.decode(&packet, &mut pcm, false).unwrap(), 960);
        }
        assert!(frames.recv().await.is_none());
    }
}
