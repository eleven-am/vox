//! Synthetic control speech and noise, and locating audible frames in them.

use crate::audio_fixture::to_pcm;
use crate::live_grpc::audio_clock::FRAME;
use vox_stt::SAMPLE_RATE;

pub(crate) async fn control_pcm(text: &str) -> Vec<i16> {
    let directory = tempfile::tempdir().unwrap();
    let wave = directory.path().join("control.wav");
    let status = tokio::process::Command::new("espeak-ng")
        .args(["-v", "en-us", "-w"])
        .arg(&wave)
        .arg(text)
        .status()
        .await
        .unwrap();
    assert!(status.success());
    let mut pcm = to_pcm(&wave);
    let end = last_audible_frame_end(&pcm).expect("control phrase contained no audible speech");
    pcm.truncate(end);
    pcm
}

pub(crate) fn abrupt_noise() -> Vec<i16> {
    let mut random = 17_u32;
    (0..SAMPLE_RATE / 20)
        .map(|_| {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            (random >> 16) as i16 / 3
        })
        .collect()
}

pub(crate) fn first_audible_frame(pcm: &[i16]) -> usize {
    FRAME
        * pcm
            .chunks(FRAME)
            .position(|frame| frame_rms(frame) >= 120.0)
            .expect("overlap fixture contains no audible frame")
}

fn last_audible_frame_end(pcm: &[i16]) -> Option<usize> {
    let frames = pcm.chunks(FRAME);
    let peak = frames.clone().map(frame_rms).fold(0.0_f64, f64::max);
    if peak == 0.0 {
        return None;
    }
    let threshold = (f64::from(i16::MAX) * 0.01).min(peak * 0.25);
    let last = frames.map(frame_rms).rposition(|rms| rms >= threshold)?;
    Some(((last + 1) * FRAME).min(pcm.len()))
}

fn frame_rms(frame: &[i16]) -> f64 {
    let energy: f64 = frame.iter().map(|sample| f64::from(*sample).powi(2)).sum();
    (energy / frame.len() as f64).sqrt()
}

#[test]
fn control_endpoint_excludes_trailing_silence_and_keeps_a_partial_speech_frame() {
    let mut pcm = vec![0; FRAME];
    pcm.extend([2000; FRAME]);
    pcm.extend([0; FRAME * 2]);
    assert_eq!(last_audible_frame_end(&pcm), Some(FRAME * 2));
    pcm.truncate(FRAME + 10);
    assert_eq!(last_audible_frame_end(&pcm), Some(FRAME + 10));
    assert_eq!(last_audible_frame_end(&[0; FRAME]), None);
}
