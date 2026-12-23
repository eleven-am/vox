use std::{future::Future, time::Duration};

use tokio::{sync::mpsc, time::timeout};

use super::*;
use crate::{
    live::{
        evidence::EvidenceAttempt,
        test_support::{assert_final, audio_window, gated_recording_of_decodes, recognized_length},
        turn::LiveTurn,
    },
    scheduler::{Scheduler, Work},
    Limits,
};

#[tokio::test]
async fn a_provisional_decode_cannot_replace_the_final_window() {
    let scheduler = Scheduler::start(Limits::default(), || Ok(recognized_length)).unwrap();
    let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
    let mut turn = LiveTurn::default();
    let (output, mut events) = mpsc::channel(4);
    decoder.start_partial(
        PartialSpan {
            start_sample: 200,
            end_sample: 4200,
            speech_start: 200,
            word_timestamps: false,
            started: std::time::Instant::now(),
        },
        vec![0.1; 4000],
    );
    let Some(Decoded::Partial { segment, .. }) = decoder.completed().await.unwrap() else {
        panic!("missing partial");
    };
    assert_eq!(segment.text, "4000");
    turn.set_candidate(audio_window(8000), &mut decoder);
    turn.finish(&mut decoder, &output).await.unwrap();
    assert_final(&mut events, 8000);
}

#[tokio::test]
async fn a_rejected_provisional_decode_leaves_the_final_decoder_available() {
    let scheduler = Scheduler::start(Limits::default(), || {
        Ok(|audio: &[f32]| {
            if audio.len() == 4000 {
                return Err(Error::Rejected("Parakeet rejected this window".into()));
            }
            recognized_length(audio)
        })
    })
    .unwrap();
    let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
    decoder.start_partial(
        PartialSpan {
            start_sample: 200,
            end_sample: 4200,
            speech_start: 200,
            word_timestamps: false,
            started: std::time::Instant::now(),
        },
        vec![0.1; 4000],
    );
    assert!(decoder.completed().await.unwrap().is_none());
    let mut turn = LiveTurn::default();
    let (output, mut events) = mpsc::channel(4);
    turn.set_candidate(audio_window(8000), &mut decoder);
    turn.finish(&mut decoder, &output).await.unwrap();
    assert_final(&mut events, 8000);
}

#[tokio::test]
async fn a_rejected_final_decode_leaves_the_decoder_available_for_the_next_utterance() {
    let scheduler = Scheduler::start(Limits::default(), || {
        Ok(|audio: &[f32]| {
            if audio.len() == 8000 {
                return Err(Error::Rejected("Parakeet rejected this window".into()));
            }
            recognized_length(audio)
        })
    })
    .unwrap();
    let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
    let (output, mut events) = mpsc::channel(4);
    let mut rejected = LiveTurn::default();
    rejected.set_candidate(audio_window(8000), &mut decoder);
    assert!(matches!(
        rejected.finish(&mut decoder, &output).await,
        Err(Error::Rejected(_))
    ));
    let mut turn = LiveTurn::default();
    turn.set_candidate(audio_window(4000), &mut decoder);
    turn.finish(&mut decoder, &output).await.unwrap();
    assert_final(&mut events, 4000);
}

#[tokio::test]
async fn pause_final_replaces_in_flight_interruption_evidence() {
    let (scheduler, gate, mut windows) = gated_recording_of_decodes();
    let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
    let mut turn = LiveTurn::default();
    let (output, mut events) = mpsc::channel(4);
    decoder.start_evidence(
        EvidenceScan {
            request: EvidenceRequest {
                speech_start: 200,
                candidate_id: 1,
            },
            attempt: EvidenceAttempt::Opening,
        },
        vec![0.1; 8_000],
    );
    tokio::select! {
        window = windows.recv() => assert_eq!(window, Some(8_000)),
        _ = decoder.completed() => panic!("evidence finished before release"),
    }
    turn.set_candidate(audio_window(20_000), &mut decoder);
    gate.add_permits(2);
    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        turn.finish(&mut decoder, &output),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(windows.try_recv().unwrap(), 20_000);
    assert_final(&mut events, 20_000);
}

#[tokio::test]
async fn speech_resumption_removes_a_superseded_decode_from_the_gpu_queue() {
    assert_queued_decode_is_removed(QueuedDecode::PauseTranscript).await;
}

#[tokio::test]
async fn revoked_interruption_evidence_is_removed_from_the_gpu_queue() {
    assert_queued_decode_is_removed(QueuedDecode::InterruptionEvidence).await;
}

enum QueuedDecode {
    PauseTranscript,
    InterruptionEvidence,
}

async fn assert_queued_decode_is_removed(queued: QueuedDecode) {
    let gpu = vox_runtime::Gpu::start().unwrap();
    let (entered, running) = tokio::sync::oneshot::channel();
    let (release, blocked) = tokio::sync::oneshot::channel();
    let blocker = tokio::spawn({
        let gpu = gpu.clone();
        async move {
            gpu.run(
                vox_runtime::Engine::Synthesis,
                vox_runtime::Class::ReplyOpening,
                1,
                async {
                    entered.send(()).unwrap();
                    blocked.await.unwrap();
                },
            )
            .await
            .unwrap();
        }
    });
    timeout(Duration::from_secs(2), running)
        .await
        .unwrap()
        .unwrap();
    let (entered, mut decoded) = mpsc::unbounded_channel();
    let scheduler = Scheduler::start_on(gpu, Limits::default(), move |audio| {
        let entered = entered.clone();
        async move {
            entered.send(audio.len()).unwrap();
            recognized_length(&audio)
        }
    });
    let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
    let mut turn = LiveTurn::default();
    let (output, mut events) = mpsc::channel(4);
    let request = EvidenceRequest {
        speech_start: 200,
        candidate_id: 1,
    };
    match queued {
        QueuedDecode::InterruptionEvidence => decoder.start_evidence(
            EvidenceScan {
                request,
                attempt: EvidenceAttempt::Opening,
            },
            vec![0.1; 8_000],
        ),
        QueuedDecode::PauseTranscript => {
            turn.set_candidate(audio_window(8_000), &mut decoder);
            turn.start_candidate(&mut decoder);
        }
    }
    {
        let mut first_decode = std::pin::pin!(decoder.completed());
        assert!(
            std::future::poll_fn(|cx| {
                std::task::Poll::Ready(first_decode.as_mut().poll(cx).is_pending())
            })
            .await
        );
    }
    assert_eq!(scheduler.load().pending_windows, 1);

    decoder.discard_revoked_evidence(Some(request));
    assert_eq!(scheduler.load().pending_windows, 1);
    decoder.discard_revoked_evidence(None);
    if matches!(queued, QueuedDecode::PauseTranscript) {
        assert_eq!(scheduler.load().pending_windows, 1);
        turn.resume(&mut decoder);
    }
    assert_eq!(scheduler.load().pending_windows, 0);
    turn.set_candidate(audio_window(20_000), &mut decoder);
    release.send(()).unwrap();
    timeout(Duration::from_secs(2), turn.finish(&mut decoder, &output))
        .await
        .unwrap()
        .unwrap();
    timeout(Duration::from_secs(2), blocker)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(decoded.try_recv().unwrap(), 20_000);
    assert!(decoded.try_recv().is_err());
    assert_final(&mut events, 20_000);
}

#[tokio::test]
async fn spoken_continuation_during_inference_discards_the_earlier_result() {
    assert_replaced_decode(true).await;
}

#[tokio::test]
async fn replacement_at_eof_discards_the_earlier_result_without_a_resume_event() {
    assert_replaced_decode(false).await;
}

async fn assert_replaced_decode(with_resume: bool) {
    let (scheduler, gate, mut windows) = gated_recording_of_decodes();
    let mut decoder = LiveDecoder::new(scheduler.admit(Work::Live).unwrap());
    let mut turn = LiveTurn::default();
    let (output, mut events) = mpsc::channel(4);

    turn.set_candidate(audio_window(8_000), &mut decoder);
    turn.start_candidate(&mut decoder);
    tokio::select! {
        window = windows.recv() => assert_eq!(window, Some(8_000)),
        _ = decoder.completed() => panic!("first decode finished before release"),
    }
    if with_resume {
        turn.resume(&mut decoder);
    }
    turn.set_candidate(audio_window(20_000), &mut decoder);
    turn.start_candidate(&mut decoder);
    gate.add_permits(2);

    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        turn.finish(&mut decoder, &output),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(windows.try_recv().unwrap(), 20_000);
    assert!(windows.try_recv().is_err());
    assert_final(&mut events, 20_000);
}
