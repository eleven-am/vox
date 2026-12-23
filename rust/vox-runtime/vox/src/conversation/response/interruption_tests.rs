use tokio::time::Instant;
use vox_stt::{EvidenceRequest, EvidenceSource};
use vox_tts::Pcm;

use super::{test_support::response_with_text, EarlyEvidence};

#[tokio::test]
async fn a_reply_with_no_emitted_audio_cannot_mask_an_interruption_as_echo() {
    let mut response = response_with_text("This is the next stop.");
    let request = EvidenceRequest {
        speech_start: 512,
        candidate_id: 7,
    };
    assert!(response.begin_candidate(request));
    assert_eq!(
        response.observe_interruption_evidence(request, EvidenceSource::OpeningWindow, "Stop."),
        EarlyEvidence::Confirm
    );
    assert!(response.has_evidence("Stop."));
    response
        .encode_audio(Pcm {
            samples: vec![0.1; 480],
            sample_rate: 24_000,
        })
        .unwrap()
        .unwrap();
    assert_eq!(
        response.observe_interruption_evidence(request, EvidenceSource::OpeningWindow, "Stop."),
        EarlyEvidence::Pending
    );
    assert!(!response.has_evidence("Stop."));
}

#[tokio::test]
async fn an_early_echo_resume_preserves_the_candidate_for_later_user_speech() {
    let mut response = response_with_text("The ferry is approaching the shore");
    response
        .encode_audio(Pcm {
            samples: vec![0.1; 480],
            sample_rate: 24_000,
        })
        .unwrap()
        .unwrap();
    let request = EvidenceRequest {
        speech_start: 512,
        candidate_id: 7,
    };
    assert!(response.begin_candidate(request));
    assert_eq!(
        response.observe_interruption_evidence(
            EvidenceRequest {
                candidate_id: 6,
                ..request
            },
            EvidenceSource::OpeningWindow,
            "Approaching the shore."
        ),
        EarlyEvidence::Pending
    );
    assert_eq!(
        response.observe_interruption_evidence(
            request,
            EvidenceSource::OpeningWindow,
            "Approaching the shore."
        ),
        EarlyEvidence::Echo
    );
    assert_eq!(response.release_hold(), Some(7));
    assert_eq!(response.release_hold(), None);
    assert!(!response.begin_candidate(request));
    assert!(response.has_evidence("Approaching the shore, could you go back please?"));
}

#[tokio::test]
async fn a_continuing_speaker_keeps_the_same_hold_without_extending_it() {
    let mut response = response_with_text("I am still speaking.");
    let initial_request = EvidenceRequest {
        speech_start: 512,
        candidate_id: 7,
    };
    assert!(response.begin_candidate(initial_request));
    let candidate = response.candidate.as_mut().unwrap();
    let deadline = candidate.deadline();
    candidate.stop_speech(2_112);
    assert_eq!(candidate.speech_duration_ms(Instant::now()), 100);

    let resumed = response.continue_held_candidate(8_192).unwrap();
    assert_eq!(resumed.candidate_id, initial_request.candidate_id);
    assert_eq!(resumed.speech_start, 8_192);
    let candidate = response.candidate.as_mut().unwrap();
    assert_eq!(candidate.deadline(), deadline);
    candidate.stop_speech(9_792);
    assert_eq!(candidate.speech_duration_ms(Instant::now()), 100);
    assert_eq!(
        response.observe_interruption_evidence(
            initial_request,
            EvidenceSource::OpeningWindow,
            "Please change direction."
        ),
        EarlyEvidence::Pending
    );
    assert_eq!(
        response.observe_interruption_evidence(
            resumed,
            EvidenceSource::OpeningWindow,
            "Please change direction."
        ),
        EarlyEvidence::Confirm
    );

    assert_eq!(response.release_hold(), Some(initial_request.candidate_id));
    assert_eq!(response.continue_held_candidate(16_384), None);
    assert_eq!(response.release_hold(), None);
}
