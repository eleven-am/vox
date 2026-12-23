use vox_stt::{EvidenceRequest, EvidenceSource};
use vox_tts::Pcm;

use super::{
    candidate::{EVIDENCE_DEADLINE, OPENING_RETRY_DEADLINE, SPEECH_EVIDENCE_DEADLINE},
    test_support::response_with_text,
    EarlyEvidence,
};

#[tokio::test]
async fn two_current_decodes_can_extend_the_hold_without_cancelling_on_one_word() {
    let mut response = response_with_text("The ferry is approaching the shore");
    let request = EvidenceRequest {
        speech_start: 512,
        candidate_id: 7,
    };
    assert!(response.begin_candidate(request));
    let original = response.candidate.as_ref().unwrap().deadline().unwrap();
    assert_eq!(
        response.observe_interruption_evidence(request, EvidenceSource::OpeningWindow, "Saturday"),
        EarlyEvidence::Pending
    );
    assert_eq!(
        response.candidate.as_ref().unwrap().deadline(),
        Some(original - EVIDENCE_DEADLINE + OPENING_RETRY_DEADLINE)
    );
    assert_eq!(
        response.observe_interruption_evidence(request, EvidenceSource::RetryWindow, "Saturday."),
        EarlyEvidence::TentativeSpeech
    );
    assert_eq!(
        response.candidate.as_ref().unwrap().deadline(),
        Some(original - EVIDENCE_DEADLINE + SPEECH_EVIDENCE_DEADLINE)
    );
    assert!(!response.has_evidence("Saturday."));
}

#[tokio::test]
async fn early_word_agreement_does_not_cross_speech_onsets_or_accept_echo() {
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
    let original = response.candidate.as_ref().unwrap().deadline();
    for word in ["ferry", "okay", "uh", "23"] {
        assert_eq!(
            response.observe_interruption_evidence(request, EvidenceSource::OpeningWindow, word),
            EarlyEvidence::Pending
        );
        assert_eq!(
            response.observe_interruption_evidence(request, EvidenceSource::RetryWindow, word),
            EarlyEvidence::Pending
        );
    }
    assert_eq!(
        response.observe_interruption_evidence(request, EvidenceSource::OpeningWindow, "Saturday"),
        EarlyEvidence::Pending
    );
    assert_eq!(
        response.observe_interruption_evidence(request, EvidenceSource::PausedSpeech, "Saturday"),
        EarlyEvidence::Pending
    );
    assert_eq!(
        response.observe_interruption_evidence(request, EvidenceSource::RetryWindow, "Sunday"),
        EarlyEvidence::Pending
    );
    assert_eq!(
        response.observe_interruption_evidence(request, EvidenceSource::OpeningWindow, "Saturday"),
        EarlyEvidence::Pending
    );
    let resumed = response.continue_held_candidate(1024).unwrap();
    assert_eq!(
        response.observe_interruption_evidence(resumed, EvidenceSource::RetryWindow, "Saturday"),
        EarlyEvidence::Pending
    );
    assert_eq!(response.candidate.as_ref().unwrap().deadline(), original);
}

#[tokio::test]
async fn only_current_non_echo_words_can_keep_a_reply_held() {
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
    let deadline = response.candidate.as_ref().unwrap().deadline().unwrap();

    for text in [
        "The shore.",
        "Uh huh.",
        "Ferry ferry.",
        "Stop ferry.",
        "All right.",
        "Yeah sure.",
    ] {
        assert_eq!(
            response.observe_interruption_evidence(request, EvidenceSource::OpeningWindow, text),
            EarlyEvidence::Pending
        );
    }
    let stale_request = EvidenceRequest {
        speech_start: 0,
        ..request
    };
    assert_eq!(
        response.observe_interruption_evidence(
            stale_request,
            EvidenceSource::OpeningWindow,
            "Wait please."
        ),
        EarlyEvidence::Pending
    );
    assert_eq!(
        response.candidate.as_ref().unwrap().deadline(),
        Some(deadline)
    );

    assert_eq!(
        response.observe_interruption_evidence(
            request,
            EvidenceSource::OpeningWindow,
            "Wait please."
        ),
        EarlyEvidence::TentativeSpeech
    );
    assert_eq!(
        response.candidate.as_ref().unwrap().deadline(),
        Some(deadline - EVIDENCE_DEADLINE + SPEECH_EVIDENCE_DEADLINE)
    );
    assert_eq!(
        response.observe_interruption_evidence(
            request,
            EvidenceSource::RetryWindow,
            "Approaching the shore."
        ),
        EarlyEvidence::Echo
    );
    assert_eq!(response.release_hold(), Some(request.candidate_id));
    assert_eq!(response.candidate.as_ref().unwrap().deadline(), None);
}
