use std::time::Duration;

use tokio::time::Instant;
use vox_stt::{EvidenceRequest, EvidenceSource};

use super::*;
use crate::conversation::reply::response::evidence::words;

#[test]
fn tentative_speech_extends_only_a_live_hold_and_never_renews_its_cap() {
    let start = Instant::now();
    let request = EvidenceRequest {
        speech_start: 512,
        candidate_id: 7,
    };
    let mut candidate = Candidate::new(request, start);
    assert_eq!(candidate.deadline(), Some(start + EVIDENCE_DEADLINE));
    candidate.observe_tentative_speech(start + Duration::from_millis(800));
    assert_eq!(candidate.deadline(), Some(start + SPEECH_EVIDENCE_DEADLINE));
    candidate.continue_speech(8_192, start + Duration::from_millis(1100));
    candidate.observe_tentative_speech(start + Duration::from_millis(1200));
    assert_eq!(candidate.deadline(), Some(start + SPEECH_EVIDENCE_DEADLINE));

    let mut stopped = Candidate::new(request, start);
    stopped.stop_speech(1024);
    stopped.observe_tentative_speech(start + Duration::from_millis(800));
    assert_eq!(stopped.deadline(), Some(start + EVIDENCE_DEADLINE));

    let mut expired = Candidate::new(request, start);
    expired.observe_tentative_speech(start + EVIDENCE_DEADLINE);
    assert_eq!(expired.deadline(), Some(start + EVIDENCE_DEADLINE));
}

#[test]
fn an_eligible_opening_keeps_the_hold_for_a_bounded_retry() {
    let start = Instant::now();
    let request = EvidenceRequest {
        speech_start: 512,
        candidate_id: 7,
    };
    let reference = words("The ferry is approaching the shore");
    let mut candidate = Candidate::new(request, start);
    assert_eq!(
        candidate.observe_evidence(
            EvidenceSource::OpeningWindow,
            &words("Saturday."),
            &reference,
            start + Duration::from_millis(668),
        ),
        EarlyEvidence::Pending
    );
    assert_eq!(candidate.deadline(), Some(start + OPENING_RETRY_DEADLINE));

    let retry_at = start + Duration::from_millis(1026);
    assert_eq!(
        candidate.observe_evidence(
            EvidenceSource::RetryWindow,
            &words("Saturday, August."),
            &reference,
            retry_at,
        ),
        EarlyEvidence::TentativeSpeech
    );
    assert_eq!(candidate.deadline(), Some(start + SPEECH_EVIDENCE_DEADLINE));
}

#[test]
fn a_retry_that_does_not_corroborate_drops_the_allowance() {
    let start = Instant::now();
    let request = EvidenceRequest {
        speech_start: 512,
        candidate_id: 7,
    };
    let mut candidate = Candidate::new(request, start);
    candidate.observe_early_word(
        EvidenceSource::OpeningWindow,
        Some("saturday"),
        start + Duration::from_millis(650),
    );
    assert_eq!(candidate.deadline(), Some(start + OPENING_RETRY_DEADLINE));
    assert!(!candidate.observe_early_word(
        EvidenceSource::RetryWindow,
        Some("sunday"),
        start + Duration::from_millis(1050),
    ));
    assert_eq!(candidate.deadline(), Some(start + EVIDENCE_DEADLINE));
}

#[test]
fn early_word_agreement_cannot_reopen_an_expired_or_stopped_hold() {
    let start = Instant::now();
    let request = EvidenceRequest {
        speech_start: 512,
        candidate_id: 7,
    };
    let mut candidate = Candidate::new(request, start);
    let opening = start + Duration::from_millis(500);
    let retry = start + Duration::from_millis(850);
    assert!(!candidate.observe_early_word(
        EvidenceSource::OpeningWindow,
        Some("saturday"),
        opening
    ));
    assert!(!candidate.observe_early_word(
        EvidenceSource::RetryWindow,
        Some("saturday"),
        start + OPENING_RETRY_DEADLINE
    ));
    assert_eq!(candidate.deadline(), Some(start + EVIDENCE_DEADLINE));

    let mut stopped = Candidate::new(request, start);
    assert!(!stopped.observe_early_word(EvidenceSource::OpeningWindow, Some("saturday"), opening));
    stopped.stop_speech(1024);
    assert!(!stopped.observe_early_word(EvidenceSource::RetryWindow, Some("saturday"), retry));
    assert_eq!(stopped.deadline(), Some(start + EVIDENCE_DEADLINE));

    let mut empty_retry = Candidate::new(request, start);
    assert!(!empty_retry.observe_early_word(
        EvidenceSource::OpeningWindow,
        Some("saturday"),
        opening
    ));
    assert!(!empty_retry.observe_early_word(EvidenceSource::RetryWindow, None, retry));
    assert!(!empty_retry.observe_early_word(EvidenceSource::RetryWindow, Some("saturday"), retry));
    assert_eq!(empty_retry.deadline(), Some(start + EVIDENCE_DEADLINE));
}
