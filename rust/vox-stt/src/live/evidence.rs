//! When interruption evidence may be decoded: one opening scan and at most one
//! longer retry per evidence request.

use super::events::{EvidenceRequest, EvidenceSource};
use crate::SAMPLE_RATE;

const EVIDENCE_SPEECH_SAMPLES: u64 = SAMPLE_RATE as u64 / 2;
const EVIDENCE_RETRY_SAMPLES: u64 = SAMPLE_RATE as u64 * 85 / 100;

/// Which scan of a request's speech is being decoded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum EvidenceAttempt {
    Opening,
    Retry,
}

impl EvidenceAttempt {
    /// The evidence source reported for this attempt.
    pub(super) fn source(self) -> EvidenceSource {
        match self {
            Self::Opening => EvidenceSource::OpeningWindow,
            Self::Retry => EvidenceSource::RetryWindow,
        }
    }

    /// How much speech after the onset this attempt decodes.
    pub(super) fn required_samples(self) -> u64 {
        match self {
            Self::Opening => EVIDENCE_SPEECH_SAMPLES,
            Self::Retry => EVIDENCE_RETRY_SAMPLES,
        }
    }
}

/// One evidence decode: the request it answers and the attempt it makes.
#[derive(Clone, Copy)]
pub(super) struct EvidenceScan {
    pub(super) request: EvidenceRequest,
    pub(super) attempt: EvidenceAttempt,
}

/// Remembers the last scan dispatched, so each request is scanned at most twice.
#[derive(Default)]
pub(super) struct EvidenceCadence(Option<EvidenceScan>);

impl EvidenceCadence {
    /// The next scan for `request` once enough speech has arrived by `cursor`.
    pub(super) fn ready(&self, request: EvidenceRequest, cursor: u64) -> Option<EvidenceScan> {
        let attempt = match self.0.filter(|scan| scan.request == request) {
            None => EvidenceAttempt::Opening,
            Some(scan) if scan.attempt == EvidenceAttempt::Opening => EvidenceAttempt::Retry,
            Some(_) => return None,
        };
        let available = cursor.saturating_sub(request.speech_start);
        (available >= attempt.required_samples()).then_some(EvidenceScan { request, attempt })
    }

    /// Records that `scan` was dispatched.
    pub(super) fn record(&mut self, scan: EvidenceScan) {
        self.0 = Some(scan);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unresolved_interruption_gets_one_longer_scan_and_no_more() {
        let mut cadence = EvidenceCadence::default();
        let request = EvidenceRequest {
            speech_start: 2_048,
            candidate_id: 3,
        };
        let opening = request.speech_start + EVIDENCE_SPEECH_SAMPLES;
        let retry = request.speech_start + EVIDENCE_RETRY_SAMPLES;
        assert!(cadence.ready(request, opening - 1).is_none());
        let scan = cadence.ready(request, opening).unwrap();
        assert_eq!(scan.attempt, EvidenceAttempt::Opening);
        cadence.record(scan);
        assert!(cadence.ready(request, retry - 1).is_none());
        let scan = cadence.ready(request, retry).unwrap();
        assert_eq!(scan.attempt, EvidenceAttempt::Retry);
        cadence.record(scan);
        assert!(cadence.ready(request, retry + 16_000).is_none());
        let next = EvidenceRequest {
            candidate_id: 4,
            ..request
        };
        assert_eq!(
            cadence.ready(next, opening).unwrap().attempt,
            EvidenceAttempt::Opening
        );
    }
}
