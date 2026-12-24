//! The verified baseline of replay mismatches that a new run may not regress.

use crate::live_grpc::outcome::TurnResult;
use crate::live_grpc::trials::Trial;
use serde::Deserialize;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

#[derive(Deserialize)]
pub(crate) struct ReplayBaseline {
    pub(crate) commit: String,
    pub(crate) exact: usize,
    pub(crate) mismatches: Vec<String>,
}

impl ReplayBaseline {
    pub(crate) fn load(root: &Path, trials: &[Trial]) -> Self {
        let contents = fs::read_to_string(root.join("live-grpc-baseline.json"))
            .expect("read verified live gRPC baseline");
        let baseline: Self = serde_json::from_str(&contents).expect("parse live gRPC baseline");
        let ids: BTreeSet<_> = trials.iter().map(|trial| trial.id.as_str()).collect();
        let mismatches: BTreeSet<_> = baseline.mismatches.iter().map(String::as_str).collect();
        assert_eq!(ids.len(), trials.len(), "duplicate fixture ID");
        assert_eq!(mismatches.len(), baseline.mismatches.len());
        assert!(mismatches.is_subset(&ids), "baseline fixture set changed");
        assert_eq!(ids.len() - mismatches.len(), baseline.exact);
        baseline
    }

    pub(crate) fn regressed(&self, id: &str, outcome: &TurnResult) -> bool {
        !matches!(outcome, TurnResult::Exact(_)) && !self.mismatches.iter().any(|known| known == id)
    }
}

#[test]
fn an_improved_fixture_cannot_hide_a_new_transcript_regression() {
    let baseline = ReplayBaseline {
        commit: String::new(),
        exact: 1,
        mismatches: vec!["known_mismatch".into()],
    };
    assert!(!baseline.regressed("known_mismatch", &TurnResult::Exact(700.0)));
    assert!(baseline.regressed("previously_exact", &TurnResult::Wrong));
    assert!(!baseline.regressed("known_mismatch", &TurnResult::Wrong));
}
