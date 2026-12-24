//! Labelled spans: construction, merging of overlapping same-label spans, and
//! offsetting into a recording.

use std::collections::BTreeMap;

use crate::speech_context::context::Span;

const SCORE_DECIMALS_SCALE: f64 = 10_000.0;

/// A span with its label trimmed and lower-cased and its score rounded to
/// four decimals, ties to even.
pub(super) fn span(label: &str, start_ms: u64, end_ms: u64, score: Option<f32>) -> Span {
    Span {
        label: label.trim().to_lowercase(),
        start_ms,
        end_ms,
        score: score.map(|score| {
            (f64::from(score) * SCORE_DECIMALS_SCALE).round_ties_even() / SCORE_DECIMALS_SCALE
        }),
    }
}

/// `spans` with every same-label run of overlapping or touching spans merged
/// into one that keeps the highest score, in start, end, label order.
pub(super) fn merge(spans: Vec<Span>) -> Vec<Span> {
    let mut by_label: BTreeMap<String, Vec<Span>> = BTreeMap::new();
    for span in spans {
        by_label.entry(span.label.clone()).or_default().push(span);
    }
    let mut merged = Vec::new();
    for mut occurrences in by_label.into_values() {
        occurrences.sort_by_key(|span| (span.start_ms, span.end_ms));
        let mut occurrences = occurrences.into_iter();
        let mut current = occurrences.next().expect("a label has an occurrence");
        for occurrence in occurrences {
            if occurrence.start_ms <= current.end_ms {
                current.end_ms = current.end_ms.max(occurrence.end_ms);
                current.score = match (current.score, occurrence.score) {
                    (current, None) => current,
                    (current, Some(score)) => Some(current.unwrap_or(0.0).max(score)),
                };
            } else {
                merged.push(std::mem::replace(&mut current, occurrence));
            }
        }
        merged.push(current);
    }
    merged.sort_by(|a, b| (a.start_ms, a.end_ms, &a.label).cmp(&(b.start_ms, b.end_ms, &b.label)));
    merged
}

/// `spans` moved `offset_ms` later.
pub(super) fn shift(spans: Vec<Span>, offset_ms: u64) -> Vec<Span> {
    spans
        .into_iter()
        .map(|span| Span {
            start_ms: span.start_ms + offset_ms,
            end_ms: span.end_ms + offset_ms,
            ..span
        })
        .collect()
}
