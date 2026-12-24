//! Sound spans from the sound tagger's per-window class scores.

use super::{spans, ReductionError};
use crate::speech_context::{
    context::Span,
    observations::{SoundClass, SoundFrame, SoundObservations},
};

/// The lowest score at which a class counts as present in a window.
///
/// Tuned on labelled ESC-50 clips for CED small; retune for other taggers.
const MIN_FRAME_SCORE: f32 = 0.15;

/// The score that lets a class present in a single window stand as a sound.
///
/// Tuned on labelled ESC-50 clips for CED small; retune for other taggers.
const PEAK_SCORE: f32 = 0.25;

const MIN_RUN_WINDOWS: usize = 2;
const MAX_CLASSES_PER_FRAME: usize = 3;
const ANCESTOR_EXPLANATION_RATIO: f64 = 0.8;

const HUMAN_VOICE_ID: &str = "/m/09l8g";
const RESPIRATORY_SOUNDS_ID: &str = "/m/09hlz4";
const SILENCE_ID: &str = "/m/028v0c";

/// A class's selected windows joined into one stretch.
struct Event {
    class: usize,
    start_ms: u64,
    end_ms: u64,
    peak: f32,
}

/// A run of selected windows being joined.
struct Run {
    start_ms: u64,
    end_ms: u64,
    peak: f32,
    windows: usize,
}

/// The sound spans of `observations` within the first `duration_ms` of the
/// audio: the classes outside the voice, respiratory and silence taxonomies
/// that persist or peak, minus ancestors a more specific class explains.
pub(super) fn reduce(
    observations: &SoundObservations,
    duration_ms: u64,
) -> Result<Vec<Span>, ReductionError> {
    validate(observations)?;
    let classes = &observations.classes;
    let eligible: Vec<usize> = (0..classes.len())
        .filter(|&class| is_public(&classes[class]))
        .collect();
    let selected: Vec<Vec<(usize, f32)>> = observations
        .frames
        .iter()
        .map(|frame| strongest_classes(frame, &eligible))
        .collect();

    let mut events = Vec::new();
    for &class in &eligible {
        let active = observations
            .frames
            .iter()
            .zip(&selected)
            .filter(|(frame, _)| frame.start_ms < duration_ms)
            .filter_map(|(frame, selected)| {
                let &(_, score) = selected.iter().find(|(selected, _)| *selected == class)?;
                Some((frame, score))
            });
        events.extend(runs(active).filter(Run::stands_as_sound).map(|run| Event {
            class,
            start_ms: run.start_ms,
            end_ms: run.end_ms.min(duration_ms),
            peak: run.peak,
        }));
    }

    let retained = events.iter().enumerate().filter(|(index, event)| {
        !events
            .iter()
            .enumerate()
            .any(|(other, candidate)| other != *index && explains(candidate, event, classes))
    });
    Ok(spans::merge(
        retained
            .map(|(_, event)| {
                spans::span(
                    &classes[event.class].label,
                    event.start_ms,
                    event.end_ms,
                    Some(event.peak),
                )
            })
            .collect(),
    ))
}

fn validate(observations: &SoundObservations) -> Result<(), ReductionError> {
    if observations
        .frames
        .windows(2)
        .any(|pair| pair[1].start_ms < pair[0].start_ms)
    {
        return Err(ReductionError::SoundFramesOutOfOrder);
    }
    for (index, frame) in observations.frames.iter().enumerate() {
        if frame.end_ms <= frame.start_ms {
            return Err(ReductionError::SoundFrameWithoutDuration { frame: index });
        }
        if frame.scores.len() != observations.classes.len() {
            return Err(ReductionError::ScoreVectorLength { frame: index });
        }
        if !frame.scores.iter().all(|score| (0.0..=1.0).contains(score)) {
            return Err(ReductionError::ScoreOutOfRange { frame: index });
        }
    }
    Ok(())
}

fn is_public(class: &SoundClass) -> bool {
    let excluded = |id: &str| id == HUMAN_VOICE_ID || id == RESPIRATORY_SOUNDS_ID;
    class.id != SILENCE_ID
        && !excluded(&class.id)
        && !class.ancestor_ids.iter().any(|id| excluded(id))
}

/// The up to three eligible classes scoring at least [`MIN_FRAME_SCORE`] in
/// `frame`, strongest first, ties to the lower class index.
fn strongest_classes(frame: &SoundFrame, eligible: &[usize]) -> Vec<(usize, f32)> {
    let mut present: Vec<(usize, f32)> = eligible
        .iter()
        .map(|&class| (class, frame.scores[class]))
        .filter(|&(_, score)| score >= MIN_FRAME_SCORE)
        .collect();
    present.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    present.truncate(MAX_CLASSES_PER_FRAME);
    present
}

/// The runs of consecutive overlapping or touching windows in `active`.
fn runs<'a>(active: impl Iterator<Item = (&'a SoundFrame, f32)>) -> impl Iterator<Item = Run> {
    let mut finished = Vec::new();
    let mut current: Option<Run> = None;
    for (frame, score) in active {
        current = Some(match current.take() {
            Some(run) if frame.start_ms <= run.end_ms => Run {
                start_ms: run.start_ms,
                end_ms: run.end_ms.max(frame.end_ms),
                peak: run.peak.max(score),
                windows: run.windows + 1,
            },
            previous => {
                finished.extend(previous);
                Run {
                    start_ms: frame.start_ms,
                    end_ms: frame.end_ms,
                    peak: score,
                    windows: 1,
                }
            }
        });
    }
    finished.extend(current);
    finished.into_iter()
}

impl Run {
    fn stands_as_sound(&self) -> bool {
        self.windows >= MIN_RUN_WINDOWS || self.peak >= PEAK_SCORE
    }
}

/// Whether `descendant`'s class descends from `ancestor`'s and overlaps at
/// least [`ANCESTOR_EXPLANATION_RATIO`] of the ancestor's duration.
fn explains(descendant: &Event, ancestor: &Event, classes: &[SoundClass]) -> bool {
    if !classes[descendant.class]
        .ancestor_ids
        .contains(&classes[ancestor.class].id)
    {
        return false;
    }
    let overlap = descendant
        .end_ms
        .min(ancestor.end_ms)
        .saturating_sub(descendant.start_ms.max(ancestor.start_ms));
    let duration = ancestor.end_ms.saturating_sub(ancestor.start_ms);
    overlap > 0 && overlap as f64 / duration as f64 >= ANCESTOR_EXPLANATION_RATIO
}
