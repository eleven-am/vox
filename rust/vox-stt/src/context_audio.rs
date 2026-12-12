use crate::SAMPLE_RATE;

const MAX_SAMPLES: usize = 30 * SAMPLE_RATE as usize;

#[derive(Clone, Debug, PartialEq)]
pub struct ContextAudio {
    pub start_sample: u64,
    pub pcm: Vec<i16>,
}

#[derive(Default)]
pub(super) struct Capture {
    audio: Option<ContextAudio>,
    truncated: bool,
}

impl Capture {
    pub(super) fn append(&mut self, start_sample: u64, samples: impl Iterator<Item = f32>) {
        if self.truncated {
            return;
        }
        let audio = self.audio.get_or_insert_with(|| ContextAudio {
            start_sample,
            pcm: Vec::new(),
        });
        let end = audio.start_sample + audio.pcm.len() as u64;
        let missing = start_sample.saturating_sub(end);
        if missing > (MAX_SAMPLES - audio.pcm.len()) as u64 {
            self.truncate();
            return;
        }
        audio.pcm.resize(audio.pcm.len() + missing as usize, 0);
        let overlap = end.saturating_sub(start_sample) as usize;
        let remaining = MAX_SAMPLES - audio.pcm.len();
        let mut fresh = samples.skip(overlap).peekable();
        audio.pcm.extend(
            fresh
                .by_ref()
                .take(remaining)
                .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0) as i16),
        );
        if fresh.peek().is_some() {
            self.truncate();
        }
    }

    fn truncate(&mut self) {
        self.truncated = true;
        self.audio = None;
    }

    pub(super) fn finish(&mut self) -> Option<ContextAudio> {
        std::mem::take(self)
            .audio
            .filter(|audio| !audio.pcm.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_preserves_timeline_positions_when_vad_windows_have_gaps() {
        let mut capture = Capture::default();
        capture.append(100, [0.25, 0.25, 0.25].into_iter());
        capture.append(102, [0.25, 0.5].into_iter());
        capture.append(106, [0.75].into_iter());
        let audio = capture.finish().unwrap();
        assert_eq!(audio.start_sample, 100);
        assert_eq!(audio.pcm, [8191, 8191, 8191, 16383, 0, 0, 24575]);
        assert_eq!(capture.finish(), None);
    }

    #[test]
    fn oversized_turn_does_not_return_a_misleading_partial_capture() {
        let mut capture = Capture::default();
        capture.append(100, std::iter::repeat_n(0.1, MAX_SAMPLES + 1));
        capture.append(MAX_SAMPLES as u64 + 101, [0.1].into_iter());
        assert_eq!(capture.finish(), None);
        capture.append(100, [0.1].into_iter());
        assert!(capture.finish().is_some());
    }
}
