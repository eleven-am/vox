use serde_json::json;
use sherpa_onnx::Wave;
use std::{
    fs,
    path::Path,
    thread,
    time::{Duration, Instant},
};

pub const SAMPLE_RATE: i32 = 16000;
pub const FRAME_SAMPLES: usize = 320;
const CLIP_COUNT: usize = 24;
const MAX_SPEECH_RMS_THRESHOLD: f32 = 0.01;
const SPEECH_RMS_FRACTION_OF_PEAK: f32 = 0.25;
const PREROLL_MS: usize = 300;

pub struct Clip {
    id: String,
    corpus: String,
    reference: Vec<String>,
    pub samples: Vec<f32>,
    preroll: Vec<f32>,
}

pub trait ReplayStream {
    fn set_preroll(&mut self, _: &[f32]) {}
    fn update(&mut self, audio: &[f32], frame: &[f32]) -> Result<Option<String>, String>;
    fn finish(&mut self, audio: &[f32]) -> Result<String, String>;
    fn partial_work(&self) -> Option<PartialWork> {
        None
    }
}

#[derive(Clone, Copy, Default)]
pub struct PartialWork {
    pub decoded_audio_ms: usize,
    pub retry_count: usize,
}

pub fn load_clips(directory: &Path) -> Result<Vec<Clip>, String> {
    load_fixture_audio(directory)?
        .into_iter()
        .map(create_replay_clip)
        .collect()
}

pub struct FixtureAudio {
    pub id: String,
    pub wave: Wave,
    corpus: String,
    pub reference: Vec<String>,
}

pub fn load_fixture_audio(directory: &Path) -> Result<Vec<FixtureAudio>, String> {
    let clips = read_fixture_audio(directory)?;
    if clips.len() != CLIP_COUNT {
        return Err(format!(
            "expected {CLIP_COUNT} clips, found {}",
            clips.len()
        ));
    }
    if clips.iter().any(|clip| clip.reference.is_empty()) {
        return Err("labeled replay requires reference words for every clip".into());
    }
    Ok(clips)
}

pub fn load_file_audio(directory: &Path) -> Result<Vec<FixtureAudio>, String> {
    let clips = read_fixture_audio(directory)?;
    if clips.is_empty() || clips.iter().any(|clip| !clip.reference.is_empty()) {
        return Err("file comparison requires unlabeled audio segments".into());
    }
    Ok(clips)
}

fn read_fixture_audio(directory: &Path) -> Result<Vec<FixtureAudio>, String> {
    let manifest = fs::read_to_string(directory.join("clips.tsv"))
        .map_err(|error| format!("cannot read replay manifest: {error}"))?;
    manifest
        .lines()
        .map(|line| load_audio(directory, line))
        .collect()
}

fn load_audio(directory: &Path, line: &str) -> Result<FixtureAudio, String> {
    let fields = line.splitn(3, '\t').collect::<Vec<_>>();
    let [id, corpus, transcript] = fields.as_slice() else {
        return Err(format!("invalid fixture manifest entry: {line}"));
    };
    let path = directory.join(format!("{id}.wav"));
    let path = path.to_str().ok_or("invalid fixture path")?;
    let wave = Wave::read(path).ok_or_else(|| format!("could not read {path}"))?;
    if wave.sample_rate() != SAMPLE_RATE || wave.samples().is_empty() {
        return Err(format!("{id} must contain audio at {SAMPLE_RATE} Hz"));
    }
    let reference = words(transcript);
    Ok(FixtureAudio {
        id: id.to_string(),
        corpus: corpus.to_string(),
        reference,
        wave,
    })
}

fn create_replay_clip(audio: FixtureAudio) -> Result<Clip, String> {
    let samples = audio.wave.samples();
    let spoken = spoken_frame_bounds(samples)
        .ok_or_else(|| format!("{} contains no frames above the speech threshold", audio.id))?;
    let preroll_start = spoken.start.saturating_sub(samples_for_ms(PREROLL_MS));
    let preroll = samples[preroll_start..spoken.start].to_vec();
    Ok(Clip {
        id: audio.id,
        corpus: audio.corpus,
        reference: audio.reference,
        samples: samples[spoken].to_vec(),
        preroll,
    })
}

fn spoken_frame_bounds(samples: &[f32]) -> Option<std::ops::Range<usize>> {
    let frame_rms: Vec<_> = samples
        .chunks(FRAME_SAMPLES)
        .map(root_mean_square)
        .collect();
    let peak_rms = frame_rms.iter().copied().fold(0.0, f32::max);
    if peak_rms == 0.0 {
        return None;
    }

    let threshold = MAX_SPEECH_RMS_THRESHOLD.min(peak_rms * SPEECH_RMS_FRACTION_OF_PEAK);
    let mut audible = frame_rms
        .into_iter()
        .enumerate()
        .filter(|&(_, rms)| rms >= threshold);
    let (first, _) = audible.next()?;
    let (last, _) = audible.next_back().unwrap_or((first, peak_rms));
    Some(first * FRAME_SAMPLES..samples.len().min((last + 1) * FRAME_SAMPLES))
}

pub fn samples_for_ms(milliseconds: usize) -> usize {
    milliseconds * SAMPLE_RATE as usize / 1000
}

pub fn root_mean_square(frame: &[f32]) -> f32 {
    let energy = frame.iter().map(|sample| sample * sample).sum::<f32>();
    (energy / frame.len() as f32).sqrt()
}

pub fn measure<Stream: ReplayStream>(
    profile: &str,
    clips: &[Clip],
    make_stream: impl Fn() -> Stream,
) -> Result<(), String> {
    let warmup = &clips[0];
    let mut stream = make_stream();
    stream.set_preroll(&warmup.preroll);
    for (end, frame) in frames(&warmup.samples) {
        stream.update(&warmup.samples[..end], frame)?;
    }
    stream.finish(&warmup.samples)?;
    drop(stream);

    for clip in clips {
        let mut stream = make_stream();
        stream.set_preroll(&clip.preroll);
        let result = replay(clip, stream)?;
        println!(
            "clip_result={}",
            json!({
                "profile": profile,
                "id": clip.id,
                "corpus": clip.corpus,
                "latency_ms": result.correct_partial_ms,
                "errors": result.final_errors,
                "words": clip.reference.len(),
                "final_compute_ms": result.final_compute_ms,
                "audio_ms": millis(audio_duration(clip.samples.len())),
                "asr_updates": result.updates,
                "decoded_partial_audio_ms": result.partial_work.map(|work| work.decoded_audio_ms),
                "retry_count": result.partial_work.map(|work| work.retry_count),
                "peak_update_ms": result.peak_update_ms,
                "update_compute_ms": result.update_compute_ms
            })
        );
    }
    Ok(())
}

struct ClipResult {
    correct_partial_ms: Option<f64>,
    final_errors: usize,
    final_compute_ms: f64,
    updates: usize,
    partial_work: Option<PartialWork>,
    peak_update_ms: f64,
    update_compute_ms: f64,
}

fn replay(clip: &Clip, mut recognizer: impl ReplayStream) -> Result<ClipResult, String> {
    let end_of_speech = audio_duration(clip.samples.len());
    let mut stable = StableFirstWord::new(&clip.reference[0], end_of_speech);
    let start = Instant::now();
    let mut updates = 0;
    let mut peak_update_ms = 0.0_f64;
    let mut update_compute_ms = 0.0;
    for (end, frame) in frames(&clip.samples) {
        let next_frame_at = start + audio_duration(end);
        thread::sleep(next_frame_at.saturating_duration_since(Instant::now()));
        let dispatch = Instant::now();
        if let Some(partial) = recognizer.update(&clip.samples[..end], frame)? {
            let now = Instant::now();
            let update_ms = millis(now.duration_since(dispatch));
            peak_update_ms = peak_update_ms.max(update_ms);
            update_compute_ms += update_ms;
            updates += 1;
            stable.observe(&partial, now.duration_since(start));
        }
    }
    let final_start = Instant::now();
    let final_text = recognizer.finish(&clip.samples)?;
    let final_compute_ms = millis(final_start.elapsed());
    let final_words = words(&final_text);
    Ok(ClipResult {
        correct_partial_ms: stable.confirm(final_words.first().map(String::as_str)),
        final_errors: word_errors(&clip.reference, &final_words),
        final_compute_ms,
        updates,
        partial_work: recognizer.partial_work(),
        peak_update_ms,
        update_compute_ms,
    })
}

fn frames(samples: &[f32]) -> impl Iterator<Item = (usize, &[f32])> {
    samples
        .chunks(FRAME_SAMPLES)
        .enumerate()
        .map(move |(index, frame)| (index * FRAME_SAMPLES + frame.len(), frame))
}

fn audio_duration(samples: usize) -> Duration {
    Duration::from_secs_f64(samples as f64 / f64::from(SAMPLE_RATE))
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

struct StableFirstWord<'a> {
    expected: &'a str,
    end_of_speech: Duration,
    correct_at: Option<Duration>,
}

impl<'a> StableFirstWord<'a> {
    fn new(expected: &'a str, end_of_speech: Duration) -> Self {
        Self {
            expected,
            end_of_speech,
            correct_at: None,
        }
    }

    fn observe(&mut self, partial: &str, observed_at: Duration) {
        if words(partial).first().map(String::as_str) != Some(self.expected) {
            self.correct_at = None;
        } else if observed_at < self.end_of_speech && self.correct_at.is_none() {
            self.correct_at = Some(observed_at);
        }
    }

    fn confirm(self, final_word: Option<&str>) -> Option<f64> {
        if final_word == Some(self.expected) {
            return self.correct_at.map(millis);
        }
        None
    }
}

pub fn words(text: &str) -> Vec<String> {
    text.replace('’', "'")
        .split(|character: char| !character.is_ascii_alphanumeric() && character != '\'')
        .map(|word| word.trim_matches('\''))
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

pub fn word_errors(reference: &[String], hypothesis: &[String]) -> usize {
    let mut previous: Vec<_> = (0..=hypothesis.len()).collect();
    for (index, expected) in reference.iter().enumerate() {
        let mut current = vec![index + 1];
        for (index, actual) in hypothesis.iter().enumerate() {
            let delete = previous[index + 1] + 1;
            let insert = current[index] + 1;
            let replace = previous[index] + usize::from(expected != actual);
            current.push(delete.min(insert).min(replace));
        }
        previous = current;
    }
    previous[hypothesis.len()]
}

#[cfg(test)]
mod tests {
    use super::{spoken_frame_bounds, word_errors, words, StableFirstWord, FRAME_SAMPLES};
    use std::time::Duration;

    #[test]
    fn error_count_includes_insertions_deletions_and_substitutions() {
        let reference = words("Don't tell me: hello world.");
        assert_eq!(
            word_errors(&reference, &words("DON’T tell me hello world")),
            0
        );
        assert_eq!(
            word_errors(&reference, &words("tell me hello new worlds")),
            3
        );
    }

    #[test]
    fn revised_and_post_eof_partials_do_not_get_credit() {
        let mut stable = StableFirstWord::new("one", Duration::from_millis(900));
        stable.observe("one", Duration::from_millis(320));
        stable.observe("won", Duration::from_millis(480));
        stable.observe("one", Duration::from_millis(640));
        stable.observe("one two", Duration::from_millis(800));
        assert_eq!(stable.confirm(Some("one")), Some(640.0));

        let mut stable = StableFirstWord::new("one", Duration::from_millis(800));
        stable.observe("one", Duration::from_millis(800));
        assert_eq!(stable.confirm(Some("one")), None);

        let mut stable = StableFirstWord::new("one", Duration::from_millis(800));
        stable.observe("one", Duration::from_millis(640));
        assert_eq!(stable.confirm(Some("won")), None);
    }

    #[test]
    fn onset_and_end_trimming_keep_interior_pauses() {
        let mut clip = vec![0.0; FRAME_SAMPLES * 5];
        clip[FRAME_SAMPLES..2 * FRAME_SAMPLES].fill(0.1);
        clip[3 * FRAME_SAMPLES..4 * FRAME_SAMPLES].fill(0.1);
        assert_eq!(
            spoken_frame_bounds(&clip),
            Some(FRAME_SAMPLES..4 * FRAME_SAMPLES)
        );
        assert_eq!(spoken_frame_bounds(&[0.0; FRAME_SAMPLES]), None);
    }

    #[test]
    fn keeps_quiet_speech_without_amplifying_the_input() {
        let mut clip = vec![0.0; FRAME_SAMPLES * 3];
        clip[FRAME_SAMPLES..2 * FRAME_SAMPLES].fill(0.003);
        assert_eq!(
            spoken_frame_bounds(&clip),
            Some(FRAME_SAMPLES..2 * FRAME_SAMPLES)
        );
    }
}
