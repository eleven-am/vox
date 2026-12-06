use crate::probe::{self, CudaRun};
use crate::replay::{self, ReplayStream, SAMPLE_RATE};
use sherpa_onnx::{
    OnlineRecognizer, OnlineRecognizerConfig, OnlineStream, OnlineTransducerModelConfig,
};
use std::path::Path;

const STAGES: &[&str] = &["encoder", "decoder", "joiner"];
const TAIL_SILENCE: [f32; SAMPLE_RATE as usize * 640 / 1000] =
    [0.0; SAMPLE_RATE as usize * 640 / 1000];

pub fn run(directory: &Path, fixtures: &Path) -> Result<(), String> {
    let clips = replay::load_clips(fixtures)?;
    let cuda = CudaRun::new(1664)?;
    let mut config = config(directory)?;
    config.model_config.provider = Some(cuda.provider(false)?);
    {
        let engine = load(&config)?;
        replay::measure("nemotron-160", &clips, || StreamingRecognizer::new(&engine))?;
    }
    config.model_config.provider = Some(cuda.provider(true)?);
    {
        let engine = load(&config)?;
        let mut stream = StreamingRecognizer::new(&engine);
        stream.update(&clips[0].samples, &clips[0].samples)?;
        stream.finish(&clips[0].samples)?;
    }
    cuda.verify(STAGES)
}

fn config(directory: &Path) -> Result<OnlineRecognizerConfig, String> {
    let mut config = OnlineRecognizerConfig::default();
    config.feat_config.feature_dim = 128;
    config.model_config.transducer = OnlineTransducerModelConfig {
        encoder: Some(probe::model_file(directory, "encoder.onnx")?),
        decoder: Some(probe::model_file(directory, "decoder.onnx")?),
        joiner: Some(probe::model_file(directory, "joiner.onnx")?),
    };
    config.model_config.tokens = Some(probe::model_file(directory, "tokens.txt")?);
    config.model_config.num_threads = 2;
    config.enable_endpoint = false;
    Ok(config)
}

fn load(config: &OnlineRecognizerConfig) -> Result<OnlineRecognizer, String> {
    OnlineRecognizer::create(config).ok_or_else(|| "could not load Nemotron".into())
}

struct StreamingRecognizer<'a> {
    engine: &'a OnlineRecognizer,
    stream: OnlineStream,
}

impl<'a> StreamingRecognizer<'a> {
    fn new(engine: &'a OnlineRecognizer) -> Self {
        let stream = engine.create_stream();
        stream.set_option("language", "en");
        Self { engine, stream }
    }

    fn decode(&self) -> Result<Option<String>, String> {
        let mut decoded = false;
        while self.engine.is_ready(&self.stream) {
            self.engine.decode(&self.stream);
            decoded = true;
        }
        if !decoded {
            return Ok(None);
        }
        self.transcript().map(Some)
    }

    fn transcript(&self) -> Result<String, String> {
        self.engine
            .get_result(&self.stream)
            .map(|result| result.text)
            .ok_or_else(|| "Nemotron returned no result".into())
    }
}

impl ReplayStream for StreamingRecognizer<'_> {
    fn update(&mut self, _: &[f32], frame: &[f32]) -> Result<Option<String>, String> {
        self.stream.accept_waveform(SAMPLE_RATE, frame);
        self.decode()
    }

    fn finish(&mut self, _: &[f32]) -> Result<String, String> {
        self.stream.accept_waveform(SAMPLE_RATE, &TAIL_SILENCE);
        self.stream.input_finished();
        self.decode()?;
        self.transcript()
    }
}
