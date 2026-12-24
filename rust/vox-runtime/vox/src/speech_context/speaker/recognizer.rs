//! The sherpa-onnx SenseVoice recognizer, driven through the C API so the
//! emotion and audio-event tags the safe wrapper discards stay visible.

use std::{
    ffi::{c_char, CStr, CString},
    path::Path,
    ptr::NonNull,
};

use sherpa_onnx_sys as sys;

use crate::speech_context::{model_error::ModelError, sample_time::SAMPLE_RATE};

const FEATURE_DIM: i32 = 80;
const MAX_ACTIVE_PATHS: i32 = 4;

/// An offline SenseVoice recognizer.
///
/// Invariants: the pointer came from `SherpaOnnxCreateOfflineRecognizer`, is
/// non-null, and is destroyed exactly once, in `Drop`. sherpa-onnx documents
/// separate streams of one recognizer as safe to decode from several threads,
/// which makes the handle `Send` and `Sync`.
pub(super) struct Recognizer {
    handle: NonNull<sys::OfflineRecognizer>,
}

unsafe impl Send for Recognizer {}
unsafe impl Sync for Recognizer {}

/// One utterance's audio and, after decoding, its result.
///
/// Invariants: the pointer came from `SherpaOnnxCreateOfflineStream` on the
/// borrowed recognizer, is non-null, and is destroyed exactly once, in `Drop`;
/// the borrow keeps the recognizer alive for the stream's whole life.
struct Stream<'recognizer> {
    handle: NonNull<sys::OfflineStream>,
    recognizer: &'recognizer Recognizer,
}

impl Recognizer {
    /// Creates a recognizer from the int8 SenseVoice `model` and its
    /// `tokens`, detecting the language and applying inverse text
    /// normalisation, on `threads` CPU threads.
    ///
    /// The C configuration is built from zeroed memory: every field is an
    /// integer, a float or a pointer, for which all-zero bytes mean "unset".
    /// The strings assigned to it outlive the creation call, which copies what
    /// it keeps.
    pub(super) fn create(model: &Path, tokens: &Path, threads: usize) -> Result<Self, ModelError> {
        let model = path_c_string(model)?;
        let tokens = path_c_string(tokens)?;
        let language = CString::new("auto").expect("literal has no NUL byte");
        let provider = CString::new("cpu").expect("literal has no NUL byte");
        let decoding_method = CString::new("greedy_search").expect("literal has no NUL byte");
        let threads = i32::try_from(threads)
            .map_err(|_| ModelError::Invalid("thread count out of range".into()))?;

        let mut config: sys::OfflineRecognizerConfig = unsafe { std::mem::zeroed() };
        config.feat_config.sample_rate = SAMPLE_RATE as i32;
        config.feat_config.feature_dim = FEATURE_DIM;
        config.model_config.sense_voice.model = model.as_ptr();
        config.model_config.sense_voice.language = language.as_ptr();
        config.model_config.sense_voice.use_itn = 1;
        config.model_config.tokens = tokens.as_ptr();
        config.model_config.num_threads = threads;
        config.model_config.provider = provider.as_ptr();
        config.decoding_method = decoding_method.as_ptr();
        config.max_active_paths = MAX_ACTIVE_PATHS;

        let handle = unsafe { sys::SherpaOnnxCreateOfflineRecognizer(&config) };
        NonNull::new(handle.cast_mut())
            .map(|handle| Self { handle })
            .ok_or(ModelError::Engine("SenseVoice"))
    }

    /// Decodes one window of 16 kHz mono samples and returns the engine's
    /// result JSON.
    pub(super) fn decode_json(&self, samples: &[f32]) -> Result<String, ModelError> {
        let stream = Stream::create(self)?;
        stream.accept_waveform(samples)?;
        stream.decode();
        stream.result_json()
    }
}

impl Drop for Recognizer {
    fn drop(&mut self) {
        unsafe { sys::SherpaOnnxDestroyOfflineRecognizer(self.handle.as_ptr().cast_const()) }
    }
}

impl<'recognizer> Stream<'recognizer> {
    fn create(recognizer: &'recognizer Recognizer) -> Result<Self, ModelError> {
        let handle =
            unsafe { sys::SherpaOnnxCreateOfflineStream(recognizer.handle.as_ptr().cast_const()) };
        NonNull::new(handle.cast_mut())
            .map(|handle| Self { handle, recognizer })
            .ok_or(ModelError::Engine("SenseVoice"))
    }

    fn accept_waveform(&self, samples: &[f32]) -> Result<(), ModelError> {
        let count = i32::try_from(samples.len())
            .map_err(|_| ModelError::Invalid("window too long".into()))?;
        unsafe {
            sys::SherpaOnnxAcceptWaveformOffline(
                self.handle.as_ptr().cast_const(),
                SAMPLE_RATE as i32,
                samples.as_ptr(),
                count,
            )
        };
        Ok(())
    }

    fn decode(&self) {
        unsafe {
            sys::SherpaOnnxDecodeOfflineStream(
                self.recognizer.handle.as_ptr().cast_const(),
                self.handle.as_ptr().cast_const(),
            )
        }
    }

    fn result_json(&self) -> Result<String, ModelError> {
        let json: *const c_char = unsafe {
            sys::SherpaOnnxGetOfflineStreamResultAsJson(self.handle.as_ptr().cast_const())
        };
        if json.is_null() {
            return Err(ModelError::Engine("SenseVoice"));
        }
        let text = unsafe { CStr::from_ptr(json) }
            .to_string_lossy()
            .into_owned();
        unsafe { sys::SherpaOnnxDestroyOfflineStreamResultJson(json) };
        Ok(text)
    }
}

impl Drop for Stream<'_> {
    fn drop(&mut self) {
        unsafe { sys::SherpaOnnxDestroyOfflineStream(self.handle.as_ptr().cast_const()) }
    }
}

fn path_c_string(path: &Path) -> Result<CString, ModelError> {
    path.to_str()
        .and_then(|text| CString::new(text).ok())
        .ok_or_else(|| ModelError::Invalid(format!("unusable model path {}", path.display())))
}
