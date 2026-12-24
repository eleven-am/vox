//! The sherpa-onnx SenseVoice recognizer, driven through the C API so the
//! emotion and audio-event tags the safe wrapper discards stay visible.
use std::{
    ffi::{c_char, CStr, CString},
    path::Path,
    ptr::NonNull,
};

use sherpa_onnx_sys as sys;

use crate::Error;

/// The sample rate, in hertz, of the audio the recognizer accepts.
pub const SAMPLE_RATE: usize = 16_000;

const FEATURE_DIM: i32 = 80;

/// An offline SenseVoice recognizer.
///
/// Invariants: the pointer came from `SherpaOnnxCreateOfflineRecognizer`, is
/// non-null, and is destroyed exactly once, in `Drop`. sherpa-onnx documents
/// separate streams of one recognizer as safe to decode from several threads,
/// which makes the handle `Send` and `Sync`.
pub struct Recognizer {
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
    /// Fails with [`Error::InvalidInput`] when a path is not valid text without
    /// NUL bytes or `threads` exceeds the engine's range, and with
    /// [`Error::Engine`] when the engine rejects the model.
    pub fn create(model: &Path, tokens: &Path, threads: usize) -> Result<Self, Error> {
        let model = path_c_string(model)?;
        let tokens = path_c_string(tokens)?;
        let language = CString::new("auto").expect("literal has no NUL byte");
        let provider = CString::new("cpu").expect("literal has no NUL byte");
        let decoding_method = CString::new("greedy_search").expect("literal has no NUL byte");
        let threads = i32::try_from(threads)
            .map_err(|_| Error::InvalidInput("thread count out of range".into()))?;

        let mut config = unset_config();
        config.feat_config.sample_rate = SAMPLE_RATE as i32;
        config.feat_config.feature_dim = FEATURE_DIM;
        config.model_config.sense_voice.model = model.as_ptr();
        config.model_config.sense_voice.language = language.as_ptr();
        config.model_config.sense_voice.use_itn = 1;
        config.model_config.tokens = tokens.as_ptr();
        config.model_config.num_threads = threads;
        config.model_config.provider = provider.as_ptr();
        config.decoding_method = decoding_method.as_ptr();

        unsafe { create_handle(&config) }
            .map(|handle| Self { handle })
            .ok_or(Error::Engine)
    }

    /// Decodes one window of 16 kHz mono samples and returns the engine's
    /// result JSON.
    pub fn decode_json(&self, samples: &[f32]) -> Result<String, Error> {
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
    fn create(recognizer: &'recognizer Recognizer) -> Result<Self, Error> {
        let handle =
            unsafe { sys::SherpaOnnxCreateOfflineStream(recognizer.handle.as_ptr().cast_const()) };
        NonNull::new(handle.cast_mut())
            .map(|handle| Self { handle, recognizer })
            .ok_or(Error::Engine)
    }

    fn accept_waveform(&self, samples: &[f32]) -> Result<(), Error> {
        let count = i32::try_from(samples.len())
            .map_err(|_| Error::InvalidInput("window too long".into()))?;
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

    fn result_json(&self) -> Result<String, Error> {
        let json: *const c_char = unsafe {
            sys::SherpaOnnxGetOfflineStreamResultAsJson(self.handle.as_ptr().cast_const())
        };
        if json.is_null() {
            return Err(Error::Engine);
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

/// A C configuration with every field unset.
///
/// Invariants: every field is an integer, a float or a pointer, for which
/// all-zero bytes mean "unset".
fn unset_config() -> sys::OfflineRecognizerConfig {
    unsafe { std::mem::zeroed() }
}

/// Creates the engine's recognizer from `config`, or `None` when it refuses.
///
/// # Safety
///
/// Every string pointer in `config` must point to a NUL-terminated string that
/// stays valid for the duration of the call, which copies what it keeps.
unsafe fn create_handle(
    config: &sys::OfflineRecognizerConfig,
) -> Option<NonNull<sys::OfflineRecognizer>> {
    let handle = unsafe { sys::SherpaOnnxCreateOfflineRecognizer(config) };
    NonNull::new(handle.cast_mut())
}

fn path_c_string(path: &Path) -> Result<CString, Error> {
    path.to_str()
        .and_then(|text| CString::new(text).ok())
        .ok_or_else(|| Error::InvalidInput(format!("unusable model path {}", path.display())))
}
