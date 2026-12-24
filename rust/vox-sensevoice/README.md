# vox-sensevoice

A safe Rust API over the sherpa-onnx C API for the SenseVoice recognizer, keeping the emotion and audio-event tags that the `sherpa-onnx` wrapper discards. It is the only crate in the Vox workspace allowed `unsafe`: the C API is the only way to reach those tags, and confining it here keeps every other crate under `#![forbid(unsafe_code)]`.

Tests that decode audio need the speech-context models; set `VOX_CONTEXT_MODELS` to a directory holding `speech-context/sense-voice` and `fixtures/`, they are `#[ignore]`d and run with `cargo test -- --include-ignored`, panicking when the variable is unset.
