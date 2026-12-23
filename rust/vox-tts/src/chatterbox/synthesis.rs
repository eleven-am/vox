//! Chatterbox as a [`Synthesizer`]: request validation, phrase preparation and rendering.

use std::sync::Arc;

use vox_runtime::cuda::reference::{encode_reference_request, validate_reference};

use super::{Chatterbox, ChatterboxPhrase, CHATTERBOX_MODEL, SAMPLE_RATE};
use crate::{
    text::valid_chunk, worker_support::model_error, Capabilities, Error, Pcm, ReferenceVoice,
    Request, Result, Synthesizer, Voice,
};

impl Synthesizer for Chatterbox {
    type Prepared = ChatterboxPhrase;

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            model: CHATTERBOX_MODEL,
            sample_rate: SAMPLE_RATE,
            presets: &[],
            default_voice: None,
            reference_voice: true,
        }
    }

    fn validate(&self, request: &Request) -> Result<()> {
        if request
            .language
            .as_deref()
            .is_some_and(|language| !language.eq_ignore_ascii_case("en"))
        {
            return Err(Error::Unsupported(
                "Chatterbox Turbo supports English text only",
            ));
        }
        if !request.generation.is_valid() {
            return Err(Error::Invalid(
                "Chatterbox accepts max_new_tokens of 1–4096 and repetition_penalty of 0.01–10",
            ));
        }
        let reference = reference_voice(request)?;
        validate_reference(reference.sample_rate, &reference.samples).map_err(|_| {
            Error::Invalid(
                "Chatterbox Turbo requires 1–10 seconds of audible reference audio at 8–48 kHz",
            )
        })
    }

    async fn prepare(&self, text: String, request: Arc<Request>) -> Result<Vec<Self::Prepared>> {
        if !valid_chunk(&text) {
            return Err(Error::Invalid(
                "Chatterbox text piece exceeds its input limit",
            ));
        }
        let reference = reference_voice(&request)?;
        let mut worker = self.worker.lock().await;
        worker.ensure_started().await?;
        self.activity.send_replace(worker.config.idle_deadline());
        Ok(vec![ChatterboxPhrase {
            text,
            speed: request.speed,
            generation: request.generation,
            reference: reference.clone(),
            worker_lease: Arc::clone(&worker.phrase_leases),
        }])
    }

    async fn synthesize(&self, phrase: Self::Prepared) -> Result<Pcm> {
        let _lease = phrase.worker_lease;
        let payload = encode_reference_request(
            phrase.text,
            phrase.speed,
            phrase.reference.sample_rate,
            &phrase.reference.samples,
            phrase.generation,
        )
        .map_err(model_error)?;
        let mut worker = self.worker.try_lock().map_err(|_| Error::Busy)?;
        let result = worker.synthesize(&payload).await;
        self.activity.send_replace(worker.config.idle_deadline());
        result
    }
}

fn reference_voice(request: &Request) -> Result<&ReferenceVoice> {
    match &request.voice {
        Voice::Reference(reference) => Ok(reference),
        _ => Err(Error::Unsupported(
            "Chatterbox Turbo requires a reference voice",
        )),
    }
}
