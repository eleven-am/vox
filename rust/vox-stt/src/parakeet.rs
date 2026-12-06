use std::{sync::Arc, time::Duration};

use serde::{Deserialize, Serialize};
use tokio::{sync::Mutex, time::timeout};
use vox_runtime::cuda::Worker;

use crate::{Config, Error, Result};

const DECODE_DEADLINE: Duration = Duration::from_secs(20);

#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct Recognition {
    pub text: String,
    pub tokens: Vec<String>,
    pub offsets: Vec<u32>,
}

pub(crate) struct CudaWorker(Arc<Mutex<Option<Worker>>>);

impl CudaWorker {
    pub async fn start(config: &Config) -> Result<Self> {
        let worker = Worker::start(
            &config.cuda_worker,
            vec![
                config.parakeet_directory.clone().into_os_string(),
                config.cuda_warmup_wav.clone().into_os_string(),
                config.cuda_device.to_string().into(),
            ],
        )
        .await
        .map_err(|error| Error::Model(error.to_string()))?;
        Ok(Self(Arc::new(Mutex::new(Some(worker)))))
    }

    pub fn recognize(
        &self,
        audio: Vec<f32>,
    ) -> impl std::future::Future<Output = Result<Recognition>> + Send + 'static {
        let connection = Arc::clone(&self.0);
        async move {
            let samples = audio.len();
            let mut payload = Vec::with_capacity(4 + samples * 4);
            payload.extend((samples as u32).to_le_bytes());
            payload.extend(audio.into_iter().flat_map(f32::to_le_bytes));
            let mut state = connection.lock().await;
            let worker = state.as_mut().ok_or(Error::Closed)?;
            let reply = timeout(DECODE_DEADLINE, worker.request::<Recognition>(&payload)).await;
            let error = match reply {
                Ok(Ok(result)) if valid_result(&result, samples) => return Ok(result),
                Ok(Ok(_)) => Error::Model("CUDA worker sent an invalid transcript reply".into()),
                Ok(Err(error)) => Error::Model(error.to_string()),
                Err(_) => Error::Model("CUDA decode exceeded its deadline".into()),
            };
            if let Some(mut worker) = state.take() {
                worker.stop().await;
            }
            Err(error)
        }
    }
}

fn valid_result(result: &Recognition, samples: usize) -> bool {
    result.tokens.len() == result.offsets.len()
        && result.offsets.windows(2).all(|pair| pair[0] <= pair[1])
        && result
            .offsets
            .last()
            .is_none_or(|last| *last as usize <= samples)
}

#[path = "parakeet_runtime.rs"]
mod runtime;

#[doc(hidden)]
pub use runtime::run_cuda_worker;
