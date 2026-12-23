//! Test support that routes log events from the current thread into memory.

use std::{
    io::{self, Write},
    sync::{Arc, Mutex},
};

use tracing::subscriber::DefaultGuard;

use super::Settings;

#[derive(Clone, Default)]
struct Buffer(Arc<Mutex<Vec<u8>>>);

impl Write for Buffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Log lines written on this thread while the value is alive.
pub(crate) struct Captured {
    buffer: Buffer,
    _guard: DefaultGuard,
}

impl Captured {
    /// Installs the Vox subscriber with `settings` for this thread. Only
    /// callsites first reached on this thread are reliable, because tracing
    /// caches callsite interest process-wide.
    pub(crate) fn start(settings: Settings) -> Self {
        let buffer = Buffer::default();
        let guard = tracing::subscriber::set_default(super::subscriber(settings, buffer.clone()));
        Self {
            buffer,
            _guard: guard,
        }
    }

    /// The lines written so far, without their trailing newlines.
    pub(crate) fn lines(&self) -> Vec<String> {
        let output = String::from_utf8(self.buffer.0.lock().unwrap().clone()).unwrap();
        output.lines().map(str::to_owned).collect()
    }
}
