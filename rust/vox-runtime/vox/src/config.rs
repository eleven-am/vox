//! Configuration of the `vox` binary: its command line and the process
//! environment. Apart from test fixtures, this is the only module that reads
//! environment variables; everything else receives the typed settings
//! resolved here.

mod cli;
mod environment;
mod rtc;
mod server;

use std::io::{self, IsTerminal};

pub use cli::{Cli, Command};
pub use environment::Environment;
pub use server::{Chatterbox, Server};

/// The log level and format from `VOX_LOG_LEVEL` and `VOX_LOG_FORMAT`, with
/// `auto` resolved against whether stdout is a terminal. Unset or non-Unicode
/// values take the defaults.
pub fn logging(environment: &Environment) -> vox::logging::Settings {
    vox::logging::Settings::parse(
        environment.unicode("VOX_LOG_LEVEL").as_deref(),
        environment.unicode("VOX_LOG_FORMAT").as_deref(),
        io::stdout().is_terminal(),
    )
}
