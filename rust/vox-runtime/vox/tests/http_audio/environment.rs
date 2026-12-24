//! Required environment of the isolated HTTP audio acceptance.

use std::env;

pub(crate) fn required_env(name: &str) -> String {
    env::var(name).unwrap_or_else(|_| panic!("Set {name} for isolated HTTP audio acceptance"))
}
