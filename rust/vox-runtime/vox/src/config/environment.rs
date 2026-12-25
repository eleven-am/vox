//! A snapshot of environment variables that settings are resolved from.

use std::{
    collections::HashMap,
    env::VarError,
    ffi::{OsStr, OsString},
};

/// Environment variables by name.
pub struct Environment(HashMap<OsString, OsString>);

impl Environment {
    /// Captures the environment of this process.
    pub fn of_process() -> Self {
        Self(std::env::vars_os().collect())
    }

    /// An environment holding exactly `variables`.
    #[cfg(test)]
    pub fn from_pairs<'a>(variables: impl IntoIterator<Item = (&'a str, &'a str)>) -> Self {
        Self(
            variables
                .into_iter()
                .map(|(name, value)| (name.into(), value.into()))
                .collect(),
        )
    }

    /// The raw value of `name`, if it is set.
    pub fn os(&self, name: &str) -> Option<&OsStr> {
        self.0.get(OsStr::new(name)).map(OsString::as_os_str)
    }

    /// The value of `name` as text: `Ok(None)` when it is unset, and
    /// [`VarError::NotUnicode`] when it is not valid Unicode.
    pub fn text(&self, name: &str) -> Result<Option<String>, VarError> {
        self.os(name)
            .map(|value| {
                value
                    .to_str()
                    .map(str::to_owned)
                    .ok_or_else(|| VarError::NotUnicode(value.to_owned()))
            })
            .transpose()
    }

    /// The value of `name` when it is set and valid Unicode.
    pub fn unicode(&self, name: &str) -> Option<String> {
        self.text(name).ok().flatten()
    }

    /// Fails naming the first of `retired` that is set to a non-blank value,
    /// with `instead` saying what replaces it.
    pub fn reject_retired(&self, retired: &[&str], instead: &str) -> Result<(), String> {
        match retired.iter().find(|name| {
            self.unicode(name)
                .is_some_and(|value| !value.trim().is_empty())
        }) {
            Some(name) => Err(format!("{name} is retired; {instead}")),
            None => Ok(()),
        }
    }

    /// Whether `name` is set to exactly `1`.
    pub fn flag(&self, name: &str) -> bool {
        self.os(name).is_some_and(|value| value == "1")
    }
}
