use clap::Parser;

use super::*;
use crate::config::{Cli, Command};

fn read(args: &[&str], variables: &[(&str, &str)]) -> Result<Server, String> {
    let cli = Cli::try_parse_from(["vox", "serve"].iter().chain(args)).unwrap();
    let Command::Serve(args) = cli.command else {
        unreachable!()
    };
    Server::read(args, &Environment::from_pairs(variables.iter().copied()))
        .map_err(|error| error.to_string())
}

#[test]
fn defaults_serve_locally_without_keys_storage_or_analyzers() {
    let server = read(&[], &[]).unwrap();
    assert_eq!(server.upload_limit, vox::http::DEFAULT_UPLOAD_BYTES);
    assert!(server.api_key.is_none() && server.voice_directory.is_none());
    assert!(server.chatterbox.is_none() && server.annotation.is_none());
    assert!(server.speech_context.is_none() && !server.trace_interruptions);
    assert_eq!(server.cors_origins, "");
}

#[test]
fn exposed_listeners_and_voice_directories_require_an_api_key() {
    assert_eq!(
        read(&["--host", "0.0.0.0"], &[("VOX_API_KEY", "  ")])
            .err()
            .unwrap(),
        "VOX_API_KEY is required for a non-loopback listen address"
    );
    assert_eq!(
        read(&[], &[("VOX_VOICE_DIRECTORY", "/voices")])
            .err()
            .unwrap(),
        "VOX_API_KEY is required for voice storage"
    );
    let server = read(
        &["--host", "0.0.0.0"],
        &[("VOX_API_KEY", " key "), ("VOX_VOICE_DIRECTORY", "/voices")],
    )
    .unwrap();
    assert_eq!(server.api_key.as_deref(), Some("key"));
    assert_eq!(server.voice_directory, Some(PathBuf::from("/voices")));
    assert!(server.chatterbox.is_some());
}

#[test]
fn keyed_servers_store_voices_under_a_created_vox_home() {
    let home = tempfile::tempdir().unwrap();
    let vox_home = home.path().join("vox");
    let server = read(
        &[],
        &[
            ("VOX_API_KEY", "key"),
            ("VOX_HOME", vox_home.to_str().unwrap()),
        ],
    )
    .unwrap();
    assert!(vox_home.is_dir());
    assert_eq!(server.voice_directory, Some(vox_home.join("voices")));
}

#[test]
fn analyzer_bridges_and_chatterbox_settings_are_validated() {
    assert_eq!(
        read(&[], &[("VOX_ANNOTATION_PYTHON", "python")])
            .err()
            .unwrap(),
        "VOX_ANNOTATION_PYTHON and VOX_ANNOTATION_BRIDGE must be configured together"
    );
    assert_eq!(
        read(&[], &[("VOX_SPEECH_CONTEXT_PYTHON", "python")])
            .err()
            .unwrap(),
        "VOX_SPEECH_CONTEXT_BRIDGE is required when speech context is configured"
    );
    assert!(read(&[], &[("VOX_CHATTERBOX_MIN_FREE_VRAM_MIB", "lots")]).is_ok());
    let error = read(
        &[],
        &[
            ("VOX_CHATTERBOX_REFERENCE_WAV", "/voice.wav"),
            ("VOX_CHATTERBOX_MIN_FREE_VRAM_MIB", "lots"),
        ],
    )
    .err()
    .unwrap();
    assert!(error.contains("Chatterbox memory settings must be integers"));
    let server = read(
        &["--ttl", "0"],
        &[
            ("VOX_CHATTERBOX_REFERENCE_WAV", "/voice.wav"),
            ("VOX_CHATTERBOX_MIN_FREE_RAM_MIB", "512"),
        ],
    )
    .unwrap();
    let chatterbox = server.chatterbox.unwrap();
    assert_eq!(chatterbox.config.minimum_free_ram_mib, 512);
    assert_eq!(chatterbox.config.idle_timeout, None);
    assert_eq!(chatterbox.reference_wav, Some(PathBuf::from("/voice.wav")));
}

#[test]
fn upload_limits_and_preloads_come_from_the_environment() {
    let server = read(
        &["--preload", "kokoro"],
        &[
            ("VOX_MAX_UPLOAD_BYTES", "1024"),
            ("VOX_PRELOAD", "parakeet,kokoro"),
        ],
    )
    .unwrap();
    assert_eq!(server.upload_limit, 1024);
    assert_eq!(server.flags.preload, ["kokoro", "parakeet"]);
}

#[test]
fn upload_limits_and_cors_origins_are_checked_before_serving() {
    for value in ["0", "17179869185", "big"] {
        assert_eq!(
            read(&[], &[("VOX_MAX_UPLOAD_BYTES", value)]).err().unwrap(),
            "Invalid VOX_MAX_UPLOAD_BYTES",
            "{value}"
        );
    }
    assert_eq!(
        read(
            &[],
            &[("VOX_CORS_ORIGINS", "https://ok.example,bad\norigin")]
        )
        .err()
        .unwrap(),
        "Invalid VOX_CORS_ORIGINS"
    );
}
