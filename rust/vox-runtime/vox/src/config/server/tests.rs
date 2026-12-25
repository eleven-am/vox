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
fn defaults_serve_locally_without_isis_storage_or_analyzers() {
    let server = read(&[], &[]).unwrap();
    assert_eq!(server.upload_limit, vox::http::DEFAULT_UPLOAD_BYTES);
    assert!(!server.access.may_store_voices() && server.voice_directory.is_none());
    assert!(server.chatterbox.is_none() && server.annotation.is_none());
    assert!(server.speech_context.is_none() && !server.trace_interruptions);
    assert_eq!(server.cors_origins, "");
}

const ISIS: (&str, &str) = ("VOX_ISIS_AUDIENCE", "https://vox.example");

const VOICES: (&str, &str) = ("VOX_VOICE_DIRECTORY", "/voices");
const PROXIES: (&str, &str) = ("VOX_ISIS_TRUSTED_PROXIES", "10.244.0.0/24");

#[test]
fn exposed_listeners_and_voice_directories_require_isis() {
    assert_eq!(
        read(&["--host", "0.0.0.0"], &[("VOX_ISIS_AUDIENCE", "  ")])
            .err()
            .unwrap(),
        "VOX_ISIS_AUDIENCE is required for a non-loopback listen address"
    );
    assert_eq!(
        read(&[], &[("VOX_VOICE_DIRECTORY", "/voices")])
            .err()
            .unwrap(),
        "Voice storage requires ISIS (VOX_ISIS_AUDIENCE)"
    );
    let server = read(
        &["--host", "0.0.0.0"],
        &[ISIS, PROXIES, ("VOX_VOICE_DIRECTORY", "/voices")],
    )
    .unwrap();
    assert!(server.access.may_store_voices());
    assert_eq!(server.voice_directory, Some(PathBuf::from("/voices")));
}

#[test]
fn exposed_listeners_with_isis_must_name_their_trusted_proxies() {
    let missing = "VOX_ISIS_TRUSTED_PROXIES is required for a non-loopback listen address";
    for variables in [vec![ISIS], vec![ISIS, ("VOX_ISIS_TRUSTED_PROXIES", "  ")]] {
        assert_eq!(
            read(&["--host", "0.0.0.0"], &variables).err().unwrap(),
            missing
        );
    }
    for list in [",", " , ,", "10.244.0.0", "nowhere"] {
        let error = read(
            &["--host", "0.0.0.0"],
            &[ISIS, ("VOX_ISIS_TRUSTED_PROXIES", list)],
        )
        .err()
        .unwrap();
        assert!(
            error.starts_with("Invalid VOX_ISIS_TRUSTED_PROXIES: "),
            "{list:?}: {error}"
        );
    }
    assert!(read(&[], &[ISIS, VOICES]).is_ok());
}

#[test]
fn blank_entries_in_the_trusted_proxies_are_ignored() {
    for list in [
        "10.244.0.0/24,",
        " , 10.244.0.0/24",
        "10.244.0.0/24,,fd00::/8",
    ] {
        let variables = [ISIS, ("VOX_ISIS_TRUSTED_PROXIES", list), VOICES];
        assert!(read(&["--host", "0.0.0.0"], &variables).is_ok(), "{list:?}");
    }
}

#[test]
fn the_retired_api_key_is_refused() {
    for host in [&["--host", "0.0.0.0"][..], &[][..]] {
        assert_eq!(
            read(host, &[("VOX_API_KEY", "key")]).err().unwrap(),
            "VOX_API_KEY is retired; set VOX_ISIS_AUDIENCE to require ISIS identities"
        );
    }
    assert_eq!(
        read(&[], &[ISIS, ("VOX_API_KEY", "key")]).err().unwrap(),
        "VOX_API_KEY is retired; remove it, since VOX_ISIS_AUDIENCE already requires ISIS identities"
    );
    assert!(read(&[], &[("VOX_API_KEY", " ")]).is_ok());
}

#[test]
fn isis_settings_are_checked_before_serving() {
    assert_eq!(
        read(&[], &[("VOX_ISIS_ISSUER", "https://isis.example")])
            .err()
            .unwrap(),
        "VOX_ISIS_ISSUER and VOX_ISIS_TRUSTED_PROXIES need VOX_ISIS_AUDIENCE"
    );
    let server = read(
        &[],
        &[
            ISIS,
            ("VOX_ISIS_TRUSTED_PROXIES", "10.244.0.0/24, fd00::/8"),
            ("VOX_VOICE_DIRECTORY", "/voices"),
        ],
    )
    .unwrap();
    assert!(server.access.may_store_voices());
}

#[test]
fn isis_construction_errors_name_the_setting_to_fix() {
    let error = read(&[], &[("VOX_ISIS_AUDIENCE", "vox.example")])
        .err()
        .unwrap();
    assert!(error.starts_with("Invalid VOX_ISIS_AUDIENCE: "), "{error}");
    let error = read(&[], &[ISIS, ("VOX_ISIS_ISSUER", "not a url")])
        .err()
        .unwrap();
    assert!(error.starts_with("Invalid VOX_ISIS_ISSUER: "), "{error}");
    let error = read(&[], &[ISIS, ("VOX_CORS_ORIGINS", "*")]).err().unwrap();
    assert!(
        error.starts_with("Invalid VOX_CORS_ORIGINS for ISIS sessions: "),
        "{error}"
    );
    assert!(read(
        &[],
        &[
            ISIS,
            VOICES,
            (
                "VOX_CORS_ORIGINS",
                "https://app.example, https://b.example/"
            )
        ]
    )
    .is_ok());
}

#[test]
fn a_voice_directory_enables_chatterbox() {
    let server = read(&[], &[ISIS, ("VOX_VOICE_DIRECTORY", "/voices")]).unwrap();
    assert!(server.chatterbox.is_some());
}

#[test]
fn isis_servers_store_voices_under_a_created_vox_home() {
    let home = tempfile::tempdir().unwrap();
    let vox_home = home.path().join("vox");
    let server = read(&[], &[ISIS, ("VOX_HOME", vox_home.to_str().unwrap())]).unwrap();
    assert!(vox_home.is_dir());
    assert_eq!(server.voice_directory, Some(vox_home.join("voices")));
}

#[test]
fn annotation_bridge_and_chatterbox_settings_are_validated() {
    assert_eq!(
        read(&[], &[("VOX_ANNOTATION_PYTHON", "python")])
            .err()
            .unwrap(),
        "VOX_ANNOTATION_PYTHON and VOX_ANNOTATION_BRIDGE must be configured together"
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

fn models_with_default_voice() -> tempfile::TempDir {
    let models = tempfile::tempdir().unwrap();
    std::fs::create_dir(models.path().join("chatterbox")).unwrap();
    std::fs::write(models.path().join("chatterbox/default-voice.wav"), b"wav").unwrap();
    models
}

#[test]
fn bundled_default_voice_is_the_reference_unless_the_environment_names_one() {
    let models = models_with_default_voice();
    let flags = ["--models", models.path().to_str().unwrap()];
    let bundled = models.path().join("chatterbox/default-voice.wav");
    let chatterbox = read(&flags, &[]).unwrap().chatterbox.unwrap();
    assert_eq!(chatterbox.reference_wav, Some(bundled));
    let chatterbox = read(&flags, &[("VOX_CHATTERBOX_REFERENCE_WAV", "/voice.wav")])
        .unwrap()
        .chatterbox
        .unwrap();
    assert_eq!(chatterbox.reference_wav, Some(PathBuf::from("/voice.wav")));
}

#[test]
fn chatterbox_stays_off_without_a_reference_or_a_bundled_default_voice() {
    let models = tempfile::tempdir().unwrap();
    let flags = ["--models", models.path().to_str().unwrap()];
    assert!(read(&flags, &[]).unwrap().chatterbox.is_none());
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

#[test]
fn speech_context_is_off_until_the_models_directory_holds_a_speech_context_directory() {
    let models = tempfile::tempdir().unwrap();
    let flags = ["--models", models.path().to_str().unwrap()];
    assert!(read(&flags, &[]).unwrap().speech_context.is_none());
    let directory = models.path().join("speech-context");
    std::fs::create_dir(&directory).unwrap();
    assert_eq!(read(&flags, &[]).unwrap().speech_context, Some(directory));
}

#[test]
fn a_speech_context_entry_that_is_not_a_directory_is_a_startup_error() {
    let models = tempfile::tempdir().unwrap();
    let entry = models.path().join("speech-context");
    std::fs::write(&entry, b"not a directory").unwrap();

    let error = read(&["--models", models.path().to_str().unwrap()], &[])
        .err()
        .unwrap();

    assert_eq!(error, format!("{} is not a directory", entry.display()));
}

#[test]
fn an_unreadable_speech_context_entry_is_a_startup_error() {
    let models = tempfile::tempdir().unwrap();
    let blocked = models.path().join("speech-context");
    std::os::unix::fs::symlink(&blocked, &blocked).unwrap();

    let error = read(&["--models", models.path().to_str().unwrap()], &[])
        .err()
        .unwrap();

    assert!(error.starts_with(&blocked.display().to_string()), "{error}");
}
