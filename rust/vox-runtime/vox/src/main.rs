//! The `vox` binary: serves the bundled speech models over HTTP and gRPC,
//! checks model assets, and imports Python Vox voices.

use std::{error::Error, net::SocketAddr, path::Path, process::ExitCode, sync::Arc};

use clap::Parser;
use vox::ChatterboxVoice;
use vox_tts::read_reference_wav;

mod config;

use config::bundle;
use config::{Chatterbox, Cli, Command, Environment, Server};

#[tokio::main]
async fn main() -> ExitCode {
    match run(Cli::parse()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

async fn run(cli: Cli) -> Result<(), Box<dyn Error>> {
    let environment = Environment::of_process();
    vox::logging::init(config::logging(&environment))?;
    match cli.command {
        Command::ImportPythonVoices {
            source,
            destination,
        } => {
            let count = vox::import_python_voices(&source, &destination).await?;
            println!("Imported {count} saved voices.");
            Ok(())
        }
        Command::CheckModels {
            parakeet,
            warmup_wav,
            silero,
            kokoro,
        } => {
            let vox = start_models(
                bundle::stt_config(&parakeet, &warmup_wav, &silero),
                bundle::kokoro_config(&kokoro),
                None,
                None,
            )?;
            println!("Parakeet and {} ready", vox.kokoro().capabilities().model);
            vox.shutdown().await;
            Ok(())
        }
        Command::CheckBundle(args) => {
            args.bundle().check()?;
            println!("Bundle is complete");
            Ok(())
        }
        Command::Serve(args) => serve(Server::read(args, &environment)?).await,
    }
}

async fn serve(settings: Server) -> Result<(), Box<dyn Error>> {
    let http_listener = tokio::net::TcpListener::bind(settings.flags.http).await?;
    let grpc_listener = match settings.flags.grpc {
        Some(address) => Some(tokio::net::TcpListener::bind(address).await?),
        None => None,
    };
    let smart_turn = vox_stt::SmartTurn::load(settings.flags.bundle.smart_turn())?;
    smart_turn.warm().await?;
    let chatterbox = settings.chatterbox.map(chatterbox_voice).transpose()?;
    let mut vox = start_models(
        settings.flags.bundle.stt_config(),
        settings.flags.bundle.kokoro_config(),
        chatterbox,
        settings.voice_directory.as_deref(),
    )?;
    if let Some(directory) = settings.speech_context {
        vox.configure_speech_context(&directory).await?;
    }
    if let Some(bridge) = settings.annotation {
        vox.configure_annotation(bridge.python, bridge.script)
            .await?;
    }
    if settings.trace_interruptions {
        vox.trace_interruptions();
    }
    for name in &settings.flags.preload {
        if let Err(reason) = vox.preload(name) {
            tracing::warn!("Failed to preload {name}: {reason}");
        }
    }
    let vox = Arc::new(vox);
    let rtc = vox::rtc::Rtc::new(vox.clone(), smart_turn.clone(), settings.rtc)?;
    let access = settings.access.discover().await?;
    let announcing = access.clone();
    tokio::spawn(async move { announcing.announce().await });
    let upload_limit = settings.upload_limit;
    let app = vox::http::served_app(
        vox.clone(),
        &rtc,
        access.clone(),
        upload_limit,
        &settings.cors_origins,
    )
    .await?;
    let shutdown = vox::shutdown::Shutdown::new();
    let signals = vox::shutdown::termination_signals()?;
    let grpc = async {
        if let Some(listener) = grpc_listener {
            tracing::info!("Serving gRPC on {}", listener.local_addr()?);
            vox::grpc::serve_with_rtc_upload_limit(
                vox.clone(),
                smart_turn,
                rtc,
                listener,
                access,
                upload_limit,
                shutdown.signal(),
            )
            .await
            .map_err(|error| -> Box<dyn Error> { error })?;
        }
        Ok::<(), Box<dyn Error>>(())
    };
    let http = async {
        tracing::info!("Serving HTTP on {}", http_listener.local_addr()?);
        axum::serve(
            http_listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .with_graceful_shutdown(shutdown.signal().requested())
        .await?;
        Ok::<(), Box<dyn Error>>(())
    };
    let servers = async { tokio::try_join!(grpc, http).map(|_| ()) };
    let result = shutdown
        .run(servers, signals, vox::shutdown::DRAIN_DEADLINE)
        .await
        .unwrap_or(Ok(()));
    vox.shutdown().await;
    tracing::info!("Vox server stopped");
    result
}

/// Chatterbox with its default reference voice read from its WAV file.
fn chatterbox_voice(chatterbox: Chatterbox) -> Result<ChatterboxVoice, vox_tts::Error> {
    let reference = chatterbox
        .reference_wav
        .as_deref()
        .map(read_reference_wav)
        .transpose()?;
    Ok(ChatterboxVoice {
        config: chatterbox.config,
        reference,
    })
}

fn start_models(
    stt: vox_stt::Config,
    tts: vox_tts::KokoroConfig,
    chatterbox: Option<ChatterboxVoice>,
    voices: Option<&Path>,
) -> Result<vox::Vox, Box<dyn Error>> {
    Ok(vox::Vox::start_with_voice_storage(
        stt, tts, chatterbox, voices,
    )?)
}
