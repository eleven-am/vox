use std::{env, error::Error, fs::File, time::Duration};

use serde_json::{Value, json};
use tokio::{sync::mpsc, time::timeout};
use vox_rtc_server::{SessionConfig, VoxRtcServerClient};

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let url = args.next().ok_or("Vox HTTP URL is required")?;
    let source = args.next().ok_or("Local browser offer path is required")?;
    let offer: Value = serde_json::from_reader(File::open(source)?)?;
    let client = VoxRtcServerClient::new(url)?;
    let call = timeout(Duration::from_secs(20), exchange(&client, offer)).await;
    client.disconnect().await;
    let report = call??;
    println!("{report}");
    if report["answered"] != true || report["has_sdp"] != true {
        return Err("The existing Rust SDK did not receive an SDP answer".into());
    }
    Ok(())
}

async fn exchange(client: &VoxRtcServerClient, offer: Value) -> Result<Value, Box<dyn Error>> {
    let controlled = client.create_controlled_session().await?;
    let session = controlled.session;
    let (events, mut receive) = mpsc::channel(16);
    let _events = session.on_event(move |event| {
        if matches!(
            event.r#type.as_str(),
            "session.created" | "rtc.answer" | "rtc.signaling_error" | "error"
        ) {
            let _ = events.try_send((event.r#type, event.data));
        }
    });
    session
        .configure(SessionConfig {
            stt_model: Some("parakeet-stt:tdt-0.6b-v3".into()),
            tts_model: Some("kokoro-tts:v1.0".into()),
            voice: Some("af_heart".into()),
            turn_profile: Some("browser_default".into()),
            ..Default::default()
        })
        .await?;
    let mut configured = false;
    let report = loop {
        let Some((kind, data)) = receive.recv().await else {
            return Err("SDK event stream ended".into());
        };
        match kind.as_str() {
            "session.created" if !configured => {
                configured = true;
                session.send_offer(offer.clone(), false, Some(1)).await?;
            }
            "rtc.answer" => {
                break json!({
                    "test":"rust_sdk", "configured":configured, "answered":true,
                    "generation":data.get("generation"),
                    "has_sdp":data.get("answer").and_then(|answer| answer.get("sdp")).and_then(Value::as_str).is_some_and(|sdp| !sdp.is_empty()),
                });
            }
            "rtc.signaling_error" | "error" => {
                break json!({
                    "test":"rust_sdk", "configured":configured, "answered":false,
                    "code":data.get("code"), "message":data.get("message"),
                });
            }
            _ => {}
        }
    };
    session.close_rtc("sdk_diagnostic_finished").await?;
    let _ = session.close().await;
    Ok(report)
}
