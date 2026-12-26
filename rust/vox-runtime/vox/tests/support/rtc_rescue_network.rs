//! A loopback UDP relay that drops media and ICE packets during a test outage.

use std::{
    net::{Ipv4Addr, SocketAddr},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};
use tokio::{net::UdpSocket, task::JoinHandle};
use webrtc::peer_connection::RTCIceCandidateInit;

#[derive(Clone, Copy)]
pub(super) enum Side {
    Browser = 0,
    Server = 1,
}

pub(super) struct Network {
    address: SocketAddr,
    endpoints: Arc<Mutex<[Option<SocketAddr>; 2]>>,
    paused: Arc<AtomicBool>,
    task: JoinHandle<()>,
}

impl Network {
    pub(super) async fn start() -> Self {
        let socket = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let address = socket.local_addr().unwrap();
        let endpoints = Arc::new(Mutex::new([None, None]));
        let paused = Arc::new(AtomicBool::new(false));
        let task = tokio::spawn(relay(socket, endpoints.clone(), paused.clone()));
        Self {
            address,
            endpoints,
            paused,
            task,
        }
    }

    pub(super) fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Relaxed);
    }

    pub(super) fn rewrite(&self, side: Side, candidate: &mut RTCIceCandidateInit) {
        candidate.candidate = self.rewrite_candidate(side, &candidate.candidate);
    }

    pub(super) fn rewrite_sdp(&self, side: Side, sdp: &str) -> String {
        sdp.lines()
            .map(|line| {
                if line.starts_with("a=candidate:") {
                    self.rewrite_candidate(side, line)
                } else {
                    line.to_owned()
                }
            })
            .collect::<Vec<_>>()
            .join("\r\n")
            + "\r\n"
    }

    fn rewrite_candidate(&self, side: Side, candidate: &str) -> String {
        let mut fields: Vec<_> = candidate.split_whitespace().map(str::to_owned).collect();
        assert!(
            fields.len() >= 8 && fields[2].eq_ignore_ascii_case("udp"),
            "expected a loopback UDP host candidate"
        );
        let endpoint = SocketAddr::new(fields[4].parse().unwrap(), fields[5].parse().unwrap());
        self.endpoints.lock().unwrap()[side as usize] = Some(endpoint);
        fields[4] = self.address.ip().to_string();
        fields[5] = self.address.port().to_string();
        fields.join(" ")
    }
}

impl Drop for Network {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn relay(
    socket: UdpSocket,
    endpoints: Arc<Mutex<[Option<SocketAddr>; 2]>>,
    paused: Arc<AtomicBool>,
) {
    let mut packet = vec![0; 65_536];
    while let Ok((length, sender)) = socket.recv_from(&mut packet).await {
        if paused.load(Ordering::Relaxed) {
            continue;
        }
        let [browser, server] = *endpoints.lock().unwrap();
        let target = match (browser, server) {
            (Some(browser), Some(server)) if sender == browser => Some(server),
            (Some(browser), Some(server)) if sender == server => Some(browser),
            _ => None,
        };
        if let Some(target) = target {
            let _ = socket.send_to(&packet[..length], target).await;
        }
    }
}
