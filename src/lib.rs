//! Priority proxy in front of the local inference server.
//!
//! The backend serves up to `parallelism` requests at once and queues the rest
//! FIFO, so this process is the only scheduler. It keeps at most that many
//! requests in flight and cancels none, except one whose client stopped reading
//! its answer for `client_stall`. Who gets the next
//! free slot depends on the mode (see `schedule`):
//! - priority: the owner first, otherwise a guest once the owner has been idle
//!   for `idle_hold`;
//! - fair: the owner and the guests each get half the slots (the owner gets the
//!   odd one), and a side that has been quiet for `lend_after` lends its unused
//!   share to the other until the next request finishes.
//!
//! Access: only loopback and Tailscale peers are served, and no remote peer may
//! hold more than `max_connections_per_peer` connections (this machine has its
//! own pool). Guests reach only the generation and model-description routes:
//! the backend checks no key, and its other routes show every prompt and answer
//! and control the model. A request acting as the owner must not come from a
//! web page (foreign `Origin`) or under a host name that is not this machine's.

mod config;
mod control;
mod http_util;
mod identity;
mod limits;
mod net;
mod proxy;
mod schedule;
mod sockets;

pub use config::Config;

use std::sync::Arc;

use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::{error, info, warn};

/// Listen (on sockets passed by systemd, or by binding the configured
/// addresses) and serve until SIGINT or SIGTERM. On the signal it stops
/// accepting, lets every open connection finish the request it is on, and
/// returns once they have closed or `drain` has passed. A second signal
/// returns at once.
pub async fn run(config: Config) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    for warning in &config.warnings {
        warn!("config: {warning}");
    }
    let shared = Arc::new(proxy::Shared::new(config));
    if let Err(err) = shared.identity.refresh_self().await {
        warn!(error = %err, "tailscale status unavailable; non-loopback peers stay guests until it recovers");
    }
    shared.spawn_identity_refresh();
    shared.scheduler.spawn_pump();

    let listeners = match sockets::from_systemd()? {
        Some(listeners) => {
            let mut passed = Vec::with_capacity(listeners.len());
            for listener in &listeners {
                passed.push(listener.local_addr()?);
            }
            let mut configured = shared.config.listen.clone();
            configured.sort();
            passed.sort();
            if passed != configured {
                warn!(?passed, ?configured, "the sockets systemd passed differ from `listen` in the config; serving the passed ones");
            }
            info!(count = listeners.len(), "using sockets passed by systemd");
            listeners
        }
        None => bind_all(&shared.config.listen).await?,
    };
    for listener in &listeners {
        info!(addr = %listener.local_addr()?, "listening");
    }
    info!(upstream = %shared.config.upstream_addr, "upstream");

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let mut tasks = Vec::with_capacity(listeners.len());
    for listener in listeners {
        let shared = Arc::clone(&shared);
        let shutdown = shutdown_rx.clone();
        tasks.push(tokio::spawn(async move {
            accept_loop(listener, shared, shutdown).await;
        }));
    }

    wait_for_signal().await;
    let open = open_connections(&shared);
    info!(
        open,
        drain_secs = shared.config.drain.as_secs(),
        "shutting down: no new connections, finishing open ones"
    );
    let _ = shutdown_tx.send(true);
    for task in tasks {
        let _ = task.await;
    }
    drain(&shared).await;
    Ok(())
}

/// Refused connections are logged at most every ten seconds per listener, with a
/// count of the ones in between, so a peer that keeps trying cannot flood the log.
#[derive(Default)]
struct Refusals {
    last: Option<std::time::Instant>,
    quiet: u64,
}

impl Refusals {
    fn note(&mut self, peer: std::net::SocketAddr, why: &'static str) {
        let now = std::time::Instant::now();
        if self
            .last
            .is_some_and(|last| now.duration_since(last) < std::time::Duration::from_secs(10))
        {
            self.quiet += 1;
            return;
        }
        warn!(%peer, also_refused = self.quiet, "connection refused: {why}");
        self.last = Some(now);
        self.quiet = 0;
    }

    fn note_error(&mut self, err: &std::io::Error) {
        let now = std::time::Instant::now();
        if self
            .last
            .is_some_and(|last| now.duration_since(last) < std::time::Duration::from_secs(10))
        {
            self.quiet += 1;
            return;
        }
        warn!(error = %err, also_failed = self.quiet, "accept failed");
        self.last = Some(now);
        self.quiet = 0;
    }
}

fn open_connections(shared: &proxy::Shared) -> usize {
    shared.conns.open()
}

/// Wait for every open connection to close, up to `drain`, or until a second
/// signal. Requests still queued are served by this process meanwhile.
async fn drain(shared: &proxy::Shared) {
    let started = tokio::time::Instant::now();
    let deadline = started + shared.config.drain;
    let second_signal = wait_for_signal();
    tokio::pin!(second_signal);
    loop {
        let open = open_connections(shared);
        if open == 0 {
            info!(waited_ms = started.elapsed().as_millis() as u64, "drained");
            return;
        }
        if tokio::time::Instant::now() >= deadline {
            warn!(open, "drain time is up; closing the remaining connections");
            return;
        }
        tokio::select! {
            _ = &mut second_signal => {
                warn!(open, "second signal; closing the remaining connections now");
                return;
            }
            _ = tokio::time::sleep(std::time::Duration::from_millis(200)) => {}
        }
    }
}

async fn accept_loop(
    listener: TcpListener,
    shared: Arc<proxy::Shared>,
    mut shutdown: watch::Receiver<bool>,
) {
    let mut refusals = Refusals::default();
    loop {
        tokio::select! {
            biased;
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    break;
                }
            }
            accepted = listener.accept() => {
                let (stream, peer) = match accepted {
                    Ok(pair) => pair,
                    Err(err) => {
                        if *shutdown.borrow() {
                            break;
                        }
                        // Out of descriptors or memory: back off instead of
                        // spinning on the same error, and log at most every 10 s.
                        refusals.note_error(&err);
                        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                        continue;
                    }
                };
                let ip = identity::normalize(peer.ip());
                if shared.config.tailnet_only && !identity::in_tailnet_or_loopback(ip) {
                    refusals.note(peer, "not a loopback or tailnet address");
                    drop(stream);
                    continue;
                }
                let permit = match shared.conns.admit(ip, shared.identity.is_this_machine(ip)) {
                    Ok(permit) => permit,
                    Err(why) => {
                        refusals.note(peer, why.as_str());
                        drop(stream);
                        continue;
                    }
                };
                let shared = Arc::clone(&shared);
                let shutdown = shutdown.clone();
                tokio::spawn(async move {
                    let _permit = permit;
                    if let Err(err) = proxy::serve_socket(stream, peer, shared, shutdown).await {
                        tracing::debug!(error = %err, %peer, "connection closed");
                    }
                });
            }
        }
    }
}

async fn bind_all(
    addrs: &[std::net::SocketAddr],
) -> Result<Vec<TcpListener>, Box<dyn std::error::Error + Send + Sync>> {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        match try_bind_all(addrs).await {
            Ok(listeners) => return Ok(listeners),
            Err(err) if tokio::time::Instant::now() < deadline => {
                warn!(error = %err, "bind failed, retrying");
                tokio::time::sleep(std::time::Duration::from_secs(1)).await;
            }
            Err(err) => return Err(err),
        }
    }
}

async fn try_bind_all(
    addrs: &[std::net::SocketAddr],
) -> Result<Vec<TcpListener>, Box<dyn std::error::Error + Send + Sync>> {
    let mut listeners = Vec::with_capacity(addrs.len());
    for addr in addrs {
        match TcpListener::bind(addr).await {
            Ok(listener) => listeners.push(listener),
            Err(err) => {
                error!(%addr, error = %err, "bind failed");
                return Err(format!("bind {addr}: {err}").into());
            }
        }
    }
    Ok(listeners)
}

async fn wait_for_signal() {
    let ctrl_c = tokio::signal::ctrl_c();
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut term = match signal(SignalKind::terminate()) {
            Ok(sig) => sig,
            Err(err) => {
                warn!(error = %err, "no SIGTERM handler");
                let _ = ctrl_c.await;
                return;
            }
        };
        tokio::select! {
            _ = ctrl_c => {}
            _ = term.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = ctrl_c.await;
    }
}
