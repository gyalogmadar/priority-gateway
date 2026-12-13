//! HTTP/1.1 reverse proxy.
//!
//! GPU-backed calls wait for a scheduler slot. Cheap reads (`/health`, `/v1/models`,
//! `/slots`, `/metrics`) go around the slots so a health poll cannot take the owner's
//! place in line. Response bytes are forwarded as they arrive.
//!
//! Loopback clients also get `GET /gateway/status`, and `GET`/`POST /gateway/mode`
//! to read or switch the scheduling mode while running.

use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::os::fd::AsRawFd;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::header::{CONNECTION, CONTENT_LENGTH, CONTENT_TYPE, HOST, ORIGIN, RETRY_AFTER};
use http::{HeaderMap, HeaderValue, Method, Request, Response, StatusCode, Uri};
use http_body::Frame;
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::{Body, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use pin_project_lite::pin_project;
use tokio::net::TcpStream;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tracing::{debug, info, warn};

use crate::config::Config;
use crate::http_util::{
    authority_name, cap_output_tokens, content_length, guest_may_use, has_body, is_bypassed,
    is_safe_origin_form, origin_name, peer_forwarded_for, set_content_length,
    strip_request_headers, strip_response_headers,
};
use crate::identity::Identity;
use crate::limits::ConnLimits;
use crate::net::{self, ConnWatch};
use crate::schedule::{AdmitError, Mode, Permit, Role, Scheduler};

const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(20);
const BODY_READ_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_HEADER_BUF: usize = 128 * 1024;
const BYPASS_LIMIT: usize = 16;
/// How long a diagnostics read (bypass path) may wait for the upstream's
/// headers. They answer at once; a stalled one must not keep a bypass permit
/// for the generation timeout.
const BYPASS_HEADERS_TIMEOUT: Duration = Duration::from_secs(15);
const RETRY_AFTER_SECS: &str = "60";
const MODE_BODY_LIMIT: usize = 1024;

pub struct Stats {
    admitted_owner: AtomicU64,
    admitted_guest: AtomicU64,
    rejected_full: AtomicU64,
    upstream_errors: AtomicU64,
    refused_guest_route: AtomicU64,
    refused_web_page: AtomicU64,
    guest_output_capped: AtomicU64,
    bypass_busy: AtomicU64,
    /// Milliseconds after `started` of the last "bypass busy" warning.
    bypass_busy_warned_ms: AtomicU64,
    started: Instant,
    log_window_ms: AtomicU64,
    log_used: AtomicU64,
    log_suppressed: AtomicU64,
    /// Diagnostics reads by remote peers, per (peer, path): which upstream
    /// diagnostics guests actually use (these reads are not logged). Bounded by
    /// the tailnet peers times the bypass paths.
    remote_reads: std::sync::Mutex<std::collections::BTreeMap<(IpAddr, &'static str), u64>>,
}

/// Peer-triggered refusal lines: at most LOG_BURST per LOG_WINDOW_MS. A peer that
/// repeats a refused request must not flood the journal: journald would then
/// drop this unit's lines, the owner's and the guest watchdog's evidence too.
const LOG_BURST: u64 = 20;
/// Peer and path pairs counted in `remote_diagnostics_reads`; more are not added.
const REMOTE_READS_MAX: usize = 256;
const LOG_WINDOW_MS: u64 = 10_000;

impl Stats {
    /// Whether a refusal line may be written now; if so, how many were
    /// suppressed since the last one written.
    fn log_ok(&self) -> Option<u64> {
        let now = self.started.elapsed().as_millis() as u64;
        let start = self.log_window_ms.load(Ordering::Relaxed);
        if now.saturating_sub(start) >= LOG_WINDOW_MS
            && self
                .log_window_ms
                .compare_exchange(start, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            self.log_used.store(0, Ordering::Relaxed);
        }
        if self.log_used.fetch_add(1, Ordering::Relaxed) < LOG_BURST {
            Some(self.log_suppressed.swap(0, Ordering::Relaxed))
        } else {
            self.log_suppressed.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

impl Stats {
    fn new() -> Self {
        Self {
            admitted_owner: AtomicU64::new(0),
            admitted_guest: AtomicU64::new(0),
            rejected_full: AtomicU64::new(0),
            upstream_errors: AtomicU64::new(0),
            refused_guest_route: AtomicU64::new(0),
            refused_web_page: AtomicU64::new(0),
            guest_output_capped: AtomicU64::new(0),
            bypass_busy: AtomicU64::new(0),
            bypass_busy_warned_ms: AtomicU64::new(0),
            started: Instant::now(),
            log_window_ms: AtomicU64::new(0),
            log_used: AtomicU64::new(0),
            log_suppressed: AtomicU64::new(0),
            remote_reads: std::sync::Mutex::new(std::collections::BTreeMap::new()),
        }
    }
}

pub struct Shared {
    pub config: Config,
    pub scheduler: Scheduler,
    pub identity: Identity,
    pub conns: ConnLimits,
    /// Extra names this machine answers to in `Host`: its system host name.
    host_names: Vec<String>,
    /// Diagnostics permits: one pool for this machine (the owner's local tools)
    /// and one for remote peers, so a guest cannot use up the local ones.
    bypass: Arc<Semaphore>,
    bypass_local: Arc<Semaphore>,
    stats: Stats,
    /// Needed to switch the mode (see `control`); None disables switching.
    control_token: Option<String>,
}

impl Shared {
    pub fn new(config: Config) -> Self {
        let identity = Identity::tailscale(
            config.tailscale_socket.clone(),
            config.owner_logins.clone(),
            config.owner_node_names.clone(),
            config.guest_node_names.clone(),
        );
        let mut shared = Self::with_identity(config, identity);
        shared.control_token = match crate::control::create() {
            Ok((token, path)) => {
                info!(path = %path.display(), "control token written");
                Some(token)
            }
            Err(err) => {
                warn!(error = %err, "no control token: switching the mode over HTTP is disabled");
                None
            }
        };
        shared
    }

    fn with_identity(config: Config, identity: Identity) -> Self {
        let scheduler = Scheduler::new(
            config.owner_queue_limit,
            config.guest_queue_limit,
            config.idle_hold,
            config.lend_after,
            config.parallelism,
            config.mode,
        );
        let conns = ConnLimits::new(config.max_connections, config.max_connections_per_peer);
        let host_names = std::fs::read_to_string("/proc/sys/kernel/hostname")
            .ok()
            .and_then(|name| authority_name(name.trim()))
            .into_iter()
            .collect();
        Self {
            config,
            scheduler,
            identity,
            conns,
            host_names,
            bypass: Arc::new(Semaphore::new(BYPASS_LIMIT)),
            bypass_local: Arc::new(Semaphore::new(BYPASS_LIMIT)),
            stats: Stats::new(),
            control_token: cfg!(test).then(|| "test-token".to_string()),
        }
    }

    pub fn spawn_identity_refresh(&self) {
        self.identity.clone().spawn_refresh();
    }
}

/// Serve one client connection. When `shutdown` turns true the connection is
/// closed gracefully: a request in progress (queued, uploading or streaming)
/// finishes, and the connection closes instead of waiting for another.
pub async fn serve_socket(
    stream: TcpStream,
    peer: SocketAddr,
    shared: Arc<Shared>,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let (stream, monitor) = net::prepare_accepted(stream)?;
    let watch = ConnWatch::new();
    watch.arm(monitor.try_clone()?);
    let watcher = tokio::spawn(net::watch_peer(monitor, Arc::clone(&watch)));
    let service = {
        let shared = Arc::clone(&shared);
        let watch = Arc::clone(&watch);
        service_fn(move |request| {
            let shared = Arc::clone(&shared);
            let watch = Arc::clone(&watch);
            async move {
                Ok::<_, std::convert::Infallible>(handle(request, peer.ip(), shared, watch).await)
            }
        })
    };
    let io = TokioIo::new(stream);
    let connection = http1::Builder::new()
        .timer(TokioTimer::new())
        .header_read_timeout(HEADER_READ_TIMEOUT)
        .max_buf_size(MAX_HEADER_BUF)
        .keep_alive(true)
        .serve_connection(io, service);
    tokio::pin!(connection);
    let mut draining = false;
    let result = loop {
        if !draining && *shutdown.borrow_and_update() {
            draining = true;
            connection.as_mut().graceful_shutdown();
        }
        tokio::select! {
            result = connection.as_mut() => break result,
            changed = shutdown.changed(), if !draining => {
                if changed.is_err() {
                    draining = true;
                    connection.as_mut().graceful_shutdown();
                }
            }
        }
    };
    watch.close();
    watcher.abort();
    result.map_err(Into::into)
}

async fn handle(
    request: Request<Incoming>,
    peer: IpAddr,
    shared: Arc<Shared>,
    watch: Arc<ConnWatch>,
) -> Response<GwBody> {
    let method = request.method().clone();
    if method == Method::CONNECT || method == Method::TRACE {
        return json_error(StatusCode::METHOD_NOT_ALLOWED, "method not allowed", true);
    }
    let uri = request.uri().clone();
    if !is_safe_origin_form(&uri) {
        return json_error(StatusCode::BAD_REQUEST, "bad request target", true);
    }
    let path = uri.path();
    if path == "/gateway/status" {
        if method == Method::GET && peer_is_local(peer) && host_is_local(request.headers()) {
            return status_response(&shared);
        }
        return json_error(StatusCode::NOT_FOUND, "not found", true);
    }
    if path == "/gateway/mode" {
        if !peer_is_local(peer) || !host_is_local(request.headers()) {
            return json_error(StatusCode::NOT_FOUND, "not found", true);
        }
        return mode_request(request, peer, &shared, &watch).await;
    }

    let this_machine = shared.identity.is_this_machine(peer);
    if this_machine {
        if let Some(response) = refuse_web_page(&request, peer, &shared) {
            return response;
        }
    }

    if is_bypassed(&method, path) {
        if has_body(request.headers()) {
            return json_error(StatusCode::BAD_REQUEST, "this request takes no body", true);
        }
        return proxy_now(request, peer, &shared, &watch).await;
    }

    if let Some(response) = reject_declared_length(request.headers(), shared.config.body_limit) {
        if let Some(suppressed) = shared.stats.log_ok() {
            info!(suppressed, %peer, path = %log_path(path), status = response.status().as_u16(), "rejected: declared body length");
        }
        return response;
    }

    let role = shared.identity.classify(peer).await;
    match role {
        Role::Guest if !guest_may_use(&method, path) => {
            shared
                .stats
                .refused_guest_route
                .fetch_add(1, Ordering::Relaxed);
            if let Some(suppressed) = shared.stats.log_ok() {
                info!(suppressed, %peer, role = role.as_str(), method = %method, path = %log_path(path), "refused: route not open to guests");
            }
            return json_error(StatusCode::NOT_FOUND, "not found", true);
        }
        Role::Owner if !this_machine => {
            if let Some(response) = refuse_web_page(&request, peer, &shared) {
                return response;
            }
        }
        _ => {}
    }
    let reservation = match shared.scheduler.try_reserve(role) {
        Ok(reservation) => reservation,
        Err(_) => {
            shared.stats.rejected_full.fetch_add(1, Ordering::Relaxed);
            if let Some(suppressed) = shared.stats.log_ok() {
                warn!(suppressed, %peer, role = role.as_str(), path = %log_path(path), "queue full");
            }
            return json_error(StatusCode::TOO_MANY_REQUESTS, "gateway queue full", true);
        }
    };

    let (parts, incoming) = request.into_parts();
    let body = match read_body(incoming, shared.config.body_limit, &watch).await {
        Ok(body) => body,
        Err(err) => {
            if let Some(suppressed) = shared.stats.log_ok() {
                info!(suppressed, %peer, role = role.as_str(), path = %log_path(parts.uri.path()), reason = ?err, "rejected: request body");
            }
            return body_error(err);
        }
    };
    let cap = shared.config.guest_max_output_tokens;
    let body = match (role, &parts.method) {
        (Role::Guest, &Method::POST) if cap > 0 => {
            match cap_output_tokens(parts.uri.path(), &body, cap) {
                Some(capped) => {
                    shared
                        .stats
                        .guest_output_capped
                        .fetch_add(1, Ordering::Relaxed);
                    debug!(%peer, path = %log_path(parts.uri.path()), cap, "guest output limit set");
                    Bytes::from(capped)
                }
                None => body,
            }
        }
        _ => body,
    };

    let queued_at = Instant::now();
    let permit = match reservation.admit(&watch).await {
        Ok(permit) => permit,
        Err(AdmitError::ClientClosed | AdmitError::Cancelled) => {
            let waited_ms = queued_at.elapsed().as_millis() as u64;
            if let Some(suppressed) = shared.stats.log_ok() {
                info!(suppressed, %peer, role = role.as_str(), waited_ms, "client left the queue");
            }
            return json_error(StatusCode::BAD_REQUEST, "client closed", true);
        }
    };
    if watch.is_closed() {
        if let Some(suppressed) = shared.stats.log_ok() {
            info!(suppressed, %peer, role = role.as_str(), "client left as its slot came free");
        }
        permit.give_back_unused();
        return json_error(StatusCode::BAD_REQUEST, "client closed", true);
    }

    match role {
        Role::Owner => shared.stats.admitted_owner.fetch_add(1, Ordering::Relaxed),
        Role::Guest => shared.stats.admitted_guest.fetch_add(1, Ordering::Relaxed),
    };
    let waited_ms = queued_at.elapsed().as_millis() as u64;
    info!(%peer, role = role.as_str(), path = %log_path(parts.uri.path()), waited_ms, "admitted");

    proxy_buffered(
        &shared,
        peer,
        parts.method,
        &parts.uri,
        parts.headers,
        body,
        &watch,
        Some(permit),
    )
    .await
}

async fn proxy_now(
    request: Request<Incoming>,
    peer: IpAddr,
    shared: &Arc<Shared>,
    watch: &Arc<ConnWatch>,
) -> Response<GwBody> {
    if let Some(response) = reject_declared_length(request.headers(), shared.config.body_limit) {
        return response;
    }
    let this_machine = shared.identity.is_this_machine(peer);
    if !this_machine {
        let path: &'static str = match request.uri().path() {
            "/health" => "/health",
            "/healthz" => "/healthz",
            "/metrics" => "/metrics",
            "/slots" => "/slots",
            "/props" => "/props",
            "/v1/models" => "/v1/models",
            _ => "/v1/models/*",
        };
        let mut reads = shared
            .stats
            .remote_reads
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        if let Some(count) = reads.get_mut(&(peer, path)) {
            *count += 1;
        } else if reads.len() < REMOTE_READS_MAX {
            reads.insert((peer, path), 1);
        }
    }
    let pool = if this_machine {
        &shared.bypass_local
    } else {
        &shared.bypass
    };
    let bypass = match pool.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            let stats = &shared.stats;
            let busy = stats.bypass_busy.fetch_add(1, Ordering::Relaxed) + 1;
            // At most one line every 10 s: a peer that keeps trying must not
            // flood the journal (and journald's rate limit with it).
            let now_ms = stats.started.elapsed().as_millis() as u64;
            let last = stats.bypass_busy_warned_ms.load(Ordering::Relaxed);
            if (last == 0 || now_ms.saturating_sub(last) >= 10_000)
                && stats
                    .bypass_busy_warned_ms
                    .compare_exchange(last, now_ms.max(1), Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
            {
                warn!(%peer, path = %log_path(request.uri().path()), busy_total = busy, "bypass busy: diagnostics permits all taken");
            }
            return json_error(StatusCode::SERVICE_UNAVAILABLE, "gateway is busy", true);
        }
    };
    let (parts, incoming) = request.into_parts();
    let body = match read_body(incoming, shared.config.body_limit, watch).await {
        Ok(body) => body,
        Err(BodyRead::TooLarge) => {
            return json_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request body exceeds gateway limit",
                true,
            )
        }
        Err(BodyRead::Timeout) => {
            return json_error(StatusCode::REQUEST_TIMEOUT, "request body timed out", true)
        }
        Err(BodyRead::Closed | BodyRead::Bad) => {
            return json_error(StatusCode::BAD_REQUEST, "bad request body", true)
        }
    };
    proxy_buffered(
        shared,
        peer,
        parts.method,
        &parts.uri,
        parts.headers,
        body,
        watch,
        None,
    )
    .await
    .hold_bypass(bypass)
}

#[allow(clippy::too_many_arguments)]
async fn proxy_buffered(
    shared: &Shared,
    peer: IpAddr,
    method: Method,
    uri: &Uri,
    headers: http::HeaderMap,
    body: Bytes,
    watch: &Arc<ConnWatch>,
    permit: Option<Permit>,
) -> Response<GwBody> {
    let role = permit.as_ref().map(Permit::role);
    let path = uri.path().to_string();
    let upstream = build_upstream_request(shared, peer, method, uri, headers, body);
    let upstream = match upstream {
        Ok(upstream) => upstream,
        Err(_) => {
            shared.stats.upstream_errors.fetch_add(1, Ordering::Relaxed);
            return json_error(StatusCode::BAD_REQUEST, "bad request", true);
        }
    };

    let dial = dial_upstream(
        shared.config.upstream_addr,
        shared.config.upstream_connect_timeout,
    )
    .await;
    let (stream, killer) = match dial {
        Ok(pair) => pair,
        Err(err) => {
            shared.stats.upstream_errors.fetch_add(1, Ordering::Relaxed);
            warn!(%peer, error = %err, "upstream connect failed");
            return json_error(StatusCode::BAD_GATEWAY, "upstream unavailable", false);
        }
    };

    let io = TokioIo::new(stream);
    let handshake = hyper::client::conn::http1::handshake::<_, Full<Bytes>>(io).await;
    let (mut sender, connection) = match handshake {
        Ok(pair) => pair,
        Err(err) => {
            shared.stats.upstream_errors.fetch_add(1, Ordering::Relaxed);
            warn!(%peer, error = %err, "upstream handshake failed");
            let _ = killer.shutdown(std::net::Shutdown::Both);
            return json_error(StatusCode::BAD_GATEWAY, "upstream unavailable", false);
        }
    };
    let connection_task = tokio::spawn(async move {
        if let Err(err) = connection.await {
            debug!(error = %err, "upstream connection ended");
        }
    });

    let headers_timeout = match permit {
        Some(_) => shared.config.upstream_headers_timeout,
        None => shared
            .config
            .upstream_headers_timeout
            .min(BYPASS_HEADERS_TIMEOUT),
    };
    let headers_wait = tokio::time::timeout(headers_timeout, sender.send_request(upstream));
    let response = tokio::select! {
        biased;
        _ = watch.until_closed() => {
            let _ = killer.shutdown(std::net::Shutdown::Both);
            connection_task.abort();
            debug!(%peer, "client closed while waiting for upstream headers");
            return json_error(StatusCode::BAD_REQUEST, "client closed", true);
        }
        response = headers_wait => response,
    };
    let response = match response {
        Ok(Ok(response)) => response,
        Ok(Err(err)) => {
            shared.stats.upstream_errors.fetch_add(1, Ordering::Relaxed);
            warn!(%peer, error = %err, "upstream request failed");
            let _ = killer.shutdown(std::net::Shutdown::Both);
            connection_task.abort();
            return json_error(StatusCode::BAD_GATEWAY, "upstream unavailable", false);
        }
        Err(_) => {
            shared.stats.upstream_errors.fetch_add(1, Ordering::Relaxed);
            warn!(%peer, "upstream headers timed out");
            let _ = killer.shutdown(std::net::Shutdown::Both);
            connection_task.abort();
            return json_error(StatusCode::GATEWAY_TIMEOUT, "upstream timeout", true);
        }
    };

    let status = response.status().as_u16();
    let (mut parts, incoming) = response.into_parts();
    strip_response_headers(&mut parts.headers);
    let progress = Progress::new();
    let watchdog = tokio::spawn(response_watchdog(
        Arc::clone(watch),
        Arc::clone(&progress),
        shared.config.client_stall,
        shared.config.upstream_total_timeout,
        peer,
        role,
        path.clone(),
    ));
    let body = DeadlineBody {
        inner: incoming,
        guard: StreamGuard {
            watchdog: Some(watchdog),
            connection: Some(connection_task),
            killer: Some(killer),
            permit,
            bypass: None,
            peer,
            role,
            path,
            status,
            started: Instant::now(),
            clean: false,
            stop: None,
            logged: false,
        },
        watch: Arc::clone(watch),
        idle: shared.config.upstream_idle_timeout,
        idle_sleep: Box::pin(tokio::time::sleep(shared.config.upstream_idle_timeout)),
        total_deadline: Instant::now() + shared.config.upstream_total_timeout,
        progress,
    };
    let mut response = Response::new(GwBody {
        kind: GwKind::Stream { inner: body },
    });
    *response.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY);
    *response.headers_mut() = parts.headers;
    let _ = sender;
    response
}

fn build_upstream_request(
    shared: &Shared,
    peer: IpAddr,
    method: Method,
    uri: &Uri,
    mut headers: http::HeaderMap,
    body: Bytes,
) -> Result<Request<Full<Bytes>>, ()> {
    strip_request_headers(&mut headers);
    headers.insert(HOST, shared.config.upstream_authority.clone());
    headers.insert("x-forwarded-for", peer_forwarded_for(peer));
    headers.insert(CONNECTION, HeaderValue::from_static("close"));
    set_content_length(&mut headers, body.len());
    let path = uri
        .path_and_query()
        .map(|path| path.as_str())
        .unwrap_or("/");
    let mut request = Request::builder()
        .method(method)
        .uri(path)
        .body(Full::new(body))
        .map_err(|_| ())?;
    *request.headers_mut() = headers;
    Ok(request)
}

async fn dial_upstream(
    addr: SocketAddr,
    timeout: Duration,
) -> Result<(TcpStream, std::net::TcpStream), String> {
    let stream = tokio::time::timeout(timeout, TcpStream::connect(addr))
        .await
        .map_err(|_| format!("timed out connecting to {addr}"))?
        .map_err(|err| format!("connect {addr}: {err}"))?;
    stream.set_nodelay(true).map_err(|err| err.to_string())?;
    let std_stream = stream.into_std().map_err(|err| err.to_string())?;
    std_stream
        .set_nonblocking(true)
        .map_err(|err| err.to_string())?;
    net::set_keepalive(std_stream.as_raw_fd()).map_err(|err| err.to_string())?;
    let killer = std_stream.try_clone().map_err(|err| err.to_string())?;
    let stream = TcpStream::from_std(std_stream).map_err(|err| err.to_string())?;
    Ok((stream, killer))
}

#[derive(Debug)]
enum BodyRead {
    TooLarge,
    Timeout,
    Closed,
    Bad,
}

fn body_error(err: BodyRead) -> Response<GwBody> {
    match err {
        BodyRead::TooLarge => json_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "request body exceeds gateway limit",
            true,
        ),
        BodyRead::Timeout => {
            json_error(StatusCode::REQUEST_TIMEOUT, "request body timed out", true)
        }
        BodyRead::Closed | BodyRead::Bad => {
            json_error(StatusCode::BAD_REQUEST, "bad request body", true)
        }
    }
}

async fn read_body(body: Incoming, limit: usize, watch: &ConnWatch) -> Result<Bytes, BodyRead> {
    let collect = Limited::new(body, limit).collect();
    let result = tokio::select! {
        biased;
        _ = watch.until_closed() => return Err(BodyRead::Closed),
        result = tokio::time::timeout(BODY_READ_TIMEOUT, collect) => result,
    };
    match result {
        Err(_) => Err(BodyRead::Timeout),
        Ok(Err(err)) => map_body_error(&err),
        Ok(Ok(collected)) => Ok(collected.to_bytes()),
    }
}

fn map_body_error(err: &impl std::fmt::Display) -> Result<Bytes, BodyRead> {
    let text = err.to_string().to_ascii_lowercase();
    if text.contains("length limit") || text.contains("too large") {
        Err(BodyRead::TooLarge)
    } else if text.contains("incomplete") || text.contains("closed") || text.contains("reset") {
        Err(BodyRead::Closed)
    } else {
        Err(BodyRead::Bad)
    }
}

fn reject_declared_length(headers: &http::HeaderMap, limit: usize) -> Option<Response<GwBody>> {
    match content_length(headers) {
        Err(()) => Some(json_error(
            StatusCode::BAD_REQUEST,
            "bad content-length",
            true,
        )),
        Ok(Some(length)) if length > limit as u64 => Some(json_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "request body exceeds gateway limit",
            true,
        )),
        Ok(_) => None,
    }
}

/// The control endpoints answer only requests addressed to a loopback name, so a
/// web page that rebinds its own hostname to 127.0.0.1 cannot read them.
fn host_is_local(headers: &HeaderMap) -> bool {
    let Some(host) = headers.get(HOST).and_then(|value| value.to_str().ok()) else {
        return false;
    };
    let name = if let Some(rest) = host.strip_prefix('[') {
        match rest.split_once(']') {
            Some((inside, _)) => inside,
            None => return false,
        }
    } else {
        host.rsplit_once(':').map_or(host, |(name, _)| name)
    };
    name.eq_ignore_ascii_case("localhost") || name.parse::<IpAddr>().is_ok_and(peer_is_local)
}

/// Refuse what looks like a web page acting as the owner: an `Origin` that is
/// not this machine, or a `Host` that does not name it (a page whose DNS name
/// was rebound to this machine still sends its own name). Programs send no
/// `Origin` and a `Host` naming this machine. The backend refuses foreign
/// origins on its /v1 POSTs too, but only after this gateway gave the request a
/// slot, and on no other path.
fn refuse_web_page(
    request: &Request<Incoming>,
    peer: IpAddr,
    shared: &Shared,
) -> Option<Response<GwBody>> {
    let names_us = |name: &str| {
        shared.identity.names_this_machine(name)
            || shared.host_names.iter().any(|ours| ours == name)
    };
    let headers = request.headers();
    let mut hosts = headers.get_all(HOST).iter();
    let host_ok = match (hosts.next(), hosts.next()) {
        (None, _) => true,
        (Some(host), None) => host
            .to_str()
            .ok()
            .and_then(authority_name)
            .is_some_and(|name| names_us(&name)),
        (Some(_), Some(_)) => false,
    };
    let origin_ok = headers.get_all(ORIGIN).iter().all(|origin| {
        match origin.to_str().map_err(|_| ()).and_then(origin_name) {
            Ok(None) => true,
            Ok(Some(name)) => names_us(&name),
            Err(()) => false,
        }
    });
    if host_ok && origin_ok {
        return None;
    }
    shared
        .stats
        .refused_web_page
        .fetch_add(1, Ordering::Relaxed);
    let check = if host_ok { "origin" } else { "host" };
    if let Some(suppressed) = shared.stats.log_ok() {
        warn!(suppressed, %peer, path = %log_path(request.uri().path()), check, "refused: request from a web page or a foreign Host");
    }
    Some(json_error(
        StatusCode::FORBIDDEN,
        "requests from web pages or through other host names are refused",
        true,
    ))
}

fn peer_is_local(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => ip.is_loopback(),
        IpAddr::V6(ip) => {
            ip.is_loopback() || ip.to_ipv4_mapped().is_some_and(|ip| ip.is_loopback())
        }
    }
}

fn log_path(path: &str) -> &str {
    if path.len() <= 128 {
        return path;
    }
    let mut end = 128;
    while end > 0 && !path.is_char_boundary(end) {
        end -= 1;
    }
    &path[..end]
}

/// Read or switch the scheduling mode. A web page must not be able to switch
/// it: browsers send `Origin` on every POST, and the JSON content type also
/// needs a CORS preflight that this endpoint never answers.
async fn mode_request(
    request: Request<Incoming>,
    peer: IpAddr,
    shared: &Shared,
    watch: &ConnWatch,
) -> Response<GwBody> {
    let method = request.method().clone();
    if method == Method::GET {
        return mode_response(shared, None);
    }
    if method != Method::POST {
        return json_error(StatusCode::METHOD_NOT_ALLOWED, "use GET or POST", true);
    }
    if request.headers().contains_key(ORIGIN) {
        return json_error(StatusCode::FORBIDDEN, "browser requests are refused", true);
    }
    let token_ok = shared.control_token.as_deref().is_some_and(|expected| {
        request
            .headers()
            .get(crate::control::HEADER)
            .is_some_and(|given| crate::control::matches(expected, given.as_bytes()))
    });
    if !token_ok {
        warn!(%peer, "refused a mode switch without the control token");
        return json_error(
            StatusCode::FORBIDDEN,
            "switching the mode needs the control token (scripts/gateway-mode sends it)",
            true,
        );
    }
    let is_json = request
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("application/json"));
    if !is_json {
        return json_error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "content-type must be application/json",
            true,
        );
    }
    if let Some(response) = reject_declared_length(request.headers(), MODE_BODY_LIMIT) {
        return response;
    }
    let body = match read_body(request.into_body(), MODE_BODY_LIMIT, watch).await {
        Ok(body) => body,
        Err(err) => return body_error(err),
    };
    let wanted = serde_json::from_slice::<serde_json::Value>(&body)
        .ok()
        .and_then(|value| value.get("mode")?.as_str().and_then(Mode::parse));
    let Some(mode) = wanted else {
        return json_error(
            StatusCode::BAD_REQUEST,
            r#"expected {"mode": "priority"} or {"mode": "fair"}"#,
            true,
        );
    };
    match shared.scheduler.set_mode(mode) {
        Ok(previous) => {
            if previous != mode {
                info!(%peer, from = previous.as_str(), to = mode.as_str(), "scheduling mode changed");
            }
            mode_response(shared, Some(previous))
        }
        Err(_) => json_error(
            StatusCode::CONFLICT,
            "fair mode needs parallelism of at least 2",
            true,
        ),
    }
}

fn mode_response(shared: &Shared, previous: Option<Mode>) -> Response<GwBody> {
    let mut body = serde_json::json!({
        "mode": shared.scheduler.snapshot().mode.as_str(),
        "parallelism": shared.config.parallelism,
        "lend_after_secs": shared.config.lend_after.as_secs(),
    });
    if let Some(previous) = previous {
        body["previous"] = previous.as_str().into();
    }
    json_body(StatusCode::OK, body, false)
}

fn status_response(shared: &Shared) -> Response<GwBody> {
    let snapshot = shared.scheduler.snapshot();
    let body = serde_json::json!({
        "mode": snapshot.mode.as_str(),
        "inflight_owner": snapshot.inflight_owner,
        "inflight_guest": snapshot.inflight_guest,
        "owner_waiting": snapshot.owner_waiting,
        "guest_waiting": snapshot.guest_waiting,
        "owner_idle_secs": snapshot.owner_idle.map(|idle| idle.as_secs_f64()),
        "inflight_ages": snapshot.inflight_ages.iter().map(|(role, age)| serde_json::json!({
            "role": role.as_str(),
            "secs": age.as_secs(),
        })).collect::<Vec<_>>(),
        "idle_hold_secs": shared.config.idle_hold.as_secs(),
        "lend_after_secs": shared.config.lend_after.as_secs(),
        "admitted_owner": shared.stats.admitted_owner.load(Ordering::Relaxed),
        "admitted_guest": shared.stats.admitted_guest.load(Ordering::Relaxed),
        "rejected_full": shared.stats.rejected_full.load(Ordering::Relaxed),
        "upstream_errors": shared.stats.upstream_errors.load(Ordering::Relaxed),
        "refused_guest_route": shared.stats.refused_guest_route.load(Ordering::Relaxed),
        "refused_web_page": shared.stats.refused_web_page.load(Ordering::Relaxed),
        "guest_output_capped": shared.stats.guest_output_capped.load(Ordering::Relaxed),
        "guest_max_output_tokens": shared.config.guest_max_output_tokens,
        "bypass_busy": shared.stats.bypass_busy.load(Ordering::Relaxed),
        "remote_diagnostics_reads": shared
            .stats
            .remote_reads
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .iter()
            .map(|((peer, path), count)| (format!("{peer} {path}"), serde_json::Value::from(*count)))
            .collect::<serde_json::Map<String, serde_json::Value>>(),
        "open_connections": shared.conns.open(),
        "identity": if shared.identity.ready() { "ok" } else { "degraded" },
        "upstream": shared.config.upstream_addr.to_string(),
    });
    json_body(StatusCode::OK, body, false)
}

fn json_error(status: StatusCode, message: &str, close: bool) -> Response<GwBody> {
    let mut response = json_body(
        status,
        serde_json::json!({"error": {"message": message, "type": "gateway_error"}}),
        close,
    );
    if status == StatusCode::TOO_MANY_REQUESTS {
        response
            .headers_mut()
            .insert(RETRY_AFTER, HeaderValue::from_static(RETRY_AFTER_SECS));
    }
    response
}

fn json_body(status: StatusCode, body: serde_json::Value, close: bool) -> Response<GwBody> {
    let bytes = Bytes::from(serde_json::to_vec(&body).unwrap_or_else(|_| {
        br#"{"error":{"message":"gateway error","type":"gateway_error"}}"#.to_vec()
    }));
    let mut response = Response::new(GwBody {
        kind: GwKind::Full {
            inner: Full::new(bytes.clone()),
        },
    });
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    response.headers_mut().insert(
        CONTENT_LENGTH,
        HeaderValue::from_str(&bytes.len().to_string()).expect("length is decimal"),
    );
    if close {
        response
            .headers_mut()
            .insert(CONNECTION, HeaderValue::from_static("close"));
    }
    response
}

trait HoldBypass {
    fn hold_bypass(self, permit: OwnedSemaphorePermit) -> Self;
}

impl HoldBypass for Response<GwBody> {
    fn hold_bypass(mut self, permit: OwnedSemaphorePermit) -> Self {
        if let GwKind::Stream { inner } = &mut self.body_mut().kind {
            inner.guard.bypass = Some(permit);
        }
        self
    }
}

pin_project! {
    struct GwBody {
        #[pin]
        kind: GwKind,
    }
}

pin_project! {
    #[project = GwKindProj]
    enum GwKind {
        Full { #[pin] inner: Full<Bytes> },
        Stream { #[pin] inner: DeadlineBody },
    }
}

pin_project! {
    struct DeadlineBody {
        #[pin]
        inner: Incoming,
        guard: StreamGuard,
        watch: Arc<ConnWatch>,
        idle: Duration,
        idle_sleep: Pin<Box<tokio::time::Sleep>>,
        total_deadline: Instant,
        progress: Arc<Progress>,
    }
}

/// Whether hyper has a frame from us that it has not finished writing. Set when
/// poll_frame hands a frame over, cleared when hyper polls for the next one.
/// hyper only polls again once it can buffer more, so a frame stays outstanding
/// while the client is not taking data (or is taking it slowly: the kernel
/// reports the socket writable only after much of its buffer drains, so the
/// watchdog also requires the client to have acknowledged nothing new).
struct Progress {
    started: Instant,
    handed_at_ms: AtomicU64,
}

impl Progress {
    const NONE: u64 = u64::MAX;

    fn new() -> Arc<Self> {
        Arc::new(Self {
            started: Instant::now(),
            handed_at_ms: AtomicU64::new(Self::NONE),
        })
    }

    fn now_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    fn polled(&self) {
        self.handed_at_ms.store(Self::NONE, Ordering::Relaxed);
    }

    fn handed(&self) {
        self.handed_at_ms.store(self.now_ms(), Ordering::Relaxed);
    }

    /// How long the current frame has been waiting on the client, if any.
    fn stalled_for(&self) -> Option<Duration> {
        let handed = self.handed_at_ms.load(Ordering::Relaxed);
        (handed != Self::NONE).then(|| Duration::from_millis(self.now_ms().saturating_sub(handed)))
    }
}

/// Enforce the stall and total limits without relying on hyper polling the
/// body: when the client stops reading, hyper stops polling, so the checks in
/// `DeadlineBody::poll_frame` never run. Cutting the client socket makes the
/// blocked write fail, hyper drops the body, and the slot is released.
async fn response_watchdog(
    watch: Arc<ConnWatch>,
    progress: Arc<Progress>,
    stall: Duration,
    total: Duration,
    peer: IpAddr,
    role: Option<Role>,
    path: String,
) {
    let tick = Duration::from_millis(500).min(stall);
    let mut acked = watch.bytes_acked();
    let mut acked_changed = Instant::now();
    loop {
        tokio::time::sleep(tick).await;
        let role = role.map(Role::as_str).unwrap_or("bypass");
        let now_acked = watch.bytes_acked();
        if now_acked != acked {
            acked = now_acked;
            acked_changed = Instant::now();
        }
        if let Some(stalled) = progress.stalled_for() {
            if stalled >= stall && acked_changed.elapsed() >= stall {
                warn!(%peer, role, path = %log_path(&path), stalled_secs = stalled.as_secs(), "client stopped reading the response; connection cut, slot released");
                watch.cut();
                return;
            }
        }
        if progress.started.elapsed() >= total + Duration::from_secs(1) {
            warn!(%peer, role, path = %log_path(&path), "response passed the total time limit while the client was not reading; connection cut");
            watch.cut();
            return;
        }
    }
}

struct StreamGuard {
    watchdog: Option<tokio::task::JoinHandle<()>>,
    connection: Option<tokio::task::JoinHandle<()>>,
    killer: Option<std::net::TcpStream>,
    permit: Option<Permit>,
    bypass: Option<OwnedSemaphorePermit>,
    peer: IpAddr,
    role: Option<Role>,
    path: String,
    status: u16,
    started: Instant,
    clean: bool,
    stop: Option<Stop>,
    logged: bool,
}

#[derive(Clone, Copy)]
enum Stop {
    Client,
    Idle,
    Total,
}

impl Drop for StreamGuard {
    fn drop(&mut self) {
        if let Some(watchdog) = self.watchdog.take() {
            watchdog.abort();
        }
        if !self.logged {
            self.logged = true;
            let duration_ms = self.started.elapsed().as_millis() as u64;
            let role = self.role.map(Role::as_str).unwrap_or("bypass");
            let peer = self.peer;
            let status = self.status;
            let clean = self.clean;
            let stop = self.stop;
            let scheduled = self.permit.is_some();
            let path = self.path.clone();
            if scheduled {
                if matches!(stop, Some(Stop::Idle | Stop::Total)) {
                    warn!(%peer, role, path = %log_path(&path), status, duration_ms, "upstream stream timed out");
                } else if clean {
                    info!(%peer, role, path = %log_path(&path), status, duration_ms, "finished");
                } else {
                    debug!(%peer, role, path = %log_path(&path), status, duration_ms, "finished");
                }
            }
        }
        if !self.clean {
            if let Some(killer) = self.killer.take() {
                let _ = killer.shutdown(std::net::Shutdown::Both);
            }
            if let Some(connection) = self.connection.take() {
                connection.abort();
            }
        }
        // Release the GPU slot only after the upstream socket is shut down.
        self.permit.take();
        self.bypass.take();
    }
}

#[derive(Debug)]
enum BodyError {
    Hyper(hyper::Error),
    Idle,
    Total,
    Client,
}

impl std::fmt::Display for BodyError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BodyError::Hyper(err) => write!(formatter, "{err}"),
            BodyError::Idle => write!(formatter, "upstream idle timeout"),
            BodyError::Total => write!(formatter, "upstream total timeout"),
            BodyError::Client => write!(formatter, "client closed"),
        }
    }
}

impl std::error::Error for BodyError {}

impl Body for GwBody {
    type Data = Bytes;
    type Error = BodyError;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, BodyError>>> {
        match self.project().kind.project() {
            GwKindProj::Full { inner } => match inner.poll_frame(cx) {
                Poll::Ready(Some(Ok(frame))) => Poll::Ready(Some(Ok(frame))),
                Poll::Ready(Some(Err(never))) => match never {},
                Poll::Ready(None) => Poll::Ready(None),
                Poll::Pending => Poll::Pending,
            },
            GwKindProj::Stream { inner } => inner.poll_frame(cx),
        }
    }

    fn is_end_stream(&self) -> bool {
        match &self.kind {
            GwKind::Full { inner } => inner.is_end_stream(),
            GwKind::Stream { inner } => inner.inner.is_end_stream(),
        }
    }

    fn size_hint(&self) -> http_body::SizeHint {
        match &self.kind {
            GwKind::Full { inner } => inner.size_hint(),
            GwKind::Stream { inner } => inner.inner.size_hint(),
        }
    }
}

impl Body for DeadlineBody {
    type Data = Bytes;
    type Error = BodyError;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, BodyError>>> {
        let this = self.project();
        this.progress.polled();
        if this.watch.poll_closed(cx).is_ready() {
            this.guard.stop = Some(Stop::Client);
            return Poll::Ready(Some(Err(BodyError::Client)));
        }
        if Instant::now() >= *this.total_deadline {
            this.guard.stop = Some(Stop::Total);
            return Poll::Ready(Some(Err(BodyError::Total)));
        }
        let idle_fired = this.idle_sleep.as_mut().poll(cx).is_ready();
        match this.inner.poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) => {
                this.idle_sleep.set(tokio::time::sleep(*this.idle));
                let _ = this.idle_sleep.as_mut().poll(cx);
                this.progress.handed();
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(None) => {
                this.guard.clean = true;
                Poll::Ready(None)
            }
            Poll::Ready(Some(Err(err))) => Poll::Ready(Some(Err(BodyError::Hyper(err)))),
            Poll::Pending if idle_fired => {
                this.guard.stop = Some(Stop::Idle);
                Poll::Ready(Some(Err(BodyError::Idle)))
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

#[cfg(test)]
struct ChanBody {
    rx: tokio::sync::mpsc::Receiver<Bytes>,
}

#[cfg(test)]
impl Body for ChanBody {
    type Data = Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, std::convert::Infallible>>> {
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(bytes)) => Poll::Ready(Some(Ok(Frame::data(bytes)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refusal_lines_are_rate_limited() {
        let mut stats = Stats::new();
        stats.started = Instant::now() - Duration::from_secs(20);
        for _ in 0..LOG_BURST {
            assert_eq!(stats.log_ok(), Some(0));
        }
        for _ in 0..5 {
            assert_eq!(stats.log_ok(), None);
        }
        // A new window writes again and reports what it skipped.
        stats.log_window_ms.store(0, Ordering::Relaxed);
        assert_eq!(stats.log_ok(), Some(5));
        assert_eq!(stats.log_ok(), Some(0));
    }
    use crate::schedule::Snapshot;
    use http_body_util::combinators::BoxBody;
    use http_body_util::BodyExt;
    use std::sync::atomic::AtomicU64;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn test_config(
        upstream: SocketAddr,
        idle_secs: u64,
        guest_limit: usize,
        body_limit: usize,
        parallelism: usize,
    ) -> Config {
        Config {
            listen: vec!["127.0.0.1:1".parse().unwrap()],
            upstream_addr: upstream,
            upstream_authority: HeaderValue::from_str(&upstream.to_string()).unwrap(),
            idle_hold: Duration::from_secs(idle_secs),
            lend_after: Duration::from_secs(5),
            guest_queue_limit: guest_limit,
            owner_queue_limit: 8,
            parallelism,
            mode: Mode::Priority,
            max_connections: 64,
            max_connections_per_peer: 32,
            tailnet_only: true,
            body_limit,
            upstream_connect_timeout: Duration::from_secs(2),
            upstream_headers_timeout: Duration::from_secs(5),
            upstream_idle_timeout: Duration::from_secs(5),
            upstream_total_timeout: Duration::from_secs(10),
            drain: Duration::from_secs(5),
            client_stall: Duration::from_secs(1),
            guest_max_output_tokens: 65_536,
            warnings: Vec::new(),
            owner_logins: vec![],
            owner_node_names: vec![],
            guest_node_names: vec![],
            tailscale_socket: "/no/such/socket".into(),
        }
    }

    fn test_role(ip: IpAddr) -> Role {
        if ip == IpAddr::V4(std::net::Ipv4Addr::new(127, 0, 0, 2)) {
            Role::Guest
        } else {
            Role::Owner
        }
    }

    fn test_shared(
        upstream: SocketAddr,
        idle_secs: u64,
        guest_limit: usize,
        body_limit: usize,
        parallelism: usize,
    ) -> Arc<Shared> {
        let shared = Arc::new(Shared::with_identity(
            test_config(upstream, idle_secs, guest_limit, body_limit, parallelism),
            Identity::from_fn(test_role),
        ));
        shared.scheduler.spawn_pump();
        shared
    }

    async fn spawn_proxy(shared: Arc<Shared>) -> SocketAddr {
        let (addr, shutdown_tx) = spawn_proxy_with_shutdown(shared).await;
        // Keep the sender alive for the whole test: dropping it means shutdown.
        std::mem::forget(shutdown_tx);
        addr
    }

    async fn spawn_proxy_with_shutdown(
        shared: Arc<Shared>,
    ) -> (SocketAddr, tokio::sync::watch::Sender<bool>) {
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (socket, peer) = listener.accept().await.unwrap();
                let shared = Arc::clone(&shared);
                let shutdown = shutdown_rx.clone();
                tokio::spawn(async move {
                    let _ = serve_socket(socket, peer, shared, shutdown).await;
                });
            }
        });
        (addr, shutdown_tx)
    }

    type MockBody = BoxBody<Bytes, hyper::Error>;

    fn full_response(status: StatusCode, body: &'static [u8]) -> Response<MockBody> {
        let bytes = Bytes::from_static(body);
        let mut response = Response::new(
            Full::new(bytes.clone())
                .map_err(|never| match never {})
                .boxed(),
        );
        *response.status_mut() = status;
        response
            .headers_mut()
            .insert(CONTENT_TYPE, HeaderValue::from_static("text/plain"));
        response.headers_mut().insert(
            CONTENT_LENGTH,
            HeaderValue::from_str(&bytes.len().to_string()).unwrap(),
        );
        response
    }

    async fn bind_mock<F, Fut>(handler: Arc<F>) -> SocketAddr
    where
        F: Fn(Request<Incoming>) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Response<MockBody>> + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (socket, _) = listener.accept().await.unwrap();
                let handler = Arc::clone(&handler);
                tokio::spawn(async move {
                    let io = TokioIo::new(socket);
                    let service = service_fn(move |request| {
                        let handler = Arc::clone(&handler);
                        async move { Ok::<_, std::convert::Infallible>(handler(request).await) }
                    });
                    let _ = http1::Builder::new().serve_connection(io, service).await;
                });
            }
        });
        addr
    }

    async fn connect_from(local: SocketAddr, remote: SocketAddr) -> TcpStream {
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.bind(local).unwrap();
        socket.connect(remote).await.unwrap()
    }

    async fn exchange(remote: SocketAddr, local: Option<&str>, request: &str) -> String {
        let mut stream = match local {
            Some(local) => connect_from(local.parse().unwrap(), remote).await,
            None => TcpStream::connect(remote).await.unwrap(),
        };
        stream.set_nodelay(true).unwrap();
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(8);
        loop {
            if tokio::time::Instant::now() >= deadline {
                break;
            }
            let mut tmp = [0u8; 1024];
            let read = tokio::time::timeout_at(deadline, stream.read(&mut tmp)).await;
            let n = match read {
                Ok(Ok(n)) => n,
                _ => break,
            };
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
            if let Some(done) = complete_http(&buf) {
                return done;
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    fn complete_http(buf: &[u8]) -> Option<String> {
        let end = buf.windows(4).position(|window| window == b"\r\n\r\n")?;
        let headers = std::str::from_utf8(buf.get(..end)?).ok()?;
        let length = headers.lines().find_map(|line| {
            let (name, value) = line.split_once(':')?;
            if name.eq_ignore_ascii_case("content-length") {
                value.trim().parse::<usize>().ok()
            } else {
                None
            }
        })?;
        let start = end + 4;
        if buf.len() < start + length {
            return None;
        }
        Some(String::from_utf8_lossy(&buf[..start + length]).into_owned())
    }

    fn forwarded_for(request: &Request<Incoming>) -> String {
        request
            .headers()
            .get("x-forwarded-for")
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_string()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn streams_the_first_chunk_before_the_rest_exists() {
        let release = Arc::new(tokio::sync::Notify::new());
        let release_upstream = Arc::clone(&release);
        let upstream = bind_mock(Arc::new(move |_request: Request<Incoming>| {
            let release_upstream = Arc::clone(&release_upstream);
            async move {
                let (body_tx, body_rx) = tokio::sync::mpsc::channel(1);
                tokio::spawn(async move {
                    let _ = body_tx.send(Bytes::from("data: one\n\n")).await;
                    release_upstream.notified().await;
                    let _ = body_tx.send(Bytes::from("data: two\n\n")).await;
                });
                Response::new(
                    super::ChanBody { rx: body_rx }
                        .map_err(|never| match never {})
                        .boxed(),
                )
            }
        }))
        .await;
        let proxy = spawn_proxy(test_shared(upstream, 0, 4, 32 * 1024, 1)).await;
        let mut stream = TcpStream::connect(proxy).await.unwrap();
        stream.set_nodelay(true).unwrap();
        stream
            .write_all(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
            )
            .await
            .unwrap();
        let mut buf = Vec::new();
        let saw_first = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let mut tmp = [0u8; 256];
                let n = stream.read(&mut tmp).await.unwrap();
                if n == 0 {
                    break false;
                }
                buf.extend_from_slice(&tmp[..n]);
                if buf.windows(9).any(|window| window == b"data: one") {
                    break true;
                }
            }
        })
        .await
        .expect("timed out waiting for the first chunk");
        assert!(saw_first);
        assert!(
            !buf.windows(9).any(|window| window == b"data: two"),
            "the proxy buffered the stream: {buf:?}"
        );
        release.notify_one();
        let _ = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let mut tmp = [0u8; 256];
                let n = stream.read(&mut tmp).await.unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if buf.windows(9).any(|window| window == b"data: two") {
                    break;
                }
            }
        })
        .await;
        assert!(buf.windows(9).any(|window| window == b"data: two"));
    }

    async fn wait_for(shared: &Shared, what: &str, done: impl Fn(&Snapshot) -> bool) {
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if done(&shared.scheduler.snapshot()) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for: {what}"));
    }

    async fn read_to_close(stream: &mut TcpStream, within: Duration) -> Option<String> {
        let mut buf = Vec::new();
        let deadline = tokio::time::Instant::now() + within;
        loop {
            let mut tmp = [0u8; 1024];
            match tokio::time::timeout_at(deadline, stream.read(&mut tmp)).await {
                Ok(Ok(0)) | Ok(Err(_)) => return Some(String::from_utf8_lossy(&buf).into_owned()),
                Ok(Ok(n)) => buf.extend_from_slice(&tmp[..n]),
                Err(_) => return None,
            }
        }
    }

    /// Upstream mock: `/stream` answers with `total` bytes in 16 KiB chunks (or
    /// endlessly when `total` is 0); anything else gets a short 200.
    async fn bind_streaming_mock(total: usize) -> SocketAddr {
        bind_mock(Arc::new(move |request: Request<Incoming>| async move {
            if request.uri().path() != "/v1/completions" {
                return full_response(StatusCode::OK, b"ok");
            }
            let (body_tx, body_rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let chunk = Bytes::from(vec![b'x'; 16 * 1024]);
                let mut sent = 0;
                while total == 0 || sent < total {
                    if body_tx.send(chunk.clone()).await.is_err() {
                        break;
                    }
                    sent += chunk.len();
                }
            });
            Response::new(
                super::ChanBody { rx: body_rx }
                    .map_err(|never| match never {})
                    .boxed(),
            )
        }))
        .await
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_client_that_stops_reading_loses_its_slot() {
        let upstream = bind_streaming_mock(0).await;
        let shared = test_shared(upstream, 0, 4, 32 * 1024, 1);
        let proxy = spawn_proxy(Arc::clone(&shared)).await;

        // A guest takes the only slot, then never reads its endless response.
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.set_recv_buffer_size(4096).unwrap();
        socket.bind("127.0.0.2:0".parse().unwrap()).unwrap();
        let mut stalled = socket.connect(proxy).await.unwrap();
        stalled
            .write_all(
                b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
            )
            .await
            .unwrap();
        wait_for(&shared, "guest in flight", |s| s.inflight_guest == 1).await;

        // The owner queues behind it and is served once the stalled client is cut
        // (stall limit 1 s in the test config), without the guest closing.
        let started = tokio::time::Instant::now();
        let owner = exchange(
            proxy,
            None,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        )
        .await;
        assert!(owner.starts_with("HTTP/1.1 200"), "{owner}");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "{:?}",
            started.elapsed()
        );
        assert_eq!(shared.scheduler.snapshot().inflight_guest, 0);
        drop(stalled);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_slow_client_that_keeps_reading_is_not_cut() {
        const TOTAL: usize = 1024 * 1024;
        let upstream = bind_streaming_mock(TOTAL).await;
        let shared = test_shared(upstream, 0, 4, 32 * 1024, 1);
        let proxy = spawn_proxy(Arc::clone(&shared)).await;
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.set_recv_buffer_size(4096).unwrap();
        let mut slow = socket.connect(proxy).await.unwrap();
        slow.write_all(b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
            .await
            .unwrap();
        // Read 16 KiB every 50 ms (about 320 KiB/s): slow, but never stalled for a
        // whole second.
        let mut got = Vec::new();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(9);
        loop {
            let mut tmp = vec![0u8; 16 * 1024];
            let n = tokio::time::timeout_at(deadline, slow.read(&mut tmp))
                .await
                .expect("read timed out")
                .unwrap();
            if n == 0 {
                break;
            }
            got.extend_from_slice(&tmp[..n]);
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let text = String::from_utf8_lossy(&got);
        assert!(
            text.starts_with("HTTP/1.1 200"),
            "{}",
            &text[..text.len().min(200)]
        );
        assert!(
            text.ends_with("0\r\n\r\n"),
            "the stream was cut short ({} bytes)",
            got.len()
        );
        let body_bytes = got.iter().filter(|b| **b == b'x').count();
        assert_eq!(body_bytes, TOTAL);
    }

    #[test]
    fn control_endpoints_need_a_loopback_host() {
        let host = |value: &str| {
            let mut headers = HeaderMap::new();
            headers.insert(http::header::HOST, HeaderValue::from_str(value).unwrap());
            host_is_local(&headers)
        };
        assert!(host("127.0.0.1:8081"));
        assert!(host("[::1]:8081"));
        assert!(host("localhost:8081"));
        assert!(host("LOCALHOST"));
        assert!(host("127.0.0.1"));
        assert!(!host("rebind.example:8081"));
        assert!(!host("100.98.0.1:8081"));
        assert!(!host("[::1"));
        assert!(!host_is_local(&HeaderMap::new()));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn shutdown_lets_a_running_request_finish_and_then_closes() {
        let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();
        let release_rx = Arc::new(tokio::sync::Mutex::new(Some(release_rx)));
        let upstream = bind_mock(Arc::new(move |request: Request<Incoming>| {
            let release_rx = Arc::clone(&release_rx);
            // Only the generation is held: the /health below can reach the
            // upstream first, and must not take the hold meant for it.
            let generation = request.uri().path() == "/v1/chat/completions";
            async move {
                let held = if generation {
                    release_rx.lock().await.take()
                } else {
                    None
                };
                if let Some(rx) = held {
                    let _ = rx.await;
                }
                full_response(StatusCode::OK, b"finished")
            }
        }))
        .await;
        let shared = test_shared(upstream, 0, 4, 32 * 1024, 1);
        let (proxy, shutdown_tx) = spawn_proxy_with_shutdown(Arc::clone(&shared)).await;

        // A keep-alive client: without the shutdown it would stay open.
        let mut running = TcpStream::connect(proxy).await.unwrap();
        running
            .write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}")
            .await
            .unwrap();
        wait_for(&shared, "request in flight", |s| s.inflight_owner == 1).await;
        // An idle keep-alive connection closes at once.
        let mut idle = TcpStream::connect(proxy).await.unwrap();
        idle.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await
            .unwrap();
        let mut first = [0u8; 12];
        idle.read_exact(&mut first).await.unwrap();

        shutdown_tx.send(true).unwrap();
        let idle_rest = read_to_close(&mut idle, Duration::from_secs(2)).await;
        assert!(
            idle_rest.is_some(),
            "an idle connection should close on shutdown"
        );
        let early = read_to_close(&mut running, Duration::from_millis(200)).await;
        assert!(
            early.is_none(),
            "the running request must not be cut: {early:?}"
        );

        release_tx.send(()).unwrap();
        let response = read_to_close(&mut running, Duration::from_secs(2))
            .await
            .expect("the connection closes once the response is done");
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(response.ends_with("finished"), "{response}");
        assert!(
            response.to_ascii_lowercase().contains("connection: close"),
            "{response}"
        );
        wait_for(&shared, "slot released", |s| s.inflight_owner == 0).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn owner_runs_before_a_guest_who_was_already_waiting() {
        let order = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (hold_tx, hold_rx) = tokio::sync::oneshot::channel::<()>();
        let hold_rx = Arc::new(tokio::sync::Mutex::new(Some(hold_rx)));
        let order_mock = Arc::clone(&order);
        let upstream = bind_mock(Arc::new(move |request: Request<Incoming>| {
            let order_mock = Arc::clone(&order_mock);
            let hold_rx = Arc::clone(&hold_rx);
            async move {
                let who = forwarded_for(&request);
                order_mock.lock().unwrap().push(who);
                if order_mock.lock().unwrap().len() == 1 {
                    if let Some(rx) = hold_rx.lock().await.take() {
                        let _ = rx.await;
                    }
                }
                full_response(StatusCode::OK, b"ok")
            }
        }))
        .await;
        let shared = test_shared(upstream, 0, 4, 32 * 1024, 1);
        let proxy = spawn_proxy(Arc::clone(&shared)).await;

        let guest = tokio::spawn(exchange(
            proxy,
            Some("127.0.0.2:0"),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        ));
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if shared.scheduler.snapshot().inflight_guest == 1 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("guest never became in flight");

        let owner = tokio::spawn(exchange(proxy, None, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"));
        let guest_again = tokio::spawn(exchange(
            proxy,
            Some("127.0.0.2:0"),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        ));
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let snapshot = shared.scheduler.snapshot();
                if snapshot.owner_waiting >= 1 && snapshot.guest_waiting >= 1 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("owner and second guest were not both queued");

        hold_tx.send(()).unwrap();
        let guest_body = guest.await.unwrap();
        let owner_body = owner.await.unwrap();
        let guest_again_body = guest_again.await.unwrap();
        assert!(guest_body.contains("200"));
        assert!(owner_body.contains("200"));
        assert!(guest_again_body.contains("200"));
        let order = order.lock().unwrap().clone();
        assert_eq!(
            order,
            vec![
                "127.0.0.2".to_string(),
                "127.0.0.1".to_string(),
                "127.0.0.2".to_string()
            ],
            "{order:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn two_requests_are_forwarded_before_either_completes() {
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let barrier_mock = Arc::clone(&barrier);
        let upstream = bind_mock(Arc::new(move |_request: Request<Incoming>| {
            let barrier_mock = Arc::clone(&barrier_mock);
            async move {
                barrier_mock.wait().await;
                full_response(StatusCode::OK, b"ok")
            }
        }))
        .await;
        let shared = test_shared(upstream, 0, 4, 32 * 1024, 2);
        let proxy = spawn_proxy(shared).await;
        let first = tokio::spawn(exchange(
            proxy,
            None,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        ));
        let second = tokio::spawn(exchange(
            proxy,
            Some("127.0.0.2:0"),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        ));
        let first_body = first.await.unwrap();
        let second_body = second.await.unwrap();
        assert!(first_body.contains("200"), "{first_body}");
        assert!(second_body.contains("200"), "{second_body}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn health_bypasses_a_held_generation() {
        let (hold_tx, hold_rx) = tokio::sync::oneshot::channel::<()>();
        let hold_rx = Arc::new(tokio::sync::Mutex::new(Some(hold_rx)));
        let upstream = bind_mock(Arc::new(move |request: Request<Incoming>| {
            let hold_rx = Arc::clone(&hold_rx);
            async move {
                if request.uri().path() == "/health" {
                    return full_response(StatusCode::OK, b"ok");
                }
                if let Some(rx) = hold_rx.lock().await.take() {
                    let _ = rx.await;
                }
                full_response(StatusCode::OK, b"done")
            }
        }))
        .await;
        let proxy = spawn_proxy(test_shared(upstream, 0, 4, 32 * 1024, 1)).await;
        let held = tokio::spawn(exchange(proxy, None, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"));
        tokio::time::sleep(Duration::from_millis(50)).await;
        let health = tokio::time::timeout(
            Duration::from_secs(1),
            exchange(
                proxy,
                None,
                "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            ),
        )
        .await
        .expect("health waited behind the generation");
        assert!(health.contains("200"));
        assert!(health.contains("ok"));
        hold_tx.send(()).unwrap();
        assert!(held.await.unwrap().contains("done"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn guest_queue_limit_returns_retry_after() {
        let (hold_tx, hold_rx) = tokio::sync::oneshot::channel::<()>();
        let hold_rx = Arc::new(tokio::sync::Mutex::new(Some(hold_rx)));
        let upstream = bind_mock(Arc::new(move |_request: Request<Incoming>| {
            let hold_rx = Arc::clone(&hold_rx);
            async move {
                if let Some(rx) = hold_rx.lock().await.take() {
                    let _ = rx.await;
                }
                full_response(StatusCode::OK, b"ok")
            }
        }))
        .await;
        let shared = test_shared(upstream, 0, 1, 32 * 1024, 1);
        let proxy = spawn_proxy(Arc::clone(&shared)).await;
        let first = tokio::spawn(exchange(
            proxy,
            Some("127.0.0.2:0"),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        ));
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if shared.scheduler.snapshot().inflight_guest == 1 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let second = tokio::spawn(exchange(
            proxy,
            Some("127.0.0.2:0"),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        ));
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if shared.scheduler.snapshot().guest_waiting >= 1 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let third = exchange(
            proxy,
            Some("127.0.0.2:0"),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        )
        .await;
        assert!(third.contains("429"), "{third}");
        assert!(third.to_ascii_lowercase().contains("retry-after: 60"));
        hold_tx.send(()).unwrap();
        let _ = first.await;
        let _ = second.await;
    }

    fn recording_mock(
        seen: Arc<std::sync::Mutex<Vec<String>>>,
    ) -> impl Fn(
        Request<Incoming>,
    )
        -> std::pin::Pin<Box<dyn std::future::Future<Output = Response<MockBody>> + Send>>
           + Send
           + Sync
           + 'static {
        move |request: Request<Incoming>| {
            seen.lock().unwrap().push(format!(
                "{} {} {}",
                forwarded_for(&request),
                request.method(),
                request.uri().path()
            ));
            Box::pin(async move { full_response(StatusCode::OK, b"ok") })
        }
    }

    fn status_of(response: &str) -> u16 {
        response
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse().ok())
            .unwrap_or(0)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn guests_reach_only_the_inference_routes() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let upstream = bind_mock(Arc::new(recording_mock(Arc::clone(&seen)))).await;
        let shared = test_shared(upstream, 0, 4, 2048, 1);
        let proxy = spawn_proxy(Arc::clone(&shared)).await;
        let guest = Some("127.0.0.2:0");
        let ask = |method: &'static str, path: &'static str, from: Option<&'static str>| async move {
            let body = if method == "POST" {
                "Content-Length: 2\r\n\r\n{}"
            } else {
                "\r\n"
            };
            status_of(
                &exchange(
                    proxy,
                    from,
                    &format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{body}"
            ),
                )
                .await,
            )
        };
        for (method, path) in [
            ("GET", "/api/monitor"),
            ("GET", "/api/logs/stream"),
            ("POST", "/unload"),
            ("POST", "/sleep"),
            ("POST", "/models/load"),
            ("POST", "/v1/vram"),
            ("POST", "/api/totals-reset"),
            ("GET", "/"),
            ("DELETE", "/v1/chat/completions"),
        ] {
            assert_eq!(ask(method, path, guest).await, 404, "guest {method} {path}");
        }
        for (method, path) in [
            ("POST", "/v1/chat/completions"),
            ("POST", "/v1/chat/completions/"),
            ("POST", "/api/show"),
            ("GET", "/models"),
            ("GET", "/models/qwen4-35b-a3b"),
        ] {
            assert_eq!(ask(method, path, guest).await, 200, "guest {method} {path}");
        }
        // The owner keeps every route.
        assert_eq!(ask("GET", "/api/monitor", None).await, 200);
        assert_eq!(ask("POST", "/unload", None).await, 200);

        let seen = seen.lock().unwrap().clone();
        assert_eq!(
            seen,
            vec![
                "127.0.0.2 POST /v1/chat/completions",
                "127.0.0.2 POST /v1/chat/completions/",
                "127.0.0.2 POST /api/show",
                "127.0.0.2 GET /models",
                "127.0.0.2 GET /models/qwen4-35b-a3b",
                "127.0.0.1 GET /api/monitor",
                "127.0.0.1 POST /unload",
            ]
        );
        assert_eq!(shared.stats.refused_guest_route.load(Ordering::Relaxed), 9);
        assert_eq!(shared.stats.admitted_guest.load(Ordering::Relaxed), 5);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn web_pages_cannot_act_as_the_owner() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let upstream = bind_mock(Arc::new(recording_mock(Arc::clone(&seen)))).await;
        let shared = test_shared(upstream, 0, 4, 2048, 1);
        let proxy = spawn_proxy(Arc::clone(&shared)).await;
        let ask = |method: &'static str, path: &'static str, extra: &'static str| async move {
            let body = if method == "POST" {
                "Content-Length: 2\r\n\r\n{}"
            } else {
                "\r\n"
            };
            status_of(
                &exchange(
                    proxy,
                    None,
                    &format!("{method} {path} HTTP/1.1\r\n{extra}Connection: close\r\n{body}"),
                )
                .await,
            )
        };
        for (method, path, extra) in [
            (
                "POST",
                "/v1/chat/completions",
                "Host: localhost:8081\r\nOrigin: https://attacker.example\r\n",
            ),
            (
                "POST",
                "/v1/chat/completions",
                "Host: localhost:8081\r\nOrigin: null\r\n",
            ),
            (
                "POST",
                "/v1/chat/completions",
                "Host: attacker.example:8081\r\n",
            ),
            ("GET", "/api/monitor", "Host: attacker.example:8081\r\n"),
            ("GET", "/slots", "Host: rebind.attacker.example\r\n"),
            (
                "GET",
                "/v1/models",
                "Host: localhost\r\nOrigin: http://attacker.example:8081\r\n",
            ),
            (
                "POST",
                "/v1/chat/completions",
                "Host: localhost\r\nHost: attacker.example\r\n",
            ),
            (
                "POST",
                "/v1/chat/completions",
                "Host: 127.0.0.1:8081\r\nOrigin: http://127.0.0.1.attacker.example\r\n",
            ),
        ] {
            assert_eq!(
                ask(method, path, extra).await,
                403,
                "{method} {path} {extra:?}"
            );
        }
        for (method, path, extra) in [
            ("POST", "/v1/chat/completions", "Host: 127.0.0.1:8081\r\n"),
            ("POST", "/v1/chat/completions", "Host: [::1]:8081\r\n"),
            (
                "POST",
                "/v1/chat/completions",
                "Host: localhost\r\nOrigin: http://localhost:3000\r\n",
            ),
            (
                "POST",
                "/v1/chat/completions",
                "Host: localhost\r\nOrigin: http://127.0.0.1:5173/\r\n",
            ),
            (
                "POST",
                "/v1/chat/completions",
                "Host: localhost\r\nOrigin: app://obsidian.md\r\n",
            ),
            ("GET", "/slots", "Host: localhost.\r\n"),
        ] {
            assert_eq!(
                ask(method, path, extra).await,
                200,
                "{method} {path} {extra:?}"
            );
        }
        // A diagnostics GET takes no body.
        assert_eq!(
            ask(
                "GET",
                "/health",
                "Host: localhost\r\nContent-Length: 2\r\n\r\n{}"
            )
            .await,
            400
        );
        assert_eq!(seen.lock().unwrap().len(), 6);
        assert_eq!(shared.stats.refused_web_page.load(Ordering::Relaxed), 8);
        assert_eq!(shared.stats.admitted_owner.load(Ordering::Relaxed), 5);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn replaces_spoofed_forwarding_headers_and_rejects_absolute_urls() {
        let seen = Arc::new(std::sync::Mutex::new(String::new()));
        let seen_mock = Arc::clone(&seen);
        let upstream = bind_mock(Arc::new(move |request: Request<Incoming>| {
            let seen_mock = Arc::clone(&seen_mock);
            async move {
                *seen_mock.lock().unwrap() = forwarded_for(&request);
                assert!(request.headers().get("accept-encoding").is_none());
                full_response(StatusCode::OK, b"ok")
            }
        }))
        .await;
        let proxy = spawn_proxy(test_shared(upstream, 0, 4, 2048, 1)).await;
        let response = exchange(
            proxy,
            None,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nAccept-Encoding: gzip\r\nX-Forwarded-For: 1.2.3.4\r\nConnection: close\r\n\r\n{}",
        )
        .await;
        assert!(response.contains("200"), "{response}");
        assert_eq!(seen.lock().unwrap().as_str(), "127.0.0.1");

        let rejected = exchange(
            proxy,
            None,
            "GET http://example.com/ HTTP/1.1\r\nHost: example.com\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(rejected.contains("400"), "{rejected}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn oversized_body_is_rejected_and_the_next_request_still_works() {
        let upstream = bind_mock(Arc::new(|request: Request<Incoming>| async move {
            if request.uri().path() == "/health" {
                full_response(StatusCode::OK, b"ok")
            } else {
                full_response(StatusCode::OK, b"nope")
            }
        }))
        .await;
        let proxy = spawn_proxy(test_shared(upstream, 0, 4, 1024, 1)).await;
        let mut big = String::from("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2048\r\nConnection: close\r\n\r\n");
        big.push_str(&"x".repeat(2048));
        let rejected = exchange(proxy, None, &big).await;
        assert!(rejected.contains("413"), "{rejected}");
        let health = exchange(
            proxy,
            None,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(health.contains("ok"), "{health}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn disconnect_while_queued_frees_the_slot() {
        let hits = Arc::new(AtomicU64::new(0));
        let hits_mock = Arc::clone(&hits);
        let (hold_tx, hold_rx) = tokio::sync::oneshot::channel::<()>();
        let hold_rx = Arc::new(tokio::sync::Mutex::new(Some(hold_rx)));
        let upstream = bind_mock(Arc::new(move |_request: Request<Incoming>| {
            let hits_mock = Arc::clone(&hits_mock);
            let hold_rx = Arc::clone(&hold_rx);
            async move {
                hits_mock.fetch_add(1, Ordering::SeqCst);
                if let Some(rx) = hold_rx.lock().await.take() {
                    let _ = rx.await;
                }
                full_response(StatusCode::OK, b"ok")
            }
        }))
        .await;
        let shared = test_shared(upstream, 0, 4, 32 * 1024, 1);
        let proxy = spawn_proxy(Arc::clone(&shared)).await;
        let owner = tokio::spawn(exchange(proxy, None, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"));
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if shared.scheduler.snapshot().inflight_owner == 1 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        let mut guest = connect_from("127.0.0.2:0".parse().unwrap(), proxy).await;
        guest
            .write_all(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
            )
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if shared.scheduler.snapshot().guest_waiting >= 1 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        drop(guest);
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if shared.scheduler.snapshot().guest_waiting == 0 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .expect("queued guest was not dropped after disconnect");
        hold_tx.send(()).unwrap();
        let _ = owner.await;
        assert_eq!(hits.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mode_switches_live_and_refuses_browsers_and_bad_input() {
        let upstream = bind_mock(Arc::new(|_request: Request<Incoming>| async move {
            full_response(StatusCode::OK, b"ok")
        }))
        .await;
        let shared = test_shared(upstream, 0, 4, 32 * 1024, 2);
        let proxy = spawn_proxy(Arc::clone(&shared)).await;

        let read = exchange(
            proxy,
            None,
            "GET /gateway/mode HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(
            read.contains("200") && read.contains(r#""mode":"priority""#),
            "{read}"
        );

        let browser = exchange(proxy, None, "POST /gateway/mode HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nOrigin: http://evil.example\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"mode\":\"fair\"}").await;
        assert!(browser.contains("403"), "{browser}");
        let no_token = exchange(proxy, None, "POST /gateway/mode HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"mode\":\"fair\"}").await;
        assert!(no_token.contains("403"), "{no_token}");
        let wrong_token = exchange(proxy, None, "POST /gateway/mode HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nX-Gateway-Token: test-tokem\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"mode\":\"fair\"}").await;
        assert!(wrong_token.contains("403"), "{wrong_token}");
        let plain = exchange(proxy, None, "POST /gateway/mode HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nX-Gateway-Token: test-token\r\nContent-Type: text/plain\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"mode\":\"fair\"}").await;
        assert!(plain.contains("415"), "{plain}");
        let unknown = exchange(proxy, None, "POST /gateway/mode HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nX-Gateway-Token: test-token\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"mode\":\"fast\"}").await;
        assert!(unknown.contains("400"), "{unknown}");
        assert_eq!(shared.scheduler.snapshot().mode, Mode::Priority);

        let set = exchange(proxy, None, "POST /gateway/mode HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nX-Gateway-Token: test-token\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"mode\":\"fair\"}").await;
        assert!(set.contains("200"), "{set}");
        assert!(
            set.contains(r#""mode":"fair""#) && set.contains(r#""previous":"priority""#),
            "{set}"
        );
        assert_eq!(shared.scheduler.snapshot().mode, Mode::Fair);

        let status = exchange(
            proxy,
            None,
            "GET /gateway/status HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(status.contains(r#""mode":"fair""#), "{status}");
    }

    #[derive(Default)]
    struct Gates {
        open: bool,
        held: Vec<tokio::sync::oneshot::Sender<()>>,
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn fair_mode_lends_the_idle_slot_and_hands_it_back_to_the_guest() {
        let gates = Arc::new(std::sync::Mutex::new(Gates::default()));
        let gates_mock = Arc::clone(&gates);
        let upstream = bind_mock(Arc::new(move |_request: Request<Incoming>| {
            let gates_mock = Arc::clone(&gates_mock);
            async move {
                let wait = {
                    let mut gates = gates_mock.lock().unwrap();
                    if gates.open {
                        None
                    } else {
                        let (tx, rx) = tokio::sync::oneshot::channel();
                        gates.held.push(tx);
                        Some(rx)
                    }
                };
                if let Some(rx) = wait {
                    let _ = rx.await;
                }
                full_response(StatusCode::OK, b"ok")
            }
        }))
        .await;
        let shared = test_shared(upstream, 3600, 4, 32 * 1024, 2);
        shared.scheduler.set_mode(Mode::Fair).unwrap();
        let proxy = spawn_proxy(Arc::clone(&shared)).await;
        let request = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
        let wait_for = |check: fn(&crate::schedule::Snapshot) -> bool, what: &'static str| {
            let shared = Arc::clone(&shared);
            async move {
                tokio::time::timeout(Duration::from_secs(2), async {
                    while !check(&shared.scheduler.snapshot()) {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect(what);
            }
        };

        let mut tasks = vec![
            tokio::spawn(exchange(proxy, None, request)),
            tokio::spawn(exchange(proxy, None, request)),
        ];
        wait_for(
            |s| s.inflight_owner == 2,
            "the idle guest slot was not lent to the owner",
        )
        .await;

        tasks.push(tokio::spawn(exchange(proxy, Some("127.0.0.2:0"), request)));
        wait_for(|s| s.guest_waiting == 1, "guest never queued").await;
        tasks.push(tokio::spawn(exchange(proxy, None, request)));
        wait_for(|s| s.owner_waiting == 1, "third owner request never queued").await;

        // Admission comes before the upstream sees the request: wait until
        // both owner requests are held there.
        tokio::time::timeout(Duration::from_secs(2), async {
            while gates.lock().unwrap().held.len() < 2 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the upstream never held both owner requests");
        let first = gates.lock().unwrap().held.remove(0);
        first.send(()).unwrap();
        wait_for(
            |s| s.inflight_owner == 1 && s.inflight_guest == 1 && s.owner_waiting == 1,
            "the freed slot did not go back to the guest",
        )
        .await;

        {
            let mut gates = gates.lock().unwrap();
            gates.open = true;
            for tx in gates.held.drain(..) {
                let _ = tx.send(());
            }
        }
        for task in tasks {
            assert!(task.await.unwrap().contains("200"));
        }
    }

    #[test]
    fn status_is_local_only() {
        assert!(peer_is_local("127.0.0.1".parse().unwrap()));
        assert!(peer_is_local("::1".parse().unwrap()));
        assert!(peer_is_local("::ffff:127.0.0.1".parse().unwrap()));
        assert!(!peer_is_local("100.98.0.2".parse().unwrap()));
    }
}
