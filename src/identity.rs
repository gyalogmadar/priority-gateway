//! Who is allowed to jump the queue.
//!
//! Loopback and this machine's own Tailscale addresses are the owner without a
//! lookup. Every other peer is classified with the local Tailscale whois API.
//! The client does not get to pick a role: forwarding headers are ignored, and a
//! failed lookup is a guest.

use std::collections::{HashMap, HashSet};
use std::net::IpAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::{Request, StatusCode};
use http_body_util::{BodyExt, Full, Limited};
use hyper_util::rt::TokioIo;
use serde::Deserialize;
use tokio::net::UnixStream;
use tracing::{info, warn};

use crate::schedule::Role;

/// Role-cache size past which expired entries are swept on insert.
const CACHE_SWEEP_AT: usize = 1024;
const WHOIS_TIMEOUT: Duration = Duration::from_secs(2);
const POSITIVE_TTL: Duration = Duration::from_secs(600);
const NEGATIVE_TTL: Duration = Duration::from_secs(60);
const ERROR_TTL: Duration = Duration::from_secs(5);
const WARN_INTERVAL: Duration = Duration::from_secs(30);
const REFRESH_INTERVAL: Duration = Duration::from_secs(300);
const RETRY_INITIAL: Duration = Duration::from_secs(2);
const RETRY_MAX: Duration = Duration::from_secs(60);
const WHOIS_BODY_LIMIT: usize = 1024 * 1024;
const STATUS_BODY_LIMIT: usize = 16 * 1024 * 1024;

#[derive(Clone)]
pub struct Identity {
    inner: Arc<Inner>,
}

enum Inner {
    Tailscale(Box<Tailscale>),
    #[cfg(test)]
    Fn(fn(IpAddr) -> Role),
}

struct Tailscale {
    socket: String,
    owner_logins: Vec<String>,
    owner_node_names: HashSet<String>,
    guest_node_names: HashSet<String>,
    self_info: Mutex<Option<SelfInfo>>,
    cache: Mutex<HashMap<IpAddr, CacheEntry>>,
    last_warn: Mutex<Instant>,
}

#[derive(Clone)]
struct SelfInfo {
    node_id: u64,
    user_id: u64,
    ips: HashSet<IpAddr>,
    owner_user_ids: HashSet<u64>,
    /// This tailnet's MagicDNS suffix (for example `tail111111.ts.net`), so a
    /// configured node name only matches a node of this tailnet.
    dns_suffix: String,
    /// This machine's MagicDNS name and its first label (`myhost`), lowercase.
    dns_name: String,
    short_name: String,
}

struct CacheEntry {
    role: Role,
    expires: Instant,
}

struct WhoisView {
    node_id: u64,
    node_user: u64,
    /// The node's control-assigned MagicDNS name, lowercase, without the
    /// trailing dot (for example `old-myhost.tail111111.ts.net`). Never the
    /// hostname a device reports about itself, which anyone can set.
    name: String,
    login: String,
    login_id: u64,
}

#[allow(clippy::infallible_destructuring_match)]
impl Identity {
    pub fn tailscale(
        socket: String,
        owner_logins: Vec<String>,
        owner_node_names: Vec<String>,
        guest_node_names: Vec<String>,
    ) -> Self {
        let long_ago = Instant::now() - WARN_INTERVAL - Duration::from_secs(1);
        Self {
            inner: Arc::new(Inner::Tailscale(Box::new(Tailscale {
                socket,
                owner_logins,
                owner_node_names: owner_node_names.into_iter().collect(),
                guest_node_names: guest_node_names.into_iter().collect(),
                self_info: Mutex::new(None),
                cache: Mutex::new(HashMap::new()),
                last_warn: Mutex::new(long_ago),
            }))),
        }
    }

    #[cfg(test)]
    pub fn from_fn(classify: fn(IpAddr) -> Role) -> Self {
        Self {
            inner: Arc::new(Inner::Fn(classify)),
        }
    }

    pub fn ready(&self) -> bool {
        match &*self.inner {
            Inner::Tailscale(tailscale) => tailscale.lock_self().is_some(),
            #[cfg(test)]
            Inner::Fn(_) => true,
        }
    }

    /// Whether `ip` is this machine: loopback or one of its Tailscale addresses.
    pub fn is_this_machine(&self, ip: IpAddr) -> bool {
        let ip = normalize(ip);
        if ip.is_loopback() {
            return true;
        }
        match &*self.inner {
            Inner::Tailscale(tailscale) => tailscale
                .lock_self()
                .as_ref()
                .is_some_and(|info| info.ips.contains(&ip)),
            #[cfg(test)]
            Inner::Fn(_) => false,
        }
    }

    /// Whether a host name (lowercase, no port, no trailing dot) names this
    /// machine: localhost, a loopback or Tailscale address of it, or its
    /// MagicDNS name, short or full.
    pub fn names_this_machine(&self, name: &str) -> bool {
        if name == "localhost" || name.ends_with(".localhost") {
            return true;
        }
        if let Ok(ip) = name.parse::<IpAddr>() {
            return self.is_this_machine(ip);
        }
        match &*self.inner {
            Inner::Tailscale(tailscale) => tailscale.lock_self().as_ref().is_some_and(|info| {
                (!info.short_name.is_empty() && name == info.short_name)
                    || (!info.dns_name.is_empty() && name == info.dns_name)
            }),
            #[cfg(test)]
            Inner::Fn(_) => false,
        }
    }

    pub async fn refresh_self(&self) -> Result<(), String> {
        let tailscale = match &*self.inner {
            Inner::Tailscale(tailscale) => tailscale,
            #[cfg(test)]
            Inner::Fn(_) => return Ok(()),
        };
        let (status, bytes) =
            localapi_get(&tailscale.socket, "/localapi/v0/status", STATUS_BODY_LIMIT).await?;
        if status != StatusCode::OK {
            return Err(format!("tailscale status returned {status}"));
        }
        let info = parse_status(&bytes, &tailscale.owner_logins)?;
        *tailscale.lock_self_mut() = Some(info);
        let mut cache = tailscale
            .cache
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        cache.clear();
        cache.shrink_to_fit();
        Ok(())
    }

    pub fn spawn_refresh(self) {
        match &*self.inner {
            Inner::Tailscale(_) => {}
            #[cfg(test)]
            Inner::Fn(_) => return,
        }
        tokio::spawn(async move {
            let mut retry_backoff = RETRY_INITIAL;
            loop {
                let was_ready = self.ready();
                let delay = next_refresh_delay(was_ready, &mut retry_backoff);
                tokio::time::sleep(delay).await;
                match self.refresh_self().await {
                    Ok(()) => {
                        if !was_ready {
                            info!("tailscale status recovered");
                        }
                        retry_backoff = RETRY_INITIAL;
                    }
                    Err(err) => {
                        self.warn_throttled(&err);
                    }
                }
            }
        });
    }

    pub async fn classify(&self, ip: IpAddr) -> Role {
        let ip = normalize(ip);
        let tailscale = match &*self.inner {
            Inner::Tailscale(tailscale) => tailscale,
            #[cfg(test)]
            Inner::Fn(classify) => return classify(ip),
        };
        if is_machine_local(ip) {
            return Role::Owner;
        }
        if tailscale
            .lock_self()
            .as_ref()
            .is_some_and(|info| info.ips.contains(&ip))
        {
            return Role::Owner;
        }
        if let Some(role) = tailscale.cached(ip) {
            return role;
        }
        let outcome = match whois(tailscale, ip).await {
            Ok(Some(view)) => {
                let guard = tailscale.lock_self();
                let self_info = guard.as_ref();
                let role = decide(
                    &view,
                    self_info,
                    &tailscale.owner_logins,
                    &tailscale.owner_node_names,
                    &tailscale.guest_node_names,
                );
                let ttl = if self_info.is_some() {
                    POSITIVE_TTL
                } else {
                    ERROR_TTL
                };
                (role, ttl)
            }
            Ok(None) => (Role::Guest, NEGATIVE_TTL),
            Err(err) => {
                self.warn_throttled(&err);
                (Role::Guest, ERROR_TTL)
            }
        };
        tailscale.store(ip, outcome.0, outcome.1);
        outcome.0
    }

    fn warn_throttled(&self, err: &str) {
        let tailscale = match &*self.inner {
            Inner::Tailscale(tailscale) => tailscale,
            #[cfg(test)]
            Inner::Fn(_) => return,
        };
        let mut last = tailscale
            .last_warn
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        if last.elapsed() >= WARN_INTERVAL {
            warn!(error = %err, "tailscale whois failed; peer classified as guest");
            *last = Instant::now();
        }
    }
}

impl Tailscale {
    fn lock_self(&self) -> std::sync::MutexGuard<'_, Option<SelfInfo>> {
        self.self_info.lock().unwrap_or_else(|err| err.into_inner())
    }

    fn lock_self_mut(&self) -> std::sync::MutexGuard<'_, Option<SelfInfo>> {
        self.lock_self()
    }

    fn cached(&self, ip: IpAddr) -> Option<Role> {
        let mut cache = self.cache.lock().unwrap_or_else(|err| err.into_inner());
        let entry = cache.get(&ip)?;
        if entry.expires <= Instant::now() {
            cache.remove(&ip);
            return None;
        }
        Some(entry.role)
    }

    fn store(&self, ip: IpAddr, role: Role, ttl: Duration) {
        let now = Instant::now();
        let mut cache = self.cache.lock().unwrap_or_else(|err| err.into_inner());
        // Expired entries are otherwise dropped only when their IP comes back
        // or a status refresh succeeds; sweep them once the map gets large.
        if cache.len() >= CACHE_SWEEP_AT {
            cache.retain(|_, entry| entry.expires > now);
            cache.shrink_to_fit();
        }
        cache.insert(
            ip,
            CacheEntry {
                role,
                expires: now + ttl,
            },
        );
    }
}

fn next_refresh_delay(ready: bool, retry_backoff: &mut Duration) -> Duration {
    if ready {
        *retry_backoff = RETRY_INITIAL;
        REFRESH_INTERVAL
    } else {
        let delay = *retry_backoff;
        *retry_backoff = (*retry_backoff * 2).min(RETRY_MAX);
        delay
    }
}

fn is_tagged_devices_login(login: &str) -> bool {
    login.eq_ignore_ascii_case("tagged-devices")
}

fn parse_status(bytes: &[u8], owner_logins: &[String]) -> Result<SelfInfo, String> {
    let parsed: StatusFile =
        serde_json::from_slice(bytes).map_err(|err| format!("tailscale status json: {err}"))?;
    let mut ips = HashSet::new();
    for raw in &parsed.this.ips {
        match raw.parse::<IpAddr>() {
            Ok(ip) => {
                ips.insert(normalize(ip));
            }
            Err(err) => {
                warn!(addr = %raw, error = %err, "ignored tailscale self address");
            }
        }
    }
    let self_is_tagged = parsed
        .this
        .tags
        .as_ref()
        .is_some_and(|tags| !tags.is_empty())
        || parsed
            .user
            .values()
            .any(|u| u.id == parsed.this.user_id && is_tagged_devices_login(&u.login_name));
    let self_user_id = if self_is_tagged || parsed.this.user_id == 0 {
        0
    } else {
        parsed.this.user_id
    };
    let mut owner_user_ids = HashSet::new();
    if self_user_id != 0 {
        owner_user_ids.insert(self_user_id);
    }
    for user in parsed.user.values() {
        if user.id != 0
            && !is_tagged_devices_login(&user.login_name)
            && owner_logins.iter().any(|login| login == &user.login_name)
        {
            owner_user_ids.insert(user.id);
        }
    }
    let dns_name = magic_name(&parsed.this.dns_name);
    let (short_name, dns_suffix) = match dns_name.split_once('.') {
        Some((short, suffix)) => (short.to_string(), suffix.to_string()),
        None => (dns_name.clone(), String::new()),
    };
    Ok(SelfInfo {
        node_id: parsed.this.id,
        user_id: self_user_id,
        ips,
        owner_user_ids,
        dns_suffix,
        dns_name,
        short_name,
    })
}

fn decide(
    view: &WhoisView,
    self_info: Option<&SelfInfo>,
    owner_logins: &[String],
    owner_node_names: &HashSet<String>,
    guest_node_names: &HashSet<String>,
) -> Role {
    if guest_node_listed(&view.name, guest_node_names, self_info) {
        return Role::Guest;
    }
    if node_listed(&view.name, owner_node_names, self_info) {
        return Role::Owner;
    }
    let is_tagged_peer = is_tagged_devices_login(&view.login);
    if let Some(info) = self_info {
        let same_node = info.node_id != 0 && view.node_id == info.node_id;
        let same_human_user =
            !is_tagged_peer && info.user_id != 0 && view.node_user == info.user_id;
        let owner_uid =
            !is_tagged_peer && view.login_id != 0 && info.owner_user_ids.contains(&view.login_id);
        if same_node || same_human_user || owner_uid {
            return Role::Owner;
        }
    }
    if !is_tagged_peer
        && !view.login.is_empty()
        && owner_logins.iter().any(|login| login == &view.login)
    {
        return Role::Owner;
    }
    Role::Guest
}

fn is_machine_local(ip: IpAddr) -> bool {
    normalize(ip).is_loopback()
}

/// Loopback, or an address Tailscale hands out: 100.64.0.0/10 (CGNAT) or
/// fd7a:115c:a1e0::/48. The listeners sit on loopback and the Tailscale
/// addresses, but Linux delivers a packet for any local address on any
/// interface, so a LAN host that routes 100.64.x.x to this machine could reach
/// them; its address gives it away.
pub fn in_tailnet_or_loopback(ip: IpAddr) -> bool {
    match normalize(ip) {
        IpAddr::V4(v4) => {
            let [a, b, ..] = v4.octets();
            v4.is_loopback() || (a == 100 && (64..128).contains(&b))
        }
        IpAddr::V6(v6) => {
            let s = v6.segments();
            v6.is_loopback() || (s[0] == 0xfd7a && s[1] == 0x115c && s[2] == 0xa1e0)
        }
    }
}

pub fn normalize(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => v6
            .to_ipv4_mapped()
            .map(IpAddr::V4)
            .unwrap_or(IpAddr::V6(v6)),
        v4 => v4,
    }
}

async fn whois(tailscale: &Tailscale, ip: IpAddr) -> Result<Option<WhoisView>, String> {
    let addr = std::net::SocketAddr::new(ip, 1);
    let path = format!("/localapi/v0/whois?addr={}", urlencode(&addr.to_string()));
    let (status, bytes) = localapi_get(&tailscale.socket, &path, WHOIS_BODY_LIMIT).await?;
    if status == StatusCode::NOT_FOUND {
        return Ok(None);
    }
    if status != StatusCode::OK {
        return Err(format!("whois for {ip} returned {status}"));
    }
    let parsed: WhoisFile =
        serde_json::from_slice(&bytes).map_err(|err| format!("whois json for {ip}: {err}"))?;
    let Some(node) = parsed.node else {
        return Err(format!("whois for {ip} had no node"));
    };
    let (login, login_id) = match parsed.user_profile {
        Some(profile) => (profile.login_name, profile.id),
        None => (String::new(), 0),
    };
    Ok(Some(WhoisView {
        node_id: node.id,
        node_user: node.user,
        name: magic_name(&node.name),
        login,
        login_id,
    }))
}

/// Whether a node's MagicDNS name is listed as a guest override (denylist).
///
/// Unlike [`node_listed`] (used for owner allowlists), plain (dotless) entries
/// MUST fail CLOSED when `self_info` (and therefore this tailnet's DNS suffix)
/// is unavailable: we match on the first DNS label (and treat an empty node
/// name as listed) so a demoted device can never fall through to `owner_logins`
/// during a degraded boot window.
fn guest_node_listed(name: &str, listed: &HashSet<String>, self_info: Option<&SelfInfo>) -> bool {
    if listed.is_empty() {
        return false;
    }
    if name.is_empty() {
        return true;
    }
    let suffix = self_info.map(|info| info.dns_suffix.as_str()).unwrap_or("");
    let first_label = name.split('.').next().unwrap_or("");
    listed.iter().any(|entry| {
        let entry = entry.trim_end_matches('.').to_ascii_lowercase();
        if entry.is_empty() {
            return false;
        }
        if entry.contains('.') {
            name == entry
        } else if !suffix.is_empty() {
            name.len() == entry.len() + 1 + suffix.len()
                && name.starts_with(&entry)
                && name[entry.len()..].starts_with('.')
                && name.ends_with(suffix)
        } else {
            first_label == entry
        }
    })
}

/// Whether a node's MagicDNS name is listed. A plain entry (`old-myhost`)
/// means that name in this tailnet, so a device of another tailnet (a node shared
/// in) can never match it, whatever it calls itself; an entry with dots is a full
/// MagicDNS name. Without this tailnet's suffix (status unavailable) plain
/// entries match nothing, which fails closed for owner entries.
fn node_listed(name: &str, listed: &HashSet<String>, self_info: Option<&SelfInfo>) -> bool {
    if name.is_empty() {
        return false;
    }
    let suffix = self_info.map(|info| info.dns_suffix.as_str()).unwrap_or("");
    listed.iter().any(|entry| {
        let entry = entry.trim_end_matches('.').to_ascii_lowercase();
        if entry.contains('.') {
            name == entry
        } else {
            !suffix.is_empty()
                && name.len() == entry.len() + 1 + suffix.len()
                && name.starts_with(&entry)
                && name[entry.len()..].starts_with('.')
                && name.ends_with(suffix)
        }
    })
}

fn magic_name(name: &str) -> String {
    name.trim_end_matches('.').to_ascii_lowercase()
}

async fn localapi_get(
    socket: &str,
    path: &str,
    limit: usize,
) -> Result<(StatusCode, Bytes), String> {
    let socket = socket.to_string();
    let path = path.to_string();
    let result = tokio::time::timeout(WHOIS_TIMEOUT, async move {
        let stream = UnixStream::connect(&socket)
            .await
            .map_err(|err| format!("connect tailscaled: {err}"))?;
        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake::<_, Full<Bytes>>(io)
            .await
            .map_err(|err| format!("tailscaled handshake: {err}"))?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let request = Request::builder()
            .method(http::Method::GET)
            .uri(path)
            .header(http::header::HOST, "local-tailscaled.sock")
            .body(Full::new(Bytes::new()))
            .map_err(|err| format!("tailscaled request: {err}"))?;
        let response = sender
            .send_request(request)
            .await
            .map_err(|err| format!("tailscaled request failed: {err}"))?;
        let status = response.status();
        let bytes = Limited::new(response.into_body(), limit)
            .collect()
            .await
            .map_err(|err| format!("tailscaled body: {err}"))?
            .to_bytes();
        Ok::<_, String>((status, bytes))
    })
    .await;
    match result {
        Ok(inner) => inner,
        Err(_) => Err("tailscale localapi timed out".into()),
    }
}

fn urlencode(value: &str) -> String {
    let mut out = String::with_capacity(value.len() * 3);
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

#[derive(Deserialize)]
struct StatusFile {
    #[serde(rename = "Self")]
    this: StatusSelf,
    #[serde(rename = "User")]
    user: HashMap<String, StatusUser>,
}

#[derive(Deserialize)]
struct StatusSelf {
    #[serde(rename = "NodeID")]
    id: u64,
    #[serde(rename = "UserID")]
    user_id: u64,
    #[serde(rename = "TailscaleIPs")]
    ips: Vec<String>,
    #[serde(default, rename = "DNSName")]
    dns_name: String,
    #[serde(default, rename = "Tags")]
    tags: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct StatusUser {
    #[serde(rename = "ID")]
    id: u64,
    #[serde(rename = "LoginName")]
    login_name: String,
}

#[derive(Deserialize)]
struct WhoisFile {
    #[serde(rename = "Node")]
    node: Option<WhoisNode>,
    #[serde(rename = "UserProfile")]
    user_profile: Option<UserProfile>,
}

#[derive(Deserialize)]
struct WhoisNode {
    #[serde(rename = "ID")]
    id: u64,
    #[serde(rename = "User")]
    user: u64,
    #[serde(default, rename = "Name")]
    name: String,
}

#[derive(Deserialize)]
struct UserProfile {
    #[serde(rename = "ID")]
    id: u64,
    #[serde(default, rename = "LoginName")]
    login_name: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    const SUFFIX: &str = "tail111111.ts.net";

    fn view(login: &str, name: &str, node_id: u64, login_id: u64) -> WhoisView {
        WhoisView {
            node_id,
            node_user: node_id,
            name: magic_name(name),
            login: login.into(),
            login_id,
        }
    }

    fn self_info() -> SelfInfo {
        SelfInfo {
            node_id: 10,
            user_id: 10,
            ips: HashSet::new(),
            owner_user_ids: HashSet::from([10, 99]),
            dns_suffix: SUFFIX.into(),
            dns_name: format!("myhost.{SUFFIX}"),
            short_name: "myhost".into(),
        }
    }

    #[test]
    fn tailnet_ranges() {
        for ip in [
            "127.0.0.1",
            "::1",
            "::ffff:127.0.0.1",
            "100.64.0.1",
            "100.98.0.2",
            "100.127.255.255",
            "fd7a:115c:a1e0::2",
            "::ffff:100.98.0.1",
        ] {
            assert!(in_tailnet_or_loopback(ip.parse().unwrap()), "{ip}");
        }
        for ip in [
            "100.63.255.255",
            "100.128.0.1",
            "192.168.1.20",
            "10.0.0.5",
            "172.17.0.2",
            "fd7a:115c:a1e1::1",
            "fe80::1",
            "2001:db8::1",
            "::ffff:192.168.1.20",
        ] {
            assert!(!in_tailnet_or_loopback(ip.parse().unwrap()), "{ip}");
        }
    }

    #[test]
    fn owner_login_beats_everyone_else_and_failure_is_not_owner() {
        let logins = vec!["alice@github".into()];
        let owners = HashSet::new();
        let guests = HashSet::new();
        let info = self_info();
        assert_eq!(
            decide(
                &view("alice@github", "phone", 5, 99),
                Some(&info),
                &logins,
                &owners,
                &guests
            ),
            Role::Owner
        );
        assert_eq!(
            decide(
                &view("someone@github", "device-of-shared-to-user", 7, 3),
                Some(&info),
                &logins,
                &owners,
                &guests
            ),
            Role::Guest
        );
        assert_eq!(
            decide(
                &view("tagged-devices", "old-myhost", 8, 4),
                Some(&info),
                &logins,
                &owners,
                &guests
            ),
            Role::Guest
        );
        assert_eq!(
            decide(
                &view("myhost.tail111111.ts.net", "myhost", 10, 10),
                Some(&info),
                &logins,
                &owners,
                &guests
            ),
            Role::Owner
        );
    }

    #[test]
    fn node_name_overrides_can_demote_an_owner_login() {
        let logins = vec!["alice@github".into()];
        let owners = HashSet::new();
        let guests = HashSet::from(["Guest-Laptop".into()]);
        assert_eq!(
            decide(
                &view(
                    "alice@github",
                    "guest-laptop.tail111111.ts.net.",
                    5,
                    99
                ),
                Some(&self_info()),
                &logins,
                &owners,
                &guests
            ),
            Role::Guest
        );
    }

    #[test]
    fn node_names_match_only_control_names_in_this_tailnet() {
        let logins = vec!["alice@github".into()];
        let owners = HashSet::from(["old-myhost".into()]);
        let guests = HashSet::new();
        let info = self_info();
        let role = |view: &WhoisView, info: Option<&SelfInfo>| {
            decide(view, info, &logins, &owners, &guests)
        };
        // The owner's tagged machine, by its MagicDNS name in this tailnet.
        assert_eq!(
            role(
                &view("tagged-devices", "old-myhost.tail111111.ts.net.", 8, 4),
                Some(&info)
            ),
            Role::Owner
        );
        // A guest whose device calls itself old-myhost lives in another tailnet.
        assert_eq!(
            role(
                &view("someone@github", "old-myhost.tail222222.ts.net.", 7, 3),
                Some(&info)
            ),
            Role::Guest
        );
        // Look-alikes in this tailnet are different names.
        assert_eq!(
            role(
                &view("tagged-devices", "old-myhost-1.tail111111.ts.net.", 8, 4),
                Some(&info)
            ),
            Role::Guest
        );
        assert_eq!(
            role(
                &view("tagged-devices", "xold-myhost.tail111111.ts.net.", 8, 4),
                Some(&info)
            ),
            Role::Guest
        );
        // Without this tailnet's suffix a plain entry matches nothing (fail closed).
        assert_eq!(
            role(
                &view("tagged-devices", "old-myhost.tail111111.ts.net.", 8, 4),
                None
            ),
            Role::Guest
        );
        // A full name in the config matches that name exactly, any case.
        let full = HashSet::from(["Old-MyHost.tail111111.ts.net".into()]);
        assert_eq!(
            decide(
                &view("tagged-devices", "old-myhost.tail111111.ts.net.", 8, 4),
                None,
                &logins,
                &full,
                &guests
            ),
            Role::Owner
        );
    }

    #[test]
    fn guest_node_names_fail_closed_when_self_info_unavailable() {
        let logins = vec!["alice@github".into()];
        let owners = HashSet::new();
        let guests = HashSet::from(["Guest-Laptop".into()]);
        // Plain (dotless) guest_node_names MUST NOT fall through to owner_logins
        // when self_info is None (e.g. tailscaled status unavailable at boot).
        assert_eq!(
            decide(
                &view(
                    "alice@github",
                    "guest-laptop.tail111111.ts.net.",
                    5,
                    99
                ),
                None,
                &logins,
                &owners,
                &guests
            ),
            Role::Guest
        );
        // Empty node name also fails closed when guest_node_names is non-empty.
        assert_eq!(
            decide(
                &view("alice@github", "", 5, 99),
                None,
                &logins,
                &owners,
                &guests
            ),
            Role::Guest
        );
        // Unrelated device of the owner still resolves via owner_logins.
        assert_eq!(
            decide(
                &view("alice@github", "phone.tail111111.ts.net.", 6, 99),
                None,
                &logins,
                &owners,
                &guests
            ),
            Role::Owner
        );
    }

    #[test]
    fn login_id_zero_and_tagged_devices_do_not_escalate_to_owner() {
        let logins = vec!["alice@github".into()];
        let owners = HashSet::new();
        let guests = HashSet::new();

        // Even if owner_user_ids somehow held 0, a peer with login_id == 0
        // (missing UserProfile) must never match.
        let mut info_with_zero = self_info();
        info_with_zero.owner_user_ids.insert(0);
        assert_eq!(
            decide(
                &WhoisView {
                    node_id: 77,
                    node_user: 77,
                    name: format!("stranger.{SUFFIX}"),
                    login: String::new(),
                    login_id: 0,
                },
                Some(&info_with_zero),
                &logins,
                &owners,
                &guests
            ),
            Role::Guest
        );

        // If this host is tagged (`tagged-devices`), parse_status strips its
        // synthetic tagged-devices UserID so other tagged devices do NOT get Owner.
        let tagged_status = br#"{
            "Self": {
                "NodeID": 10,
                "UserID": 5555,
                "TailscaleIPs": ["100.64.0.10"],
                "DNSName": "gpu-box.tail111111.ts.net.",
                "Tags": ["tag:inference"]
            },
            "User": {
                "5555": {"ID": 5555, "LoginName": "tagged-devices"},
                "99": {"ID": 99, "LoginName": "alice@github"}
            }
        }"#;
        let tagged_info = parse_status(tagged_status, &logins).expect("parse tagged status");
        assert_eq!(tagged_info.user_id, 0);
        assert!(!tagged_info.owner_user_ids.contains(&5555));
        assert!(tagged_info.owner_user_ids.contains(&99));

        // Another tagged device sharing UserID 5555 stays Guest.
        assert_eq!(
            decide(
                &WhoisView {
                    node_id: 11,
                    node_user: 5555,
                    name: format!("other-tagged.{SUFFIX}"),
                    login: "tagged-devices".into(),
                    login_id: 5555,
                },
                Some(&tagged_info),
                &logins,
                &owners,
                &guests
            ),
            Role::Guest
        );
        // This host itself (same NodeID 10) is still Owner.
        assert_eq!(
            decide(
                &WhoisView {
                    node_id: 10,
                    node_user: 5555,
                    name: format!("gpu-box.{SUFFIX}"),
                    login: "tagged-devices".into(),
                    login_id: 5555,
                },
                Some(&tagged_info),
                &logins,
                &owners,
                &guests
            ),
            Role::Owner
        );
        // Human owner login still gets Owner on a tagged host.
        assert_eq!(
            decide(
                &WhoisView {
                    node_id: 12,
                    node_user: 99,
                    name: format!("laptop.{SUFFIX}"),
                    login: "alice@github".into(),
                    login_id: 99,
                },
                Some(&tagged_info),
                &logins,
                &owners,
                &guests
            ),
            Role::Owner
        );
        // Also detect tagged-devices via User map even when Tags is null/omitted.
        let tagged_via_user_only = br#"{
            "Self": {
                "NodeID": 10,
                "UserID": 5555,
                "TailscaleIPs": ["100.64.0.10"],
                "DNSName": "gpu-box.tail111111.ts.net.",
                "Tags": null
            },
            "User": {
                "5555": {"ID": 5555, "LoginName": "tagged-devices"}
            }
        }"#;
        let tagged_info2 = parse_status(tagged_via_user_only, &logins).expect("parse null tags");
        assert_eq!(tagged_info2.user_id, 0);
        assert!(!tagged_info2.owner_user_ids.contains(&5555));

        // Even if SelfInfo had a non-zero user_id equal to a tagged peer's
        // node_user, decide() still refuses to grant Owner to `tagged-devices`.
        let mut fake_tagged_info = self_info();
        fake_tagged_info.user_id = 5555;
        fake_tagged_info.owner_user_ids.insert(5555);
        assert_eq!(
            decide(
                &WhoisView {
                    node_id: 99,
                    node_user: 5555,
                    name: format!("random-tagged.{SUFFIX}"),
                    login: "tagged-devices".into(),
                    login_id: 5555,
                },
                Some(&fake_tagged_info),
                &logins,
                &owners,
                &guests
            ),
            Role::Guest
        );
    }

    #[test]
    fn refresh_backoff_doubles_from_2s_to_60s_and_resets_when_ready() {
        let mut backoff = RETRY_INITIAL;
        let expected = [2, 4, 8, 16, 32, 60, 60];
        for secs in expected {
            assert_eq!(
                next_refresh_delay(false, &mut backoff),
                Duration::from_secs(secs)
            );
        }
        // Once ready, returns normal 300s interval and resets backoff to 2s.
        assert_eq!(
            next_refresh_delay(true, &mut backoff),
            Duration::from_secs(300)
        );
        assert_eq!(backoff, Duration::from_secs(2));
        // If not ready again, starts back at 2s.
        assert_eq!(
            next_refresh_delay(false, &mut backoff),
            Duration::from_secs(2)
        );
    }

    #[test]
    fn loopback_and_mapped_loopback_are_local() {
        assert!(is_machine_local("127.0.0.1".parse().unwrap()));
        assert!(is_machine_local("127.0.0.2".parse().unwrap()));
        assert!(is_machine_local("::1".parse().unwrap()));
        assert!(is_machine_local("::ffff:127.0.0.1".parse().unwrap()));
        assert!(!is_machine_local("192.0.2.10".parse().unwrap()));
        assert_eq!(
            normalize("::ffff:192.0.2.10".parse().unwrap()),
            "192.0.2.10".parse::<IpAddr>().unwrap()
        );
    }

    #[tokio::test]
    async fn live_whois_classifies_this_node_and_unknown_peers() {
        if !std::path::Path::new("/run/tailscale/tailscaled.sock").exists() {
            return;
        }
        let identity = Identity::tailscale(
            "/run/tailscale/tailscaled.sock".into(),
            vec![],
            vec![],
            vec![],
        );
        identity.refresh_self().await.expect("tailscale status");
        assert!(identity.ready());
        // Loopback is always the owner.
        assert_eq!(
            identity.classify("127.0.0.1".parse().unwrap()).await,
            Role::Owner
        );
        // This machine's own Tailscale addresses are the owner. Read them at
        // runtime so the test carries no identifying addresses.
        let own_ips: Vec<IpAddr> = match &*identity.inner {
            Inner::Tailscale(t) => t
                .lock_self()
                .as_ref()
                .map(|info| info.ips.iter().copied().collect())
                .unwrap_or_default(),
            #[cfg(test)]
            Inner::Fn(_) => vec![],
        };
        for ip in own_ips {
            assert_eq!(identity.classify(ip).await, Role::Owner);
        }
        // A Tailscale-range address with no whois result is a guest, and so is
        // any address off the tailnet.
        assert_eq!(
            identity.classify("100.98.0.2".parse().unwrap()).await,
            Role::Guest
        );
        assert_eq!(
            identity.classify("192.0.2.10".parse().unwrap()).await,
            Role::Guest
        );
    }
}
