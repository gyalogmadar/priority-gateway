//! Request checks and header filtering.
//!
//! Identity comes from the accepted socket, never from a client header. Forwarding
//! headers are stripped and replaced with that socket address. The origin-form
//! check refuses absolute URLs so a client cannot retarget the upstream.

use http::header::{
    HeaderMap, HeaderName, HeaderValue, CONNECTION, CONTENT_LENGTH, TRANSFER_ENCODING,
};
use http::{Method, Uri};

const HOP_BY_HOP: &[&str] = &[
    "connection",
    "proxy-connection",
    "keep-alive",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "proxy-authenticate",
    "proxy-authorization",
];

const FORWARDED: &[&str] = &[
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-real-ip",
    "cf-connecting-ip",
    "true-client-ip",
    "x-original-forwarded-for",
    "x-priority",
];

pub fn is_safe_origin_form(uri: &Uri) -> bool {
    if uri.scheme().is_some() || uri.authority().is_some() {
        return false;
    }
    match uri.path() {
        "" => false,
        path if path.starts_with('/') && !path.starts_with("//") => {
            !path.as_bytes().contains(&b'\\')
        }
        _ => false,
    }
}

/// What a guest may ask the backend for: generation, token counting and model
/// descriptions. The rest of the backend is the owner's alone: its request
/// monitor holds every prompt and answer, and it has logs, load, unload, sleep,
/// VRAM, trace and pricing controls, behind no key of its own.
pub fn guest_may_use(method: &Method, path: &str) -> bool {
    const GENERATE: &[&str] = &[
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/responses",
        "/chat/completions",
        "/completions",
        "/completion",
        "/tokenize",
        "/detokenize",
        "/apply-template",
        "/api/chat",
        "/api/generate",
        "/api/v1/generate",
        "/api/extra/generate/stream",
        "/api/extra/tokencount",
    ];
    const DESCRIBE: &[&str] = &[
        "/models",
        "/v1/models",
        "/api/tags",
        "/api/show",
        "/api/version",
        "/api/v1/models",
        "/api/extra/version",
        "/version",
        "/props",
        "/v1/props",
        "/health",
        "/healthz",
    ];
    let path = match path.strip_suffix('/') {
        Some(trimmed) if !trimmed.is_empty() => trimmed,
        _ => path,
    };
    let read = matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS);
    if GENERATE.contains(&path) || DESCRIBE.contains(&path) {
        return read || *method == Method::POST;
    }
    // One model's description; never a POST, which on /models/... loads or unloads.
    read && (path.starts_with("/v1/models/") || path.starts_with("/models/"))
        && !has_dot_segment(path)
}

/// Request fields that set how many tokens a generation may produce, across
/// the OpenAI, Anthropic, llama.cpp and KoboldAI APIs the backend speaks.
const OUTPUT_LIMIT_FIELDS: &[&str] = &[
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "n_predict",
    "max_length",
];

/// Where a generation route takes its output limit when a request names none.
enum LimitField {
    Top(&'static str),
    /// Ollama: `options.num_predict`.
    OllamaOptions,
}

fn output_limit_field(path: &str) -> Option<LimitField> {
    let path = match path.strip_suffix('/') {
        Some(trimmed) if !trimmed.is_empty() => trimmed,
        _ => path,
    };
    Some(match path {
        "/v1/chat/completions"
        | "/chat/completions"
        | "/v1/completions"
        | "/completions"
        | "/v1/messages" => LimitField::Top("max_tokens"),
        "/v1/responses" => LimitField::Top("max_output_tokens"),
        "/completion" => LimitField::Top("n_predict"),
        "/api/v1/generate" | "/api/extra/generate/stream" => LimitField::Top("max_length"),
        "/api/chat" | "/api/generate" => LimitField::OllamaOptions,
        _ => return None,
    })
}

/// Lower a limit above `cap` to `cap`. Null and negative limits (llama.cpp and
/// Ollama read -1 as "until the context is full") count as above it; any other
/// value is left for the backend to judge. True when the value changed.
fn clamp_limit(value: &mut serde_json::Value, cap: u64) -> bool {
    use serde_json::Value;
    let over = match value {
        Value::Null => true,
        Value::Number(number) => match number.as_u64() {
            Some(limit) => limit > cap,
            None => number
                .as_f64()
                .is_some_and(|limit| limit < 0.0 || limit > cap as f64),
        },
        _ => false,
    };
    if over {
        *value = Value::from(cap);
    }
    over
}

/// Bound a guest's generation at `cap` tokens: lower a larger limit, and add
/// one to a request that sets none. A reply the model never ends (a repetition
/// loop runs until the context is full) would otherwise hold the guest slot
/// for minutes. Returns the rewritten body, or None when nothing changed, the
/// route does not generate, or the body is not a JSON object.
pub fn cap_output_tokens(path: &str, body: &[u8], cap: u64) -> Option<Vec<u8>> {
    let field = output_limit_field(path)?;
    let mut value: serde_json::Value = serde_json::from_slice(body).ok()?;
    let object = value.as_object_mut()?;
    let mut named = false;
    let mut changed = false;
    for name in OUTPUT_LIMIT_FIELDS {
        if let Some(limit) = object.get_mut(*name) {
            named = true;
            changed |= clamp_limit(limit, cap);
        }
    }
    if let Some(limit) = object
        .get_mut("options")
        .and_then(|options| options.as_object_mut())
        .and_then(|options| options.get_mut("num_predict"))
    {
        named = true;
        changed |= clamp_limit(limit, cap);
    }
    if !named {
        match field {
            LimitField::Top(name) => {
                object.insert(name.to_string(), cap.into());
                changed = true;
            }
            LimitField::OllamaOptions => {
                let options = object
                    .entry("options")
                    .or_insert_with(|| serde_json::Value::Object(Default::default()));
                if let Some(options) = options.as_object_mut() {
                    options.insert("num_predict".to_string(), cap.into());
                    changed = true;
                }
            }
        }
    }
    if !changed {
        return None;
    }
    serde_json::to_vec(&value).ok()
}

/// The host name of a `Host` value or an origin's authority: lowercase, without
/// port, brackets or trailing dot. None when it is not a plain host[:port].
pub fn authority_name(authority: &str) -> Option<String> {
    let authority = authority.trim();
    let name = if let Some(rest) = authority.strip_prefix('[') {
        let (inside, after) = rest.split_once(']')?;
        if !(after.is_empty() || after.strip_prefix(':').is_some_and(is_port)) {
            return None;
        }
        inside
    } else {
        match authority.split_once(':') {
            Some((name, port)) if is_port(port) => name,
            Some(_) => return None,
            None => authority,
        }
    };
    let name = name.strip_suffix('.').unwrap_or(name).to_ascii_lowercase();
    let plain = !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b':'));
    plain.then_some(name)
}

fn is_port(port: &str) -> bool {
    !port.is_empty() && port.len() <= 5 && port.bytes().all(|b| b.is_ascii_digit())
}

/// The host name of an http(s) `Origin`, `Ok(None)` for another scheme (no web
/// site can send one; desktop apps do), `Err` for `null` or anything malformed.
pub fn origin_name(origin: &str) -> Result<Option<String>, ()> {
    let origin = origin.trim();
    let origin = origin.strip_suffix('/').unwrap_or(origin);
    let (scheme, rest) = origin.split_once("://").ok_or(())?;
    let scheme = scheme.to_ascii_lowercase();
    if scheme.is_empty()
        || !scheme
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"+-.".contains(&b))
    {
        return Err(());
    }
    if scheme != "http" && scheme != "https" {
        return Ok(None);
    }
    authority_name(rest).map(Some).ok_or(())
}

/// Whether a request carries a body (a GET to a diagnostics path has none).
pub fn has_body(headers: &HeaderMap) -> bool {
    headers.contains_key(TRANSFER_ENCODING)
        || headers
            .get_all(CONTENT_LENGTH)
            .iter()
            .any(|value| value.as_bytes() != b"0")
}

pub fn is_bypassed(method: &http::Method, path: &str) -> bool {
    if *method != http::Method::GET && *method != http::Method::HEAD {
        return false;
    }
    matches!(
        path,
        "/health" | "/healthz" | "/metrics" | "/slots" | "/props" | "/v1/models"
    ) || (path.starts_with("/v1/models/") && !has_dot_segment(path))
}

/// Whether a path has a `.` or `..` segment, plain or percent-encoded. The
/// prefix rules (`/v1/models/...`) must not reach another route through an
/// upstream that normalizes the path.
pub fn has_dot_segment(path: &str) -> bool {
    path.split('/').any(|segment| {
        let lower = segment.to_ascii_lowercase().replace("%2e", ".");
        lower == "." || lower == ".."
    })
}

pub fn content_length(headers: &HeaderMap) -> Result<Option<u64>, ()> {
    let mut values = headers.get_all(CONTENT_LENGTH).iter();
    let Some(first) = values.next() else {
        return Ok(None);
    };
    if values.next().is_some() {
        return Err(());
    }
    let text = std::str::from_utf8(first.as_bytes()).map_err(|_| ())?;
    let length: u64 = text.parse().map_err(|_| ())?;
    Ok(Some(length))
}

pub fn strip_request_headers(headers: &mut HeaderMap) {
    strip_hop_by_hop(headers);
    for name in FORWARDED {
        headers.remove(*name);
    }
    headers.remove("accept-encoding");
    headers.remove("expect");
}

pub fn strip_response_headers(headers: &mut HeaderMap) {
    strip_hop_by_hop(headers);
}

fn strip_hop_by_hop(headers: &mut HeaderMap) {
    let extras = connection_tokens(headers);
    for name in extras {
        headers.remove(name);
    }
    for name in HOP_BY_HOP {
        headers.remove(*name);
    }
}

fn connection_tokens(headers: &HeaderMap) -> Vec<HeaderName> {
    let mut names = Vec::new();
    for value in headers.get_all(CONNECTION) {
        let Ok(text) = value.to_str() else {
            continue;
        };
        for part in text.split(',') {
            let token = part.trim();
            if token.is_empty() {
                continue;
            }
            if let Ok(name) = HeaderName::from_bytes(token.as_bytes()) {
                names.push(name);
            }
        }
    }
    names
}

pub fn set_content_length(headers: &mut HeaderMap, len: usize) {
    headers.remove(TRANSFER_ENCODING);
    headers.insert(
        CONTENT_LENGTH,
        HeaderValue::from_str(&len.to_string()).expect("length is decimal"),
    );
}

pub fn peer_forwarded_for(peer: std::net::IpAddr) -> HeaderValue {
    HeaderValue::from_str(&peer.to_string()).expect("ip address is a valid header value")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capped(path: &str, body: &str) -> Option<serde_json::Value> {
        cap_output_tokens(path, body.as_bytes(), 1000)
            .map(|bytes| serde_json::from_slice(&bytes).unwrap())
    }

    #[test]
    fn guest_output_limit_is_added_or_lowered() {
        // No limit named: the route's own field is added.
        let body = capped("/v1/chat/completions", r#"{"messages":[],"stream":true}"#).unwrap();
        assert_eq!(body["max_tokens"], 1000);
        assert_eq!(body["stream"], true);
        assert_eq!(
            capped("/v1/responses", "{}").unwrap()["max_output_tokens"],
            1000
        );
        assert_eq!(capped("/completion", "{}").unwrap()["n_predict"], 1000);
        assert_eq!(
            capped("/api/v1/generate", "{}").unwrap()["max_length"],
            1000
        );
        assert_eq!(
            capped("/api/chat", "{}").unwrap()["options"]["num_predict"],
            1000
        );
        let body = capped("/api/generate", r#"{"options":{"temperature":0.7}}"#).unwrap();
        assert_eq!(body["options"]["num_predict"], 1000);
        assert_eq!(body["options"]["temperature"], 0.7);
        assert_eq!(
            capped("/v1/chat/completions/", "{}").unwrap()["max_tokens"],
            1000
        );

        // Too large, unbounded or null: lowered to the cap.
        assert_eq!(
            capped("/v1/messages", r#"{"max_tokens":250000}"#).unwrap()["max_tokens"],
            1000
        );
        assert_eq!(
            capped("/completion", r#"{"n_predict":-1}"#).unwrap()["n_predict"],
            1000
        );
        assert_eq!(
            capped("/v1/chat/completions", r#"{"max_tokens":null}"#).unwrap()["max_tokens"],
            1000
        );
        assert_eq!(
            capped("/v1/chat/completions", r#"{"max_tokens":5e9}"#).unwrap()["max_tokens"],
            1000
        );
        assert_eq!(
            capped("/api/chat", r#"{"options":{"num_predict":-2}}"#).unwrap()["options"]
                ["num_predict"],
            1000
        );
        // A duplicate key cannot slip a second, larger limit past the cap.
        let body = capped(
            "/v1/chat/completions",
            r#"{"max_tokens":10,"max_tokens":999999}"#,
        )
        .unwrap();
        assert_eq!(body["max_tokens"], 1000);
        // Each field present is bounded, and none is added beside them.
        let body = capped(
            "/v1/chat/completions",
            r#"{"max_completion_tokens":2000000,"max_tokens":50}"#,
        )
        .unwrap();
        assert_eq!(body["max_completion_tokens"], 1000);
        assert_eq!(body["max_tokens"], 50);
    }

    #[test]
    fn guest_output_limit_leaves_the_rest_alone() {
        // Within the cap, or a field the backend reads itself: untouched.
        assert_eq!(
            capped("/v1/chat/completions", r#"{"max_tokens":1000}"#),
            None
        );
        assert_eq!(
            capped("/v1/chat/completions", r#"{"max_completion_tokens":20}"#),
            None
        );
        assert_eq!(capped("/v1/chat/completions", r#"{"max_tokens":0}"#), None);
        assert_eq!(
            capped("/v1/chat/completions", r#"{"max_tokens":"lots"}"#),
            None
        );
        // Not a generation route, not a JSON object, not JSON.
        assert_eq!(capped("/v1/messages/count_tokens", "{}"), None);
        assert_eq!(capped("/tokenize", "{}"), None);
        assert_eq!(capped("/v1/models", "{}"), None);
        assert_eq!(capped("/v1/chat/completions", "[1,2]"), None);
        assert_eq!(capped("/v1/chat/completions", "not json"), None);
        assert_eq!(capped("/v1/chat/completions", ""), None);
        assert_eq!(capped("/api/chat", r#"{"options":"fast"}"#), None);
    }

    #[test]
    fn dot_segments_leave_the_prefix_routes() {
        assert!(is_bypassed(&http::Method::GET, "/v1/models/qwen4-35b-a3b"));
        assert!(is_bypassed(&http::Method::GET, "/v1/models/qwen3.6-27b"));
        for path in [
            "/v1/models/../../api/monitor",
            "/v1/models/%2e%2e/x",
            "/v1/models/%2E./x",
            "/v1/models/./x",
        ] {
            assert!(!is_bypassed(&http::Method::GET, path), "{path}");
            assert!(!guest_may_use(&Method::GET, path), "{path}");
        }
        assert!(guest_may_use(&Method::GET, "/models/qwen3.6-27b"));
    }

    #[test]
    fn authority_and_origin_names() {
        assert_eq!(
            authority_name("LocalHost:8081").as_deref(),
            Some("localhost")
        );
        assert_eq!(
            authority_name("myhost.tail111111.ts.net.").as_deref(),
            Some("myhost.tail111111.ts.net")
        );
        assert_eq!(authority_name("[::1]:8081").as_deref(), Some("::1"));
        assert_eq!(
            authority_name("[fd7a:115c:a1e0::1]").as_deref(),
            Some("fd7a:115c:a1e0::1")
        );
        assert_eq!(
            authority_name("100.98.0.1:8081").as_deref(),
            Some("100.98.0.1")
        );
        for bad in [
            "",
            ":8081",
            "a:b",
            "::1",
            "[::1",
            "[::1]x",
            "u@host",
            "host/path",
            "host:123456",
            "a b",
        ] {
            assert_eq!(authority_name(bad), None, "{bad:?}");
        }
        assert_eq!(
            origin_name("http://localhost:3000"),
            Ok(Some("localhost".into()))
        );
        assert_eq!(
            origin_name("HTTPS://Example.COM/"),
            Ok(Some("example.com".into()))
        );
        assert_eq!(origin_name("app://obsidian.md"), Ok(None));
        assert_eq!(origin_name("null"), Err(()));
        assert_eq!(origin_name("http://"), Err(()));
        assert_eq!(origin_name("://x"), Err(()));
    }

    #[test]
    fn guest_routes() {
        let (get, post, del) = (Method::GET, Method::POST, Method::DELETE);
        assert!(guest_may_use(&post, "/v1/chat/completions"));
        assert!(guest_may_use(&post, "/v1/messages/"));
        assert!(guest_may_use(&post, "/api/show"));
        assert!(guest_may_use(&get, "/models"));
        assert!(guest_may_use(&get, "/v1/models/qwen"));
        assert!(!guest_may_use(&post, "/models/load"));
        assert!(!guest_may_use(&post, "/v1/models/x"));
        assert!(!guest_may_use(&del, "/v1/chat/completions"));
        for path in [
            "/api/monitor",
            "/api/monitor/clear",
            "/api/logs",
            "/api/logs/stream",
            "/api/state/stream",
            "/unload",
            "/load",
            "/sleep",
            "/wake",
            "/v1/vram",
            "/v1/trace",
            "/api/pricing",
            "/api/totals-reset",
            "/v1/answer_now",
            "/v1/responses/abc",
            "/",
            "/web/x",
            "/slots",
            "/metrics",
            "/v1/status",
            "/status",
        ] {
            assert!(!guest_may_use(&get, path), "{path}");
            assert!(!guest_may_use(&post, path), "{path}");
        }
    }
    use http::header::HeaderValue as HV;

    #[test]
    fn origin_form_rejects_absolute_urls() {
        assert!(is_safe_origin_form(
            &"/v1/chat/completions".parse().unwrap()
        ));
        assert!(is_safe_origin_form(&"/v1/models?x=1".parse().unwrap()));
        assert!(!is_safe_origin_form(
            &"http://evil/v1/chat/completions".parse().unwrap()
        ));
        assert!(!is_safe_origin_form(
            &"https://127.0.0.1/health".parse().unwrap()
        ));
        assert!(!is_safe_origin_form(&"*".parse().unwrap()));
    }

    #[test]
    fn strips_spoofed_forwarding_and_hop_headers() {
        let mut headers = HeaderMap::new();
        headers.insert("x-forwarded-for", HV::from_static("1.2.3.4"));
        headers.insert("x-real-ip", HV::from_static("1.2.3.4"));
        headers.insert("connection", HV::from_static("close, x-secret"));
        headers.insert("x-secret", HV::from_static("nope"));
        headers.insert("accept-encoding", HV::from_static("gzip"));
        headers.insert("content-type", HV::from_static("application/json"));
        strip_request_headers(&mut headers);
        assert!(headers.get("x-forwarded-for").is_none());
        assert!(headers.get("x-real-ip").is_none());
        assert!(headers.get("x-secret").is_none());
        assert!(headers.get("accept-encoding").is_none());
        assert!(headers.get("connection").is_none());
        assert_eq!(headers.get("content-type").unwrap(), "application/json");
    }

    #[test]
    fn bypass_is_only_cheap_reads() {
        assert!(is_bypassed(&http::Method::GET, "/health"));
        assert!(is_bypassed(&http::Method::HEAD, "/v1/models"));
        assert!(is_bypassed(&http::Method::GET, "/v1/models/foo"));
        assert!(!is_bypassed(&http::Method::POST, "/health"));
        assert!(!is_bypassed(&http::Method::GET, "/v1/chat/completions"));
        assert!(!is_bypassed(&http::Method::GET, "/Health"));
    }
}
