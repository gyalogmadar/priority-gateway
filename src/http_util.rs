//! Request checks and header filtering.
//!
//! Identity comes from the accepted socket, never from a client header. Forwarding
//! headers are stripped and replaced with that socket address. The origin-form
//! check refuses absolute URLs so a client cannot retarget the upstream.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;

use http::header::{
    HeaderMap, HeaderName, HeaderValue, CONNECTION, CONTENT_LENGTH, TRANSFER_ENCODING,
};
use http::{Method, Uri};
use serde::de::{self, Deserialize, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::ser::{Serialize, Serializer};
use serde_json::value::RawValue;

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

/// Trim a single trailing slash from non-root paths for route matching.
fn trim_trailing_slash(path: &str) -> &str {
    match path.strip_suffix('/') {
        Some(trimmed) if !trimmed.is_empty() => trimmed,
        _ => path,
    }
}

/// True when `path` is a single safe path segment directly beneath `prefix`
/// (which must end with `'/'`). Rejects empty segments, nested `/` segments,
/// dot segments, `//`, backslashes, and percent-encoded separators or NUL.
fn is_single_segment_under(path: &str, prefix: &str) -> bool {
    if has_dot_segment(path) {
        return false;
    }
    let Some(rest) = path.strip_prefix(prefix) else {
        return false;
    };
    !rest.is_empty() && !rest.contains('/')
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
        "/api/version",
        "/api/v1/models",
        "/api/extra/version",
        "/version",
        "/props",
        "/v1/props",
        "/health",
        "/healthz",
    ];
    if has_dot_segment(path) {
        return false;
    }
    let trimmed = trim_trailing_slash(path);
    if trimmed == "/api/show" {
        return *method == Method::POST;
    }
    if GENERATE.contains(&trimmed) {
        return matches!(*method, Method::POST | Method::OPTIONS);
    }
    let read = matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS);
    if DESCRIBE.contains(&trimmed) {
        return read;
    }
    // One model's description; never a POST, which on /models/... loads or unloads.
    read && (is_single_segment_under(trimmed, "/v1/models/")
        || is_single_segment_under(trimmed, "/models/"))
}

/// Routes that do not execute GPU inference and should use the non-GPU
/// concurrency pool rather than holding GPU scheduler slots.
///
/// NOTE: This is a resource classification, NOT an authorization check.
/// Callers must still enforce identity, `guest_may_use`, and origin/host checks
/// before dispatching to the non-GPU pool.
pub fn is_non_gpu_route(method: &Method, path: &str) -> bool {
    if *method == Method::OPTIONS {
        return true;
    }
    if has_dot_segment(path) {
        return false;
    }
    let trimmed = trim_trailing_slash(path);
    if matches!(*method, Method::GET | Method::HEAD) {
        if trimmed == "/" {
            return true;
        }
        if trimmed == "/web" || trimmed.starts_with("/web/") {
            return true;
        }
        if matches!(
            trimmed,
            "/health"
                | "/healthz"
                | "/metrics"
                | "/slots"
                | "/status"
                | "/v1/status"
                | "/props"
                | "/v1/props"
                | "/models"
                | "/v1/models"
                | "/api/v1/models"
                | "/api/tags"
                | "/api/version"
                | "/api/extra/version"
                | "/version"
                | "/api/logs"
                | "/api/logs/stream"
                | "/api/state/stream"
                | "/api/monitor"
                | "/v1/vram"
                | "/v1/trace"
                | "/api/pricing"
        ) {
            return true;
        }
        return is_single_segment_under(trimmed, "/v1/models/")
            || is_single_segment_under(trimmed, "/models/");
    }
    if *method == Method::POST {
        return matches!(
            trimmed,
            "/v1/messages/count_tokens"
                | "/tokenize"
                | "/detokenize"
                | "/apply-template"
                | "/api/extra/tokencount"
                | "/api/show"
        );
    }
    false
}

/// Errors returned by [`cap_output_tokens_checked`] when a guest generation
/// request body cannot be safely inspected and bounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapError {
    /// The body is empty, starts with a UTF-8 BOM, is invalid UTF-8, or is not
    /// syntactically valid JSON.
    InvalidJson,
    /// The body is valid JSON, but its top-level value is not an object.
    NotObject,
}

impl fmt::Display for CapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson => f.write_str("invalid JSON request body"),
            Self::NotObject => f.write_str("request body must be a JSON object"),
        }
    }
}

impl std::error::Error for CapError {}

/// Route-scoped output-token limit specification.
#[derive(Clone, Copy)]
enum RouteLimitSpec {
    /// OpenAI `/v1/chat/completions` & `/chat/completions`:
    /// accepts `max_completion_tokens` and/or `max_tokens`; defaults to `max_tokens`.
    OpenAiChat,
    /// Single top-level limit field (e.g. `max_tokens`, `max_output_tokens`,
    /// `n_predict`, `max_length`).
    SingleTop(&'static str),
    /// Anthropic `/v1/messages`: `max_tokens` plus `thinking.budget_tokens < max_tokens`.
    AnthropicMessages,
    /// Ollama `/api/chat` & `/api/generate`: `options.num_predict`.
    OllamaOptions,
}

fn route_limit_spec(path: &str) -> Option<RouteLimitSpec> {
    let path = trim_trailing_slash(path);
    Some(match path {
        "/v1/chat/completions" | "/chat/completions" => RouteLimitSpec::OpenAiChat,
        "/v1/completions" | "/completions" => RouteLimitSpec::SingleTop("max_tokens"),
        "/v1/messages" => RouteLimitSpec::AnthropicMessages,
        "/v1/responses" => RouteLimitSpec::SingleTop("max_output_tokens"),
        "/completion" => RouteLimitSpec::SingleTop("n_predict"),
        "/api/v1/generate" | "/api/extra/generate/stream" => {
            RouteLimitSpec::SingleTop("max_length")
        }
        "/api/chat" | "/api/generate" => RouteLimitSpec::OllamaOptions,
        _ => return None,
    })
}

/// Whether `path` is a token-generating route whose guest requests must have
/// their output token limit bounded.
pub fn is_generation_route(path: &str) -> bool {
    route_limit_spec(path).is_some()
}

/// A JSON object key that records whether the wire form used escape sequences.
struct JsonKey<'de> {
    text: Cow<'de, str>,
    escaped: bool,
}

impl<'de> Deserialize<'de> for JsonKey<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;
        impl<'de> Visitor<'de> for KeyVisitor {
            type Value = JsonKey<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object key")
            }

            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(JsonKey {
                    text: Cow::Borrowed(v),
                    escaped: false,
                })
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(JsonKey {
                    text: Cow::Owned(v.to_owned()),
                    escaped: true,
                })
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(JsonKey {
                    text: Cow::Owned(v),
                    escaped: true,
                })
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

/// A top-level JSON field value, borrowed verbatim from the request slice
/// unless rewritten. Avoids DOM allocation for large fields like `messages`.
enum RawField<'a> {
    Borrowed(&'a RawValue),
    Owned(Box<RawValue>),
}

impl<'a> RawField<'a> {
    fn as_raw(&self) -> &RawValue {
        match self {
            Self::Borrowed(raw) => raw,
            Self::Owned(raw) => raw,
        }
    }

    fn from_u64(n: u64) -> Self {
        let raw = RawValue::from_string(n.to_string()).expect("decimal u64 is valid JSON");
        Self::Owned(raw)
    }
}

impl Serialize for RawField<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_raw().serialize(serializer)
    }
}

struct TopObject<'de> {
    fields: BTreeMap<Cow<'de, str>, RawField<'de>>,
    /// True if duplicate keys or escaped keys were seen, requiring canonical
    /// re-emission even if the surviving limit value is within `cap`.
    needs_canonicalize: bool,
}

enum TopValue<'de> {
    Object(TopObject<'de>),
    NotObject,
}

impl<'de> Deserialize<'de> for TopValue<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TopVisitor;
        impl<'de> Visitor<'de> for TopVisitor {
            type Value = TopValue<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON value")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut fields = BTreeMap::new();
                let mut needs_canonicalize = false;
                while let Some((key, value)) = map.next_entry::<JsonKey<'de>, &'de RawValue>()? {
                    if key.escaped {
                        needs_canonicalize = true;
                    }
                    if fields.insert(key.text, RawField::Borrowed(value)).is_some() {
                        needs_canonicalize = true;
                    }
                }
                Ok(TopValue::Object(TopObject {
                    fields,
                    needs_canonicalize,
                }))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(TopValue::NotObject)
            }

            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(TopValue::NotObject)
            }
            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(TopValue::NotObject)
            }
            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(TopValue::NotObject)
            }
            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(TopValue::NotObject)
            }
            fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
                Ok(TopValue::NotObject)
            }
            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(TopValue::NotObject)
            }
        }
        deserializer.deserialize_any(TopVisitor)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LimitState {
    /// Positive whole number within `1..=max_allowed`.
    Valid(u64),
    /// Explicit JSON `null`.
    Null,
    /// Zero, negative, fractional, above `max_allowed`, non-finite, or non-number.
    OutOfBounds,
}

fn classify_limit(raw: &RawValue, max_allowed: u64) -> LimitState {
    let text = raw.get();
    if text == "null" {
        return LimitState::Null;
    }
    let Ok(value) = serde_json::from_str::<serde_json::Value>(text) else {
        return LimitState::OutOfBounds;
    };
    match value {
        serde_json::Value::Null => LimitState::Null,
        serde_json::Value::Number(num) => {
            if let Some(u) = num.as_u64() {
                if u >= 1 && u <= max_allowed {
                    LimitState::Valid(u)
                } else {
                    LimitState::OutOfBounds
                }
            } else if num.as_i64().is_some() {
                // Non-negative integers were handled by `as_u64`; remaining i64s are negative.
                LimitState::OutOfBounds
            } else if let Some(f) = num.as_f64() {
                if f.is_finite() && f >= 1.0 && f <= max_allowed as f64 && f.fract() == 0.0 {
                    LimitState::Valid(f as u64)
                } else {
                    LimitState::OutOfBounds
                }
            } else {
                LimitState::OutOfBounds
            }
        }
        _ => LimitState::OutOfBounds,
    }
}

/// Clamp a single top-level field to `1..=cap`, inserting `cap` if absent or
/// replacing null / `<= 0` / `> cap` / non-number values with `cap`.
/// Returns `(effective_limit, changed)`.
fn enforce_single_field(
    fields: &mut BTreeMap<Cow<'_, str>, RawField<'_>>,
    name: &'static str,
    cap: u64,
) -> (u64, bool) {
    match fields.get(name).map(|f| classify_limit(f.as_raw(), cap)) {
        Some(LimitState::Valid(v)) => (v, false),
        _ => {
            fields.insert(Cow::Borrowed(name), RawField::from_u64(cap));
            (cap, true)
        }
    }
}

/// Bound a guest's generation at `cap` tokens using shallow top-level JSON
/// deserialization (`RawValue`, zero DOM parsing of `messages`), rejecting
/// invalid JSON, UTF-8 BOMs, and non-object bodies with [`CapError`].
///
/// Returns:
/// - `Ok(None)` when `cap == 0`, `path` is not a generation route, or the body
///   already has a valid bounded limit for that route with no duplicate/escaped
///   keys requiring canonicalization.
/// - `Ok(Some(bytes))` when a limit was inserted/clamped, a `null` sibling was
///   removed, `thinking.budget_tokens` was clamped, or duplicate/escaped keys
///   were canonicalized.
/// - `Err(CapError::InvalidJson | CapError::NotObject)` when a generation route
///   receives malformed JSON, a UTF-8 BOM, or a non-object JSON body.
pub fn cap_output_tokens_checked(
    path: &str,
    body: &[u8],
    cap: u64,
) -> Result<Option<Vec<u8>>, CapError> {
    if cap == 0 {
        return Ok(None);
    }
    let Some(spec) = route_limit_spec(path) else {
        return Ok(None);
    };
    // Explicitly reject UTF-8 BOM so upstream parsers that strip BOMs cannot
    // bypass capping.
    if body.starts_with(b"\xEF\xBB\xBF") {
        return Err(CapError::InvalidJson);
    }
    let TopValue::Object(mut obj) =
        serde_json::from_slice::<TopValue<'_>>(body).map_err(|_| CapError::InvalidJson)?
    else {
        return Err(CapError::NotObject);
    };

    let mut changed = obj.needs_canonicalize;
    match spec {
        RouteLimitSpec::OpenAiChat => {
            let mt = obj
                .fields
                .get("max_tokens")
                .map(|f| classify_limit(f.as_raw(), cap));
            let mct = obj
                .fields
                .get("max_completion_tokens")
                .map(|f| classify_limit(f.as_raw(), cap));
            match (mt, mct) {
                (None, None) => {
                    obj.fields
                        .insert(Cow::Borrowed("max_tokens"), RawField::from_u64(cap));
                    changed = true;
                }
                (Some(LimitState::Valid(_)), None) | (None, Some(LimitState::Valid(_))) => {}
                (Some(_), None) => {
                    obj.fields
                        .insert(Cow::Borrowed("max_tokens"), RawField::from_u64(cap));
                    changed = true;
                }
                (None, Some(_)) => {
                    obj.fields.insert(
                        Cow::Borrowed("max_completion_tokens"),
                        RawField::from_u64(cap),
                    );
                    changed = true;
                }
                (Some(LimitState::Valid(_)), Some(LimitState::Valid(_))) => {}
                (Some(LimitState::Null), Some(LimitState::Valid(_))) => {
                    // Preserve valid `max_completion_tokens`; drop `max_tokens: null`.
                    obj.fields.remove("max_tokens");
                    changed = true;
                }
                (Some(LimitState::Valid(_)), Some(LimitState::Null)) => {
                    // Preserve valid `max_tokens`; drop `max_completion_tokens: null`.
                    obj.fields.remove("max_completion_tokens");
                    changed = true;
                }
                (Some(LimitState::Null), Some(LimitState::OutOfBounds)) => {
                    obj.fields.remove("max_tokens");
                    obj.fields.insert(
                        Cow::Borrowed("max_completion_tokens"),
                        RawField::from_u64(cap),
                    );
                    changed = true;
                }
                (Some(LimitState::OutOfBounds), Some(LimitState::Null)) => {
                    obj.fields.remove("max_completion_tokens");
                    obj.fields
                        .insert(Cow::Borrowed("max_tokens"), RawField::from_u64(cap));
                    changed = true;
                }
                (Some(LimitState::Null), Some(LimitState::Null)) => {
                    obj.fields.remove("max_completion_tokens");
                    obj.fields
                        .insert(Cow::Borrowed("max_tokens"), RawField::from_u64(cap));
                    changed = true;
                }
                (Some(mt_state), Some(mct_state)) => {
                    if !matches!(mt_state, LimitState::Valid(_)) {
                        obj.fields
                            .insert(Cow::Borrowed("max_tokens"), RawField::from_u64(cap));
                        changed = true;
                    }
                    if !matches!(mct_state, LimitState::Valid(_)) {
                        obj.fields.insert(
                            Cow::Borrowed("max_completion_tokens"),
                            RawField::from_u64(cap),
                        );
                        changed = true;
                    }
                }
            }
        }
        RouteLimitSpec::SingleTop(name) => {
            let (_, field_changed) = enforce_single_field(&mut obj.fields, name, cap);
            changed |= field_changed;
        }
        RouteLimitSpec::AnthropicMessages => {
            let (effective_max, field_changed) =
                enforce_single_field(&mut obj.fields, "max_tokens", cap);
            changed |= field_changed;
            // Anthropic requires `thinking.budget_tokens < max_tokens`.
            if let Some(thinking_raw) = obj.fields.get("thinking").map(|f| f.as_raw().get()) {
                if let Ok(TopValue::Object(mut thinking)) =
                    serde_json::from_str::<TopValue<'_>>(thinking_raw)
                {
                    let mut thinking_changed = thinking.needs_canonicalize;
                    if let Some(budget_raw) =
                        thinking.fields.get("budget_tokens").map(|f| f.as_raw())
                    {
                        let max_budget = effective_max.saturating_sub(1);
                        let state = if max_budget == 0 {
                            match classify_limit(budget_raw, 0) {
                                LimitState::Null => LimitState::Null,
                                _ => LimitState::OutOfBounds,
                            }
                        } else {
                            classify_limit(budget_raw, max_budget)
                        };
                        if matches!(state, LimitState::OutOfBounds) {
                            thinking.fields.insert(
                                Cow::Borrowed("budget_tokens"),
                                RawField::from_u64(max_budget),
                            );
                            thinking_changed = true;
                        }
                    }
                    if thinking_changed {
                        let serialized = serde_json::to_string(&thinking.fields)
                            .map_err(|_| CapError::InvalidJson)?;
                        let raw =
                            RawValue::from_string(serialized).map_err(|_| CapError::InvalidJson)?;
                        obj.fields
                            .insert(Cow::Borrowed("thinking"), RawField::Owned(raw));
                        changed = true;
                    }
                }
            }
        }
        RouteLimitSpec::OllamaOptions => {
            let existing = obj
                .fields
                .get("options")
                .and_then(|f| serde_json::from_str::<TopValue<'_>>(f.as_raw().get()).ok());
            match existing {
                Some(TopValue::Object(mut options)) => {
                    let (_, field_changed) =
                        enforce_single_field(&mut options.fields, "num_predict", cap);
                    if field_changed || options.needs_canonicalize {
                        let serialized = serde_json::to_string(&options.fields)
                            .map_err(|_| CapError::InvalidJson)?;
                        let raw =
                            RawValue::from_string(serialized).map_err(|_| CapError::InvalidJson)?;
                        obj.fields
                            .insert(Cow::Borrowed("options"), RawField::Owned(raw));
                        changed = true;
                    }
                }
                _ => {
                    // Absent, null, or non-object `options`: replace cleanly with
                    // `{"num_predict": cap}`.
                    let raw = RawValue::from_string(format!("{{\"num_predict\":{cap}}}"))
                        .expect("ollama options object is valid JSON");
                    obj.fields
                        .insert(Cow::Borrowed("options"), RawField::Owned(raw));
                    changed = true;
                }
            }
        }
    }

    if !changed {
        return Ok(None);
    }
    serde_json::to_vec(&obj.fields)
        .map(Some)
        .map_err(|_| CapError::InvalidJson)
}

/// Legacy wrapper around [`cap_output_tokens_checked`], kept for unit tests.
#[cfg(test)]
pub fn cap_output_tokens(path: &str, body: &[u8], cap: u64) -> Option<Vec<u8>> {
    cap_output_tokens_checked(path, body, cap).ok().flatten()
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
    ) || is_single_segment_under(path, "/v1/models/")
}

/// Whether a path contains a traversal or normalization hazard: `.` or `..`
/// segments (plain or `%2e`-encoded), double slashes (`//`), backslashes, NUL
/// bytes, or percent-encoded path separators / NUL (`%2f`, `%5c`, `%00` in any
/// case). Prefix rules (`/v1/models/...`, `/models/...`, `/web/...`) must not
/// reach another route through an upstream that normalizes or decodes paths.
pub fn has_dot_segment(path: &str) -> bool {
    if path.contains("//") || path.as_bytes().iter().any(|&b| b == b'\\' || b == 0) {
        return true;
    }
    let lower = path.to_ascii_lowercase();
    if lower.contains("%2f") || lower.contains("%5c") || lower.contains("%00") {
        return true;
    }
    lower.split('/').any(|segment| {
        let decoded = segment.replace("%2e", ".");
        decoded == "." || decoded == ".."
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

    fn capped_checked(path: &str, body: &[u8]) -> Result<Option<serde_json::Value>, CapError> {
        cap_output_tokens_checked(path, body, 1000)
            .map(|opt| opt.map(|bytes| serde_json::from_slice(&bytes).unwrap()))
    }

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

        // Too large, unbounded, zero, negative, non-number, or null: clamped to cap.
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
            capped("/v1/chat/completions", r#"{"max_tokens":0}"#).unwrap()["max_tokens"],
            1000
        );
        assert_eq!(
            capped("/v1/chat/completions", r#"{"max_tokens":-5}"#).unwrap()["max_tokens"],
            1000
        );
        assert_eq!(
            capped("/v1/chat/completions", r#"{"max_tokens":0.5}"#).unwrap()["max_tokens"],
            1000
        );
        assert_eq!(
            capped("/v1/chat/completions", r#"{"max_tokens":5e9}"#).unwrap()["max_tokens"],
            1000
        );
        assert_eq!(
            capped("/v1/chat/completions", r#"{"max_tokens":"lots"}"#).unwrap()["max_tokens"],
            1000
        );
        assert_eq!(
            capped("/v1/chat/completions", r#"{"max_tokens":true}"#).unwrap()["max_tokens"],
            1000
        );
        assert_eq!(
            capped("/api/chat", r#"{"options":{"num_predict":-2}}"#).unwrap()["options"]
                ["num_predict"],
            1000
        );
        assert_eq!(
            capped("/api/chat", r#"{"options":{"num_predict":0}}"#).unwrap()["options"]
                ["num_predict"],
            1000
        );
        // Ollama options: null or non-object is overwritten cleanly.
        assert_eq!(
            capped("/api/chat", r#"{"options":null}"#).unwrap()["options"]["num_predict"],
            1000
        );
        assert_eq!(
            capped("/api/chat", r#"{"options":"fast"}"#).unwrap()["options"]["num_predict"],
            1000
        );
        assert_eq!(
            capped("/api/generate", r#"{"options":[1,2]}"#).unwrap()["options"]["num_predict"],
            1000
        );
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
    fn guest_output_limit_blocks_bypasses_and_handles_siblings() {
        // Cross-endpoint decoy bypasses: foreign fields do NOT suppress capping.
        let body = capped("/v1/chat/completions", r#"{"messages":[],"max_length":1}"#).unwrap();
        assert_eq!(body["max_tokens"], 1000);
        assert_eq!(body["max_length"], 1);

        let body = capped("/v1/responses", r#"{"input":"hi","max_tokens":1}"#).unwrap();
        assert_eq!(body["max_output_tokens"], 1000);

        let body = capped(
            "/v1/completions",
            r#"{"prompt":"hi","max_completion_tokens":1}"#,
        )
        .unwrap();
        assert_eq!(body["max_tokens"], 1000);

        let body = capped("/api/chat", r#"{"messages":[],"max_tokens":1}"#).unwrap();
        assert_eq!(body["options"]["num_predict"], 1000);

        let body = capped("/v1/messages", r#"{"messages":[],"max_output_tokens":1}"#).unwrap();
        assert_eq!(body["max_tokens"], 1000);

        // Duplicate-key differentials: even when the last key is within cap,
        // canonicalized JSON MUST be re-emitted so first-key-wins upstreams
        // cannot see the larger earlier key.
        let raw_bytes = cap_output_tokens_checked(
            "/v1/chat/completions",
            br#"{"max_tokens":999999,"max_tokens":10}"#,
            1000,
        )
        .unwrap()
        .expect("duplicate key must force canonical re-emission");
        let text = std::str::from_utf8(&raw_bytes).unwrap();
        assert_eq!(text.matches("max_tokens").count(), 1);
        let parsed: serde_json::Value = serde_json::from_slice(&raw_bytes).unwrap();
        assert_eq!(parsed["max_tokens"], 10);

        let body = capped(
            "/v1/chat/completions",
            r#"{"max_tokens":10,"max_tokens":999999}"#,
        )
        .unwrap();
        assert_eq!(body["max_tokens"], 1000);

        // Duplicate keys inside Ollama `options` are also canonicalized.
        let raw_bytes = cap_output_tokens_checked(
            "/api/chat",
            br#"{"options":{"num_predict":999999,"num_predict":10}}"#,
            1000,
        )
        .unwrap()
        .expect("duplicate nested key must force canonical re-emission");
        let text = std::str::from_utf8(&raw_bytes).unwrap();
        assert_eq!(text.matches("num_predict").count(), 1);
        let parsed: serde_json::Value = serde_json::from_slice(&raw_bytes).unwrap();
        assert_eq!(parsed["options"]["num_predict"], 10);

        // Escaped keys (e.g. `max\u005ftokens`) are canonicalized and bounded.
        let raw_bytes =
            cap_output_tokens_checked("/v1/chat/completions", br#"{"max\u005ftokens":10}"#, 1000)
                .unwrap()
                .expect("escaped key must force canonical re-emission");
        assert!(std::str::from_utf8(&raw_bytes)
            .unwrap()
            .contains(r#""max_tokens":10"#));

        // Escaped duplicate key differential (`max\u005ftokens` + `max_tokens`).
        let raw_bytes = cap_output_tokens_checked(
            "/v1/chat/completions",
            br#"{"max\u005ftokens":999999,"max_tokens":10}"#,
            1000,
        )
        .unwrap()
        .expect("escaped duplicate key must force canonical re-emission");
        let text = std::str::from_utf8(&raw_bytes).unwrap();
        assert_eq!(text.matches("max_tokens").count(), 1);
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&raw_bytes).unwrap()["max_tokens"],
            10
        );

        // Overflowing float / integer / negative-zero numbers are clamped cleanly.
        assert_eq!(
            capped("/v1/chat/completions", r#"{"max_tokens":1e1000}"#).unwrap()["max_tokens"],
            1000
        );
        assert_eq!(
            capped(
                "/v1/chat/completions",
                r#"{"max_tokens":18446744073709551616}"#
            )
            .unwrap()["max_tokens"],
            1000
        );
        assert_eq!(
            capped("/v1/chat/completions", r#"{"max_tokens":-0}"#).unwrap()["max_tokens"],
            1000
        );

        // Zero-DOM preservation: nested `messages` raw JSON bytes are emitted
        // verbatim without re-escaping or whitespace normalization.
        let raw_messages = r#"[  {"role":"user",  "content":"hi \u0041"}  ]"#;
        let input = format!(r#"{{"messages":{raw_messages}}}"#);
        let rewritten = cap_output_tokens_checked("/v1/chat/completions", input.as_bytes(), 1000)
            .unwrap()
            .unwrap();
        let rewritten_str = std::str::from_utf8(&rewritten).unwrap();
        assert!(
            rewritten_str.contains(raw_messages),
            "expected raw messages slice verbatim in {rewritten_str}"
        );

        // OpenAI chat sibling null handling: do NOT overwrite `max_tokens: null`
        // into `cap` when a valid `max_completion_tokens` is present!
        let body = capped(
            "/v1/chat/completions",
            r#"{"max_tokens":null,"max_completion_tokens":500}"#,
        )
        .unwrap();
        assert!(body.get("max_tokens").is_none());
        assert_eq!(body["max_completion_tokens"], 500);

        let body = capped(
            "/v1/chat/completions",
            r#"{"max_tokens":500,"max_completion_tokens":null}"#,
        )
        .unwrap();
        assert_eq!(body["max_tokens"], 500);
        assert!(body.get("max_completion_tokens").is_none());

        let body = capped(
            "/v1/chat/completions",
            r#"{"max_tokens":null,"max_completion_tokens":50000}"#,
        )
        .unwrap();
        assert!(body.get("max_tokens").is_none());
        assert_eq!(body["max_completion_tokens"], 1000);

        let body = capped(
            "/v1/chat/completions",
            r#"{"max_tokens":null,"max_completion_tokens":null}"#,
        )
        .unwrap();
        assert_eq!(body["max_tokens"], 1000);
        assert!(body.get("max_completion_tokens").is_none());
    }

    #[test]
    fn anthropic_thinking_budget_is_clamped_below_max_tokens() {
        // Clamping max_tokens below budget_tokens also clamps budget_tokens.
        let body = capped(
            "/v1/messages",
            r#"{"max_tokens":50000,"thinking":{"type":"enabled","budget_tokens":32000}}"#,
        )
        .unwrap();
        assert_eq!(body["max_tokens"], 1000);
        assert_eq!(body["thinking"]["budget_tokens"], 999);
        assert_eq!(body["thinking"]["type"], "enabled");

        // budget_tokens == max_tokens is invalid on Anthropic -> clamp to max_tokens - 1.
        let body = capped(
            "/v1/messages",
            r#"{"max_tokens":800,"thinking":{"type":"enabled","budget_tokens":800}}"#,
        )
        .unwrap();
        assert_eq!(body["max_tokens"], 800);
        assert_eq!(body["thinking"]["budget_tokens"], 799);

        // Valid budget_tokens < max_tokens is untouched.
        assert_eq!(
            capped(
                "/v1/messages",
                r#"{"max_tokens":1000,"thinking":{"type":"enabled","budget_tokens":500}}"#,
            ),
            None
        );

        // Disabled thinking without budget_tokens is untouched.
        assert_eq!(
            capped(
                "/v1/messages",
                r#"{"max_tokens":1000,"thinking":{"type":"disabled"}}"#,
            ),
            None
        );

        // Duplicate budget_tokens inside thinking is canonicalized.
        let raw_bytes = cap_output_tokens_checked(
            "/v1/messages",
            br#"{"max_tokens":1000,"thinking":{"type":"enabled","budget_tokens":999999,"budget_tokens":500}}"#,
            1000,
        )
        .unwrap()
        .expect("duplicate thinking key must force canonical re-emission");
        let text = std::str::from_utf8(&raw_bytes).unwrap();
        assert_eq!(text.matches("budget_tokens").count(), 1);
        let parsed: serde_json::Value = serde_json::from_slice(&raw_bytes).unwrap();
        assert_eq!(parsed["thinking"]["budget_tokens"], 500);
    }

    #[test]
    fn guest_output_limit_errors_on_invalid_json_bom_and_non_object() {
        assert_eq!(
            capped_checked("/v1/chat/completions", b""),
            Err(CapError::InvalidJson)
        );
        assert_eq!(
            capped_checked("/v1/chat/completions", b"not json"),
            Err(CapError::InvalidJson)
        );
        assert_eq!(
            capped_checked("/v1/chat/completions", b"\xEF\xBB\xBF{\"max_tokens\":10}"),
            Err(CapError::InvalidJson)
        );
        assert_eq!(
            capped_checked("/v1/chat/completions", b"{\"max_tokens\":10} trailing"),
            Err(CapError::InvalidJson)
        );
        assert_eq!(
            capped_checked("/v1/chat/completions", b"[1,2]"),
            Err(CapError::NotObject)
        );
        assert_eq!(
            capped_checked("/v1/chat/completions", b"null"),
            Err(CapError::NotObject)
        );
        assert_eq!(
            capped_checked("/v1/chat/completions", b"\"hello\""),
            Err(CapError::NotObject)
        );
        assert_eq!(
            capped_checked("/v1/chat/completions", b"[1, bad]"),
            Err(CapError::InvalidJson)
        );
    }

    #[test]
    fn guest_output_limit_leaves_the_rest_alone() {
        // Within the cap: untouched (returns Ok(None)).
        assert_eq!(
            capped_checked("/v1/chat/completions", br#"{"max_tokens":1000}"#),
            Ok(None)
        );
        assert_eq!(
            capped_checked("/v1/chat/completions", br#"{"max_completion_tokens":20}"#),
            Ok(None)
        );
        assert_eq!(
            capped_checked("/api/chat", br#"{"options":{"num_predict":256}}"#),
            Ok(None)
        );
        // cap == 0 disables capping.
        assert_eq!(
            cap_output_tokens_checked("/v1/chat/completions", b"not json", 0),
            Ok(None)
        );
        // Not a generation route: untouched even without JSON parsing.
        assert_eq!(capped_checked("/v1/messages/count_tokens", b"{}"), Ok(None));
        assert_eq!(capped_checked("/tokenize", b"{}"), Ok(None));
        assert_eq!(capped_checked("/v1/models", b"{}"), Ok(None));
        assert!(!is_generation_route("/v1/messages/count_tokens"));
        assert!(is_generation_route("/v1/chat/completions"));
        assert!(is_generation_route("/api/chat"));
        // Legacy wrapper maps errors to None.
        assert_eq!(capped("/v1/chat/completions", "[1,2]"), None);
        assert_eq!(capped("/v1/chat/completions", "not json"), None);
        assert_eq!(capped("/v1/chat/completions", ""), None);
    }

    #[test]
    fn dot_segments_and_encoded_separators_leave_prefix_routes() {
        assert!(is_bypassed(&http::Method::GET, "/v1/models/qwen4-35b-a3b"));
        assert!(is_bypassed(&http::Method::GET, "/v1/models/qwen3.6-27b"));
        assert!(guest_may_use(&Method::GET, "/models/qwen3.6-27b"));
        for path in [
            "/v1/models/../../api/monitor",
            "/v1/models/%2e%2e/x",
            "/v1/models/%2E./x",
            "/v1/models/./x",
            "/v1/models/%2e%2e%2fapi%2fmonitor",
            "/v1/models/foo%2fbar",
            "/v1/models/foo%2Fbar",
            "/v1/models/foo%5cbar",
            "/v1/models/foo%5Cbar",
            "/v1/models/foo%00bar",
            "/v1/models//qwen",
            "/v1/models/a/b",
            "/models/a/b",
            "/models/%2e%2e%2fapi%2fmonitor",
            "/models/foo%2Fbar",
            "/models/foo%5Cbar",
            "/models/foo%00bar",
            "/models//qwen",
        ] {
            assert!(!is_bypassed(&http::Method::GET, path), "{path}");
            assert!(!guest_may_use(&Method::GET, path), "{path}");
        }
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
        let (get, head, opts, post, del) = (
            Method::GET,
            Method::HEAD,
            Method::OPTIONS,
            Method::POST,
            Method::DELETE,
        );
        // GENERATE routes: POST and OPTIONS only.
        assert!(guest_may_use(&post, "/v1/chat/completions"));
        assert!(guest_may_use(&opts, "/v1/chat/completions"));
        assert!(!guest_may_use(&get, "/v1/chat/completions"));
        assert!(!guest_may_use(&head, "/v1/chat/completions"));
        assert!(guest_may_use(&post, "/v1/messages/"));
        assert!(guest_may_use(&opts, "/v1/messages"));
        assert!(!guest_may_use(&get, "/v1/messages"));
        assert!(!guest_may_use(&del, "/v1/chat/completions"));

        // `/api/show`: POST only.
        assert!(guest_may_use(&post, "/api/show"));
        assert!(!guest_may_use(&get, "/api/show"));
        assert!(!guest_may_use(&head, "/api/show"));
        assert!(!guest_may_use(&opts, "/api/show"));

        // Read-only DESCRIBE routes: GET, HEAD, OPTIONS only (POST blocked!).
        for path in [
            "/models",
            "/v1/models",
            "/api/tags",
            "/api/version",
            "/api/v1/models",
            "/api/extra/version",
            "/version",
            "/props",
            "/v1/props",
            "/health",
            "/healthz",
        ] {
            assert!(guest_may_use(&get, path), "GET {path}");
            assert!(guest_may_use(&head, path), "HEAD {path}");
            assert!(guest_may_use(&opts, path), "OPTIONS {path}");
            assert!(!guest_may_use(&post, path), "POST {path} must be blocked");
        }

        // Single-segment model descriptions: GET/HEAD/OPTIONS only.
        assert!(guest_may_use(&get, "/v1/models/qwen"));
        assert!(guest_may_use(&head, "/v1/models/qwen"));
        assert!(guest_may_use(&opts, "/v1/models/qwen"));
        assert!(!guest_may_use(&post, "/models/load"));
        assert!(!guest_may_use(&post, "/v1/models/x"));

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

    #[test]
    fn non_gpu_routes_cover_ui_sse_metadata_and_options() {
        let (get, head, opts, post) = (Method::GET, Method::HEAD, Method::OPTIONS, Method::POST);
        // Owner Web-UI, SSE, monitor, and cheap metadata GET/HEAD routes.
        for path in [
            "/",
            "/web/index.html",
            "/web/assets/app.js",
            "/api/logs/stream",
            "/api/logs",
            "/api/state/stream",
            "/api/monitor",
            "/models",
            "/v1/models",
            "/models/qwen4-35b-a3b",
            "/v1/models/qwen4-35b-a3b",
            "/api/tags",
            "/v1/props",
            "/props",
            "/health",
            "/healthz",
            "/slots",
            "/metrics",
        ] {
            assert!(is_non_gpu_route(&get, path), "GET {path}");
            assert!(is_non_gpu_route(&head, path), "HEAD {path}");
        }
        // Cheap tokenization/metadata POST routes.
        for path in [
            "/v1/messages/count_tokens",
            "/tokenize",
            "/detokenize",
            "/apply-template",
            "/api/extra/tokencount",
            "/api/show",
        ] {
            assert!(is_non_gpu_route(&post, path), "POST {path}");
        }
        // OPTIONS preflights never need a GPU slot.
        assert!(is_non_gpu_route(&opts, "/v1/chat/completions"));
        assert!(is_non_gpu_route(&opts, "/v1/messages"));

        // Generation and GPU-mutating admin routes MUST NOT be non-GPU.
        for path in [
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/messages",
            "/v1/responses",
            "/api/chat",
            "/api/generate",
            "/completion",
            "/load",
            "/unload",
            "/sleep",
            "/wake",
            "/models/load",
            "/props",
        ] {
            assert!(!is_non_gpu_route(&post, path), "POST {path}");
        }
        // Traversal paths must not qualify as non-GPU.
        assert!(!is_non_gpu_route(&get, "/web/../api/monitor"));
        assert!(!is_non_gpu_route(&get, "/models/a/b"));
        assert!(!is_non_gpu_route(&get, "/v1/models/foo%2fbar"));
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
