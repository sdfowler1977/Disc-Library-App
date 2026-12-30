//! Online metadata, artwork and sidecar metadata for the media library.
//!
//! A user-configured movie and television metadata service is searched by
//! title and year, the candidates are matched against local media, and the
//! chosen match is written beside the media as a sidecar metadata file and
//! cover art. The transport is the in-house HTTP and TLS client, so no
//! third-party engine, subprocess or unsafe code is involved.
//!
//! The service credential is carried in the request only. It never reaches a
//! sidecar file, a log line or an error message: an error names the host and
//! the reason, never the address that carried the credential. Every failure
//! is scoped to this operation, so a network, authentication or malformed
//! response never interrupts ripping, playback or the rest of the library.

use serde_json::{json, Map, Value};
use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::net::{IpAddr, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub type R<T> = Result<T, String>;

/// Actions the operation accepts.
pub const ACTIONS: [&str; 6] = ["status", "search", "match", "fetch", "write", "rename"];
/// Media kinds the service can describe.
pub const KINDS: [&str; 3] = ["movie", "tvshow", "episode"];
/// Media server layouts the sidecar metadata can target.
pub const TARGETS: [&str; 3] = crate::library_export::TARGETS;
/// What to do when a destination path already holds a file.
pub const COLLISIONS: [&str; 4] = crate::library_export::COLLISIONS;
/// How the service credential is carried on the wire.
pub const CREDENTIAL_MODES: [&str; 2] = ["query", "header"];

/// Every field the operation understands. A request that names a field
/// outside this list is refused rather than ignored.
const FIELDS: &[&str] = &[
    "action",
    "enabled",
    "endpoint",
    "credential",
    "credential_parameter",
    "credential_mode",
    "image_base",
    "fanart_base",
    "language",
    "kind",
    "target",
    "collision",
    "artwork",
    "overwrite",
    "dry_run",
    "xml_indent",
    "timeout_ms",
    "title",
    "year",
    "query",
    "id",
    "source",
    "output",
    "season",
    "episode",
    "limit",
    "auto_score",
    "auto_margin",
];

// Every action reads the service settings first: the switch that turns the
// lookup off, the address, the credential and the way it is carried, the
// artwork bases, the language, the media kind and the timeout. The lists
// below repeat that prefix so an action only ever names the fields it
// really reads.

const STATUS_FIELDS: &[&str] = &[
    "enabled",
    "endpoint",
    "credential",
    "credential_parameter",
    "credential_mode",
    "image_base",
    "fanart_base",
    "language",
    "kind",
    "target",
    "collision",
    "artwork",
    "overwrite",
    "dry_run",
    "xml_indent",
    "timeout_ms",
    "auto_score",
    "auto_margin",
];

const SEARCH_FIELDS: &[&str] = &[
    "enabled",
    "endpoint",
    "credential",
    "credential_parameter",
    "credential_mode",
    "image_base",
    "fanart_base",
    "language",
    "kind",
    "title",
    "query",
    "year",
    "limit",
    "timeout_ms",
];

const MATCH_FIELDS: &[&str] = &[
    "enabled",
    "endpoint",
    "credential",
    "credential_parameter",
    "credential_mode",
    "image_base",
    "fanart_base",
    "language",
    "kind",
    "title",
    "query",
    "year",
    "source",
    "limit",
    "timeout_ms",
    "auto_score",
    "auto_margin",
];

const FETCH_FIELDS: &[&str] = &[
    "enabled",
    "endpoint",
    "credential",
    "credential_parameter",
    "credential_mode",
    "image_base",
    "fanart_base",
    "language",
    "kind",
    "id",
    "season",
    "episode",
    "timeout_ms",
];

const WRITE_FIELDS: &[&str] = &[
    "enabled",
    "endpoint",
    "credential",
    "credential_parameter",
    "credential_mode",
    "image_base",
    "fanart_base",
    "language",
    "kind",
    "id",
    "title",
    "query",
    "year",
    "season",
    "episode",
    "source",
    "output",
    "target",
    "collision",
    "artwork",
    "overwrite",
    "dry_run",
    "xml_indent",
    "timeout_ms",
    "auto_score",
    "auto_margin",
];

const RENAME_FIELDS: &[&str] = &[
    "enabled",
    "endpoint",
    "credential",
    "credential_parameter",
    "credential_mode",
    "image_base",
    "fanart_base",
    "language",
    "kind",
    "id",
    "title",
    "query",
    "year",
    "season",
    "episode",
    "source",
    "collision",
    "overwrite",
    "dry_run",
    "timeout_ms",
];

/// The smallest score a candidate may reach before it is chosen without the
/// user picking it.
const DEFAULT_AUTO_SCORE: u32 = 90;
/// How far the best candidate must lead the runner-up before the choice is
/// unambiguous.
const DEFAULT_AUTO_MARGIN: u32 = 5;
/// How many candidates a search returns unless the caller asks for fewer.
const DEFAULT_LIMIT: usize = 20;
/// The fields each action reads. A field an action does not read is left out
/// of the request, so a saved preference for one action never rides into
/// another.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    match action {
        "status" => Ok(STATUS_FIELDS),
        "search" => Ok(SEARCH_FIELDS),
        "match" => Ok(MATCH_FIELDS),
        "fetch" => Ok(FETCH_FIELDS),
        "write" => Ok(WRITE_FIELDS),
        "rename" => Ok(RENAME_FIELDS),
        _ => Err(format!(
            "Unknown online metadata action {action:?}; expected one of {}",
            ACTIONS.join(", ")
        )),
    }
}

/// The kind of value a field carries.
fn field_kind(name: &str) -> &'static str {
    match name {
        "enabled" | "artwork" | "overwrite" | "dry_run" | "xml_indent" => "bool",
        "year" | "season" | "episode" | "limit" | "timeout_ms" | "auto_score" | "auto_margin" => {
            "int"
        }
        _ => "text",
    }
}

/// Refuse a request that names an unknown field or carries the wrong kind of
/// value for one.
pub fn validate_request_fields(fields: &Map<String, Value>) -> R<()> {
    for (name, value) in fields {
        if !FIELDS.contains(&name.as_str()) {
            return Err(format!("Unknown online metadata field {name:?}"));
        }
        check_value(name, value)?;
    }
    Ok(())
}

/// Check a saved default before it is stored with the operation.
pub fn validate_defaults(fields: &Map<String, Value>) -> R<()> {
    for (name, value) in fields {
        if !FIELDS.contains(&name.as_str()) {
            return Err(format!("Unknown online metadata field {name:?}"));
        }
        check_value(name, value)?;
    }
    Ok(())
}

fn check_value(name: &str, value: &Value) -> R<()> {
    match (field_kind(name), value) {
        ("bool", Value::Bool(_)) => Ok(()),
        ("int", Value::Number(number)) if number.as_u64().is_some() => Ok(()),
        ("text", Value::String(_)) => Ok(()),
        ("text", Value::Null) => Ok(()),
        _ => Err(format!(
            "The online metadata field {name:?} expects a {} value",
            field_kind(name)
        )),
    }
}

// ---------------------------------------------------------------------------
// Request fields
// ---------------------------------------------------------------------------

fn text_field(fields: &Map<String, Value>, name: &str) -> Option<String> {
    fields
        .get(name)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

fn bool_field(fields: &Map<String, Value>, name: &str, fallback: bool) -> bool {
    fields
        .get(name)
        .and_then(Value::as_bool)
        .unwrap_or(fallback)
}

fn int_field(fields: &Map<String, Value>, name: &str) -> Option<u32> {
    fields.get(name).and_then(Value::as_u64).map(|n| n as u32)
}

// ---------------------------------------------------------------------------
// Service transport
// ---------------------------------------------------------------------------

/// A parsed service address.
struct ParsedUrl {
    https: bool,
    host: String,
    port: u16,
    path: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Origin {
    https: bool,
    host: String,
    port: u16,
}

impl ParsedUrl {
    fn origin(&self) -> Origin {
        Origin {
            https: self.https,
            host: self.host.to_ascii_lowercase(),
            port: self.port,
        }
    }
}

fn parse_url(url: &str) -> R<ParsedUrl> {
    let (https, rest) = if let Some(rest) = url.strip_prefix("https://") {
        (true, rest)
    } else if let Some(rest) = url.strip_prefix("http://") {
        (false, rest)
    } else {
        return Err("The metadata service address must start with http:// or https://".into());
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_owned()),
        None => (rest, "/".to_owned()),
    };
    if authority.is_empty() {
        return Err("The metadata service address carries no host".into());
    }
    let (host, port) = if let Some(stripped) = authority.strip_prefix('[') {
        let end = stripped
            .find(']')
            .ok_or("Invalid IPv6 host in the metadata service address")?;
        let host = stripped[..end].to_owned();
        let tail = &stripped[end + 1..];
        let port = match tail.strip_prefix(':') {
            Some(port) => port
                .parse::<u16>()
                .map_err(|_| "Invalid port in the metadata service address")?,
            None if https => 443,
            None => 80,
        };
        (host, port)
    } else if let Some((host, port)) = authority.rsplit_once(':') {
        if port.is_empty() || !port.chars().all(|c| c.is_ascii_digit()) {
            return Err("Invalid port in the metadata service address".into());
        }
        (
            host.to_owned(),
            port.parse::<u16>()
                .map_err(|_| "Invalid port in the metadata service address")?,
        )
    } else {
        (authority.to_owned(), if https { 443 } else { 80 })
    };
    Ok(ParsedUrl {
        https,
        host,
        port,
        path,
    })
}

/// The connection the transport reads from and writes to.
enum Conn {
    Plain(TcpStream),
    Tls(disc_os_ffi::tls_http::TlsStream),
}

impl Read for Conn {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Conn::Plain(stream) => stream.read(buf),
            Conn::Tls(stream) => stream.read(buf),
        }
    }
}

impl Write for Conn {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Conn::Plain(stream) => stream.write(buf),
            Conn::Tls(stream) => stream.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Conn::Plain(stream) => stream.flush(),
            Conn::Tls(stream) => stream.flush(),
        }
    }
}

/// Percent-encode a query value so a title with a space, an ampersand or a
/// non-ASCII character reaches the service intact.
fn percent_encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// One HTTP response: the status, the headers and the body.
#[derive(Debug)]
struct HttpResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpResponse {
    fn header(&self, name: &str) -> Option<&str> {
        let name = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.as_str())
    }
}

/// Fetch one address over HTTP or HTTPS with the in-house client.
fn http_get(
    url: &str,
    headers: &[(String, String)],
    timeout: Duration,
    allowed_private_origins: &[Origin],
) -> R<HttpResponse> {
    let parsed = parse_url(url)?;
    let host = parsed.host.trim_start_matches('[').trim_end_matches(']');
    let addr = if host.contains(':') {
        format!("[{host}]:{}", parsed.port)
    } else {
        format!("{host}:{}", parsed.port)
    };
    let socket_addrs = addr
        .to_socket_addrs()
        .map_err(|e| format!("Resolve {host}: {}", e))?;
    let socket_addrs = socket_addrs.collect::<Vec<_>>();
    if socket_addrs.is_empty() {
        return Err(format!("No address resolved for {host}"));
    }
    let private_origin_allowed = allowed_private_origins.contains(&parsed.origin());
    if !private_origin_allowed
        && socket_addrs
            .iter()
            .any(|address| !is_public_ip(address.ip()))
    {
        return Err(
            "Refusing an artwork or metadata request to a private or non-public network address"
                .into(),
        );
    }
    let socket = socket_addrs[0];
    let stream = if timeout.is_zero() {
        TcpStream::connect(socket)
    } else {
        TcpStream::connect_timeout(&socket, timeout)
    }
    .map_err(|e| format!("Connect {host}: {e}"))?;
    if !timeout.is_zero() {
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
    }
    let mut conn = if parsed.https {
        Conn::Tls(disc_os_ffi::tls_http::TlsStream::from_tcp(host, stream)?)
    } else {
        Conn::Plain(stream)
    };

    let host_header =
        if (parsed.https && parsed.port == 443) || (!parsed.https && parsed.port == 80) {
            parsed.host.clone()
        } else {
            format!("{}:{}", parsed.host, parsed.port)
        };
    let mut request = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: DiscLibrary\r\nAccept: */*\r\nConnection: close\r\n",
        parsed.path, host_header
    );
    for (name, value) in headers {
        request.push_str(&format!("{name}: {value}\r\n"));
    }
    request.push_str("\r\n");
    conn.write_all(request.as_bytes())
        .map_err(|e| format!("Write the request to {host}: {e}"))?;
    conn.flush()
        .map_err(|e| format!("Flush the request to {host}: {e}"))?;

    let mut raw = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        let read = conn
            .read(&mut chunk)
            .map_err(|e| format!("Read the reply from {host}: {e}"))?;
        if read == 0 {
            return Err(format!("The reply from {host} ended before the header"));
        }
        raw.extend_from_slice(&chunk[..read]);
    };

    let header_text = String::from_utf8_lossy(&raw[..header_end]).into_owned();
    let mut lines = header_text.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| format!("The reply from {host} carried a malformed status line"))?;
    let mut headers = Vec::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.push((name.trim().to_ascii_lowercase(), value.trim().to_owned()));
        }
    }

    let chunked = headers.iter().any(|(name, value)| {
        name == "transfer-encoding" && value.to_ascii_lowercase().contains("chunked")
    });
    let mut length = None;
    for (_, value) in headers.iter().filter(|(name, _)| name == "content-length") {
        let parsed_length = value
            .parse::<usize>()
            .map_err(|_| format!("The reply from {host} carried an invalid content length"))?;
        if length.is_some_and(|previous| previous != parsed_length) {
            return Err(format!(
                "The reply from {host} carried conflicting content lengths"
            ));
        }
        length = Some(parsed_length);
    }
    if chunked {
        length = None;
    }

    let mut body = raw[header_end + 4..].to_vec();
    let mut buffer = [0u8; 16 * 1024];
    if let Some(target) = length {
        body.truncate(target.min(body.len()));
    }
    while length.map_or(true, |target| body.len() < target) {
        if length.is_some_and(|target| body.len() >= target) {
            break;
        }
        match conn.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => body.extend_from_slice(&buffer[..read]),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return Err(format!(
                    "The reply from {host} timed out before the response was complete"
                ));
            }
            Err(e) => return Err(format!("Read the reply from {host}: {e}")),
        }
    }
    if let Some(target) = length {
        if body.len() < target {
            return Err(format!(
                "The reply from {host} ended after {} of {target} declared bytes",
                body.len()
            ));
        }
        body.truncate(target);
    }
    if chunked {
        body = decode_chunked(&body)?;
    }
    Ok(HttpResponse {
        status,
        headers,
        body,
    })
}

/// Return whether an address is globally routable rather than local,
/// reserved, shared, or intended for documentation and protocol assignment.
fn is_public_ip(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(address) => {
            let [a, b, c, _] = address.octets();
            !address.is_private()
                && !address.is_loopback()
                && !address.is_link_local()
                && !address.is_unspecified()
                && !(a == 0
                    || (a == 100 && (64..=127).contains(&b))
                    || (a == 192 && b == 0 && c == 0)
                    || (a == 192 && b == 0 && c == 2)
                    || (a == 198 && (b == 18 || b == 19))
                    || (a == 198 && b == 51 && c == 100)
                    || (a == 203 && b == 0 && c == 113)
                    || a >= 224)
        }
        IpAddr::V6(address) => {
            if let Some(mapped) = address.to_ipv4_mapped() {
                return is_public_ip(IpAddr::V4(mapped));
            }
            let segments = address.segments();
            let global_unicast = segments[0] & 0xe000 == 0x2000;
            let unique_local = segments[0] & 0xfe00 == 0xfc00;
            let link_local = segments[0] & 0xffc0 == 0xfe80;
            let documentation = segments[0] == 0x2001 && segments[1] == 0x0db8;
            let special_assignment = segments[0] == 0x2001 && segments[1] <= 0x01ff;
            let six_to_four = segments[0] == 0x2002;
            let nat64 = segments[0] == 0x0064 && segments[1] == 0xff9b;
            let documentation_3fff = segments[0] == 0x3fff && segments[1] & 0xfff0 == 0;
            global_unicast
                && !unique_local
                && !link_local
                && !address.is_unspecified()
                && !address.is_loopback()
                && !address.is_multicast()
                && !documentation
                && !special_assignment
                && !six_to_four
                && !nat64
                && !documentation_3fff
        }
    }
}

/// Decode a chunked transfer body.
fn decode_chunked(raw: &[u8]) -> R<Vec<u8>> {
    let mut out = Vec::new();
    let mut rest = raw;
    loop {
        let line_end = rest
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or("The reply carried a truncated chunk header")?;
        let header = String::from_utf8_lossy(&rest[..line_end]).into_owned();
        let size = usize::from_str_radix(header.trim().split(';').next().unwrap_or("").trim(), 16)
            .map_err(|_| "The reply carried a malformed chunk header")?;
        rest = &rest[line_end + 2..];
        if size == 0 {
            break;
        }
        if rest.len() < size {
            return Err("The reply carried a truncated chunk".into());
        }
        out.extend_from_slice(&rest[..size]);
        rest = &rest[size..];
        if rest.len() >= 2 {
            rest = &rest[2..];
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Service protocol
// ---------------------------------------------------------------------------

/// How the operation reaches the metadata service.
struct Service {
    endpoint: String,
    credential: String,
    credential_parameter: String,
    credential_mode: String,
    image_base: String,
    fanart_base: String,
    language: String,
    timeout: Duration,
}

impl Service {
    /// The host the service runs on, without the path or the credential.
    fn host(&self) -> String {
        match parse_url(&self.endpoint) {
            Ok(parsed) => parsed.host,
            Err(_) => self.endpoint.clone(),
        }
    }

    /// The base the fan artwork takes. An empty fan base falls back to the
    /// poster base, so one address is enough for both images.
    fn fanart_base(&self) -> &str {
        if self.fanart_base.trim().is_empty() {
            &self.image_base
        } else {
            &self.fanart_base
        }
    }

    /// The private origins a user explicitly configured for this operation.
    /// A service may use an on-device or local endpoint, but a response cannot
    /// redirect artwork fetches to a different private origin.
    fn allowed_private_origins(&self) -> Vec<Origin> {
        self.origins([&self.endpoint, &self.image_base, &self.fanart_base])
    }

    /// The private image origins a user explicitly configured for artwork.
    fn artwork_private_origins(&self) -> Vec<Origin> {
        self.origins([&self.image_base, &self.fanart_base])
    }

    fn origins<const N: usize>(&self, configured_origins: [&String; N]) -> Vec<Origin> {
        let mut origins = Vec::new();
        for configured in configured_origins {
            if let Ok(parsed) = parse_url(configured) {
                let origin = parsed.origin();
                if !origins.contains(&origin) {
                    origins.push(origin);
                }
            }
        }
        origins
    }

    /// Build the address of one service resource.
    fn url(&self, path: &str, query: &[(String, String)]) -> String {
        let mut url = format!("{}{}", self.endpoint.trim_end_matches('/'), path);
        let mut parts: Vec<String> = Vec::new();
        if self.credential_mode == "query" && !self.credential.is_empty() {
            parts.push(format!(
                "{}={}",
                percent_encode(&self.credential_parameter),
                percent_encode(&self.credential)
            ));
        }
        for (name, value) in query {
            parts.push(format!(
                "{}={}",
                percent_encode(name),
                percent_encode(value)
            ));
        }
        if !parts.is_empty() {
            url.push('?');
            url.push_str(&parts.join("&"));
        }
        url
    }

    /// The headers one request carries.
    fn headers(&self) -> Vec<(String, String)> {
        let mut headers = vec![("Accept".to_string(), "application/json".to_string())];
        if self.credential_mode == "header" && !self.credential.is_empty() {
            headers.push((
                "Authorization".to_string(),
                format!("Bearer {}", self.credential),
            ));
        }
        headers
    }

    /// Fetch one JSON resource. The address carries the credential, so an
    /// error names the host and the reason, never the address.
    fn get_json(&self, path: &str, query: &[(String, String)]) -> R<Value> {
        let url = self.url(path, query);
        let allowed_private_origins = self.allowed_private_origins();
        let response = http_get(
            &url,
            &self.headers(),
            self.timeout,
            &allowed_private_origins,
        )
        .map_err(|e| format!("The metadata service at {}: {e}", self.host()))?;
        if response.status == 401 || response.status == 403 {
            return Err(format!(
                "The metadata service at {} refused the credential (status {})",
                self.host(),
                response.status
            ));
        }
        if !(200..300).contains(&response.status) {
            return Err(format!(
                "The metadata service at {} answered with status {}",
                self.host(),
                response.status
            ));
        }
        let text = String::from_utf8_lossy(&response.body).into_owned();
        serde_json::from_str(&text).map_err(|_| {
            format!(
                "The metadata service at {} returned a malformed response",
                self.host()
            )
        })
    }

    /// Resolve a relative artwork path against the configured image base.
    fn image_url(&self, path: &str, base: &str) -> Option<String> {
        let path = path.trim();
        if path.is_empty() {
            return None;
        }
        if path.starts_with("http://") || path.starts_with("https://") {
            return Some(path.to_owned());
        }
        let base = base.trim();
        if base.is_empty() {
            return None;
        }
        Some(format!(
            "{}/{}",
            base.trim_end_matches('/'),
            path.trim_start_matches('/')
        ))
    }
}

// ---------------------------------------------------------------------------
// Candidates
// ---------------------------------------------------------------------------

/// One title the service offers.
#[derive(Clone, Debug)]
struct Candidate {
    id: String,
    kind: String,
    title: String,
    original_title: String,
    year: Option<u32>,
    overview: String,
    poster: Option<String>,
    fanart: Option<String>,
    score: f64,
}

impl Candidate {
    fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "original_title": self.original_title,
            "year": self.year,
            "overview": self.overview,
            "poster": self.poster,
            "fanart": self.fanart,
            "score": (self.score * 1000.0).round() / 1000.0,
        })
    }
}

/// Read a string field from a service answer.
fn answer_text(value: &Value, names: &[&str]) -> Option<String> {
    for name in names {
        if let Some(text) = value.get(*name).and_then(Value::as_str) {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

/// Read the year out of a date such as `1972-03-24`.
fn answer_year(value: &Value, names: &[&str]) -> Option<u32> {
    let text = answer_text(value, names)?;
    text.get(..4)
        .and_then(|year| year.parse::<u32>().ok())
        .filter(|year| (1900..=2200).contains(year))
}

/// Read the identifier of a service answer.
fn answer_id(value: &Value) -> Option<String> {
    match value.get("id") {
        Some(Value::Number(number)) => Some(number.to_string()),
        Some(Value::String(text)) if !text.trim().is_empty() => Some(text.trim().to_owned()),
        _ => None,
    }
}

/// Read the artwork path of a service answer.
fn answer_image(value: &Value, url_names: &[&str], path_names: &[&str]) -> Option<String> {
    answer_text(value, url_names).or_else(|| answer_text(value, path_names))
}

/// Build a candidate from one service answer.
fn parse_candidate(value: &Value, kind: &str, service: &Service) -> Option<Candidate> {
    let id = answer_id(value)?;
    let title = answer_text(value, &["title", "name"])?;
    let original_title =
        answer_text(value, &["original_title", "original_name"]).unwrap_or_default();
    let year = answer_year(value, &["release_date", "first_air_date", "air_date"]);
    let overview = answer_text(value, &["overview"]).unwrap_or_default();
    let poster = answer_image(value, &["poster_url"], &["poster_path"])
        .and_then(|path| service.image_url(&path, &service.image_base));
    let fanart = answer_image(
        value,
        &["backdrop_url", "fanart_url"],
        &["backdrop_path", "fanart_path"],
    )
    .and_then(|path| service.image_url(&path, service.fanart_base()));
    Some(Candidate {
        id,
        kind: kind.to_owned(),
        title,
        original_title,
        year,
        overview,
        poster,
        fanart,
        score: 0.0,
    })
}

/// The search resource of one media kind.
fn search_path(kind: &str) -> &'static str {
    match kind {
        "tvshow" | "episode" => "/3/search/tv",
        _ => "/3/search/movie",
    }
}

/// The detail resource of one media kind or selected episode.
fn detail_path(kind: &str, id: &str, season: Option<u32>, episode: Option<u32>) -> R<String> {
    let id = id.trim();
    if id.is_empty()
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err("The chosen title identifier is not valid".into());
    }
    if kind == "episode" {
        let season = season.ok_or("The selected episode has no season number")?;
        let episode = episode.ok_or("The selected episode has no episode number")?;
        return Ok(format!("/3/tv/{id}/season/{season}/episode/{episode}"));
    }
    Ok(match kind {
        "tvshow" => format!("/3/tv/{id}"),
        _ => format!("/3/movie/{id}"),
    })
}

/// The year parameter one search resource takes.
fn search_year_parameter(kind: &str) -> &'static str {
    match kind {
        "tvshow" | "episode" => "first_air_date_year",
        _ => "year",
    }
}

/// Search the service for one title.
fn search_candidates(
    service: &Service,
    kind: &str,
    query: &str,
    year: Option<u32>,
    limit: usize,
) -> R<Vec<Candidate>> {
    let query = query.trim();
    if query.is_empty() {
        return Err("The search carries no title".into());
    }
    let mut parameters = vec![("query".to_string(), query.to_owned())];
    if let Some(year) = year {
        parameters.push((search_year_parameter(kind).to_string(), year.to_string()));
    }
    if !service.language.is_empty() {
        parameters.push(("language".to_string(), service.language.clone()));
    }
    let answer = service.get_json(search_path(kind), &parameters)?;
    let results = match answer.get("results") {
        Some(Value::Array(items)) => items,
        Some(_) => {
            return Err(format!(
                "The metadata service at {} returned a malformed response",
                service.host()
            ))
        }
        None => return Ok(Vec::new()),
    };
    let mut candidates = Vec::new();
    for item in results {
        if candidates.len() >= limit {
            break;
        }
        if let Some(candidate) = parse_candidate(item, kind, service) {
            candidates.push(candidate);
        }
    }
    Ok(candidates)
}

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

/// Release words that describe a copy rather than the work itself.
const RELEASE_WORDS: &[&str] = &[
    "1080p",
    "720p",
    "2160p",
    "480p",
    "4k",
    "uhd",
    "bluray",
    "blu-ray",
    "bdrip",
    "brrip",
    "dvdrip",
    "webrip",
    "web-dl",
    "webdl",
    "web",
    "hdtv",
    "pdtv",
    "remux",
    "x264",
    "x265",
    "h264",
    "h265",
    "hevc",
    "avc",
    "aac",
    "dts",
    "truehd",
    "atmos",
    "proper",
    "repack",
    "remastered",
    "unrated",
    "uncut",
    "imax",
    "multi",
    "dual",
    "subs",
    "subtitles",
    "dubbed",
    "extended",
    "theatrical",
    "limited",
    "complete",
    "season",
    "volume",
];

/// Reduce a title to comparable words.
fn normalize_title(value: &str) -> String {
    let lowered: String = value
        .chars()
        .map(|c| {
            if c.is_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect();
    let tokens: Vec<&str> = lowered.split_whitespace().collect();
    let year_positions: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter_map(|(index, word)| is_year_token(word).then_some(index))
        .collect();
    let has_title_word = tokens
        .iter()
        .any(|word| !RELEASE_WORDS.contains(word) && !is_year_token(word));
    let release_year = match year_positions.as_slice() {
        [] => None,
        [year] if has_title_word => Some(*year),
        [_, .., last] => Some(*last),
        [_] => None,
    };
    let mut words: Vec<String> = Vec::new();
    for (index, word) in tokens.into_iter().enumerate() {
        if RELEASE_WORDS.contains(&word) {
            continue;
        }
        if release_year == Some(index) {
            continue;
        }
        words.push(word.to_owned());
    }
    words.join(" ")
}

fn is_year_token(word: &str) -> bool {
    word.len() == 4
        && word.chars().all(|character| character.is_ascii_digit())
        && word
            .parse::<u32>()
            .is_ok_and(|year| (1900..=2200).contains(&year))
}

/// The year a local name carries, when it carries one.
fn year_in_name(name: &str) -> Option<u32> {
    let tokens: Vec<String> = name
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    let years: Vec<u32> = tokens
        .iter()
        .filter(|word| is_year_token(word))
        .filter_map(|word| word.parse::<u32>().ok())
        .collect();
    match years.as_slice() {
        [] => None,
        [year]
            if tokens
                .iter()
                .any(|word| !RELEASE_WORDS.contains(&word.as_str()) && !is_year_token(word)) =>
        {
            Some(*year)
        }
        [_, .., year] => Some(*year),
        [_] => None,
    }
}

/// How closely two titles agree.
fn title_score(left: &str, right: &str) -> f64 {
    let left = normalize_title(left);
    let right = normalize_title(right);
    if left.is_empty() || right.is_empty() {
        return 0.0;
    }
    if left == right {
        return 1.0;
    }
    let left_words: BTreeSet<&str> = left.split(' ').collect();
    let right_words: BTreeSet<&str> = right.split(' ').collect();
    let shared = left_words.intersection(&right_words).count();
    if shared == 0 {
        return 0.0;
    }
    let dice = 2.0 * shared as f64 / (left_words.len() + right_words.len()) as f64;
    let containment = shared as f64 / left_words.len().min(right_words.len()) as f64;
    // A title whose every word also appears in a longer title is not the
    // same work: "The Matrix" and "Matrix Reloaded" share every word of the
    // shorter one but are different films, so a full containment never
    // scores as a full match.
    if containment >= 1.0 {
        dice.min(0.85)
    } else {
        dice
    }
}

/// How closely two years agree.
fn year_score(left: Option<u32>, right: Option<u32>) -> f64 {
    match (left, right) {
        (Some(left), Some(right)) => match left.abs_diff(right) {
            0 => 1.0,
            1 => 0.6,
            2 => 0.3,
            _ => 0.0,
        },
        _ => 0.5,
    }
}

/// Score every candidate against the wanted title and year.
fn score_candidates(candidates: &mut [Candidate], title: &str, year: Option<u32>) {
    for candidate in candidates.iter_mut() {
        let mut title_part = title_score(title, &candidate.title);
        if title_part < 1.0 {
            let original = title_score(title, &candidate.original_title);
            title_part = title_part.max(original);
        }
        let score = match year {
            Some(year) => 0.75 * title_part + 0.25 * year_score(Some(year), candidate.year),
            None => title_part,
        };
        candidate.score = score;
    }
}

/// Choose the candidate that needs no user decision, when there is one.
/// The score a candidate must reach and the lead it must hold are settings,
/// so the user decides how strict an automatic choice is.
fn choose_candidate(candidates: &[Candidate], score: f64, margin: f64) -> Option<&Candidate> {
    let mut ranked: Vec<&Candidate> = candidates.iter().collect();
    ranked.sort_by(|left, right| {
        right
            .score
            .partial_cmp(&left.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let best = ranked.first()?;
    if best.score < score {
        return None;
    }
    if let Some(second) = ranked.get(1) {
        if best.score - second.score < margin {
            return None;
        }
    }
    Some(best)
}

/// The score a candidate must reach, in percent.
fn auto_score(fields: &Map<String, Value>) -> f64 {
    let value = int_field(fields, "auto_score").unwrap_or(DEFAULT_AUTO_SCORE);
    (value.min(100) as f64) / 100.0
}

/// The lead the best candidate must hold over the runner-up, in percent.
fn auto_margin(fields: &Map<String, Value>) -> f64 {
    let value = int_field(fields, "auto_margin").unwrap_or(DEFAULT_AUTO_MARGIN);
    (value.min(100) as f64) / 100.0
}

// ---------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------

/// The metadata of one title, ready to be written beside the media.
struct TitleMetadata {
    kind: String,
    id: String,
    title: String,
    original_title: Option<String>,
    year: Option<u32>,
    plot: Option<String>,
    tagline: Option<String>,
    genre: Vec<String>,
    studio: Option<String>,
    director: Vec<String>,
    actors: Vec<(String, Option<String>)>,
    rating: Option<f64>,
    premiered: Option<String>,
    mpaa: Option<String>,
    showtitle: Option<String>,
    season: Option<u32>,
    episode: Option<u32>,
    poster: Option<String>,
    fanart: Option<String>,
}

impl TitleMetadata {
    /// The export metadata the in-house writer takes.
    fn to_export_metadata(&self) -> crate::library_export::Metadata {
        crate::library_export::Metadata {
            title: self.title.clone(),
            original_title: self.original_title.clone(),
            year: self.year,
            plot: self.plot.clone(),
            tagline: self.tagline.clone(),
            genre: self.genre.clone(),
            studio: self.studio.clone(),
            director: self.director.clone(),
            actors: self.actors.clone(),
            rating: self.rating,
            premiered: self.premiered.clone(),
            mpaa: self.mpaa.clone(),
            showtitle: self.showtitle.clone(),
            season: self.season,
            episode: self.episode,
        }
    }

    /// The folder and file name the title takes.
    fn file_stem(&self) -> String {
        let mut stem = self.title.trim().to_owned();
        if stem.is_empty() {
            stem = self.id.clone();
        }
        // A name that cannot sit in a file name is reduced to a plain title.
        stem = stem
            .chars()
            .map(|character| {
                if character.is_control()
                    || matches!(
                        character,
                        '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|'
                    )
                {
                    ' '
                } else {
                    character
                }
            })
            .collect();
        stem = crate::library_export::tidy_name(&stem);
        if stem.is_empty() {
            stem = "Untitled".to_owned();
        }
        match self.year {
            Some(year) => format!("{stem} ({year})"),
            None => stem,
        }
    }

    fn to_json(&self) -> Value {
        json!({
            "kind": self.kind,
            "id": self.id,
            "title": self.title,
            "original_title": self.original_title,
            "year": self.year,
            "plot": self.plot,
            "tagline": self.tagline,
            "genre": self.genre,
            "studio": self.studio,
            "director": self.director,
            "actors": self.actors
                .iter()
                .map(|(name, role)| json!({"name": name, "role": role}))
                .collect::<Vec<_>>(),
            "rating": self.rating,
            "premiered": self.premiered,
            "mpaa": self.mpaa,
            "showtitle": self.showtitle,
            "season": self.season,
            "episode": self.episode,
            "poster": self.poster,
            "fanart": self.fanart,
        })
    }
}

/// Read the genres of a service answer.
fn answer_genres(value: &Value) -> Vec<String> {
    value
        .get("genres")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| match item {
                    Value::String(text) => Some(text.trim().to_owned()),
                    Value::Object(_) => answer_text(item, &["name"]),
                    _ => None,
                })
                .filter(|name| !name.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

/// Read the studio of a service answer.
fn answer_studio(value: &Value) -> Option<String> {
    if let Some(studio) = answer_text(value, &["studio"]) {
        return Some(studio);
    }
    for key in ["production_companies", "networks", "production_companies"] {
        if let Some(items) = value.get(key).and_then(Value::as_array) {
            if let Some(name) = items.first().and_then(|item| answer_text(item, &["name"])) {
                return Some(name);
            }
        }
    }
    None
}

/// Read the cast of a service answer.
fn answer_actors(value: &Value) -> Vec<(String, Option<String>)> {
    value
        .get("credits")
        .and_then(|credits| credits.get("cast"))
        .or_else(|| value.get("cast"))
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let name = answer_text(item, &["name"])?;
                    let role = answer_text(item, &["character", "role"]);
                    Some((name, role))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Read the directors of a service answer.
fn answer_directors(value: &Value) -> Vec<String> {
    value
        .get("credits")
        .and_then(|credits| credits.get("crew"))
        .or_else(|| value.get("crew"))
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter(|item| {
                    answer_text(item, &["job"])
                        .map(|job| job.eq_ignore_ascii_case("director"))
                        .unwrap_or(false)
                })
                .filter_map(|item| answer_text(item, &["name"]))
                .collect()
        })
        .unwrap_or_default()
}

/// Build the metadata of one title from a service answer.
fn metadata_from_answer(
    value: &Value,
    kind: &str,
    id: String,
    service: &Service,
) -> R<TitleMetadata> {
    let title = answer_text(value, &["title", "name"])
        .ok_or("The metadata service returned a title without a name")?;
    let original_title = answer_text(value, &["original_title", "original_name"]);
    let premiered = answer_text(value, &["release_date", "first_air_date", "air_date"]);
    let year = answer_year(value, &["release_date", "first_air_date", "air_date"]);
    let poster = answer_image(value, &["poster_url"], &["poster_path"])
        .and_then(|path| service.image_url(&path, &service.image_base));
    let fanart = answer_image(
        value,
        &["backdrop_url", "fanart_url"],
        &["backdrop_path", "fanart_path"],
    )
    .and_then(|path| service.image_url(&path, service.fanart_base()));
    Ok(TitleMetadata {
        kind: kind.to_owned(),
        id,
        title,
        original_title,
        year,
        plot: answer_text(value, &["overview"]),
        tagline: answer_text(value, &["tagline"]),
        genre: answer_genres(value),
        studio: answer_studio(value),
        director: answer_directors(value),
        actors: answer_actors(value),
        rating: value.get("vote_average").and_then(Value::as_f64),
        premiered,
        mpaa: answer_text(value, &["certification"])
            .or_else(|| answer_text(value, &["content_rating"])),
        showtitle: None,
        season: None,
        episode: None,
        poster,
        fanart,
    })
}

/// Fetch the metadata of one chosen title.
fn fetch_metadata(
    service: &Service,
    kind: &str,
    id: &str,
    season: Option<u32>,
    episode: Option<u32>,
) -> R<TitleMetadata> {
    if kind == "episode" {
        let season = season.ok_or("The selected episode has no season number")?;
        let episode = episode.ok_or("The selected episode has no episode number")?;
        let path = detail_path(kind, id, Some(season), Some(episode))?;
        let answer = service.get_json(&path, &[])?;
        let show_path = detail_path("tvshow", id, None, None)?;
        let show = service.get_json(&show_path, &[])?;
        return episode_metadata(service, &answer, &show, id, season, episode);
    }
    let path = detail_path(kind, id, season, episode)?;
    let answer = service.get_json(&path, &[])?;
    let mut metadata = metadata_from_answer(&answer, kind, id.to_owned(), service)?;
    if kind == "tvshow" {
        if let Some(season) = season {
            metadata.season = Some(season);
        }
    }
    Ok(metadata)
}

/// Build the metadata of one episode from a season answer.
fn episode_metadata(
    service: &Service,
    answer: &Value,
    show_answer: &Value,
    id: &str,
    season: u32,
    episode: u32,
) -> R<TitleMetadata> {
    let show = answer_text(show_answer, &["name", "title"])
        .ok_or("The metadata service returned a show without a name")?;
    let title = answer_text(answer, &["name", "title"])
        .ok_or("The metadata service returned an episode without a name")?;
    let poster = answer_image(answer, &["still_url"], &["still_path"])
        .and_then(|path| service.image_url(&path, &service.image_base));
    Ok(TitleMetadata {
        kind: "episode".to_owned(),
        id: id.to_owned(),
        title,
        original_title: None,
        year: answer_year(answer, &["air_date"]),
        plot: answer_text(answer, &["overview"]),
        tagline: None,
        genre: Vec::new(),
        studio: None,
        director: Vec::new(),
        actors: Vec::new(),
        rating: answer.get("vote_average").and_then(Value::as_f64),
        premiered: answer_text(answer, &["air_date"]),
        mpaa: None,
        showtitle: Some(show),
        season: Some(season),
        episode: Some(episode),
        poster,
        fanart: None,
    })
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

/// Where the sidecar metadata and the artwork of one item are written.
struct Destination {
    directory: PathBuf,
    stem: String,
    /// The prefix each artwork name takes. A media folder keeps the plain
    /// names the media servers look for, while a loose file takes a name of
    /// its own so two items in one folder never share artwork.
    artwork_prefix: String,
}

/// Work out where one media item keeps its sidecar metadata.
fn destination_for(source: &Path, output: Option<&Path>, stem: &str) -> R<Destination> {
    let folder = source.is_dir();
    let (directory, stem) = match output {
        Some(output) => {
            let stem = match source.file_stem() {
                Some(value) if !value.is_empty() => value.to_string_lossy().into_owned(),
                _ => stem.to_owned(),
            };
            (output.to_path_buf(), stem)
        }
        None => {
            if folder {
                let name = source
                    .file_name()
                    .map(|value| value.to_string_lossy().into_owned())
                    .unwrap_or_else(|| stem.to_owned());
                (source.to_path_buf(), name)
            } else {
                let directory = source
                    .parent()
                    .map(Path::to_path_buf)
                    .ok_or("The media item has no folder to write beside")?;
                let stem = match source.file_stem() {
                    Some(value) if !value.is_empty() => value.to_string_lossy().into_owned(),
                    _ => stem.to_owned(),
                };
                (directory, stem)
            }
        }
    };
    let artwork_prefix = if folder {
        String::new()
    } else {
        format!("{stem}-")
    };
    Ok(Destination {
        directory,
        stem,
        artwork_prefix,
    })
}

/// The sidecar metadata document of one title.
fn document_for(
    metadata: &TitleMetadata,
    target: &str,
    art: &std::collections::BTreeMap<String, String>,
) -> crate::library_export::XmlNode {
    let export = metadata.to_export_metadata();
    match metadata.kind.as_str() {
        "episode" => crate::library_export::build_episode_document(target, &export),
        "tvshow" => crate::library_export::build_show_document(target, &export, art),
        _ => crate::library_export::build_movie_document(target, &export, art),
    }
}

/// Download one artwork file and report the name it was written under.
fn write_artwork(
    service: &Service,
    url: &str,
    destination: &Destination,
    role: &str,
    claimed: &mut crate::library_export::Claims,
    policy: &str,
    overwrite: bool,
    dry_run: bool,
) -> R<Option<(String, bool)>> {
    let allowed_private_origins = service.artwork_private_origins();
    let response = http_get(url, &[], service.timeout, &allowed_private_origins)
        .map_err(|e| format!("The artwork at {}: {e}", service.host()))?;
    if !(200..300).contains(&response.status) {
        return Err(format!(
            "The artwork at {} answered with status {}",
            service.host(),
            response.status
        ));
    }
    if response.body.is_empty() {
        return Err(format!(
            "The artwork at {} carried no image",
            service.host()
        ));
    }
    let extension = image_extension(&response);
    let name = format!("{}{role}.{extension}", destination.artwork_prefix);
    let path = destination.directory.join(&name);
    let (target, resolution) = crate::library_export::resolve_destination(&path, policy, claimed)?;
    let target_name = target
        .file_name()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or(name);
    if resolution == "skip" {
        // The artwork that is already there is left alone and keeps its name.
        return Ok(Some((target_name, true)));
    }
    if resolution == "overwrite" && !overwrite {
        return Err(format!(
            "{} already exists; allow the overwrite to replace it",
            target.display()
        ));
    }
    if dry_run {
        return Ok(Some((target_name, false)));
    }
    fs::create_dir_all(&destination.directory)
        .map_err(|e| format!("Create {}: {e}", destination.directory.display()))?;
    crate::library_export::write_file(&target, &response.body, overwrite)?;
    Ok(Some((target_name, false)))
}

/// The file extension an artwork body takes.
fn image_extension(response: &HttpResponse) -> String {
    let content = response
        .header("content-type")
        .unwrap_or("")
        .to_ascii_lowercase();
    if content.contains("png") {
        "png".to_string()
    } else if content.contains("webp") {
        "webp".to_string()
    } else if content.contains("gif") {
        "gif".to_string()
    } else if content.contains("jpeg") || content.contains("jpg") {
        "jpg".to_string()
    } else {
        let body = &response.body;
        if body.starts_with(b"\x89PNG") {
            "png".to_string()
        } else if body.starts_with(b"GIF8") {
            "gif".to_string()
        } else if body.starts_with(b"RIFF") && body.len() > 12 {
            "webp".to_string()
        } else {
            "jpg".to_string()
        }
    }
}

/// Write the sidecar metadata and the artwork of one title.
fn write_metadata(
    service: &Service,
    metadata: &TitleMetadata,
    source: &Path,
    output: Option<&Path>,
    target: &str,
    policy: &str,
    artwork: bool,
    overwrite: bool,
    dry_run: bool,
    xml_indent: bool,
) -> R<Value> {
    let destination = destination_for(source, output, &metadata.file_stem())?;
    let mut claimed = crate::library_export::Claims::new();
    let mut art_names = std::collections::BTreeMap::new();
    let mut written = Vec::new();
    let mut skipped = Vec::new();

    if artwork {
        if let Some(url) = &metadata.poster {
            match write_artwork(
                service,
                url,
                &destination,
                "poster",
                &mut claimed,
                policy,
                overwrite,
                dry_run,
            ) {
                Ok(Some((name, was_skipped))) => {
                    art_names.insert("poster".to_string(), name.clone());
                    if was_skipped {
                        skipped.push(name);
                    } else {
                        written.push(name);
                    }
                }
                Ok(None) => {}
                Err(e) => return Err(e),
            }
        }
        if let Some(url) = &metadata.fanart {
            match write_artwork(
                service,
                url,
                &destination,
                "fanart",
                &mut claimed,
                policy,
                overwrite,
                dry_run,
            ) {
                Ok(Some((name, was_skipped))) => {
                    art_names.insert("fanart".to_string(), name.clone());
                    if was_skipped {
                        skipped.push(name);
                    } else {
                        written.push(name);
                    }
                }
                Ok(None) => {}
                Err(e) => return Err(e),
            }
        }
    }

    let document = document_for(metadata, target, &art_names);
    let xml = crate::library_export::write_xml(&document, xml_indent, true);
    let name = format!("{}.nfo", destination.stem);
    let path = destination.directory.join(&name);
    let (target_path, resolution) =
        crate::library_export::resolve_destination(&path, policy, &mut claimed)?;
    if resolution == "skip" {
        skipped.push(target_path.display().to_string());
    } else {
        if resolution == "overwrite" && !overwrite {
            return Err(format!(
                "{} already exists; allow the overwrite to replace it",
                target_path.display()
            ));
        }
        if dry_run {
            written.push(target_path.display().to_string());
        } else {
            fs::create_dir_all(&destination.directory)
                .map_err(|e| format!("Create {}: {e}", destination.directory.display()))?;
            crate::library_export::write_file(&target_path, xml.as_bytes(), overwrite)?;
            written.push(target_path.display().to_string());
        }
    }

    Ok(json!({
        "written": written,
        "skipped": skipped,
        "directory": destination.directory.display().to_string(),
        "artwork": art_names,
        "dry_run": dry_run,
    }))
}

/// Work out the name a renamed item takes when the wanted name is taken.
/// A media folder is renamed like a file, so the name a folder takes is the
/// name plus a counter rather than a second copy of the work.
fn rename_target(wanted: &Path, policy: &str, overwrite: bool) -> R<(PathBuf, &'static str)> {
    if !wanted.exists() {
        return Ok((wanted.to_path_buf(), "write"));
    }
    match policy {
        "skip" => Ok((wanted.to_path_buf(), "skip")),
        "fail" => Err(format!(
            "{} already exists and the collision policy is fail",
            wanted.display()
        )),
        "overwrite" => {
            if !overwrite {
                return Err(format!(
                    "{} already exists; allow the overwrite to replace it",
                    wanted.display()
                ));
            }
            Ok((wanted.to_path_buf(), "overwrite"))
        }
        _ => {
            let stem = wanted
                .file_stem()
                .map(|value| value.to_string_lossy().into_owned())
                .unwrap_or_default();
            let extension = wanted
                .extension()
                .map(|value| format!(".{}", value.to_string_lossy()))
                .unwrap_or_default();
            let mut counter = 1u64;
            loop {
                let candidate = wanted.with_file_name(format!("{stem} ({counter}){extension}"));
                if !candidate.exists() {
                    return Ok((candidate, "rename"));
                }
                counter = counter.checked_add(1).ok_or("Exhausted the name counter")?;
            }
        }
    }
}

/// Rename one media item to the title and year it matched.
fn rename_media(
    source: &Path,
    metadata: &TitleMetadata,
    policy: &str,
    overwrite: bool,
    dry_run: bool,
) -> R<Value> {
    let stem = metadata.file_stem();
    let target = if source.is_dir() {
        source.with_file_name(&stem)
    } else {
        let extension = source
            .extension()
            .map(|value| value.to_string_lossy().into_owned())
            .unwrap_or_default();
        let name = if extension.is_empty() {
            stem.clone()
        } else {
            format!("{stem}.{extension}")
        };
        source.with_file_name(name)
    };
    if target == source {
        return Ok(json!({
            "renamed": false,
            "source": source.display().to_string(),
            "target": target.display().to_string(),
            "reason": "the name already matches",
            "dry_run": dry_run,
        }));
    }
    let (destination, resolution) = rename_target(&target, policy, overwrite)?;
    if resolution == "skip" {
        return Ok(json!({
            "renamed": false,
            "source": source.display().to_string(),
            "target": destination.display().to_string(),
            "reason": "the collision policy skipped the name",
            "dry_run": dry_run,
        }));
    }
    if dry_run {
        return Ok(json!({
            "renamed": false,
            "source": source.display().to_string(),
            "target": destination.display().to_string(),
            "dry_run": true,
        }));
    }
    if resolution == "overwrite" {
        if destination.is_dir() {
            fs::remove_dir_all(&destination)
                .map_err(|e| format!("Replace {}: {e}", destination.display()))?;
        } else {
            fs::remove_file(&destination)
                .map_err(|e| format!("Replace {}: {e}", destination.display()))?;
        }
    }
    fs::rename(source, &destination).map_err(|e| {
        format!(
            "Rename {} to {}: {e}",
            source.display(),
            destination.display()
        )
    })?;
    Ok(json!({
        "renamed": true,
        "source": source.display().to_string(),
        "target": destination.display().to_string(),
        "dry_run": dry_run,
    }))
}

// ---------------------------------------------------------------------------
// Operation
// ---------------------------------------------------------------------------

/// Read the service settings out of a request.
fn service_from(fields: &Map<String, Value>) -> Service {
    let timeout_ms = int_field(fields, "timeout_ms").unwrap_or(15_000);
    Service {
        endpoint: text_field(fields, "endpoint").unwrap_or_default(),
        credential: text_field(fields, "credential").unwrap_or_default(),
        credential_parameter: text_field(fields, "credential_parameter")
            .unwrap_or_else(|| "api_key".to_string()),
        credential_mode: text_field(fields, "credential_mode")
            .filter(|mode| CREDENTIAL_MODES.contains(&mode.as_str()))
            .unwrap_or_else(|| "query".to_string()),
        image_base: text_field(fields, "image_base").unwrap_or_default(),
        fanart_base: text_field(fields, "fanart_base").unwrap_or_default(),
        language: text_field(fields, "language").unwrap_or_default(),
        timeout: Duration::from_millis(u64::from(timeout_ms)),
    }
}

/// Refuse a network action while the lookup is switched off.
fn require_enabled(fields: &Map<String, Value>) -> R<()> {
    if bool_field(fields, "enabled", false) {
        Ok(())
    } else {
        Err("Online metadata lookup is switched off; switch it on before searching".into())
    }
}

/// Refuse a network action without a configured service.
fn require_endpoint(service: &Service) -> R<()> {
    if service.endpoint.trim().is_empty() {
        return Err("No metadata service address is configured".into());
    }
    parse_url(&service.endpoint).map(|_| ())
}

/// The title and year a match request asks about.
fn wanted_title(fields: &Map<String, Value>) -> R<(String, Option<u32>)> {
    if let Some(title) = text_field(fields, "title").or_else(|| text_field(fields, "query")) {
        return Ok((title, int_field(fields, "year")));
    }
    if let Some(source) = text_field(fields, "source") {
        let path = Path::new(&source);
        let name = path
            .file_name()
            .map(|value| value.to_string_lossy().into_owned())
            .unwrap_or_else(|| source.clone());
        let stem = path
            .file_stem()
            .map(|value| value.to_string_lossy().into_owned())
            .unwrap_or_else(|| name.clone());
        let year = year_in_name(&stem);
        let title = normalize_title(&stem);
        if title.is_empty() {
            return Err("The media item carries no readable title".into());
        }
        return Ok((title, year));
    }
    Err("The request names no title to look for".into())
}

/// Run the operation.
pub fn operation(input: &Value) -> R<Value> {
    let fields = match input {
        Value::Object(map) => map.clone(),
        Value::String(text) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Object(map)) => map,
            _ => return Err("The online metadata request must be a JSON object".into()),
        },
        _ => return Err("The online metadata request must be a JSON object".into()),
    };
    validate_request_fields(&fields)?;
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status")
        .to_owned();
    let allowed = allowed_fields_for_action(&action)?;
    for name in fields.keys() {
        if name == "action" {
            continue;
        }
        if !allowed.contains(&name.as_str()) {
            return Err(format!(
                "The online metadata action {action:?} does not read the field {name:?}"
            ));
        }
    }
    match action.as_str() {
        "status" => Ok(status(&fields)),
        "search" => search(&fields),
        "match" => find_match(&fields),
        "fetch" => fetch(&fields),
        "write" => write(&fields),
        "rename" => rename(&fields),
        _ => Err(format!("Unknown online metadata action {action:?}")),
    }
}

/// Report how the operation is configured, without naming the credential.
fn status(fields: &Map<String, Value>) -> Value {
    let service = service_from(fields);
    json!({
        "action": "status",
        "enabled": bool_field(fields, "enabled", false),
        "endpoint": service.endpoint,
        "credential_present": !service.credential.is_empty(),
        "credential_mode": service.credential_mode,
        "image_base": service.image_base,
        "fanart_base": service.fanart_base,
        "language": service.language,
        "kind": text_field(fields, "kind").unwrap_or_else(|| "movie".to_string()),
        "target": text_field(fields, "target").unwrap_or_else(|| "kodi".to_string()),
        "collision": text_field(fields, "collision").unwrap_or_else(|| "rename".to_string()),
        "artwork": bool_field(fields, "artwork", true),
        "overwrite": bool_field(fields, "overwrite", false),
        "dry_run": bool_field(fields, "dry_run", false),
        "xml_indent": bool_field(fields, "xml_indent", true),
        "timeout_ms": int_field(fields, "timeout_ms").unwrap_or(15_000),
        "auto_score": int_field(fields, "auto_score").unwrap_or(DEFAULT_AUTO_SCORE),
        "auto_margin": int_field(fields, "auto_margin").unwrap_or(DEFAULT_AUTO_MARGIN),
        "ready": bool_field(fields, "enabled", false) && !service.endpoint.trim().is_empty(),
    })
}

/// Search the service for one title.
fn search(fields: &Map<String, Value>) -> R<Value> {
    require_enabled(fields)?;
    let service = service_from(fields);
    require_endpoint(&service)?;
    let kind = text_field(fields, "kind").unwrap_or_else(|| "movie".to_string());
    if !KINDS.contains(&kind.as_str()) {
        return Err(format!("Unknown media kind {kind:?}"));
    }
    let title = text_field(fields, "title")
        .or_else(|| text_field(fields, "query"))
        .ok_or("The search carries no title")?;
    let limit = int_field(fields, "limit").unwrap_or(DEFAULT_LIMIT as u32) as usize;
    let year = int_field(fields, "year");
    let mut candidates = search_candidates(&service, &kind, &title, year, limit)?;
    score_candidates(&mut candidates, &title, year);
    candidates.sort_by(|left, right| {
        right
            .score
            .partial_cmp(&left.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(json!({
        "action": "search",
        "kind": kind,
        "title": title,
        "year": year,
        "candidates": candidates.iter().map(Candidate::to_json).collect::<Vec<_>>(),
        "count": candidates.len(),
    }))
}

/// Match one media item against the service.
fn find_match(fields: &Map<String, Value>) -> R<Value> {
    require_enabled(fields)?;
    let service = service_from(fields);
    require_endpoint(&service)?;
    let kind = text_field(fields, "kind").unwrap_or_else(|| "movie".to_string());
    if !KINDS.contains(&kind.as_str()) {
        return Err(format!("Unknown media kind {kind:?}"));
    }
    let (title, year) = wanted_title(fields)?;
    let limit = int_field(fields, "limit").unwrap_or(DEFAULT_LIMIT as u32) as usize;
    let mut candidates = search_candidates(&service, &kind, &title, year, limit)?;
    score_candidates(&mut candidates, &title, year);
    candidates.sort_by(|left, right| {
        right
            .score
            .partial_cmp(&left.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let chosen = choose_candidate(&candidates, auto_score(fields), auto_margin(fields));
    Ok(json!({
        "action": "match",
        "kind": kind,
        "title": title,
        "year": year,
        "candidates": candidates.iter().map(Candidate::to_json).collect::<Vec<_>>(),
        "count": candidates.len(),
        "selected": chosen.map(Candidate::to_json),
        "automatic": chosen.is_some(),
        "reason": if chosen.is_some() {
            "the match was unambiguous".to_string()
        } else {
            "the match needs a choice from the candidates".to_string()
        },
    }))
}

/// Fetch the metadata of one chosen title.
fn fetch(fields: &Map<String, Value>) -> R<Value> {
    require_enabled(fields)?;
    let service = service_from(fields);
    require_endpoint(&service)?;
    let kind = text_field(fields, "kind").unwrap_or_else(|| "movie".to_string());
    if !KINDS.contains(&kind.as_str()) {
        return Err(format!("Unknown media kind {kind:?}"));
    }
    let id = text_field(fields, "id").ok_or("The request names no title to fetch")?;
    let season = int_field(fields, "season");
    let metadata = fetch_metadata(&service, &kind, &id, season, int_field(fields, "episode"))?;
    Ok(json!({
        "action": "fetch",
        "metadata": metadata.to_json(),
        "file_stem": metadata.file_stem(),
    }))
}

/// The metadata a write or a rename works from.
fn metadata_for(fields: &Map<String, Value>) -> R<TitleMetadata> {
    let service = service_from(fields);
    let kind = text_field(fields, "kind").unwrap_or_else(|| "movie".to_string());
    if !KINDS.contains(&kind.as_str()) {
        return Err(format!("Unknown media kind {kind:?}"));
    }
    if let Some(id) = text_field(fields, "id") {
        require_enabled(fields)?;
        require_endpoint(&service)?;
        let season = int_field(fields, "season");
        let episode = int_field(fields, "episode");
        return fetch_metadata(&service, &kind, &id, season, episode);
    }
    let title = text_field(fields, "title")
        .or_else(|| text_field(fields, "query"))
        .ok_or("The request names no title to write")?;
    Ok(TitleMetadata {
        kind,
        id: String::new(),
        title,
        original_title: None,
        year: int_field(fields, "year"),
        plot: None,
        tagline: None,
        genre: Vec::new(),
        studio: None,
        director: Vec::new(),
        actors: Vec::new(),
        rating: None,
        premiered: None,
        mpaa: None,
        showtitle: None,
        season: int_field(fields, "season"),
        episode: int_field(fields, "episode"),
        poster: None,
        fanart: None,
    })
}

/// The title the service offers for a wanted title. The title is taken only
/// when one candidate leads the rest by enough; otherwise the candidates are
/// named so the user can pick one.
fn matched_metadata(
    service: &Service,
    wanted: &TitleMetadata,
    fields: &Map<String, Value>,
) -> R<TitleMetadata> {
    require_enabled(fields)?;
    require_endpoint(service)?;
    let limit = int_field(fields, "limit").unwrap_or(DEFAULT_LIMIT as u32) as usize;
    let mut candidates =
        search_candidates(service, &wanted.kind, &wanted.title, wanted.year, limit)?;
    score_candidates(&mut candidates, &wanted.title, wanted.year);
    candidates.sort_by(|left, right| {
        right
            .score
            .partial_cmp(&left.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    match choose_candidate(&candidates, auto_score(fields), auto_margin(fields)) {
        Some(candidate) => fetch_metadata(
            service,
            &wanted.kind,
            &candidate.id,
            wanted.season,
            wanted.episode,
        ),
        None => {
            let choices = candidates
                .iter()
                .map(|candidate| format!("{} ({:.0}%)", candidate.title, candidate.score * 100.0))
                .collect::<Vec<_>>()
                .join(", ");
            Err(format!(
                "The title {:?} needs a choice from the candidates: {}. Pass the identifier of the one you want, or narrow the search.",
                wanted.title,
                if choices.is_empty() {
                    "the service offered none".to_string()
                } else {
                    choices
                }
            ))
        }
    }
}

/// Write the sidecar metadata and the artwork of one media item.
fn write(fields: &Map<String, Value>) -> R<Value> {
    let service = service_from(fields);
    let mut metadata = metadata_for(fields)?;
    if text_field(fields, "id").is_none() {
        // Without a chosen title the title is looked up, and it is taken only
        // when the answer is unambiguous.
        metadata = matched_metadata(&service, &metadata, fields)?;
    }
    let source = text_field(fields, "source").ok_or("The request names no media item to write")?;
    let source = Path::new(&source);
    if !source.exists() {
        return Err(format!("{} does not exist", source.display()));
    }
    let output = text_field(fields, "output").map(PathBuf::from);
    let target = text_field(fields, "target").unwrap_or_else(|| "kodi".to_string());
    if !TARGETS.contains(&target.as_str()) {
        return Err(format!("Unknown media server layout {target:?}"));
    }
    let policy = text_field(fields, "collision").unwrap_or_else(|| "rename".to_string());
    if !COLLISIONS.contains(&policy.as_str()) {
        return Err(format!("Unknown collision policy {policy:?}"));
    }
    let overwrite = bool_field(fields, "overwrite", false);
    let dry_run = bool_field(fields, "dry_run", false);
    let artwork = bool_field(fields, "artwork", true);
    let xml_indent = bool_field(fields, "xml_indent", true);
    let report = write_metadata(
        &service,
        &metadata,
        source,
        output.as_deref(),
        &target,
        &policy,
        artwork,
        overwrite,
        dry_run,
        xml_indent,
    )?;
    Ok(json!({
        "action": "write",
        "metadata": metadata.to_json(),
        "file_stem": metadata.file_stem(),
        "result": report,
    }))
}

/// Rename one media item to the title and year it matched.
fn rename(fields: &Map<String, Value>) -> R<Value> {
    let metadata = metadata_for(fields)?;
    let source = text_field(fields, "source").ok_or("The request names no media item to rename")?;
    let source = Path::new(&source);
    if !source.exists() {
        return Err(format!("{} does not exist", source.display()));
    }
    let policy = text_field(fields, "collision").unwrap_or_else(|| "rename".to_string());
    if !COLLISIONS.contains(&policy.as_str()) {
        return Err(format!("Unknown collision policy {policy:?}"));
    }
    let overwrite = bool_field(fields, "overwrite", false);
    let dry_run = bool_field(fields, "dry_run", false);
    let report = rename_media(source, &metadata, &policy, overwrite, dry_run)?;
    Ok(json!({
        "action": "rename",
        "metadata": metadata.to_json(),
        "file_stem": metadata.file_stem(),
        "result": report,
    }))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread::JoinHandle;

    /// A title with only the fields the tests need.
    fn title_metadata(title: &str, year: Option<u32>) -> TitleMetadata {
        TitleMetadata {
            kind: "movie".to_owned(),
            id: "101".to_owned(),
            title: title.to_owned(),
            original_title: None,
            year,
            plot: None,
            tagline: None,
            genre: Vec::new(),
            studio: None,
            director: Vec::new(),
            actors: Vec::new(),
            rating: None,
            premiered: None,
            mpaa: None,
            showtitle: None,
            season: None,
            episode: None,
            poster: None,
            fanart: None,
        }
    }

    /// A candidate with a score the test sets.
    fn candidate(id: &str, title: &str, score: f64) -> Candidate {
        Candidate {
            id: id.to_owned(),
            kind: "movie".to_owned(),
            title: title.to_owned(),
            original_title: title.to_owned(),
            year: Some(1972),
            overview: String::new(),
            poster: None,
            fanart: None,
            score,
        }
    }

    fn local_response(response: Vec<u8>) -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind the test listener");
        let port = listener
            .local_addr()
            .expect("read the test listener address")
            .port();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept the test request");
            stream
                .write_all(&response)
                .expect("write the test response");
        });
        (format!("http://127.0.0.1:{port}/reply"), handle)
    }

    fn local_response_held_open(response: Vec<u8>, hold: Duration) -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind the test listener");
        let port = listener
            .local_addr()
            .expect("read the test listener address")
            .port();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept the test request");
            stream
                .write_all(&response)
                .expect("write the test response");
            std::thread::sleep(hold);
        });
        (format!("http://127.0.0.1:{port}/reply"), handle)
    }

    fn test_service(endpoint: String) -> Service {
        Service {
            endpoint: endpoint.clone(),
            credential: String::new(),
            credential_parameter: "api_key".to_owned(),
            credential_mode: "query".to_owned(),
            image_base: endpoint,
            fanart_base: String::new(),
            language: String::new(),
            timeout: Duration::from_secs(2),
        }
    }

    #[test]
    fn the_file_name_drops_the_characters_that_cannot_sit_in_one() {
        let metadata = title_metadata("Salt & Stone <Voyage>", Some(1972));
        assert_eq!(metadata.file_stem(), "Salt & Stone Voyage (1972)");
        // A title that is nothing but unusable characters still gets a name.
        let metadata = title_metadata("<>", Some(1972));
        assert_eq!(metadata.file_stem(), "Untitled (1972)");
    }

    #[test]
    fn the_normalised_title_drops_the_release_words_and_the_year() {
        assert_eq!(
            normalize_title("The Long Voyage 1972 1080p BluRay x264"),
            "the long voyage"
        );
    }

    #[test]
    fn a_numeric_title_is_not_discarded_as_a_release_year() {
        assert_eq!(normalize_title("1917"), "1917");
        assert_eq!(year_in_name("1917"), None);
        assert_eq!(title_score("1917", "1917"), 1.0);
        let fields = json!({"source": "1917.mkv"}).as_object().unwrap().clone();
        assert_eq!(wanted_title(&fields).unwrap(), ("1917".to_owned(), None));
        assert_eq!(normalize_title("1917 (2019) 1080p"), "1917");
        assert_eq!(year_in_name("1917 (2019) 1080p"), Some(2019));
    }

    #[test]
    fn private_artwork_destinations_are_refused_before_connecting() {
        for address in [
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "::1",
            "fd00::1",
            "fe80::1",
            "2001:db8::1",
        ] {
            let address = address.parse::<IpAddr>().expect("parse the address");
            assert!(!is_public_ip(address), "{address} is not globally routable");
        }
        assert!(is_public_ip("8.8.8.8".parse().unwrap()));
        assert!(is_public_ip("2606:4700:4700::1111".parse().unwrap()));

        let service = test_service("https://metadata.example/service".to_owned());
        let url = service
            .image_url("http://127.0.0.1:9/private.png", &service.image_base)
            .unwrap();
        let error = http_get(
            &url,
            &[],
            Duration::from_secs(1),
            &service.allowed_private_origins(),
        )
        .unwrap_err();
        assert!(
            error.contains("private or non-public"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn a_short_content_length_response_is_not_returned_as_a_complete_body() {
        let response = b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 40\r\nConnection: close\r\n\r\nshort".to_vec();
        let (url, server) = local_response(response);
        let origin = parse_url(&url).unwrap().origin();
        let error = http_get(&url, &[], Duration::from_secs(2), &[origin]).unwrap_err();
        server.join().expect("finish the test service");
        assert!(
            error.contains("ended after") || error.contains("Read the reply"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn a_timed_out_content_length_response_is_not_returned_as_complete() {
        let response =
            b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 40\r\n\r\nshort"
                .to_vec();
        let (url, server) = local_response_held_open(response, Duration::from_millis(120));
        let origin = parse_url(&url).unwrap().origin();
        let error = http_get(&url, &[], Duration::from_millis(30), &[origin]).unwrap_err();
        server.join().expect("finish the test service");
        assert!(error.contains("timed out"), "unexpected error: {error}");
    }

    #[test]
    fn an_incomplete_artwork_response_never_creates_a_file() {
        static SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let response = b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 100\r\nConnection: close\r\n\r\npartial".to_vec();
        let (url, server) = local_response(response);
        let directory = std::env::temp_dir().join(format!(
            "online-metadata-incomplete-artwork-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let service = test_service(url.clone());
        let destination = Destination {
            directory: directory.clone(),
            stem: "episode".to_owned(),
            artwork_prefix: String::new(),
        };
        let mut claimed = crate::library_export::Claims::new();
        let error = write_artwork(
            &service,
            &url,
            &destination,
            "poster",
            &mut claimed,
            "rename",
            false,
            false,
        )
        .unwrap_err();
        server.join().expect("finish the test service");
        assert!(
            error.contains("ended after") || error.contains("Read the reply"),
            "unexpected error: {error}"
        );
        assert!(
            !directory.exists(),
            "a partial artwork destination was created"
        );
    }

    #[test]
    fn episode_detail_paths_and_metadata_keep_the_episode_selection() {
        assert_eq!(
            detail_path("episode", "201", Some(3), Some(7)).unwrap(),
            "/3/tv/201/season/3/episode/7"
        );
        assert!(detail_path("episode", "201", Some(3), None).is_err());
        let service = test_service("https://metadata.example".to_owned());
        let episode = json!({
            "name": "The Missing Signal",
            "air_date": "2021-11-09",
            "season_number": 2,
            "episode_number": 4,
            "still_path": "/episode.png"
        });
        let show = json!({"name": "Harbour Lights"});
        let metadata = episode_metadata(&service, &episode, &show, "201", 3, 7).unwrap();
        assert_eq!(metadata.title, "The Missing Signal");
        assert_eq!(metadata.showtitle.as_deref(), Some("Harbour Lights"));
        assert_eq!(metadata.season, Some(3));
        assert_eq!(metadata.episode, Some(7));
    }

    #[test]
    fn a_title_that_is_contained_in_a_longer_one_is_not_a_full_match() {
        let score = title_score("The Matrix", "Matrix Reloaded");
        assert!(score > 0.0 && score < 1.0, "unexpected score {score}");
    }

    #[test]
    fn the_same_title_scores_a_full_match() {
        assert_eq!(title_score("The Long Voyage", "the long voyage"), 1.0);
    }

    #[test]
    fn a_choice_is_made_only_when_the_lead_is_big_enough() {
        let candidates = vec![
            candidate("101", "The Long Voyage", 0.95),
            candidate("102", "The Long Voyage", 0.94),
        ];
        // A lead of one point is inside the default lead of five.
        assert!(choose_candidate(&candidates, 0.90, 0.05).is_none());
        // A lead of one point clears a lead of half a point.
        assert!(choose_candidate(&candidates, 0.90, 0.005).is_some());
        // A candidate under the score is never taken.
        let candidates = vec![candidate("101", "The Long Voyage", 0.50)];
        assert!(choose_candidate(&candidates, 0.90, 0.05).is_none());
    }

    #[test]
    fn each_action_reads_only_its_own_fields() {
        let write = allowed_fields_for_action("write").unwrap();
        assert!(write.contains(&"artwork"));
        assert!(!write.contains(&"limit"));
        let search = allowed_fields_for_action("search").unwrap();
        assert!(search.contains(&"title"));
        assert!(!search.contains(&"artwork"));
        // Every field of every action is a field the operation knows.
        for action in ACTIONS {
            for field in allowed_fields_for_action(action).unwrap() {
                assert!(FIELDS.contains(field), "{action} reads the unknown {field}");
            }
        }
        assert!(allowed_fields_for_action("nonsense").is_err());
    }

    #[test]
    fn an_unknown_field_and_a_wrong_value_kind_are_refused() {
        let mut fields = Map::new();
        fields.insert("nonsense".to_owned(), Value::String("x".to_owned()));
        assert!(validate_request_fields(&fields).is_err());
        let mut fields = Map::new();
        fields.insert("year".to_owned(), Value::String("nineteen".to_owned()));
        assert!(validate_request_fields(&fields).is_err());
        let mut fields = Map::new();
        fields.insert("year".to_owned(), Value::Number(1972.into()));
        assert!(validate_request_fields(&fields).is_ok());
    }

    #[test]
    fn the_request_must_be_an_object() {
        assert!(operation(&Value::String("not an object".to_owned())).is_err());
        assert!(operation(&json!({})).is_ok());
    }

    #[test]
    fn an_action_refuses_a_field_it_does_not_read() {
        let answer = operation(&json!({"action": "search", "artwork": true}));
        assert!(answer.is_err());
        assert!(answer.unwrap_err().contains("does not read the field"));
    }

    #[test]
    fn the_lookup_stays_off_until_it_is_switched_on() {
        let answer = operation(&json!({"action": "search", "title": "Anything"}));
        assert!(answer.is_err());
        assert!(answer.unwrap_err().contains("switched off"));
    }

    #[test]
    fn the_status_never_names_the_credential() {
        let answer = operation(&json!({
            "action": "status",
            "enabled": true,
            "endpoint": "https://service.example/api",
            "credential": "a-secret-credential",
        }))
        .unwrap();
        assert_eq!(answer["credential_present"], json!(true));
        assert!(!answer.to_string().contains("a-secret-credential"));
    }
}
