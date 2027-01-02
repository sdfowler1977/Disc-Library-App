//! In-house RFC 3986 URI parser, relative resolver, and local file URL converter.
use super::err;
use std::path::{Path, PathBuf};

type R<T> = Result<T, String>;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct RadioUrl {
    scheme: String,
    host: Option<String>,
    port: Option<u16>,
    path: String,
    query: Option<String>,
    rendered: String,
}

impl RadioUrl {
    pub fn parse(raw: &str) -> R<Self> {
        let s = raw.trim();
        if s.is_empty() || s.chars().any(char::is_control) {
            return Err("Missing or invalid resource URI".into());
        }
        let Some((scheme_raw, rest)) = s.split_once("://") else {
            return Err(format!("Invalid URL: {s}"));
        };
        let scheme = scheme_raw.to_ascii_lowercase();
        if !is_valid_scheme(&scheme) {
            return Err(format!("Unsupported or unsafe URL scheme: {scheme}"));
        }
        // Strip fragment.
        let before_frag = rest.split_once('#').map_or(rest, |(left, _)| left);
        if scheme == "file" {
            let (authority, path_and_query) = match before_frag.find(['/', '?']) {
                Some(idx) => (&before_frag[..idx], &before_frag[idx..]),
                None => (before_frag, ""),
            };
            if authority.contains('@') {
                return Err("Credentials in URLs are not supported".into());
            }
            let host = if authority.is_empty() {
                None
            } else {
                Some(authority.to_ascii_lowercase())
            };
            let (raw_path, query) = match path_and_query.split_once('?') {
                Some((p, q)) => (p, Some(q.to_owned())),
                None => (path_and_query, None),
            };
            let path = normalize_file_path(if raw_path.is_empty() { "/" } else { raw_path });
            return Ok(Self::from_parts(scheme, host, None, path, query));
        }

        let (authority, path_and_query) = match before_frag.find(['/', '?']) {
            Some(idx) => (&before_frag[..idx], &before_frag[idx..]),
            None => (before_frag, ""),
        };
        if authority.contains('@') {
            return Err("Credentials in URLs are not supported".into());
        }
        let (host, port) = parse_authority(authority)?;
        let (raw_path, query) = match path_and_query.split_once('?') {
            Some((p, q)) => (p, Some(q.to_owned())),
            None => (path_and_query, None),
        };
        let path = normalize_http_path(if raw_path.is_empty() { "/" } else { raw_path });
        Ok(Self::from_parts(scheme, Some(host), port, path, query))
    }

    pub fn from_file_path(path: &Path) -> R<Self> {
        let abs = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::path::absolute(path).map_err(err)?
        };
        let text = abs.to_str().ok_or("Invalid local path")?;
        #[cfg(windows)]
        let normalized = {
            let stripped = text
                .strip_prefix(r"\\?\UNC\")
                .map(|_| None)
                .unwrap_or_else(|| Some(text.strip_prefix(r"\\?\").unwrap_or(text)))
                .ok_or("Invalid local path")?;
            let slashed = stripped.replace('\\', "/");
            if slashed.as_bytes().get(1) == Some(&b':') {
                format!("/{slashed}")
            } else if slashed.starts_with('/') {
                slashed
            } else {
                return Err("Invalid local path".into());
            }
        };
        #[cfg(not(windows))]
        let normalized = {
            if !text.starts_with('/') {
                return Err("Invalid local path".into());
            }
            text.to_owned()
        };
        let encoded = encode_file_url_path(&normalized);
        Ok(Self::from_parts("file".into(), None, None, encoded, None))
    }

    pub fn to_file_path(&self) -> R<PathBuf> {
        if self.scheme != "file" || self.host.is_some() {
            return Err("Invalid file URL".into());
        }
        let decoded = percent_decode(&self.path)?;
        #[cfg(windows)]
        {
            let bytes = decoded.as_bytes();
            let path_str = if bytes.len() >= 3
                && bytes[0] == b'/'
                && bytes[1].is_ascii_alphabetic()
                && bytes[2] == b':'
            {
                &decoded[1..]
            } else {
                decoded.as_str()
            };
            Ok(PathBuf::from(path_str.replace('/', "\\")))
        }
        #[cfg(not(windows))]
        {
            Ok(PathBuf::from(decoded))
        }
    }

    pub fn join(&self, reference: &str) -> R<Self> {
        let s = reference.trim();
        if s.is_empty() || s.chars().any(char::is_control) {
            return Err("Missing or invalid resource URI".into());
        }
        let local = self.scheme == "file";
        #[cfg(windows)]
        if local && Path::new(s).is_absolute() && s.as_bytes().get(1) == Some(&b':') {
            return location(s);
        }
        if s.starts_with("//") {
            let prefix = if local { "https" } else { self.scheme.as_str() };
            return checked(Self::parse(&format!("{prefix}:{s}"))?, local);
        }
        if let Some(scheme) = leading_scheme(s) {
            if s.contains("://") {
                return checked(Self::parse(s)?, local);
            }
            return Err(format!("Unsupported or unsafe URL scheme: {scheme}"));
        }
        let before_frag = s.split_once('#').map_or(s, |(left, _)| left);
        if before_frag.is_empty() {
            return checked(self.clone(), local);
        }
        if let Some(q) = before_frag.strip_prefix('?') {
            return checked(
                Self::from_parts(
                    self.scheme.clone(),
                    self.host.clone(),
                    self.port,
                    self.path.clone(),
                    Some(q.to_owned()),
                ),
                local,
            );
        }
        let (rel_path, rel_query) = match before_frag.split_once('?') {
            Some((p, q)) => (p, Some(q.to_owned())),
            None => (before_frag, None),
        };
        let merged = if rel_path.starts_with('/') {
            if local {
                #[cfg(windows)]
                {
                    if let Some(drive) = windows_drive_prefix(&self.path) {
                        if windows_drive_prefix(rel_path).is_none() {
                            format!("{drive}{rel_path}")
                        } else {
                            rel_path.to_owned()
                        }
                    } else {
                        rel_path.to_owned()
                    }
                }
                #[cfg(not(windows))]
                {
                    rel_path.to_owned()
                }
            } else {
                rel_path.to_owned()
            }
        } else {
            let base_dir = match self.path.rfind('/') {
                Some(idx) => &self.path[..=idx],
                None => "/",
            };
            let encoded_rel = if local {
                encode_relative_file_path(rel_path)
            } else {
                rel_path.to_owned()
            };
            format!("{base_dir}{encoded_rel}")
        };
        let normalized = if local {
            normalize_file_path(&merged)
        } else {
            normalize_http_path(&merged)
        };
        checked(
            Self::from_parts(
                self.scheme.clone(),
                self.host.clone(),
                self.port,
                normalized,
                rel_query,
            ),
            local,
        )
    }

    pub fn scheme(&self) -> &str {
        &self.scheme
    }

    pub fn host_str(&self) -> Option<&str> {
        self.host.as_deref()
    }

    pub fn port_or_known_default(&self) -> Option<u16> {
        self.port.or(match self.scheme.as_str() {
            "http" => Some(80),
            "https" => Some(443),
            _ => None,
        })
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn as_str(&self) -> &str {
        &self.rendered
    }

    pub fn request_target(&self) -> String {
        match &self.query {
            Some(q) => format!("{}?{q}", self.path),
            None => self.path.clone(),
        }
    }

    pub fn authority(&self) -> String {
        let host = self.host.as_deref().unwrap_or("");
        match self.port {
            Some(port) if !is_default_port(&self.scheme, port) => format!("{host}:{port}"),
            _ => host.to_owned(),
        }
    }

    fn from_parts(
        scheme: String,
        host: Option<String>,
        port: Option<u16>,
        path: String,
        query: Option<String>,
    ) -> Self {
        let port = port.filter(|&p| !is_default_port(&scheme, p));
        let mut rendered = format!("{scheme}://");
        if let Some(ref h) = host {
            rendered.push_str(h);
            if let Some(p) = port {
                rendered.push(':');
                rendered.push_str(&p.to_string());
            }
        }
        rendered.push_str(&path);
        if let Some(ref q) = query {
            rendered.push('?');
            rendered.push_str(q);
        }
        Self {
            scheme,
            host,
            port,
            path,
            query,
            rendered,
        }
    }
}

impl std::fmt::Display for RadioUrl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.rendered)
    }
}

pub(super) fn location(source: &str) -> R<RadioUrl> {
    let source = source.trim();
    if source.is_empty() {
        return Err("Choose a file or URL".into());
    }
    if source.contains("://") {
        return checked(RadioUrl::parse(source)?, true);
    }
    if let Some(scheme) = leading_scheme(source) {
        // On Windows, `C:\...` or `C:/...` is a drive letter, not a URL scheme.
        let is_windows_drive = cfg!(windows)
            && scheme.len() == 1
            && matches!(source.as_bytes().get(2), Some(b'\\' | b'/'));
        if !is_windows_drive {
            return Err(format!("Unsupported or unsafe URL scheme: {scheme}"));
        }
    }
    let path = std::path::absolute(source).map_err(err)?;
    RadioUrl::from_file_path(&path)
}

pub(super) fn checked(url: RadioUrl, local: bool) -> R<RadioUrl> {
    match url.scheme() {
        "http" | "https" if url.host_str().is_some() => Ok(url),
        "file" if local && url.host_str().is_none() => Ok(url),
        other => Err(format!("Unsupported or unsafe URL scheme: {other}")),
    }
}

fn is_valid_scheme(s: &str) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    first.is_ascii_alphabetic()
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
}

fn leading_scheme(s: &str) -> Option<String> {
    let colon = s.find(':')?;
    let candidate = &s[..colon];
    if candidate.contains(['/', '?', '#']) {
        return None;
    }
    let lower = candidate.to_ascii_lowercase();
    is_valid_scheme(&lower).then_some(lower)
}

fn is_default_port(scheme: &str, port: u16) -> bool {
    (scheme == "http" && port == 80) || (scheme == "https" && port == 443)
}

fn parse_authority(authority: &str) -> R<(String, Option<u16>)> {
    if authority.is_empty() {
        return Err("Missing host".into());
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let end = rest.find(']').ok_or("Invalid IPv6 host")?;
        let ipv6 = &rest[..end];
        if ipv6.is_empty() || ipv6.chars().any(char::is_whitespace) {
            return Err("Invalid IPv6 host".into());
        }
        let after = &rest[end + 1..];
        let port = if after.is_empty() {
            None
        } else if let Some(ps) = after.strip_prefix(':') {
            if ps.is_empty() {
                None
            } else {
                Some(ps.parse::<u16>().map_err(|_| format!("Invalid port: {ps}"))?)
            }
        } else {
            return Err("Invalid host authority".into());
        };
        return Ok((format!("[{}]", ipv6.to_ascii_lowercase()), port));
    }
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, ps)) => {
            let p = if ps.is_empty() {
                None
            } else {
                Some(ps.parse::<u16>().map_err(|_| format!("Invalid port: {ps}"))?)
            };
            (h, p)
        }
        None => (authority, None),
    };
    if host.is_empty()
        || host.contains([':', '/', '\\', '?', '#'])
        || host.chars().any(char::is_whitespace)
    {
        return Err(format!("Invalid host: {host}"));
    }
    Ok((host.to_ascii_lowercase(), port))
}

fn normalize_http_path(raw: &str) -> String {
    let trailing = raw.ends_with('/') || raw.ends_with("/.") || raw.ends_with("/..");
    let mut segments: Vec<&str> = Vec::new();
    for seg in raw.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                segments.pop();
            }
            other => segments.push(other),
        }
    }
    if segments.is_empty() {
        "/".to_owned()
    } else {
        let mut out = format!("/{}", segments.join("/"));
        if trailing {
            out.push('/');
        }
        out
    }
}

fn windows_drive_prefix(path: &str) -> Option<&str> {
    let b = path.as_bytes();
    if b.len() >= 3 && b[0] == b'/' && b[1].is_ascii_alphabetic() && b[2] == b':' {
        Some(&path[..3])
    } else {
        None
    }
}

fn normalize_file_path(raw: &str) -> String {
    let drive = windows_drive_prefix(raw);
    let tail = drive.map_or(raw, |d| &raw[d.len()..]);
    let trailing = tail.ends_with('/') || tail.ends_with("/.") || tail.ends_with("/..");
    let mut segments: Vec<&str> = Vec::new();
    for seg in tail.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                segments.pop();
            }
            other => segments.push(other),
        }
    }
    let mut out = String::new();
    if let Some(d) = drive {
        out.push_str(d);
    }
    if segments.is_empty() {
        out.push('/');
    } else {
        out.push('/');
        out.push_str(&segments.join("/"));
        if trailing {
            out.push('/');
        }
    }
    out
}

fn encode_file_url_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for (idx, b) in path.bytes().enumerate() {
        let is_win_drive_colon = cfg!(windows) && idx == 2 && b == b':';
        if b.is_ascii_alphanumeric()
            || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~')
            || is_win_drive_colon
        {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn encode_relative_file_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    let bytes = path.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'%'
            && i + 2 < bytes.len()
            && bytes[i + 1].is_ascii_hexdigit()
            && bytes[i + 2].is_ascii_hexdigit()
        {
            out.push('%');
            out.push(bytes[i + 1] as char);
            out.push(bytes[i + 2] as char);
            i += 3;
            continue;
        }
        if b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
        i += 1;
    }
    out
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode(raw: &str) -> R<String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err("Invalid percent encoding in file URL".into());
            }
            let hi = hex_val(bytes[i + 1]).ok_or("Invalid percent encoding in file URL")?;
            let lo = hex_val(bytes[i + 2]).ok_or("Invalid percent encoding in file URL")?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| "Non-UTF-8 file URL path".into())
}
