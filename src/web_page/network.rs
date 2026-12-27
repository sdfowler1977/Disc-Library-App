use super::R;
use crate::stream_ingest::{http_exchange, resolve_url, ParsedUrl};
use std::net::{IpAddr, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

fn public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            !v.is_private()
                && !v.is_loopback()
                && !v.is_link_local()
                && !v.is_documentation()
                && !matches!(
                    v.octets(),
                    [0 | 224..=255, ..]
                        | [100, 64..=127, ..]
                        | [192, 0, 0, _]
                        | [192, 88, 99, _]
                        | [198, 18..=19, ..]
                        | [168, 63, 129, 16]
                )
        }
        IpAddr::V6(v) => {
            let [a, b, ..] = v.segments();
            (0x2000..=0x3fff).contains(&a)
                && a != 0x2002
                && !(a == 0x2001 && (b < 0x200 || b == 0xdb8))
                && !(0x3fff == a && b < 0x1000)
        }
    }
}

pub(super) fn remote(url: &str) -> bool {
    url.split_once("://")
        .is_some_and(|(s, _)| s.eq_ignore_ascii_case("http") || s.eq_ignore_ascii_case("https"))
}

pub(super) fn fetch(
    url: &str,
    max_bytes: Option<usize>,
    timeout: Option<Duration>,
) -> R<Vec<u8>> {
    let mut current = url.to_owned();
    let origin = ParsedUrl::parse(url)?.origin();
    let deadline = timeout.map(|dur| Instant::now() + dur);
    let body_limit = max_bytes.unwrap_or(usize::MAX);
    loop {
        let p = ParsedUrl::parse(current.split('#').next().unwrap_or_default())?;
        if !remote(&current)
            || !p.origin().eq_ignore_ascii_case(&origin)
            || current
                .chars()
                .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
            || p.host.contains(['@', '%', '?'])
            || p.host.is_empty()
            || p.port == 0
        {
            return Err("Invalid or cross-origin web request".into());
        }
        let host = p.host.trim_matches(['[', ']']);
        let addresses: Vec<_> = (host, p.port)
            .to_socket_addrs()
            .map_err(|e| e.to_string())?
            .collect();
        if addresses.is_empty() || addresses.iter().any(|a| !public(a.ip())) {
            return Err("Web pages require a public network address".into());
        }
        // Connect to the exact vetted address. TLS uses the original name only for authentication.
        let socket = match deadline {
            Some(dl) => {
                let remaining = dl
                    .checked_duration_since(Instant::now())
                    .ok_or("Web request timed out")?;
                let socket = TcpStream::connect_timeout(&addresses[0], remaining)
                    .map_err(|e| e.to_string())?;
                socket
                    .set_read_timeout(Some(remaining))
                    .map_err(|e| e.to_string())?;
                socket
                    .set_write_timeout(Some(remaining))
                    .map_err(|e| e.to_string())?;
                socket
            }
            None => {
                let socket = TcpStream::connect(&addresses[0]).map_err(|e| e.to_string())?;
                socket.set_read_timeout(None).map_err(|e| e.to_string())?;
                socket.set_write_timeout(None).map_err(|e| e.to_string())?;
                socket
            }
        };
        let (code, headers, body) = if p.scheme == "https" {
            http_exchange(
                disc_os_ffi::tls_http::TlsStream::from_tcp(host, socket)?,
                &p,
                &[],
                body_limit,
                true,
            )?
        } else {
            http_exchange(socket, &p, &[], body_limit, true)?
        };
        if (200..300).contains(&code) {
            return Ok(body);
        }
        if !matches!(code, 301 | 302 | 303 | 307 | 308) {
            return Err(format!("HTTP {code}"));
        }
        let (_, next) = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("location"))
            .ok_or("Missing redirect location")?;
        if next.contains("://") && !remote(next) {
            return Err("Invalid redirect scheme".into());
        }
        let target = if remote(next) {
            next.clone()
        } else {
            resolve_url(&current, next)?
        };
        if target == current {
            return Err("Redirect loop".into());
        }
        current = target;
    }
}
