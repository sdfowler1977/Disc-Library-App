use super::R;
use crate::stream_ingest::{http_exchange, resolve_url, ParsedUrl};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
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

/// Resolve `host:port` to socket addresses under the configured deadline.
///
/// The system resolver can block far longer than the HTTP deadline (a slow
/// DNS server used to hold a fetch past its timeout), so resolution runs on a
/// dedicated thread and the caller waits on it with `recv_timeout` bounded by
/// the deadline. When the wait expires the fetch fails with the scoped
/// timeout error even though the resolver thread may still be running.
fn resolve_with(
    host: &str,
    port: u16,
    deadline: Option<Instant>,
    resolver: impl FnOnce(String, u16) -> R<Vec<SocketAddr>> + Send + 'static,
) -> R<Vec<SocketAddr>> {
    let host = host.to_owned();
    let Some(deadline) = deadline else {
        return resolver(host, port);
    };
    deadline
        .checked_duration_since(Instant::now())
        .ok_or("Web request timed out")?;
    let (tx, rx) = mpsc::channel();
    thread::Builder::new()
        .name("web-page-dns".into())
        .spawn(move || {
            let _ = tx.send(resolver(host, port));
        })
        .map_err(|e| format!("DNS resolver thread failed: {e}"))?;
    let remaining = deadline
        .checked_duration_since(Instant::now())
        .ok_or("Web request timed out")?;
    match rx.recv_timeout(remaining) {
        Ok(_) if Instant::now() >= deadline => Err("Web request timed out".into()),
        Ok(result) => result,
        Err(RecvTimeoutError::Timeout) => Err("Web request timed out".into()),
        Err(RecvTimeoutError::Disconnected) => Err("DNS resolution failed".into()),
    }
}

fn resolve_addresses(host: &str, port: u16, deadline: Option<Instant>) -> R<Vec<SocketAddr>> {
    resolve_with(host, port, deadline, |host, port| {
        (host.as_str(), port)
            .to_socket_addrs()
            .map(|addrs| addrs.collect())
            .map_err(|e| e.to_string())
    })
}

pub(super) fn fetch(url: &str, max_bytes: Option<usize>, timeout: Option<Duration>) -> R<Vec<u8>> {
    let mut current = url.to_owned();
    let origin = ParsedUrl::parse(url)?.origin();
    let deadline = timeout
        .map(|dur| {
            Instant::now()
                .checked_add(dur)
                .ok_or("Web request deadline overflow")
        })
        .transpose()?;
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
        let addresses = resolve_addresses(host, p.port, deadline)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn addr(port: u16) -> Vec<SocketAddr> {
        vec![SocketAddr::from(([93, 184, 216, 34], port))]
    }

    #[test]
    fn resolver_success_within_deadline() {
        let deadline = Instant::now() + Duration::from_secs(30);
        let out = resolve_with("example.com", 80, Some(deadline), |h, p| {
            assert_eq!(h, "example.com");
            assert_eq!(p, 80);
            Ok(addr(p))
        })
        .unwrap();
        assert_eq!(out, addr(80));
    }

    #[test]
    fn resolver_success_without_deadline() {
        let out = resolve_with("example.com", 443, None, |_, p| Ok(addr(p))).unwrap();
        assert_eq!(out, addr(443));
    }

    #[test]
    fn stalling_resolver_is_cut_off_by_the_deadline() {
        let deadline = Instant::now() + Duration::from_millis(150);
        let started = Instant::now();
        let err = resolve_with("slow.example", 80, Some(deadline), |_, _| {
            thread::sleep(Duration::from_secs(5));
            Ok(addr(80))
        })
        .unwrap_err();
        assert_eq!(err, "Web request timed out");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "fetch waited {:?} for a stalling resolver",
            started.elapsed()
        );
    }

    #[test]
    fn already_expired_deadline_fails_before_resolving() {
        let deadline = Instant::now() - Duration::from_secs(1);
        let resolved = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = std::sync::Arc::clone(&resolved);
        let err = resolve_with("example.com", 80, Some(deadline), move |_, _| {
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(addr(80))
        })
        .unwrap_err();
        assert_eq!(err, "Web request timed out");
        assert!(!resolved.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn resolver_failure_propagates() {
        let deadline = Instant::now() + Duration::from_secs(30);
        let err = resolve_with("bad.example", 80, Some(deadline), |_, _| {
            Err("dns server unreachable".into())
        })
        .unwrap_err();
        assert_eq!(err, "dns server unreachable");
    }

    #[test]
    fn real_system_resolver_respects_the_deadline() {
        let deadline = Instant::now() + Duration::from_secs(30);
        let out = resolve_addresses("localhost", 80, Some(deadline)).unwrap();
        assert!(!out.is_empty());
    }
}
