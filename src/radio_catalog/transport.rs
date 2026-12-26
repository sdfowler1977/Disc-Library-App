//! Streaming HTTP and local input. Redirects are resolved against the final document URI.
use super::*;
use disc_os_ffi::tls_http::TlsStream;
use std::collections::HashSet;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use url::Position;

pub(super) fn location(source: &str) -> R<Url> {
    let source = source.trim();
    if source.is_empty() {
        return Err("Choose a file or URL".into());
    }
    if source.contains("://") {
        return checked(Url::parse(source).map_err(err)?, true);
    }
    let path = std::path::absolute(source).map_err(err)?;
    Url::from_file_path(path).map_err(|_| "Invalid local path".into())
}

fn checked(mut u: Url, local: bool) -> R<Url> {
    if !u.username().is_empty() || u.password().is_some() {
        return Err("Credentials in URLs are not supported".into());
    }
    match u.scheme() {
        "http" | "https" if u.host().is_some() => (),
        "file" if local && u.host().is_none() => (),
        _ => return Err(format!("Unsupported or unsafe URL scheme: {}", u.scheme())),
    }
    u.set_fragment(None);
    Ok(u)
}

pub(super) fn join(base: &Url, reference: &str) -> R<Url> {
    let s = reference.trim();
    if s.is_empty() || s.chars().any(char::is_control) {
        return Err("Missing or invalid resource URI".into());
    }
    let local = base.scheme() == "file";
    #[cfg(windows)]
    if local && Path::new(s).is_absolute() && s.as_bytes().get(1) == Some(&b':') {
        return location(s);
    }
    let u = if local && s.starts_with("//") {
        Url::parse(&format!("https:{s}"))
    } else {
        base.join(s)
    }
    .map_err(err)?;
    checked(u, local)
}

pub(super) struct Response {
    pub url: Url,
    pub mime: String,
    pub station: String,
    pub genre: String,
    pub bitrate: u64,
    pub interval: Option<usize>,
    pub body: BufReader<Box<dyn Read>>,
}

impl Response {
    pub fn bytes(mut self) -> R<Vec<u8>> {
        let mut bytes = Vec::new();
        let mut buf = [0; 32768];
        let ceiling = crate::memory_budget::shared_policy().system_ceiling();
        loop {
            let n = self.body.read(&mut buf).map_err(err)?;
            if n == 0 {
                break;
            }
            if (bytes.len() as u64).saturating_add(n as u64) > ceiling {
                return Err("Document exceeds the active memory budget".into());
            }
            bytes.try_reserve(n).map_err(err)?;
            bytes.extend_from_slice(&buf[..n]);
        }
        if bytes.is_empty() {
            return Err("Empty response".into());
        }
        Ok(bytes)
    }
    pub fn text(self) -> R<String> {
        String::from_utf8(self.bytes()?)
            .map_err(|_| "Expected a UTF-8 directory, feed or playlist".into())
    }
}

trait Socket: Read + Write {}
impl<T: Read + Write> Socket for T {}

fn line(reader: &mut impl BufRead) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    reader.take(65536).read_until(b'\n', &mut out)?;
    if !out.ends_with(b"\n") {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Missing or oversized HTTP line",
        ));
    }
    Ok(out)
}

/// Enforce framing even when the server closes the socket mid-recording.
struct Body<R> {
    reader: R,
    left: Option<u64>,
    chunked: bool,
    finished: bool,
}
impl<R: BufRead> Read for Body<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        use io::{Error, ErrorKind::*};
        if buf.is_empty() || self.finished {
            return Ok(0);
        }
        if self.left == Some(0) {
            if !self.chunked {
                return Ok(0);
            }
            let header = line(&mut self.reader)?;
            let size = String::from_utf8_lossy(&header);
            let len = u64::from_str_radix(size.split(';').next().unwrap_or("").trim(), 16)
                .map_err(|_| Error::new(InvalidData, "Invalid HTTP chunk length"))?;
            if len == 0 {
                self.finished = true;
                while line(&mut self.reader)? != b"\r\n" {}
                return Ok(0);
            }
            self.left = Some(len);
        }
        let take = buf.len().min(self.left.unwrap_or(u64::MAX) as usize);
        let n = self.reader.read(&mut buf[..take])?;
        if let Some(left) = &mut self.left {
            if n == 0 {
                return Err(Error::new(UnexpectedEof, "Truncated HTTP body"));
            }
            *left -= n as u64;
            if self.chunked && *left == 0 && line(&mut self.reader)? != b"\r\n" {
                return Err(Error::new(InvalidData, "Invalid HTTP chunk delimiter"));
            }
        }
        Ok(n)
    }
}

pub(super) fn open(url: Url) -> R<Response> {
    request(url, None)
}

pub(super) type Span = std::ops::Range<u64>;

pub(super) fn resource(url: Url, range: Option<&Span>) -> R<Vec<u8>> {
    let result = request(url, range)?.bytes()?;
    if range.is_some_and(|r| r.end - r.start != result.len() as u64) {
        return Err("Incomplete HLS byte range".into());
    }
    Ok(result)
}

fn request(mut url: Url, range: Option<&Span>) -> R<Response> {
    if url.scheme() == "file" {
        let path = url.to_file_path().map_err(|_| "Invalid file URL")?;
        if !path.is_file() {
            return Err(format!("File unavailable: {}", path.display()));
        }
        let mut file = File::open(path).map_err(err)?;
        let body: Box<dyn Read> = if let Some(r) = range {
            use std::io::{Seek, SeekFrom};
            file.seek(SeekFrom::Start(r.start)).map_err(err)?;
            Box::new(file.take(r.end - r.start))
        } else {
            Box::new(file)
        };
        return Ok(Response {
            url,
            mime: String::new(),
            station: String::new(),
            genre: String::new(),
            bitrate: 0,
            interval: None,
            body: BufReader::new(body),
        });
    }
    let mut seen = HashSet::new();
    for _ in 0..=10 {
        if !seen.insert(url.clone()) {
            return Err("HTTP redirect loop".into());
        }
        let timeout = Duration::from_secs(15);
        let host = url
            .host_str()
            .ok_or("Missing host")?
            .trim_matches(['[', ']']);
        let port = url.port_or_known_default().ok_or("Missing port")?;
        let mut stream: Box<dyn Socket> = if url.scheme() == "https" {
            Box::new(TlsStream::connect(host, port, timeout, false)?)
        } else {
            let mut result = Err("No reachable address".to_owned());
            for addr in (host, port).to_socket_addrs().map_err(err)? {
                result = TcpStream::connect_timeout(&addr, timeout).map_err(err);
                if result.is_ok() {
                    break;
                }
            }
            let tcp = result?;
            tcp.set_read_timeout(Some(timeout)).map_err(err)?;
            tcp.set_write_timeout(Some(timeout)).map_err(err)?;
            Box::new(tcp)
        };
        let extra = range.map_or_else(
            || "Icy-MetaData: 1\r\n".into(),
            |r| format!("Range: bytes={}-{}\r\n", r.start, r.end - 1),
        );
        let target = &url[Position::BeforePath..Position::AfterQuery];
        let authority = &url[Position::BeforeHost..Position::AfterPort];
        write!(stream,"GET {target} HTTP/1.1\r\nHost: {authority}\r\nUser-Agent: DiscLibrary\r\n{extra}Accept: */*\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n").map_err(err)?;
        stream.flush().map_err(err)?;
        let mut reader = BufReader::new(stream);
        let mut raw = line(&mut reader).map_err(err)?;
        if raw.starts_with(b"ICY ") {
            raw.splice(..3, b"HTTP/1.0".iter().copied());
        }
        loop {
            let l = line(&mut reader).map_err(err)?;
            raw.extend(&l);
            if raw.len() > 65536 {
                return Err("Oversized HTTP headers".into());
            }
            if l == b"\r\n" || l == b"\n" {
                break;
            }
        }
        let mut headers = [httparse::EMPTY_HEADER; 128];
        let mut response = httparse::Response::new(&mut headers);
        if response.parse(&raw).map_err(err)?.is_partial() {
            return Err("Truncated HTTP headers".into());
        }
        let header = |key: &str| {
            response
                .headers
                .iter()
                .find(|h| h.name.eq_ignore_ascii_case(key))
                .map(|h| String::from_utf8_lossy(h.value).trim().to_string())
                .unwrap_or_default()
        };
        let code = response.code.ok_or("Missing HTTP status")?;
        if matches!(code, 301 | 302 | 303 | 307 | 308) {
            url = join(&url, &header("location"))?;
            continue;
        }
        if code == 206 {
            let span = range.ok_or("Unexpected partial response")?;
            if !header("content-range").starts_with(&format!(
                "bytes {}-{}/",
                span.start,
                span.end - 1
            )) {
                return Err("Incorrect HTTP content range".into());
            }
        } else if code != 200 {
            return Err(format!("HTTP {code} from {host}"));
        }
        if !matches!(
            header("content-encoding").to_ascii_lowercase().as_str(),
            "" | "identity"
        ) {
            return Err("Unexpected HTTP content encoding".into());
        }
        let chunked = match header("transfer-encoding").to_ascii_lowercase().as_str() {
            "" | "identity" => false,
            "chunked" => true,
            _ => return Err("Unsupported HTTP transfer encoding".into()),
        };
        let length = header("content-length");
        let left = if chunked {
            Some(0)
        } else if length.is_empty() {
            None
        } else {
            Some(length.parse().map_err(err)?)
        };
        let metaint = header("icy-metaint");
        let interval = if metaint.is_empty() {
            None
        } else {
            Some(metaint.parse::<usize>().map_err(err)?).filter(|n| *n > 0)
        };
        let mut body: Box<dyn Read> = Box::new(Body {
            reader,
            left,
            chunked,
            finished: false,
        });
        if let Some(span) = range.filter(|_| code == 200) {
            // An origin may ignore Range and return the whole resource.
            let skipped =
                io::copy(&mut body.by_ref().take(span.start), &mut io::sink()).map_err(err)?;
            if skipped != span.start {
                return Err("HLS byte range beyond resource".into());
            }
            body = Box::new(body.take(span.end - span.start));
        }
        return Ok(Response {
            url,
            mime: header("content-type")
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase(),
            station: header("icy-name"),
            genre: header("icy-genre"),
            bitrate: header("icy-br").parse().unwrap_or(0),
            interval,
            body: BufReader::new(body),
        });
    }
    Err("Too many HTTP redirects".into())
}
