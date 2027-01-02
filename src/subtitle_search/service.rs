//! A service URL and a local catalog share the same records. Only the
//! selected result can trigger a second GET, confined to the chosen origin.
use super::*;
use crate::hdr_replay_widgets::{parse_record_json, Json};
use crate::stream_ingest::{http_exchange, resolve_url, ParsedUrl};
use std::collections::{BTreeMap, BTreeSet};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

enum Location {
    Local(PathBuf),
    Remote(String),
}

pub(super) struct Service<'a> {
    location: Location,
    timeout: Duration,
    limit: usize,
    cancel: &'a AtomicBool,
}

fn url(raw: &str) -> R<ParsedUrl> {
    if raw.contains(['#', '\\']) || raw.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("Invalid subtitle service URL".into());
    }
    let parsed = ParsedUrl::parse(raw)?;
    if !matches!(parsed.scheme.as_str(), "http" | "https")
        || parsed.port == 0
        || parsed.host.contains(['%', '@'])
    {
        return Err("Use an HTTP or HTTPS subtitle service without embedded credentials".into());
    }
    Ok(parsed)
}

fn encoded(raw: &str) -> String {
    use std::fmt::Write;
    let mut value = String::new();
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            value.push(b as char);
        } else {
            write!(value, "%{b:02X}").unwrap();
        }
    }
    value
}

fn search_url(base: &str, query: &Report) -> String {
    let join = if base.contains('?') { '&' } else { '?' };
    let mut result = format!(
        "{base}{join}title={}&language={}",
        encoded(&query.title),
        encoded(&query.language)
    );
    if let Some(year) = query.year {
        result.push_str(&format!("&year={year}"));
    }
    if let Some(hash) = &query.moviehash {
        result.push_str(&format!(
            "&moviehash={}&moviebytesize={}",
            encoded(hash),
            query.bytes
        ));
    }
    result
}

impl<'a> Service<'a> {
    pub(super) fn new(request: &Request<'_>, cancel: &'a AtomicBool) -> R<Self> {
        let endpoint = request.service.trim();
        if endpoint.is_empty() {
            return Err("Choose a subtitle service URL or local catalog".into());
        }
        let location = if endpoint.contains("://") {
            if !request.online {
                return Err("Online subtitle lookup is disabled. Use a local catalog or enable online lookup.".into());
            }
            url(endpoint)?;
            Location::Remote(endpoint.into())
        } else {
            let catalog = Path::new(endpoint)
                .canonicalize()
                .map_err(|e| format!("Cannot open subtitle catalog: {e}"))?;
            Location::Local(catalog)
        };
        if request.timeout_ms == 0 {
            return Err("Subtitle timeout must be positive".into());
        }
        // Allow for both the raw and decoded response and the parsed record
        // or cue structures (1/12 of the active system memory ceiling) when
        // max_bytes is 0. An explicit positive transport limit is the caller's
        // own operational setting and applies verbatim in every mode.
        let limit = if request.max_bytes == 0 {
            let policy =
                memory_budget::effective_config().to_policy(memory_budget::measure_system());
            if policy.bounded() {
                usize::try_from(policy.system_ceiling() / 12).unwrap_or(usize::MAX)
            } else {
                usize::MAX
            }
        } else {
            request.max_bytes
        };
        Ok(Self {
            location,
            cancel,
            timeout: Duration::from_millis(request.timeout_ms),
            limit,
        })
    }

    fn read(&self, path: &Path) -> R<Vec<u8>> {
        let mut file =
            File::open(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        if !file.metadata().map_err(|e| e.to_string())?.is_file() {
            return Err("Choose a regular subtitle file".into());
        }
        let mut buffer = [0; 16384];
        let mut data = Vec::new();
        loop {
            check(self.cancel)?;
            let n = file.read(&mut buffer).map_err(|e| e.to_string())?;
            if n == 0 {
                return Ok(data);
            }
            if data.len().saturating_add(n) > self.limit {
                return Err("Subtitle file exceeded the response size limit".into());
            }
            data.try_reserve(n).map_err(|e| e.to_string())?;
            data.extend_from_slice(&buffer[..n]);
        }
    }

    fn get(&self, target: &str) -> R<Vec<u8>> {
        check(self.cancel)?;
        let Location::Remote(base) = &self.location else {
            return Err("Network access is disabled for a local catalog".into());
        };
        let parsed = url(target)?;
        if !parsed.origin().eq_ignore_ascii_case(&url(base)?.origin()) {
            return Err("Subtitle download must use the configured service origin".into());
        }
        let host = parsed.host.trim_matches(['[', ']']);
        let addresses = (host, parsed.port)
            .to_socket_addrs()
            .map_err(|e| format!("Subtitle service address: {e}"))?;
        let mut socket = Err("No address for subtitle service".to_string());
        for addr in addresses {
            check(self.cancel)?;
            socket = TcpStream::connect_timeout(&addr, self.timeout)
                .map_err(|e| format!("Subtitle service: {e}"));
            if socket.is_ok() {
                break;
            }
        }
        let socket = socket?;
        socket
            .set_read_timeout(Some(self.timeout))
            .map_err(|e| e.to_string())?;
        socket
            .set_write_timeout(Some(self.timeout))
            .map_err(|e| e.to_string())?;
        let headers = [("Accept-Encoding".into(), "identity".into())];
        let (code, _, data) = if parsed.scheme == "https" {
            let tls = disc_os_ffi::tls_http::TlsStream::from_tcp(host, socket)?;
            http_exchange(
                Transfer(tls, self.cancel),
                &parsed,
                &headers,
                self.limit,
                true,
            )?
        } else {
            http_exchange(
                Transfer(socket, self.cancel),
                &parsed,
                &headers,
                self.limit,
                true,
            )?
        };
        check(self.cancel)?;
        if code != 200 {
            return Err(format!("Subtitle service returned HTTP {code}"));
        }
        Ok(data)
    }

    pub(super) fn search(&self, query: &Report, required: bool) -> R<Vec<Match>> {
        let data = match &self.location {
            Location::Local(path) => self.read(path)?,
            Location::Remote(base) => self.get(&search_url(base, query))?,
        };
        let _lease = BudgetLease::reserve(
            "subtitle catalog",
            (data.len() as u64).saturating_mul(12),
            query.resource_mode.is_yolo(),
        )?;
        let text =
            std::str::from_utf8(&data).map_err(|_| "Subtitle service returned invalid UTF-8")?;
        // The catalog wire schema has maximum nesting depth 3:
        // 1 = root object, 2 = `matches` array, 3 = flat match record object.
        let document = parse_record_json(text.trim_start_matches('\u{feff}'), 3)
            .map_err(|e| format!("Invalid subtitle response: {e}"))?;
        let rows = match &document {
            Json::Object(map) => map.get("matches"),
            value => Some(value),
        };
        let Some(Json::Array(rows)) = rows else {
            return Err("Subtitle service did not return a matches array".into());
        };
        let key = title_key(&query.title);
        let parts = parallel(rows, query.workers, |rows| {
            let mut results = Vec::new();
            for row in rows {
                check(self.cancel)?;
                let Json::Object(fields) = row else {
                    return Err("Invalid subtitle record".into());
                };
                if let Some(found) = candidate(fields, &key, query, required)? {
                    results.push(found);
                }
            }
            Ok(results)
        })?;
        let mut matches: Vec<_> = parts.into_iter().flatten().collect();
        let mut ids = BTreeSet::new();
        for m in &matches {
            if !ids.insert(&m.id) {
                return Err("Subtitle service returned duplicate match IDs".into());
            }
        }
        matches.sort_by(|a, b| {
            b.exact_file
                .cmp(&a.exact_file)
                .then_with(|| a.release.cmp(&b.release))
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(matches)
    }

    pub(super) fn download(&self, selected: &Match, output: &Path) -> R<Vec<u8>> {
        match &self.location {
            Location::Remote(base) => {
                let location = &selected.location;
                if location.contains("://") {
                    url(location)?;
                }
                self.get(&resolve_url(base, location)?)
            }
            Location::Local(catalog) => {
                let root = catalog.parent().ok_or("Invalid catalog folder")?;
                let relative = Path::new(&selected.location);
                if relative
                    .components()
                    .any(|part| !matches!(part, std::path::Component::Normal(_)))
                {
                    return Err("Subtitle must be a relative file in the catalog folder".into());
                }
                let path = root
                    .join(relative)
                    .canonicalize()
                    .map_err(|e| format!("Cannot open selected subtitle: {e}"))?;
                if !path.starts_with(root) {
                    return Err("Subtitle points outside its catalog".into());
                }
                if output
                    .canonicalize()
                    .is_ok_and(|out| out == *catalog || out == path)
                {
                    return Err("A subtitle output cannot replace a catalog input".into());
                }
                self.read(&path)
            }
        }
    }
}

struct Transfer<'a, T>(T, &'a AtomicBool);
impl<T: Read> Read for Transfer<'_, T> {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        check(self.1).map_err(std::io::Error::other)?;
        self.0.read(bytes)
    }
}
impl<T: Write> Write for Transfer<'_, T> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        check(self.1).map_err(std::io::Error::other)?;
        self.0.write(bytes)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}

fn candidate(
    fields: &BTreeMap<String, Json>,
    key: &str,
    query: &Report,
    required: bool,
) -> R<Option<Match>> {
    let text = |name: &str| match fields.get(name) {
        Some(Json::Str(s)) if !s.trim().is_empty() && !s.chars().any(char::is_control) => {
            Ok(s.trim())
        }
        _ => Err(format!("Missing or invalid subtitle record field {name}")),
    };
    let language = language_tag(text("language")?)?;
    if !same_language(&query.language, &language) {
        return Ok(None);
    }
    let title = text("title")?;
    let year = match fields.get("year") {
        None | Some(Json::Null) => None,
        Some(Json::Int(n)) => Some(u32::try_from(*n).map_err(|_| "Invalid subtitle year")?),
        _ => return Err("Invalid subtitle year".into()),
    };
    let exact_file = if let Some(hash) = &query.moviehash {
        if fields.contains_key("moviehash") {
            if !text("moviehash")?.eq_ignore_ascii_case(hash) {
                return Ok(None);
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    if (required && !exact_file)
        || title_key(title) != key
        || query.year.is_some_and(|y| year != Some(y))
    {
        return Ok(None);
    }
    let format = text("format")?.to_ascii_lowercase();
    if !matches!(format.as_str(), "srt" | "vtt" | "ass" | "ssa" | "ttml") {
        return Ok(None);
    }
    Ok(Some(Match {
        id: text("id")?.into(),
        title: title.into(),
        year,
        language,
        release: if fields.contains_key("release") {
            text("release")?.into()
        } else {
            String::new()
        },
        format,
        exact_file,
        location: text("url")?.into(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request<'a>(service: &'a str, max_bytes: usize) -> Request<'a> {
        Request {
            source: Path::new("unused"),
            service,
            online: false,
            title: None,
            year: None,
            language: "en",
            identity: "off",
            workers: 1,
            resource_mode: "auto",
            timeout_ms: DEFAULT_TIMEOUT_MS,
            max_bytes,
            download: None,
        }
    }

    #[test]
    fn an_explicit_response_limit_is_not_reduced_to_the_memory_policy() {
        let dir = std::env::temp_dir().join(format!("subtitle-service-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let catalog = dir.join("catalog.json");
        fs::write(&catalog, b"[]").unwrap();
        // A small bounded ceiling, so the memory policy budget is far below
        // the explicit limit under test.
        let _guard = memory_budget::enter_local_config(memory_budget::BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: memory_budget::Ceiling::Bytes(4096),
            reserve: Some(0),
        });
        let cancel = AtomicBool::new(false);
        let explicit = 1_000_000;
        let service = Service::new(&request(catalog.to_str().unwrap(), explicit), &cancel).unwrap();
        assert_eq!(service.limit, explicit);
        // A zero limit follows the memory policy instead.
        let service = Service::new(&request(catalog.to_str().unwrap(), 0), &cancel).unwrap();
        assert!(service.limit < explicit);
        fs::remove_dir_all(&dir).ok();
    }
}
