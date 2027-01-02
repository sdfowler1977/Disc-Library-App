//! Native DLNA/UPnP media server: SSDP discovery, UPnP ContentDirectory
//! browsing and search, ConnectionManager, HTTP media delivery with
//! byte-range seeking, renderer discovery with playback control, and
//! in-house conversion for players that need a compatible format.
//!
//! The server is a pure-Rust implementation of the UPnP MediaServer
//! device: it answers SSDP multicast discovery, serves a device
//! description, browses and searches the library over SOAP, hands out
//! media over HTTP with byte-range seeking, and drives discovered
//! renderers over their AVTransport and RenderingControl services. When
//! a renderer's sink protocols do not carry the source format, the item
//! is converted with the in-house media pipeline before delivery.

use crate::disc::R;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

/// The SSDP multicast address every UPnP control point and device listens
/// on.
const SSDP_MULTICAST: &str = "239.255.255.250:1900";

// The defaults live in the shared settings registry so the registry and the
// server can never disagree about what an unset knob means.
pub use crate::settings_registry::{
    DLNA_DEFAULT_ADVERTISE_SECONDS as DEFAULT_ADVERTISE_SECONDS,
    DLNA_DEFAULT_CONNECTION_IO_BUFFER_BYTES as DEFAULT_CONNECTION_IO_BUFFER_BYTES,
    DLNA_DEFAULT_CONNECTION_STACK_BYTES as DEFAULT_CONNECTION_STACK_BYTES,
    DLNA_DEFAULT_HEADER_WORKING_SET_BYTES as DEFAULT_HEADER_WORKING_SET_BYTES,
    DLNA_DEFAULT_HTTP_PORT as DEFAULT_HTTP_PORT,
    DLNA_DEFAULT_MAX_CONNECTIONS as DEFAULT_MAX_CONNECTIONS,
    DLNA_DEFAULT_MAX_REQUEST_BODY_BYTES as DEFAULT_MAX_REQUEST_BODY_BYTES,
    DLNA_DEFAULT_READ_TIMEOUT_MS as DEFAULT_READ_TIMEOUT_MS,
    DLNA_DEFAULT_REQUEST_BUFFER_BYTES as DEFAULT_REQUEST_BUFFER_BYTES,
    DLNA_DEFAULT_REQUEST_CHUNK_BYTES as DEFAULT_REQUEST_CHUNK_BYTES,
    DLNA_DEFAULT_SERVER_NAME as DEFAULT_SERVER_NAME,
    DLNA_DEFAULT_SSDP_PORT as DEFAULT_SSDP_PORT,
    DLNA_DEFAULT_SSDP_READ_TIMEOUT_MS as DEFAULT_SSDP_READ_TIMEOUT_MS,
    DLNA_DEFAULT_TRANSCODE_BITRATE_KBPS as DEFAULT_TRANSCODE_BITRATE_KBPS,
    DLNA_DEFAULT_WRITE_TIMEOUT_MS as DEFAULT_WRITE_TIMEOUT_MS,
};

const MEDIA_SERVER_TYPE: &str = "urn:schemas-upnp-org:device:MediaServer:1";
const CONTENT_DIRECTORY_TYPE: &str = "urn:schemas-upnp-org:service:ContentDirectory:1";
const CONNECTION_MANAGER_TYPE: &str = "urn:schemas-upnp-org:service:ConnectionManager:1";
const AV_TRANSPORT_TYPE: &str = "urn:schemas-upnp-org:service:AVTransport:1";
const RENDERING_CONTROL_TYPE: &str = "urn:schemas-upnp-org:service:RenderingControl:1";
const MEDIA_RENDERER_TYPE: &str = "urn:schemas-upnp-org:device:MediaRenderer:1";

/// The runtime configuration of the media server. Every field is read from
/// the settings registry, so every knob is runtime-configurable.
#[derive(Clone, Debug)]
pub struct DlnaConfig {
    /// The friendly name the device advertises.
    pub server_name: String,
    /// The port the media HTTP listener binds.
    pub http_port: u16,
    /// The port the SSDP responder binds.
    pub ssdp_port: u16,
    /// The interval between SSDP alive notifications.
    pub advertise_interval: Duration,
    /// The folder exposed as the library root.
    pub library_root: PathBuf,
    /// Convert an item when the renderer's sink protocols do not carry it.
    pub transcode_enabled: bool,
    /// The output height of a conversion, zero to keep the source height.
    pub transcode_height: u32,
    /// The target video bitrate of a conversion in kilobits per second.
    pub transcode_bitrate_kbps: u32,
    /// Maximum HTTP request body size in bytes in Standard and Performance
    /// modes, held within the mode's measured memory ceiling. Zero follows
    /// the measured ceiling; only YOLO mode lifts this software cap.
    pub max_request_body_bytes: u64,
    /// Maximum concurrent HTTP connection workers in Standard and Performance
    /// modes, held within the mode's measured thread and memory budget. Zero
    /// follows the measured budget; only YOLO mode lifts this software cap.
    pub max_connections: u64,
    /// Stack size in bytes reserved for each HTTP connection worker thread.
    pub connection_stack_bytes: usize,
    /// Per-connection I/O buffer size in bytes for streaming media payloads.
    pub connection_io_buffer_bytes: usize,
    /// Request-header working set in bytes reserved per connection before
    /// further header growth is charged to the R16 memory ledger.
    pub header_working_set_bytes: usize,
    /// HTTP connection read timeout (`None` disables the timeout).
    pub read_timeout: Option<Duration>,
    /// HTTP connection write timeout (`None` disables the timeout).
    pub write_timeout: Option<Duration>,
    /// SSDP discovery socket read timeout.
    pub ssdp_read_timeout: Duration,
    /// Initial HTTP request buffer capacity in bytes.
    pub request_buffer_bytes: usize,
    /// Chunk size in bytes for reading HTTP requests.
    pub request_chunk_bytes: usize,
}

impl Default for DlnaConfig {
    fn default() -> Self {
        Self {
            server_name: DEFAULT_SERVER_NAME.into(),
            http_port: DEFAULT_HTTP_PORT,
            ssdp_port: DEFAULT_SSDP_PORT,
            advertise_interval: Duration::from_secs(DEFAULT_ADVERTISE_SECONDS),
            library_root: PathBuf::new(),
            transcode_enabled: true,
            transcode_height: 0,
            transcode_bitrate_kbps: DEFAULT_TRANSCODE_BITRATE_KBPS,
            max_request_body_bytes: DEFAULT_MAX_REQUEST_BODY_BYTES,
            max_connections: DEFAULT_MAX_CONNECTIONS,
            connection_stack_bytes: DEFAULT_CONNECTION_STACK_BYTES,
            connection_io_buffer_bytes: DEFAULT_CONNECTION_IO_BUFFER_BYTES,
            header_working_set_bytes: DEFAULT_HEADER_WORKING_SET_BYTES,
            read_timeout: (DEFAULT_READ_TIMEOUT_MS > 0)
                .then(|| Duration::from_millis(DEFAULT_READ_TIMEOUT_MS)),
            write_timeout: (DEFAULT_WRITE_TIMEOUT_MS > 0)
                .then(|| Duration::from_millis(DEFAULT_WRITE_TIMEOUT_MS)),
            ssdp_read_timeout: Duration::from_millis(DEFAULT_SSDP_READ_TIMEOUT_MS),
            request_buffer_bytes: DEFAULT_REQUEST_BUFFER_BYTES,
            request_chunk_bytes: DEFAULT_REQUEST_CHUNK_BYTES,
        }
    }
}

impl DlnaConfig {
    /// Read the configuration from the settings registry.
    pub fn load() -> R<Self> {
        let settings = crate::engine_cli::runtime_settings()?;
        let mut config = Self::default();
        if let Ok(name) = settings.get_text("dlna.server_name") {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                config.server_name = trimmed.to_owned();
            }
        }
        if let Ok(port) = settings.get_int("dlna.http_port") {
            if (1..=65535).contains(&port) {
                config.http_port = port as u16;
            }
        }
        if let Ok(port) = settings.get_int("dlna.ssdp_port") {
            if (1..=65535).contains(&port) {
                config.ssdp_port = port as u16;
            }
        }
        if let Ok(seconds) = settings.get_int("dlna.advertise_interval_seconds") {
            if seconds > 0 {
                config.advertise_interval = Duration::from_secs(seconds as u64);
            }
        }
        if let Ok(root) = settings.get_text("dlna.library_root") {
            let trimmed = root.trim();
            if !trimmed.is_empty() {
                config.library_root = PathBuf::from(trimmed);
            }
        }
        if let Ok(enabled) = settings.get_bool("dlna.transcode_enabled") {
            config.transcode_enabled = enabled;
        }
        if let Ok(height) = settings.get_int("dlna.transcode_height") {
            if height >= 0 {
                config.transcode_height = height as u32;
            }
        }
        if let Ok(bitrate) = settings.get_int("dlna.transcode_bitrate_kbps") {
            if bitrate > 0 {
                config.transcode_bitrate_kbps = bitrate as u32;
            }
        }
        if let Ok(limit) = settings.get_int("dlna.max_request_body_bytes") {
            if limit >= 0 {
                config.max_request_body_bytes = limit as u64;
            }
        }
        if let Ok(limit) = settings.get_int("dlna.max_connections") {
            if limit >= 0 {
                config.max_connections = limit as u64;
            }
        }
        if let Ok(bytes) = settings.get_int("dlna.connection_stack_bytes") {
            if let Ok(bytes) = usize::try_from(bytes) {
                if bytes > 0 {
                    config.connection_stack_bytes = bytes;
                }
            }
        }
        if let Ok(bytes) = settings.get_int("dlna.connection_io_buffer_bytes") {
            if let Ok(bytes) = usize::try_from(bytes) {
                if bytes > 0 {
                    config.connection_io_buffer_bytes = bytes;
                }
            }
        }
        if let Ok(bytes) = settings.get_int("dlna.header_working_set_bytes") {
            if let Ok(bytes) = usize::try_from(bytes) {
                if bytes > 0 {
                    config.header_working_set_bytes = bytes;
                }
            }
        }
        if let Ok(ms) = settings.get_int("dlna.read_timeout_ms") {
            if ms == 0 {
                config.read_timeout = None;
            } else if ms > 0 {
                config.read_timeout = Some(Duration::from_millis(ms as u64));
            }
        }
        if let Ok(ms) = settings.get_int("dlna.write_timeout_ms") {
            if ms == 0 {
                config.write_timeout = None;
            } else if ms > 0 {
                config.write_timeout = Some(Duration::from_millis(ms as u64));
            }
        }
        if let Ok(ms) = settings.get_int("dlna.ssdp_read_timeout_ms") {
            if ms > 0 {
                config.ssdp_read_timeout = Duration::from_millis(ms as u64);
            }
        }
        if let Ok(bytes) = settings.get_int("dlna.request_buffer_bytes") {
            if let Ok(bytes) = usize::try_from(bytes) {
                if bytes > 0 {
                    config.request_buffer_bytes = bytes;
                }
            }
        }
        if let Ok(bytes) = settings.get_int("dlna.request_chunk_bytes") {
            if let Ok(bytes) = usize::try_from(bytes) {
                if bytes > 0 {
                    config.request_chunk_bytes = bytes;
                }
            }
        }
        Ok(config)
    }
}

/// The working set one HTTP connection worker holds under `config`: its stack,
/// header working set, media I/O buffers, initial request buffer, and request
/// chunk buffer. Request bodies and header growth beyond this are charged
/// separately to the R16 ledger as they arrive.
pub fn connection_working_set_bytes(config: &DlnaConfig) -> u64 {
    (config.connection_stack_bytes as u64)
        .saturating_add(config.header_working_set_bytes as u64)
        .saturating_add((config.connection_io_buffer_bytes as u64).saturating_mul(2))
        .saturating_add(config.request_buffer_bytes as u64)
        .saturating_add(config.request_chunk_bytes as u64)
        .max(1)
}

/// Allocate a zeroed byte buffer of `size` bytes fallibly so a large runtime
/// configuration never aborts the process.
fn try_alloc_zeroed(size: usize) -> Result<Vec<u8>, ()> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(size).map_err(|_| ())?;
    buf.resize(size, 0);
    Ok(buf)
}

/// Resolve the effective HTTP request body limit under an R16 budget policy.
///
/// Returns `None` (uncapped) only in YOLO mode. In Standard and Performance
/// the limit is the configured value held within the mode's measured
/// system-memory ceiling (50% of measured RAM in Standard, measured usable
/// RAM less the reservation in Performance, or a tighter configured
/// `memory_budget.ceiling_bytes`). A configured zero follows that measured
/// ceiling; when the host cannot report its memory, zero falls back to the
/// registry default rather than becoming uncapped.
pub fn effective_max_request_body_bytes(
    config: &DlnaConfig,
    policy: &crate::memory_budget::BudgetPolicy,
) -> Option<u64> {
    if policy.mode.is_yolo() {
        return None;
    }
    let ceiling = policy.system_ceiling();
    let measured = (ceiling != crate::memory_budget::UNBOUNDED_CEILING).then_some(ceiling);
    let limit = match (config.max_request_body_bytes, measured) {
        (0, Some(ceiling)) => ceiling,
        (0, None) => DEFAULT_MAX_REQUEST_BODY_BYTES,
        (configured, Some(ceiling)) => configured.min(ceiling),
        (configured, None) => configured,
    };
    Some(limit.max(1))
}

/// The measured connection-worker budget for a resource policy on a host
/// exposing `cores` usable logical CPU cores. `None` means uncapped and is
/// returned only in YOLO mode.
///
/// - Standard: one worker per measured core, further held within the
///   Standard memory ceiling divided by the per-connection working set.
/// - Performance: the Performance memory ceiling (measured usable RAM less
///   the reservation) divided by the per-connection working set.
/// - Either mode on a host that cannot report memory: one worker per core.
pub fn measured_connection_budget(
    policy: &crate::memory_budget::BudgetPolicy,
    cores: usize,
    working_set_bytes: u64,
) -> Option<usize> {
    use crate::memory_budget::ResourceMode;
    let cores = cores.max(1);
    let working_set = working_set_bytes.max(1);
    let ceiling = policy.system_ceiling();
    let by_memory = (ceiling != crate::memory_budget::UNBOUNDED_CEILING).then(|| {
        usize::try_from(ceiling / working_set)
            .unwrap_or(usize::MAX)
            .max(1)
    });
    match policy.mode {
        ResourceMode::Yolo => None,
        ResourceMode::Standard => Some(by_memory.map_or(cores, |memory| memory.min(cores))),
        ResourceMode::Performance => Some(by_memory.unwrap_or(cores)),
    }
}

/// The effective concurrent connection limit: a configured positive value
/// held within the measured budget, or the measured budget itself when the
/// setting is zero. `None` (uncapped) only in YOLO mode.
pub fn effective_max_connections(
    config: &DlnaConfig,
    policy: &crate::memory_budget::BudgetPolicy,
    cores: usize,
) -> Option<usize> {
    let measured =
        measured_connection_budget(policy, cores, connection_working_set_bytes(config))?;
    let configured = usize::try_from(config.max_connections).unwrap_or(usize::MAX);
    Some(if configured == 0 { measured } else { configured.min(measured) })
}

/// The resource budget a running server reports: the active mode, effective
/// body and connection limits (`null` when YOLO lifts them), and every
/// runtime-configured connection resource parameter.
fn budget_report(config: &DlnaConfig, connections: Option<&ConnectionCounter>) -> Value {
    let policy = crate::memory_budget::shared_system_policy();
    let mut report = json!({
        "resource_mode": policy.mode.key(),
        "max_request_body_bytes": effective_max_request_body_bytes(config, &policy),
        "max_connections": effective_max_connections(
            config,
            &policy,
            crate::memory_budget::host_cpu_cores(),
        ),
        "connection_working_set_bytes": connection_working_set_bytes(config),
        "connection_stack_bytes": config.connection_stack_bytes,
        "connection_io_buffer_bytes": config.connection_io_buffer_bytes,
        "header_working_set_bytes": config.header_working_set_bytes,
        "read_timeout_ms": config.read_timeout.map(|d| d.as_millis() as u64).unwrap_or(0),
        "write_timeout_ms": config.write_timeout.map(|d| d.as_millis() as u64).unwrap_or(0),
        "ssdp_read_timeout_ms": config.ssdp_read_timeout.as_millis() as u64,
        "request_buffer_bytes": config.request_buffer_bytes,
        "request_chunk_bytes": config.request_chunk_bytes,
    });
    if let Some(counter) = connections {
        report["active_connections"] = json!(counter.active());
        report["refused_connections"] = json!(counter.refused());
    }
    report
}

/// Live connection accounting for one running server.
#[derive(Debug, Default)]
pub struct ConnectionCounter {
    active: std::sync::atomic::AtomicUsize,
    refused: std::sync::atomic::AtomicU64,
}

impl ConnectionCounter {
    /// Connection workers currently serving a request.
    pub fn active(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    /// Connections refused because the active budget was exhausted.
    pub fn refused(&self) -> u64 {
        self.refused.load(Ordering::Acquire)
    }
}

/// One admitted connection: holds its slot and its working-set reservation
/// until the worker finishes.
struct ConnectionSlot {
    counter: Arc<ConnectionCounter>,
    _lease: crate::memory_budget::HostMemoryLease,
}

impl Drop for ConnectionSlot {
    fn drop(&mut self) {
        self.counter.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Admit one connection under the active R16 budget, or report why it is
/// refused. The slot count is checked and taken on the single accept thread,
/// and the working set is reserved atomically against the shared ledger, so
/// concurrent connections cannot together exceed either budget. YOLO mode
/// never refuses; the reservation is still recorded truthfully.
fn admit_connection(
    config: &DlnaConfig,
    counter: &Arc<ConnectionCounter>,
) -> Result<ConnectionSlot, String> {
    let policy = crate::memory_budget::shared_system_policy();
    let limit = effective_max_connections(config, &policy, crate::memory_budget::host_cpu_cores());
    let active = counter.active();
    if let Some(limit) = limit {
        if active >= limit {
            return Err(format!(
                "Media server connection budget exhausted: {active} of {limit} connections in {} mode",
                policy.mode.label()
            ));
        }
    }
    let lease = crate::memory_budget::reserve_host_memory(connection_working_set_bytes(config), 0)?;
    counter.active.fetch_add(1, Ordering::AcqRel);
    Ok(ConnectionSlot {
        counter: Arc::clone(counter),
        _lease: lease,
    })
}

/// Answer a connection the active budget cannot admit with a scoped 503 and
/// a retry hint, without starting a worker. Only this connection is refused;
/// the server keeps serving the connections it admitted.
fn refuse_connection(mut stream: TcpStream, reason: &str, config: &DlnaConfig) {
    let _ = stream.set_nonblocking(true);
    // Drain request bytes that already arrived so the close does not reset
    // the connection before the client reads the refusal.
    if let Ok(mut sink) = try_alloc_zeroed(config.request_chunk_bytes.max(1)) {
        while let Ok(read) = stream.read(&mut sink) {
            if read == 0 {
                break;
            }
        }
    }
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_write_timeout(config.write_timeout);
    let body = reason.as_bytes();
    let headers = format!(
        "Retry-After: 1\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    let _ = write_response(&mut stream, "503 Service Unavailable", &headers, body);
    let _ = stream.shutdown(std::net::Shutdown::Write);
}

/// One object the library exposes: a container (folder) or an item (file).
#[derive(Clone, Debug)]
pub struct LibraryObject {
    /// The UPnP object id. The library root is always "0".
    pub id: String,
    /// The id of the enclosing container.
    pub parent: String,
    /// Whether the object is a folder rather than a playable file.
    pub is_container: bool,
    /// The title shown to the player.
    pub title: String,
    /// The MIME type of the item.
    pub mime: String,
    /// The DLNA profile name the source codecs map onto, empty when the
    /// codecs carry no published profile.
    pub dlna_profile: String,
    /// The size of the item in bytes.
    pub size: u64,
    /// The file the item is served from.
    pub path: PathBuf,
    /// The duration in 100-nanosecond ticks, zero when unknown.
    pub duration_ticks: u64,
    /// The coded width, zero when unknown.
    pub width: u32,
    /// The coded height, zero when unknown.
    pub height: u32,
}

/// The browsable library: every object by id and the children of each
/// container.
#[derive(Clone, Debug, Default)]
pub struct Library {
    /// Every object by its id.
    pub objects: BTreeMap<String, LibraryObject>,
    /// The child ids of each container, in title order.
    pub children: BTreeMap<String, Vec<String>>,
    /// The id of the root container.
    pub root: String,
    /// The canonicalized root folder path used to enforce containment.
    pub canonical_root: PathBuf,
}

/// The file extensions the library exposes, mapped to their MIME type.
const MEDIA_EXTENSIONS: &[(&str, &str)] = &[
    ("mp4", "video/mp4"),
    ("m4v", "video/mp4"),
    ("mov", "video/quicktime"),
    ("mkv", "video/x-matroska"),
    ("ts", "video/mp2t"),
    ("m2ts", "video/mp2t"),
    ("mpg", "video/mpeg"),
    ("mpeg", "video/mpeg"),
    ("vob", "video/mpeg"),
    ("avi", "video/x-msvideo"),
    ("webm", "video/webm"),
    ("wmv", "video/x-ms-wmv"),
    ("flv", "video/x-flv"),
    ("mp3", "audio/mpeg"),
    ("m4a", "audio/mp4"),
    ("aac", "audio/aac"),
    ("ac3", "audio/ac3"),
    ("wav", "audio/L16"),
    ("flac", "audio/flac"),
    ("ogg", "audio/ogg"),
    ("opus", "audio/ogg"),
    ("jpg", "image/jpeg"),
    ("jpeg", "image/jpeg"),
    ("png", "image/png"),
];

/// The MIME type a file extension maps to, or an empty string.
pub fn mime_for_extension(extension: &str) -> String {
    let lowered = extension.to_ascii_lowercase();
    MEDIA_EXTENSIONS
        .iter()
        .find(|(ext, _)| *ext == lowered)
        .map(|(_, mime)| (*mime).to_owned())
        .unwrap_or_default()
}

/// The MIME type of a file, taken from its extension.
fn mime_for_path(path: &Path) -> String {
    mime_for_extension(
        path.extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default(),
    )
}

/// Whether the file is a media file the library exposes.
fn is_media_file(path: &Path) -> bool {
    let extension = path.extension().and_then(|e| e.to_str()).unwrap_or_default();
    MEDIA_EXTENSIONS
        .iter()
        .any(|(ext, _)| *ext == extension.to_ascii_lowercase().as_str())
}

/// Escape a string for inclusion in XML text and attribute values.
fn xml_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if c.is_control() && c != '\t' && c != '\n' && c != '\r' => {}
            c => out.push(c),
        }
    }
    out
}

/// The title a file or folder is shown under: the file name without its
/// extension, with separators cleaned up.
fn display_title(path: &Path) -> String {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    stem.replace(['.', '_'], " ").trim().to_owned()
}

/// Scan the library root and build the browsable object tree. Folders become
/// containers and media files become items; ids are assigned in a stable
/// depth-first order so they survive a restart of an unchanged library.
///
/// Containment and cycle protection: every candidate entry is canonicalized
/// and must reside strictly inside the canonicalized library root, and each
/// canonical directory is visited at most once. Symlinks pointing outside the
/// root or forming directory cycles are ignored.
pub fn scan_library(root: &Path) -> R<Library> {
    let root_path = if root.as_os_str().is_empty() {
        crate::queue::home()
    } else {
        root.to_path_buf()
    };
    if !root_path.is_dir() {
        return Err(format!("The library root is not a folder: {}", root_path.display()));
    }
    let canonical_root = std::fs::canonicalize(&root_path)
        .map_err(|_| format!("The library root is not a folder: {}", root_path.display()))?;
    if !canonical_root.is_dir() {
        return Err(format!("The library root is not a folder: {}", root_path.display()));
    }
    let mut library = Library {
        objects: BTreeMap::new(),
        children: BTreeMap::new(),
        root: "0".into(),
        canonical_root: canonical_root.clone(),
    };
    library.objects.insert(
        "0".into(),
        LibraryObject {
            id: "0".into(),
            parent: "-1".into(),
            is_container: true,
            title: library_title(&root_path),
            mime: String::new(),
            dlna_profile: String::new(),
            size: 0,
            path: canonical_root.clone(),
            duration_ticks: 0,
            width: 0,
            height: 0,
        },
    );
    let mut next_id = 1u64;
    let mut visited_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    visited_dirs.insert(canonical_root.clone());
    let mut queue = vec![(String::from("0"), canonical_root.clone())];
    while let Some((parent_id, dir)) = queue.pop() {
        let mut entries: Vec<PathBuf> = match std::fs::read_dir(&dir) {
            Ok(reader) => reader
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .collect(),
            Err(_) => Vec::new(),
        };
        entries.sort();
        for path in entries {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_owned();
            if name.starts_with('.') {
                continue;
            }
            // Resolve symlinks/junctions and enforce strict root containment.
            let Ok(canonical) = std::fs::canonicalize(&path) else {
                continue;
            };
            if !canonical.starts_with(&canonical_root) {
                continue;
            }
            let Ok(metadata) = std::fs::metadata(&canonical) else {
                continue;
            };
            if metadata.is_dir() {
                // Visit each canonical directory at most once so symlink or
                // junction cycles cannot recurse indefinitely.
                if !visited_dirs.insert(canonical.clone()) {
                    continue;
                }
                let id = next_id.to_string();
                next_id += 1;
                library.objects.insert(
                    id.clone(),
                    LibraryObject {
                        id: id.clone(),
                        parent: parent_id.clone(),
                        is_container: true,
                        title: display_title(&path),
                        mime: String::new(),
                        dlna_profile: String::new(),
                        size: 0,
                        path: canonical.clone(),
                        duration_ticks: 0,
                        width: 0,
                        height: 0,
                    },
                );
                library
                    .children
                    .entry(parent_id.clone())
                    .or_default()
                    .push(id.clone());
                queue.push((id, canonical));
            } else if metadata.is_file() && is_media_file(&path) {
                let id = next_id.to_string();
                next_id += 1;
                let size = metadata.len();
                let (dlna_profile, duration_ticks, width, height) = probe_object(&canonical);
                library.objects.insert(
                    id.clone(),
                    LibraryObject {
                        id: id.clone(),
                        parent: parent_id.clone(),
                        is_container: false,
                        title: display_title(&path),
                        mime: mime_for_path(&path),
                        dlna_profile,
                        size,
                        path: canonical,
                        duration_ticks,
                        width,
                        height,
                    },
                );
                library
                    .children
                    .entry(parent_id.clone())
                    .or_default()
                    .push(id);
            }
        }
    }
    Ok(library)
}

/// The title shown for the library root container.
fn library_title(root: &Path) -> String {
    root.file_name()
        .and_then(|n| n.to_str())
        .map(|name| name.to_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "Library".into())
}

/// Probe a media file for its duration, picture size and the DLNA profile
/// its codecs map onto. A file that cannot be probed still appears in the
/// library with what the file system states.
fn probe_object(path: &Path) -> (String, u64, u32, u32) {
    match crate::media_pipeline::probe(path) {
        Ok(info) => {
            let profile = codec_profile(info.video, info.audio);
            (profile, info.ticks, info.size.0, info.size.1)
        }
        Err(_) => (String::new(), 0, 0, 0),
    }
}

/// Map the source's video and audio codecs onto a DLNA profile name. The
/// name follows the published DLNA profile naming the reference servers
/// emit; a codec with no published profile yields an empty string, and the
/// protocol info then carries no DLNA.ORG_PN rather than claiming a profile
/// the renderer cannot verify.
fn codec_profile(video: u32, audio: u32) -> String {
    use crate::media_pipeline::source::{AUDIO_MP3, VIDEO_H264};
    if video != 0 {
        return match video {
            VIDEO_H264 => "AVC_MP4_BL_L3-main_AAC_LC".to_owned(),
            _ => String::new(),
        };
    }
    match audio {
        AUDIO_MP3 => "MP3".to_owned(),
        _ => String::new(),
    }
}

/// Format a duration in 100-nanosecond ticks as `H:MM:SS.mmm` for DIDL-Lite.
pub fn format_duration(ticks: u64) -> String {
    let millis = ticks / 10_000;
    let hours = millis / 3_600_000;
    let minutes = (millis / 60_000) % 60;
    let seconds = (millis / 1000) % 60;
    let fraction = millis % 1000;
    format!("{hours}:{minutes:02}:{seconds:02}.{fraction:03}")
}

// ---------------------------------------------------------------------------
// SOAP
// ---------------------------------------------------------------------------

/// Wrap a SOAP body in a ContentDirectory or ConnectionManager envelope.
fn soap_envelope(service: &str, action: &str, body: &str) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\
         <s:Envelope xmlns:s=\"http://schemas.xmlsoap.org/soap/envelope/\" \
         s:encodingStyle=\"http://schemas.xmlsoap.org/soap/encoding/\">\
         <s:Body>\
         <u:{action} xmlns:u=\"{service}\">{body}</u:{action}>\
         </s:Body></s:Envelope>",
    )
}

/// Find the text of the first element with the given local name. The search
/// ignores namespace prefixes, so it reads both `Browse` and `u:Browse`.
fn soap_find(text: &str, local_name: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let name = local_name.as_bytes();
    let mut index = 0usize;
    while index + name.len() < bytes.len() {
        // Find an opening '<' whose tag ends with the local name.
        if bytes[index] != b'<' {
            index += 1;
            continue;
        }
        let mut cursor = index + 1;
        // Skip an optional namespace prefix.
        while cursor < bytes.len() && bytes[cursor] != b'>' && bytes[cursor] != b' ' && bytes[cursor] != b'/' {
            cursor += 1;
        }
        let mut prefix_end = cursor;
        while prefix_end > index + 1 && bytes[prefix_end - 1] != b':' {
            prefix_end -= 1;
        }
        let has_prefix = prefix_end > index + 1 && bytes[prefix_end - 1] == b':';
        let local_start = if has_prefix { prefix_end } else { index + 1 };
        if &bytes[local_start..(local_start + name.len()).min(bytes.len())] == name {
            let after = local_start + name.len();
            // The match must be followed by a tag boundary, not a longer name.
            if after < bytes.len()
                && bytes[after].is_ascii_alphanumeric()
            {
                index += 1;
                continue;
            }
            // Skip to the closing '>' of the opening tag.
            while cursor < bytes.len() && bytes[cursor] != b'>' {
                cursor += 1;
            }
            if cursor >= bytes.len() {
                return None;
            }
            cursor += 1;
            // A self-closing tag carries no text.
            if cursor > index + 1 && bytes[cursor - 2] == b'/' {
                return Some(String::new());
            }
            // Read until the matching close tag.
            let close = format!("</");
            let mut search = cursor;
            while search + close.len() < bytes.len() {
                if &bytes[search..search + close.len()] == close.as_bytes() {
                    let mut end = search + close.len();
                    while end < bytes.len() && bytes[end] != b'>' {
                        end += 1;
                    }
                    let inner = &text[cursor..search];
                    return Some(unescape_xml(inner).to_owned());
                }
                search += 1;
            }
            return Some(String::new());
        }
        index += 1;
    }
    None
}

/// Reverse the XML entity escapes.
fn unescape_xml(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// The SOAP action name of a request envelope.
fn soap_action(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut index = 0usize;
    while index + 3 < bytes.len() {
        if bytes[index] == b'<' && bytes[index + 1] != b'/' && bytes[index + 1] != b'?' && bytes[index + 1] != b'!' {
            let mut cursor = index + 1;
            while cursor < bytes.len() && bytes[cursor] != b'>' && bytes[cursor] != b' ' {
                cursor += 1;
            }
            let tag: String = text[index + 1..cursor].chars().collect();
            let local = tag.rsplit(':').next().unwrap_or(&tag).to_owned();
            // The action element is the first child of s:Body and carries an
            // xmlns:u attribute; skip Envelope and Body.
            if !matches!(local.as_str(), "Envelope" | "Body" | "Encoding") {
                return Some(local);
            }
            index = cursor;
            continue;
        }
        index += 1;
    }
    None
}

/// Build a SOAP response envelope for an action.
fn soap_response(action: &str, service: &str, body: &str) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\
         <s:Envelope xmlns:s=\"http://schemas.xmlsoap.org/soap/envelope/\" \
         s:encodingStyle=\"http://schemas.xmlsoap.org/soap/encoding/\">\
         <s:Body>\
         <u:{action}Response xmlns:u=\"{service}\">{body}</u:{action}Response>\
         </s:Body></s:Envelope>",
    )
}

/// Build a SOAP fault envelope.
fn soap_fault(code: u32, description: &str) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\
         <s:Envelope xmlns:s=\"http://schemas.xmlsoap.org/soap/envelope/\">\
         <s:Body><s:Fault>\
         <faultcode>s:Client</faultcode>\
         <faultstring xml:lang=\"en\">{description}</faultstring>\
         <detail><UPnPError xmlns=\"urn:schemas-upnp-org:control-1-0\">\
         <errorCode>{code}</errorCode>\
         <errorDescription>{description}</errorDescription>\
         </UPnPError></detail>\
         </s:Fault></s:Body></s:Envelope>",
    )
}

// ---------------------------------------------------------------------------
// Device description
// ---------------------------------------------------------------------------

/// The UPnP device description document the server serves.
///
/// The MediaServer device is the root UPnP device so its `<UDN>` is a single
/// valid UUID that agrees with every SSDP discovery identity (`USN` and `ST`).
fn device_description(config: &DlnaConfig, base_url: &str, udn: &str) -> String {
    let name = xml_escape(&config.server_name);
    let udn = xml_escape(udn);
    let base_url = xml_escape(base_url);
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\
         <root xmlns=\"urn:schemas-upnp-org:device-1-0\" \
         xmlns:dlna=\"urn:schemas-dlna-org:device-1-0\">\
         <specVersion><major>1</major><minor>0</minor></specVersion>\
         <device>\
         <deviceType>{MEDIA_SERVER_TYPE}</deviceType>\
         <friendlyName>{name}</friendlyName>\
         <manufacturer>Disc Library</manufacturer>\
         <modelName>Media Server</modelName>\
         <modelDescription>DLNA media server for the Disc Library</modelDescription>\
         <UDN>{udn}</UDN>\
         <iconList>\
         <icon><mimetype>image/png</mimetype><width>48</width><height>48</height><depth>32</depth></icon>\
         </iconList>\
         <serviceList>\
         <service>\
         <serviceType>{CONTENT_DIRECTORY_TYPE}</serviceType>\
         <serviceId>urn:upnp-org:serviceId:ContentDirectory</serviceId>\
         <controlURL>/ctl/ContentDirectory</controlURL>\
         <eventSubURL>/evt/ContentDirectory</eventSubURL>\
         <SCPDURL>/scpd/ContentDirectory.xml</SCPDURL>\
         </service>\
         <service>\
         <serviceType>{CONNECTION_MANAGER_TYPE}</serviceType>\
         <serviceId>urn:upnp-org:serviceId:ConnectionManager</serviceId>\
         <controlURL>/ctl/ConnectionManager</controlURL>\
         <eventSubURL>/evt/ConnectionManager</eventSubURL>\
         <SCPDURL>/scpd/ConnectionManager.xml</SCPDURL>\
         </service>\
         </serviceList>\
         <dlna:X_DLNADOC>DMS-1.50</dlna:X_DLNADOC>\
         </device>\
         <URLBase>{base_url}</URLBase>\
         </root>",
    )
}

/// The ContentDirectory service description document.
fn content_directory_scpd() -> String {
    scpd_document(&[
        ("GetSearchCapabilities", &[], &[("SearchCaps", "string")]),
        ("GetSortCapabilities", &[], &[("SortCaps", "string")]),
        (
            "GetSortExtensionCapabilities",
            &[],
            &[("SortExtensionCapabilities", "string")],
        ),
        ("GetFeatureList", &[], &[("FeatureList", "string")]),
        ("GetSystemUpdateID", &[], &[("Id", "ui4")]),
        (
            "GetContainerUpdateIDs",
            &[("ContainerID", "string")],
            &[
                ("UpdateID", "ui4"),
                ("ContainerUpdateIDs", "string"),
                ("LastChange", "string"),
            ],
        ),
        (
            "Browse",
            &[
                ("ObjectID", "string"),
                ("BrowseFlag", "string"),
                ("Filter", "string"),
                ("StartingIndex", "ui4"),
                ("RequestedCount", "ui4"),
                ("SortCriteria", "string"),
            ],
            &[
                ("Result", "string"),
                ("NumberReturned", "ui4"),
                ("TotalMatches", "ui4"),
                ("UpdateID", "ui4"),
            ],
        ),
        (
            "Search",
            &[
                ("ContainerID", "string"),
                ("SearchCriteria", "string"),
                ("Filter", "string"),
                ("StartingIndex", "ui4"),
                ("RequestedCount", "ui4"),
                ("SortCriteria", "string"),
            ],
            &[
                ("Result", "string"),
                ("NumberReturned", "ui4"),
                ("TotalMatches", "ui4"),
                ("UpdateID", "ui4"),
            ],
        ),
    ])
}

/// The ConnectionManager service description document.
fn connection_manager_scpd() -> String {
    scpd_document(&[
        (
            "GetProtocolInfo",
            &[],
            &[("Source", "string"), ("Sink", "string")],
        ),
        (
            "PrepareForConnection",
            &[
                ("RemoteProtocolInfo", "string"),
                ("PeerConnectionManager", "string"),
                ("PeerConnectionID", "i4"),
                ("Direction", "string"),
            ],
            &[
                ("ConnectionID", "i4"),
                ("AVTransportID", "i4"),
                ("RcsID", "i4"),
            ],
        ),
        ("ConnectionComplete", &[("ConnectionID", "i4")], &[]),
        (
            "GetCurrentConnectionIDs",
            &[],
            &[("ConnectionIDs", "string")],
        ),
        (
            "GetCurrentConnectionInfo",
            &[("ConnectionID", "i4")],
            &[
                ("RcsID", "i4"),
                ("AVTransportID", "i4"),
                ("ProtocolInfo", "string"),
                ("PeerConnectionManager", "string"),
                ("PeerConnectionID", "i4"),
                ("Direction", "string"),
                ("Status", "string"),
            ],
        ),
    ])
}

/// Build an SCPD document from action names and their typed input and output
/// argument lists. Every argument emits its required `<direction>` (`in` or
/// `out`) inside `<argumentList>`, with all input arguments preceding output
/// arguments as required by UPnP Device Architecture 1.1, and references a
/// declared state variable with its UPnP `<dataType>` (such as `ui4`, `i4`,
/// or `string`).
fn scpd_document(entries: &[(&str, &[(&str, &str)], &[(&str, &str)])]) -> String {
    let mut state_variables = String::new();
    let mut seen_state: BTreeMap<&str, &str> = BTreeMap::new();
    let mut actions = String::new();
    for (name, in_args, out_args) in entries {
        let mut args = String::new();
        for (argument, data_type) in *in_args {
            if let Some(existing) = seen_state.insert(*argument, *data_type) {
                debug_assert_eq!(existing, *data_type);
            } else {
                state_variables.push_str(&format!(
                    "<stateVariable><name>{argument}</name><dataType>{data_type}</dataType></stateVariable>",
                ));
            }
            args.push_str(&format!(
                "<argument><name>{argument}</name><direction>in</direction><relatedStateVariable>{argument}</relatedStateVariable></argument>",
            ));
        }
        for (argument, data_type) in *out_args {
            if let Some(existing) = seen_state.insert(*argument, *data_type) {
                debug_assert_eq!(existing, *data_type);
            } else {
                state_variables.push_str(&format!(
                    "<stateVariable><name>{argument}</name><dataType>{data_type}</dataType></stateVariable>",
                ));
            }
            args.push_str(&format!(
                "<argument><name>{argument}</name><direction>out</direction><relatedStateVariable>{argument}</relatedStateVariable></argument>",
            ));
        }
        actions.push_str(&format!(
            "<action><name>{name}</name><argumentList>{args}</argumentList></action>"
        ));
    }
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\
         <scpd xmlns=\"urn:schemas-upnp-org:service-1-0\">\
         <specVersion><major>1</major><minor>0</minor></specVersion>\
         <actionList>{actions}</actionList>\
         <serviceStateTable>{state_variables}</serviceStateTable>\
         </scpd>",
    )
}

// ---------------------------------------------------------------------------
// DIDL-Lite and ContentDirectory
// ---------------------------------------------------------------------------

/// The DLNA protocol options for one library item. The profile name carries
/// through when the source's codecs map onto a published profile and the
/// item is a JPEG; anything else leaves the protocol info without a
/// DLNA.ORG_PN rather than claiming a profile the renderer cannot verify.
fn protocol_options(object: &LibraryObject) -> String {
    protocol_options_for(object, false)
}

fn protocol_options_for(object: &LibraryObject, converted: bool) -> String {
    let profile = if !object.dlna_profile.is_empty() {
        object.dlna_profile.clone()
    } else if object.mime == "image/jpeg" {
        "JPEG".to_owned()
    } else {
        String::new()
    };
    let ci = if converted { 1 } else { 0 };
    if profile.is_empty() {
        format!("DLNA.ORG_OP=01;DLNA.ORG_CI={ci};DLNA.ORG_FLAGS=01700000000000000000000000000000")
    } else {
        format!(
            "DLNA.ORG_PN={profile};DLNA.ORG_OP=01;DLNA.ORG_CI={ci};DLNA.ORG_FLAGS=01700000000000000000000000000000",
        )
    }
}

/// The `upnp:class` of an item.
fn upnp_class(mime: &str) -> &'static str {
    if mime.starts_with("video/") {
        "object.item.videoItem.movie"
    } else if mime.starts_with("audio/") {
        "object.item.audioItem.musicTrack"
    } else if mime.starts_with("image/") {
        "object.item.imageItem"
    } else {
        "object.item"
    }
}

/// The `upnp:class` of an object, containers included.
fn object_class(object: &LibraryObject) -> &'static str {
    if object.is_container {
        "object.container.storageFolder"
    } else {
        upnp_class(&object.mime)
    }
}

/// Render one library object as a DIDL-Lite element. The container's child
/// count comes from the library, so a renderer sees the true number of
/// children before it browses in.
fn didl_object(library: &Library, object: &LibraryObject, base_url: &str) -> String {
    let title = xml_escape(&object.title);
    if object.is_container {
        let child_count = library
            .children
            .get(&object.id)
            .map(|children| children.len())
            .unwrap_or(0);
        format!(
            "<container id=\"{id}\" parentID=\"{parent}\" restricted=\"0\" childCount=\"{child_count}\">\
             <dc:title>{title}</dc:title>\
             <upnp:class>{class}</upnp:class>\
             </container>",
            id = object.id,
            parent = object.parent,
            child_count = child_count,
            title = title,
            class = object_class(object),
        )
    } else {
        let duration = format_duration(object.duration_ticks);
        let size = object.size;
        let options = protocol_options(object);
        let url = format!("{}/content/{}", base_url, object.id);
        format!(
            "<item id=\"{id}\" parentID=\"{parent}\" restricted=\"0\">\
             <dc:title>{title}</dc:title>\
             <upnp:class>{class}</upnp:class>\
             <res protocolInfo=\"http-get:*:{mime}:{options}\" duration=\"{duration}\" size=\"{size}\" bitrate=\"0\">{url}</res>\
             </item>",
            id = object.id,
            parent = object.parent,
            title = title,
            class = upnp_class(&object.mime),
            mime = xml_escape(&object.mime),
            options = options,
            duration = duration,
            size = size,
            url = xml_escape(&url),
        )
    }
}

/// Build a DIDL-Lite result for a list of objects.
fn didl_result(library: &Library, objects: &[&LibraryObject], base_url: &str) -> String {
    let mut items = String::new();
    for object in objects {
        items.push_str(&didl_object(library, object, base_url));
    }
    format!(
        "<DIDL-Lite xmlns=\"urn:schemas-upnp-org:metadata-1-0/DIDL-Lite/\" \
         xmlns:dc=\"http://purl.org/dc/elements/1.1/\" \
         xmlns:upnp=\"urn:schemas-upnp-org:metadata-1-0/upnp/\">{items}</DIDL-Lite>",
    )
}

/// The ContentDirectory state variables a running server exposes.
#[derive(Clone, Debug)]
pub struct ContentDirectoryState {
    /// The system update id, bumped when the library changes.
    pub system_update_id: u32,
    /// The container update ids.
    pub container_update_ids: BTreeMap<String, u32>,
}

impl Default for ContentDirectoryState {
    fn default() -> Self {
        Self {
            system_update_id: 1,
            container_update_ids: BTreeMap::new(),
        }
    }
}

/// UPnP AV ContentDirectory FeatureList XML payload returned by `GetFeatureList`.
const CONTENT_DIRECTORY_FEATURE_LIST_XML: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\
<Features xmlns=\"urn:schemas-upnp-org:av:avs\" \
xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" \
xsi:schemaLocation=\"urn:schemas-upnp-org:av:avs http://www.upnp.org/schemas/av/avs.xsd\"></Features>";

/// Parse a `ui4` / unsigned integer SOAP argument from either a JSON integer
/// or an XML-decoded string.
fn arg_u64(arguments: &Map<String, Value>, name: &str) -> Result<Option<u64>, String> {
    let Some(value) = arguments.get(name) else {
        return Ok(None);
    };
    if let Some(n) = value.as_u64() {
        return Ok(Some(n));
    }
    if let Some(text) = value.as_str() {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        return trimmed
            .parse::<u64>()
            .map(Some)
            .map_err(|_| soap_fault_code(402, &format!("Invalid {name}")));
    }
    Err(soap_fault_code(402, &format!("Invalid {name}")))
}

/// Parse an `i4` / signed 32-bit integer SOAP argument from either a JSON
/// integer or an XML-decoded string.
fn arg_i32(arguments: &Map<String, Value>, name: &str) -> Result<Option<i32>, String> {
    let Some(value) = arguments.get(name) else {
        return Ok(None);
    };
    if let Some(n) = value.as_i64() {
        return i32::try_from(n)
            .map(Some)
            .map_err(|_| soap_fault_code(402, &format!("Invalid {name}")));
    }
    if let Some(text) = value.as_str() {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        return trimmed
            .parse::<i32>()
            .map(Some)
            .map_err(|_| soap_fault_code(402, &format!("Invalid {name}")));
    }
    Err(soap_fault_code(402, &format!("Invalid {name}")))
}

/// Sort object IDs in place according to a UPnP `SortCriteria` string such as
/// `+dc:title`, `-dc:title`, `+upnp:class`, or `-upnp:class`.
fn sort_ids(ids: &mut [String], library: &Library, sort_criteria: &str) {
    let criteria: Vec<(bool, &str)> = sort_criteria
        .split(',')
        .filter_map(|raw| {
            let token = raw.trim();
            if token.is_empty() {
                return None;
            }
            if let Some(prop) = token.strip_prefix('+') {
                Some((true, prop.trim()))
            } else if let Some(prop) = token.strip_prefix('-') {
                Some((false, prop.trim()))
            } else {
                Some((true, token))
            }
        })
        .collect();
    if criteria.is_empty() {
        return;
    }
    ids.sort_by(|a, b| {
        let obj_a = library.objects.get(a);
        let obj_b = library.objects.get(b);
        for (ascending, prop) in &criteria {
            let ord = match (*prop, obj_a, obj_b) {
                ("dc:title" | "title", Some(oa), Some(ob)) => oa
                    .title
                    .to_ascii_lowercase()
                    .cmp(&ob.title.to_ascii_lowercase()),
                ("upnp:class" | "class", Some(oa), Some(ob)) => {
                    object_class(oa).cmp(object_class(ob))
                }
                _ => std::cmp::Ordering::Equal,
            };
            let ord = if *ascending { ord } else { ord.reverse() };
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
        a.cmp(b)
    });
}

/// Run one ContentDirectory action against the library and state.
pub fn content_directory_action(
    action: &str,
    arguments: &Map<String, Value>,
    library: &Library,
    state: &ContentDirectoryState,
    base_url: &str,
) -> R<String> {
    match action {
        "GetSearchCapabilities" => Ok(soap_response(
            "GetSearchCapabilities",
            CONTENT_DIRECTORY_TYPE,
            "<SearchCaps>dc:title,upnp:class</SearchCaps>",
        )),
        "GetSortCapabilities" => Ok(soap_response(
            "GetSortCapabilities",
            CONTENT_DIRECTORY_TYPE,
            "<SortCaps>dc:title,upnp:class</SortCaps>",
        )),
        "GetSortExtensionCapabilities" => Ok(soap_response(
            "GetSortExtensionCapabilities",
            CONTENT_DIRECTORY_TYPE,
            "<SortExtensionCapabilities>dc:title,upnp:class</SortExtensionCapabilities>",
        )),
        "GetFeatureList" => Ok(soap_response(
            "GetFeatureList",
            CONTENT_DIRECTORY_TYPE,
            &format!(
                "<FeatureList>{}</FeatureList>",
                xml_escape(CONTENT_DIRECTORY_FEATURE_LIST_XML)
            ),
        )),
        "GetSystemUpdateID" => Ok(soap_response(
            "GetSystemUpdateID",
            CONTENT_DIRECTORY_TYPE,
            &format!("<Id>{}</Id>", state.system_update_id),
        )),
        "GetContainerUpdateIDs" => {
            let container_id = arguments
                .get("ContainerID")
                .and_then(|v| v.as_str())
                .unwrap_or(&library.root);
            let scope = library_subtree(library, container_id, true);
            let updates: Vec<String> = state
                .container_update_ids
                .iter()
                .filter(|(id, _)| scope.iter().any(|scoped| scoped == *id))
                .map(|(id, value)| format!("{id}:{value}"))
                .collect();
            let last_change = if state.container_update_ids.is_empty() {
                String::new()
            } else {
                format!("{}", state.system_update_id)
            };
            Ok(soap_response(
                "GetContainerUpdateIDs",
                CONTENT_DIRECTORY_TYPE,
                &format!(
                    "<ContainerUpdateIDs>{}</ContainerUpdateIDs><UpdateID>{}</UpdateID>\
                     <LastChange>{last_change}</LastChange>",
                    updates.join(","),
                    state.system_update_id,
                ),
            ))
        }
        "Browse" => {
            let object_id = arguments
                .get("ObjectID")
                .and_then(|v| v.as_str())
                .filter(|id| !id.is_empty())
                .unwrap_or(&library.root);
            let browse_flag = arguments
                .get("BrowseFlag")
                .and_then(|v| v.as_str())
                .unwrap_or("BrowseMetadata");
            if browse_flag != "BrowseMetadata" && browse_flag != "BrowseDirectChildren" {
                return Err(soap_fault_code(402, "Invalid BrowseFlag"));
            }
            let starting_index = arg_u64(arguments, "StartingIndex")?.unwrap_or(0);
            let requested_count = arg_u64(arguments, "RequestedCount")?.unwrap_or(0);
            let sort_criteria = arguments
                .get("SortCriteria")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            browse(
                object_id,
                browse_flag,
                starting_index,
                requested_count,
                sort_criteria,
                library,
                state,
                base_url,
            )
        }
        "Search" => {
            let container = arguments
                .get("ContainerID")
                .and_then(|v| v.as_str())
                .filter(|id| !id.is_empty())
                .unwrap_or(&library.root);
            let search_criteria = arguments
                .get("SearchCriteria")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let filter = search_criteria.unwrap_or_else(|| {
                arguments
                    .get("Filter")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
            });
            let starting_index = arg_u64(arguments, "StartingIndex")?.unwrap_or(0);
            let requested_count = arg_u64(arguments, "RequestedCount")?.unwrap_or(0);
            let sort_criteria = arguments
                .get("SortCriteria")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            search(
                container,
                filter,
                starting_index,
                requested_count,
                sort_criteria,
                library,
                state,
                base_url,
            )
        }
        other => Err(format!("Unknown ContentDirectory action: {other}")),
    }
}

/// Every id the container holds at any depth; `include_self` adds the
/// container's own id. The walk follows the library's child order.
fn library_subtree(library: &Library, root: &str, include_self: bool) -> Vec<String> {
    let mut ids = Vec::new();
    if include_self {
        ids.push(root.to_owned());
    }
    let mut queue = vec![root.to_owned()];
    while let Some(id) = queue.pop() {
        if let Some(children) = library.children.get(&id) {
            for child in children {
                ids.push(child.clone());
                queue.push(child.clone());
            }
        }
    }
    ids
}

/// The Browse action: return the metadata of one object or its children.
#[allow(clippy::too_many_arguments)]
fn browse(
    object_id: &str,
    browse_flag: &str,
    starting_index: u64,
    requested_count: u64,
    sort_criteria: &str,
    library: &Library,
    state: &ContentDirectoryState,
    base_url: &str,
) -> R<String> {
    if browse_flag == "BrowseDirectChildren" {
        if !library.objects.contains_key(object_id) {
            return Err(soap_fault_code(701, "No such object"));
        }
        let mut child_ids = library.children.get(object_id).cloned().unwrap_or_default();
        sort_ids(&mut child_ids, library, sort_criteria);
        let total = child_ids.len() as u64;
        let slice = slice_ids(&child_ids, starting_index, requested_count);
        let objects: Vec<&LibraryObject> = slice
            .iter()
            .filter_map(|id| library.objects.get(id))
            .collect();
        let result = didl_result(library, &objects, base_url);
        return Ok(soap_response(
            "Browse",
            CONTENT_DIRECTORY_TYPE,
            &format!(
                "<Result>{}</Result><NumberReturned>{}</NumberReturned>\
                 <TotalMatches>{total}</TotalMatches><UpdateID>{}</UpdateID>",
                escape_cdata(&result),
                objects.len(),
                state.system_update_id,
            ),
        ));
    }
    match library.objects.get(object_id) {
        Some(object) => {
            let result = didl_result(library, &[object], base_url);
            Ok(soap_response(
                "Browse",
                CONTENT_DIRECTORY_TYPE,
                &format!(
                    "<Result>{}</Result><NumberReturned>1</NumberReturned>\
                     <TotalMatches>1</TotalMatches><UpdateID>{}</UpdateID>",
                    escape_cdata(&result),
                    state.system_update_id,
                ),
            ))
        }
        None => Err(soap_fault_code(701, "No such object")),
    }
}

/// The Search action: match every item against a simple filter.
#[allow(clippy::too_many_arguments)]
fn search(
    container: &str,
    filter: &str,
    starting_index: u64,
    requested_count: u64,
    sort_criteria: &str,
    library: &Library,
    state: &ContentDirectoryState,
    base_url: &str,
) -> R<String> {
    let scope: Vec<String> = if container == "0" || container.is_empty() {
        library_subtree(library, &library.root, true)
    } else {
        library_subtree(library, container, false)
    };
    let mut matched: Vec<String> = scope
        .into_iter()
        .filter(|id| {
            let object = match library.objects.get(id) {
                Some(object) => object,
                None => return false,
            };
            matches_filter(object, filter)
        })
        .collect();
    sort_ids(&mut matched, library, sort_criteria);
    let total = matched.len() as u64;
    let slice = slice_ids(&matched, starting_index, requested_count);
    let objects: Vec<&LibraryObject> = slice
        .iter()
        .filter_map(|id| library.objects.get(id))
        .collect();
    let result = didl_result(library, &objects, base_url);
    Ok(soap_response(
        "Search",
        CONTENT_DIRECTORY_TYPE,
        &format!(
            "<Result>{}</Result><NumberReturned>{}</NumberReturned>\
             <TotalMatches>{total}</TotalMatches><UpdateID>{}</UpdateID>",
            escape_cdata(&result),
            objects.len(),
            state.system_update_id,
        ),
    ))
}

/// Whether an object matches a UPnP search filter. The filter is a simple
/// `tag operator value` expression; an empty filter matches everything.
fn matches_filter(object: &LibraryObject, filter: &str) -> bool {
    let filter = filter.trim();
    if filter.is_empty() || filter == "*" {
        return true;
    }
    // A filter of the form `dc:title contains "text"` or `upnp:class contains "video"`.
    for part in filter.split(" and ") {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (tag, rest) = match part.split_once(' ') {
            Some(split) => split,
            None => return false,
        };
        let (operator, value) = match rest.split_once(' ') {
            Some(split) => split,
            None => (rest, ""),
        };
        let value = value.trim().trim_matches('"');
        let haystack = match tag {
            "dc:title" | "title" => object.title.as_str(),
            "upnp:class" | "class" => upnp_class(&object.mime),
            _ => "",
        };
        let matched = match operator {
            "contains" | "=" | "exists" => haystack.to_ascii_lowercase().contains(&value.to_ascii_lowercase()),
            "doesNotContain" | "!=" => !haystack.to_ascii_lowercase().contains(&value.to_ascii_lowercase()),
            _ => false,
        };
        if !matched {
            return false;
        }
    }
    true
}

/// Slice a list of ids by a starting index and a requested count. A count of
/// zero asks for every match.
fn slice_ids(ids: &[String], starting_index: u64, requested_count: u64) -> Vec<String> {
    let start = starting_index as usize;
    if start >= ids.len() {
        return Vec::new();
    }
    let end = if requested_count == 0 {
        ids.len()
    } else {
        (start + requested_count as usize).min(ids.len())
    };
    ids[start..end].to_vec()
}

/// Wrap a DIDL-Lite result in CDATA so a SOAP parser reads it as text.
fn escape_cdata(result: &str) -> String {
    format!("<![CDATA[{result}]]>")
}

/// A SOAP fault rendered as a Result error string.
fn soap_fault_code(code: u32, description: &str) -> String {
    format!("SOAPFAULT:{code}:{description}")
}

// ---------------------------------------------------------------------------
// ConnectionManager
// ---------------------------------------------------------------------------

/// The source protocols the server can deliver, one entry per distinct
/// MIME type.
fn protocol_info_source() -> String {
    let mut entries: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for (_, mime) in MEDIA_EXTENSIONS {
        entries.insert(format!("http-get:*:{mime}:*"));
    }
    entries.into_iter().collect::<Vec<_>>().join(",")
}

/// The sink protocols the server accepts.
fn protocol_info_sink() -> String {
    protocol_info_source()
}

/// One active UPnP ConnectionManager connection prepared via `PrepareForConnection`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManagedConnection {
    /// The unique positive connection identifier assigned by the server.
    pub connection_id: i32,
    /// The RenderingControl service instance ID (-1 for a MediaServer).
    pub rcs_id: i32,
    /// The AVTransport service instance ID (-1 for a MediaServer).
    pub av_transport_id: i32,
    /// The remote protocol info negotiated for this connection.
    pub protocol_info: String,
    /// The peer connection manager UDN/service ID.
    pub peer_connection_manager: String,
    /// The peer's connection ID (-1 when unknown).
    pub peer_connection_id: i32,
    /// Direction of transfer (`Input` or `Output`).
    pub direction: String,
    /// Connection status (`OK`, etc.).
    pub status: String,
}

/// Live ConnectionManager state tracking active connections prepared via
/// `PrepareForConnection` and completed via `ConnectionComplete`.
#[derive(Clone, Debug)]
pub struct ConnectionManagerState {
    next_connection_id: i32,
    connections: BTreeMap<i32, ManagedConnection>,
}

impl Default for ConnectionManagerState {
    fn default() -> Self {
        Self {
            next_connection_id: 1,
            connections: BTreeMap::new(),
        }
    }
}

impl ConnectionManagerState {
    /// Allocate and record a new active connection.
    pub fn prepare(
        &mut self,
        remote_protocol_info: &str,
        peer_connection_manager: &str,
        peer_connection_id: i32,
        direction: &str,
    ) -> R<ManagedConnection> {
        let normalized_dir = match direction.trim() {
            "" | "Output" => "Output",
            "Input" => "Input",
            _ => return Err(soap_fault_code(402, "Invalid Direction")),
        };
        let id = self.next_connection_id;
        self.next_connection_id = self
            .next_connection_id
            .checked_add(1)
            .ok_or_else(|| soap_fault_code(705, "Connection ID space exhausted"))?;
        let entry = ManagedConnection {
            connection_id: id,
            rcs_id: -1,
            av_transport_id: -1,
            protocol_info: remote_protocol_info.to_owned(),
            peer_connection_manager: peer_connection_manager.to_owned(),
            peer_connection_id,
            direction: normalized_dir.to_owned(),
            status: "OK".to_owned(),
        };
        self.connections.insert(id, entry.clone());
        Ok(entry)
    }

    /// Complete and remove an active connection by ID.
    pub fn complete(&mut self, connection_id: i32) -> R<()> {
        if self.connections.remove(&connection_id).is_some() {
            Ok(())
        } else {
            Err(soap_fault_code(706, "Invalid connection reference"))
        }
    }

    /// Return the sorted active connection IDs.
    pub fn connection_ids(&self) -> Vec<i32> {
        self.connections.keys().copied().collect()
    }

    /// Look up the live state of an active connection by ID.
    pub fn connection_info(&self, connection_id: i32) -> R<ManagedConnection> {
        self.connections
            .get(&connection_id)
            .cloned()
            .ok_or_else(|| soap_fault_code(706, "Invalid connection reference"))
    }
}

/// Run one ConnectionManager action against live connection state.
pub fn connection_manager_action(
    action: &str,
    arguments: &Map<String, Value>,
    state: &Mutex<ConnectionManagerState>,
) -> R<String> {
    match action {
        "GetProtocolInfo" => Ok(soap_response(
            "GetProtocolInfo",
            CONNECTION_MANAGER_TYPE,
            &format!(
                "<Source>{}</Source><Sink>{}</Sink>",
                protocol_info_source(),
                protocol_info_sink()
            ),
        )),
        "PrepareForConnection" => {
            let remote_protocol_info = arguments
                .get("RemoteProtocolInfo")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let peer_connection_manager = arguments
                .get("PeerConnectionManager")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let peer_connection_id = arg_i32(arguments, "PeerConnectionID")?.unwrap_or(-1);
            let direction = arguments
                .get("Direction")
                .and_then(|v| v.as_str())
                .unwrap_or("Output");
            let mut guard = state.lock().map_err(|e| e.to_string())?;
            let conn = guard.prepare(
                remote_protocol_info,
                peer_connection_manager,
                peer_connection_id,
                direction,
            )?;
            Ok(soap_response(
                "PrepareForConnection",
                CONNECTION_MANAGER_TYPE,
                &format!(
                    "<ConnectionID>{}</ConnectionID><AVTransportID>{}</AVTransportID><RcsID>{}</RcsID>",
                    conn.connection_id, conn.av_transport_id, conn.rcs_id
                ),
            ))
        }
        "ConnectionComplete" => {
            let connection_id = arg_i32(arguments, "ConnectionID")?
                .ok_or_else(|| soap_fault_code(402, "Missing ConnectionID"))?;
            let mut guard = state.lock().map_err(|e| e.to_string())?;
            guard.complete(connection_id)?;
            Ok(soap_response(
                "ConnectionComplete",
                CONNECTION_MANAGER_TYPE,
                "",
            ))
        }
        "GetCurrentConnectionIDs" => {
            let guard = state.lock().map_err(|e| e.to_string())?;
            let ids: Vec<String> = guard
                .connection_ids()
                .into_iter()
                .map(|id| id.to_string())
                .collect();
            Ok(soap_response(
                "GetCurrentConnectionIDs",
                CONNECTION_MANAGER_TYPE,
                &format!("<ConnectionIDs>{}</ConnectionIDs>", ids.join(",")),
            ))
        }
        "GetCurrentConnectionInfo" => {
            let connection_id = arg_i32(arguments, "ConnectionID")?
                .ok_or_else(|| soap_fault_code(402, "Missing ConnectionID"))?;
            let guard = state.lock().map_err(|e| e.to_string())?;
            let info = guard.connection_info(connection_id)?;
            Ok(soap_response(
                "GetCurrentConnectionInfo",
                CONNECTION_MANAGER_TYPE,
                &format!(
                    "<RcsID>{}</RcsID>\
                     <AVTransportID>{}</AVTransportID>\
                     <ProtocolInfo>{}</ProtocolInfo>\
                     <PeerConnectionManager>{}</PeerConnectionManager>\
                     <PeerConnectionID>{}</PeerConnectionID>\
                     <Direction>{}</Direction>\
                     <Status>{}</Status>",
                    info.rcs_id,
                    info.av_transport_id,
                    xml_escape(&info.protocol_info),
                    xml_escape(&info.peer_connection_manager),
                    info.peer_connection_id,
                    xml_escape(&info.direction),
                    xml_escape(&info.status),
                ),
            ))
        }
        other => Err(format!("Unknown ConnectionManager action: {other}")),
    }
}

// ---------------------------------------------------------------------------
// HTTP media server
// ---------------------------------------------------------------------------

/// The MIME type an HTTP content type header should carry for a path.
fn http_content_type(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "xml" => "application/xml",
        "mp4" | "m4v" => "video/mp4",
        "mov" => "video/quicktime",
        "mkv" => "video/x-matroska",
        "ts" | "m2ts" => "video/mp2t",
        "mpg" | "mpeg" | "vob" => "video/mpeg",
        "avi" => "video/x-msvideo",
        "webm" => "video/webm",
        "mp3" => "audio/mpeg",
        "m4a" => "audio/mp4",
        "aac" => "audio/aac",
        "ac3" => "audio/ac3",
        "wav" => "audio/L16",
        "flac" => "audio/flac",
        "ogg" | "opus" => "audio/ogg",
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        _ => "application/octet-stream",
    }
}

/// Strip a case-insensitive `bytes=` prefix from a `Range` header value.
fn strip_bytes_prefix(header: &str) -> Option<&str> {
    let trimmed = header.trim();
    let prefix = trimmed.get(..6)?;
    if prefix.eq_ignore_ascii_case("bytes=") {
        Some(trimmed[6..].trim())
    } else {
        None
    }
}

/// The byte range a `Range` header asks for, or None when absent, malformed,
/// reversed (`end < start`), or unsatisfiable for a resource of `total` bytes.
fn parse_range(header: &str, total: u64) -> Option<(u64, u64)> {
    let value = strip_bytes_prefix(header)?;
    if value.is_empty() || total == 0 {
        return None;
    }
    let last = total - 1;
    let (start, end) = value.split_once('-')?;
    let start = start.trim();
    let end = end.trim();
    if start.is_empty() {
        // A suffix range: the last N bytes. RFC 9110: bytes=-0 is unsatisfiable.
        let suffix: u64 = end.parse().ok()?;
        if suffix == 0 {
            return None;
        }
        let from = total.saturating_sub(suffix);
        return Some((from, last));
    }
    let start: u64 = start.parse().ok()?;
    let end = if end.is_empty() {
        last
    } else {
        end.parse().ok()?
    };
    if start > last || end < start {
        return None;
    }
    Some((start, end.min(last)))
}

/// Write an HTTP response to a stream.
fn write_response(stream: &mut TcpStream, status: &str, headers: &str, body: &[u8]) -> std::io::Result<()> {
    write!(stream, "HTTP/1.1 {status}\r\n{headers}\r\n")?;
    stream.write_all(body)?;
    stream.flush()
}

/// A server-side error rendered as a SOAP fault envelope. The error is either
/// a `SOAPFAULT:code:description` marker from the action layer or a raw
/// message, which becomes a generic server fault.
fn soap_error_body(error: &str) -> String {
    if let Some(rest) = error.strip_prefix("SOAPFAULT:") {
        let (code, description) = match rest.split_once(':') {
            Some((code, description)) => (code.parse().unwrap_or(501), description.to_owned()),
            None => (501, rest.to_owned()),
        };
        return soap_fault(code, &description);
    }
    soap_fault(500, error)
}

// ---------------------------------------------------------------------------
// SSDP
// ---------------------------------------------------------------------------

/// Format the UPnP USN header value for a search target or notification type.
/// Per UPnP Device Architecture 1.1, when the target is the device UUID itself
/// the USN is just `uuid:...`; otherwise it is `uuid:...::<target>`.
fn ssdp_usn(udn: &str, target: &str) -> String {
    if target == udn {
        udn.to_owned()
    } else {
        format!("{udn}::{target}")
    }
}

/// The UPnP discovery targets advertised for the MediaServer root device.
fn ssdp_targets(udn: &str) -> Vec<String> {
    vec![
        "upnp:rootdevice".to_owned(),
        udn.to_owned(),
        MEDIA_SERVER_TYPE.to_owned(),
        CONTENT_DIRECTORY_TYPE.to_owned(),
        CONNECTION_MANAGER_TYPE.to_owned(),
    ]
}

/// Build one SSDP alive notification for a specific notification type.
fn ssdp_notify_for(nt: &str, base_url: &str, udn: &str) -> String {
    let usn = ssdp_usn(udn, nt);
    format!(
        "NOTIFY * HTTP/1.1\r\n\
         HOST: {SSDP_MULTICAST}\r\n\
         CACHE-CONTROL: max-age=1800\r\n\
         LOCATION: {base_url}/description.xml\r\n\
         NT: {nt}\r\n\
         NTS: ssdp:alive\r\n\
         SERVER: DiscLibrary UPnP/1.0\r\n\
         USN: {usn}\r\n\
         BOOTID.UPNP.ORG: 1\r\n\
         CONFIGID.UPNP.ORG: 1\r\n\r\n",
    )
}

/// All SSDP alive notifications the server broadcasts for its root device and
/// services.
fn ssdp_notifications(base_url: &str, udn: &str) -> Vec<String> {
    ssdp_targets(udn)
        .into_iter()
        .map(|nt| ssdp_notify_for(&nt, base_url, udn))
        .collect()
}

/// Build one SSDP M-SEARCH response for a specific search target.
fn ssdp_msearch_response(st: &str, base_url: &str, udn: &str) -> String {
    let usn = ssdp_usn(udn, st);
    format!(
        "HTTP/1.1 200 OK\r\n\
         CACHE-CONTROL: max-age=1800\r\n\
         EXT:\r\n\
         LOCATION: {base_url}/description.xml\r\n\
         SERVER: DiscLibrary UPnP/1.0\r\n\
         ST: {st}\r\n\
         USN: {usn}\r\n\
         BOOTID.UPNP.ORG: 1\r\n\
         CONFIGID.UPNP.ORG: 1\r\n\r\n",
    )
}

/// The SSDP M-SEARCH responses for an incoming search target `st`.
/// `ssdp:all` answers with one response per advertised target rather than an
/// invalid `USN: ...::ssdp:all`.
fn ssdp_msearch_responses(st: &str, base_url: &str, udn: &str) -> Vec<String> {
    let st = st.trim();
    if st == "ssdp:all" {
        return ssdp_targets(udn)
            .into_iter()
            .map(|target| ssdp_msearch_response(&target, base_url, udn))
            .collect();
    }
    if ssdp_targets(udn).iter().any(|target| target == st) {
        return vec![ssdp_msearch_response(st, base_url, udn)];
    }
    Vec::new()
}

// ---------------------------------------------------------------------------
// Renderer discovery and control
// ---------------------------------------------------------------------------

/// A discovered UPnP renderer.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RendererInfo {
    /// The unique device name.
    pub udn: String,
    /// The friendly name shown to the user.
    pub friendly_name: String,
    /// The manufacturer.
    pub manufacturer: String,
    /// The model name.
    pub model_name: String,
    /// The URL of the device description document.
    pub description_url: String,
    /// The AVTransport control URL, resolved to an absolute URL.
    pub av_transport_control: String,
    /// The RenderingControl control URL, resolved to an absolute URL.
    pub rendering_control: String,
    /// The sink protocols the renderer advertises.
    pub sink_protocols: Vec<String>,
}

/// The discovered renderer registry. It starts from the copy saved on disk
/// so a separate process that discovers renderers makes them available to
/// the next process.
static RENDERERS: OnceLock<Mutex<Vec<RendererInfo>>> = OnceLock::new();

/// The file the renderer registry persists to.
fn renderers_path() -> PathBuf {
    crate::queue::home().join("dlna-renderers.json")
}

/// Load the saved renderer registry, or an empty one.
fn load_renderers() -> Vec<RendererInfo> {
    std::fs::read_to_string(renderers_path())
        .ok()
        .and_then(|text| serde_json::from_str::<Vec<RendererInfo>>(&text).ok())
        .unwrap_or_default()
}

/// Save the renderer registry to disk.
fn save_renderers(registry: &[RendererInfo]) {
    if let Ok(text) = serde_json::to_string_pretty(registry) {
        if let Some(parent) = renderers_path().parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(renderers_path(), text);
    }
}

/// The renderer registry.
fn renderers() -> &'static Mutex<Vec<RendererInfo>> {
    RENDERERS.get_or_init(|| Mutex::new(load_renderers()))
}

/// Run one AVTransport SOAP action against a renderer and return the parsed
/// response arguments. Fails on non-2xx HTTP status or any SOAP fault body.
fn av_transport_action(
    renderer: &RendererInfo,
    action: &str,
    arguments: &[(&str, String)],
) -> R<Value> {
    let mut body = String::new();
    for (name, value) in arguments {
        body.push_str(&format!("<{name}>{}</{name}>", xml_escape(value)));
    }
    let envelope = soap_envelope(AV_TRANSPORT_TYPE, action, &body);
    let soap_action = format!("{AV_TRANSPORT_TYPE}#{action}");
    let response = http_post(&renderer.av_transport_control, &soap_action, &envelope)?;
    check_soap_response(action, &response)
}

/// Run one RenderingControl SOAP action against a renderer. Fails on non-2xx
/// HTTP status or any SOAP fault body.
fn rendering_control_action(
    renderer: &RendererInfo,
    action: &str,
    arguments: &[(&str, String)],
) -> R<Value> {
    let mut body = String::new();
    for (name, value) in arguments {
        body.push_str(&format!("<{name}>{}</{name}>", xml_escape(value)));
    }
    let envelope = soap_envelope(RENDERING_CONTROL_TYPE, action, &body);
    let soap_action = format!("{RENDERING_CONTROL_TYPE}#{action}");
    let response = http_post(&renderer.rendering_control, &soap_action, &envelope)?;
    check_soap_response(action, &response)
}

/// Split a raw HTTP response into its numeric status code and body text.
fn parse_http_response(raw: &str) -> R<(u16, &str)> {
    let (head, body) = if let Some(split) = raw.find("\r\n\r\n") {
        (&raw[..split], &raw[split + 4..])
    } else if let Some(split) = raw.find("\n\n") {
        (&raw[..split], &raw[split + 2..])
    } else {
        return Err("Malformed HTTP response from renderer: missing header separator".into());
    };
    let status_line = head
        .lines()
        .next()
        .ok_or_else(|| "Malformed HTTP response from renderer: empty status line".to_owned())?;
    let mut parts = status_line.split_whitespace();
    let version = parts.next().unwrap_or_default();
    if !version.to_ascii_uppercase().starts_with("HTTP/") {
        return Err(format!(
            "Malformed HTTP response from renderer: unexpected status line {status_line:?}"
        ));
    }
    let status: u16 = parts
        .next()
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| {
            format!("Malformed HTTP response from renderer: invalid status code in {status_line:?}")
        })?;
    Ok((status, body))
}

/// Validate an HTTP SOAP response: reject non-2xx HTTP statuses and any SOAP
/// Fault / UPnPError envelope, returning the parsed action arguments only on
/// genuine success.
fn check_soap_response(action: &str, raw_response: &str) -> R<Value> {
    let (status, body) = parse_http_response(raw_response)?;
    let has_fault = soap_find(body, "Fault").is_some()
        || soap_find(body, "UPnPError").is_some()
        || soap_find(body, "faultcode").is_some()
        || soap_find(body, "faultstring").is_some();
    if !(200..300).contains(&status) || has_fault {
        let error_code = soap_find(body, "errorCode").unwrap_or_default();
        let error_desc = soap_find(body, "errorDescription").unwrap_or_default();
        let fault_string = soap_find(body, "faultstring").unwrap_or_default();
        let detail = if !error_code.is_empty() && !error_desc.is_empty() {
            format!("UPnP error {error_code}: {error_desc}")
        } else if !error_code.is_empty() {
            format!("UPnP error {error_code}")
        } else if !error_desc.is_empty() {
            error_desc
        } else if !fault_string.is_empty() {
            fault_string
        } else {
            format!("HTTP {status}")
        };
        return Err(format!(
            "Renderer rejected {action} (HTTP {status}: {detail})"
        ));
    }
    Ok(parse_soap_response(body, action))
}

/// POST a SOAP envelope to a control URL and return the response body.
///
/// `soap_action` is the `serviceType#actionName` value the UPnP control
/// protocol requires in the `SOAPACTION` header. Read and write timeouts come
/// from the runtime DLNA configuration.
fn http_post(url: &str, soap_action: &str, envelope: &str) -> R<String> {
    let config = DlnaConfig::load().unwrap_or_default();
    let (host, port, path) = parse_url(url)?;
    let stream = TcpStream::connect((host.as_str(), port))
        .map_err(|e| format!("Cannot reach {url}: {e}"))?;
    let _ = stream.set_read_timeout(config.read_timeout);
    let _ = stream.set_write_timeout(config.write_timeout);
    let mut writer = std::io::BufWriter::new(stream.try_clone().map_err(|e| e.to_string())?);
    write!(
        writer,
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: text/xml; charset=\"utf-8\"\r\nContent-Length: {}\r\nSOAPACTION: \"{soap_action}\"\r\nConnection: close\r\n\r\n{envelope}",
        envelope.len()
    )
    .map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())?;
    let mut reader = std::io::BufReader::new(stream);
    let mut response = String::new();
    reader.read_to_string(&mut response).map_err(|e| e.to_string())?;
    Ok(response)
}

/// Split a URL into its host, port and path.
fn parse_url(url: &str) -> R<(String, u16, String)> {
    let without_scheme = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .unwrap_or(url);
    let (authority, path) = match without_scheme.split_once('/') {
        Some((authority, path)) => (authority, format!("/{path}")),
        None => (without_scheme, "/".to_owned()),
    };
    let (host, port) = match authority.split_once(':') {
        Some((host, port)) => (host.to_owned(), port.parse().unwrap_or(80)),
        None => (authority.to_owned(), 80),
    };
    Ok((host, port, path))
}

/// Parse the arguments of a SOAP response into a JSON object.
fn parse_soap_response(response: &str, _action: &str) -> Value {
    let mut arguments = Map::new();
    // Find the response body regardless of namespace prefix (`<s:Body>`,
    // `<SOAP-ENV:Body>`, or `<Body>`).
    if let Some(body_start) = response.find("Body>") {
        let after = &response[body_start + 5..];
        let body_end = after
            .find("Body>")
            .and_then(|pos| after[..pos].rfind("</"))
            .unwrap_or(after.len());
        let body = &after[..body_end];
        let mut index = 0usize;
        while let Some(open) = body[index..].find('<') {
            let start = index + open + 1;
            if body[start..].starts_with('/') || body[start..].starts_with('?') {
                index = start;
                continue;
            }
            let mut end = start;
            while end < body.len() && body.as_bytes()[end] != b'>' && body.as_bytes()[end] != b' ' {
                end += 1;
            }
            let tag: String = body[start..end].chars().collect();
            let local = tag.rsplit(':').next().unwrap_or(&tag).to_owned();
            // Advance to the end of the opening tag.
            let Some(gt_rel) = body[end..].find('>') else {
                break;
            };
            let gt = end + gt_rel;
            // Skip the response wrapper element and self-closing tags.
            if local.ends_with("Response") || (gt > start && body.as_bytes()[gt - 1] == b'/') {
                index = gt + 1;
                continue;
            }
            // Read the element text.
            let cursor = gt + 1;
            if let Some(close) = body[cursor..].find("</") {
                let text = &body[cursor..cursor + close];
                let after_close = body[cursor + close..]
                    .find('>')
                    .map(|p| cursor + close + p + 1)
                    .unwrap_or(body.len());
                arguments.insert(local, Value::String(unescape_xml(text)));
                index = after_close;
            } else {
                index = gt + 1;
            }
        }
    }
    Value::Object(arguments)
}

/// Discover the UPnP renderers on the local network. Every search target
/// goes out first; the responses are then collected until the deadline, so
/// one slow device cannot hide the others. A device already in the registry
/// is replaced by its fresh description. SSDP send failures are surfaced
/// truthfully rather than silently ignored.
pub fn discover_renderers(timeout: Duration) -> R<Vec<RendererInfo>> {
    discover_renderers_to(timeout, SSDP_MULTICAST)
}

/// Discover UPnP renderers by sending M-SEARCH datagrams to `multicast_target`.
fn discover_renderers_to(timeout: Duration, multicast_target: &str) -> R<Vec<RendererInfo>> {
    let config = DlnaConfig::load().unwrap_or_default();
    let socket = UdpSocket::bind("0.0.0.0:0").map_err(|e| format!("SSDP bind failed: {e}"))?;
    let poll_timeout = config.ssdp_read_timeout.min(timeout).max(Duration::from_millis(1));
    socket
        .set_read_timeout(Some(poll_timeout))
        .map_err(|e| format!("SSDP read timeout setup failed: {e}"))?;
    let targets = [
        MEDIA_RENDERER_TYPE,
        AV_TRANSPORT_TYPE,
        "upnp:rootdevice",
        "ssdp:all",
    ];
    let mut send_errors = Vec::new();
    for target in targets {
        let message = format!(
            "M-SEARCH * HTTP/1.1\r\nHOST: {SSDP_MULTICAST}\r\nMAN: \"ssdp:discover\"\r\nMX: 2\r\nST: {target}\r\n\r\n",
        );
        if let Err(error) = socket.send_to(message.as_bytes(), multicast_target) {
            send_errors.push(format!("{target} -> {multicast_target}: {error}"));
        }
    }
    if !send_errors.is_empty() {
        return Err(format!(
            "SSDP M-SEARCH send failed: {}",
            send_errors.join("; ")
        ));
    }
    let deadline = Instant::now() + timeout;
    let mut seen_locations: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut buffer = try_alloc_zeroed(config.request_chunk_bytes.max(4096))
        .map_err(|_| "Cannot allocate SSDP discovery receive buffer".to_owned())?;
    while Instant::now() < deadline {
        match socket.recv_from(&mut buffer) {
            Ok((size, _from)) => {
                let text = String::from_utf8_lossy(&buffer[..size]).to_string();
                if text.to_ascii_uppercase().starts_with("NOTIFY") {
                    // A notification is not a discovery response.
                    continue;
                }
                let Some(location) = find_header(&text, "LOCATION") else {
                    continue;
                };
                // One fetch per device description, however many targets it
                // answered. Collect all locations before fetching so a slow
                // device cannot starve other M-SEARCH responses.
                seen_locations.insert(location);
            }
            Err(_) => continue,
        }
    }
    // Fetch discovered device descriptions concurrently across threads with a
    // per-probe timeout bounded by the discovery budget and runtime timeout
    // settings, so one unreachable peer on the LAN never blocks others.
    let probe_read = match config.read_timeout {
        Some(configured) => Some(configured.min(timeout)),
        None => Some(timeout),
    };
    let probe_write = match config.write_timeout {
        Some(configured) => Some(configured.min(timeout)),
        None => Some(timeout),
    };
    let mut found: BTreeMap<String, RendererInfo> = BTreeMap::new();
    let locations: Vec<String> = seen_locations.into_iter().collect();
    let fetched: Vec<Option<RendererInfo>> = thread::scope(|scope| {
        let handles: Vec<_> = locations
            .iter()
            .map(|location| {
                scope.spawn(move || {
                    let response =
                        http_get_full_with_timeouts(location, probe_read, probe_write).ok()?;
                    let description = match response.find("\r\n\r\n") {
                        Some(body_start) => &response[body_start + 4..],
                        None => response.as_str(),
                    };
                    parse_renderer_description(description, location)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().ok().flatten())
            .collect()
    });
    for renderer in fetched.into_iter().flatten() {
        found.insert(renderer.udn.clone(), renderer);
    }
    let mut discovered: Vec<RendererInfo> = found.into_values().collect();
    discovered.sort_by(|a, b| a.friendly_name.cmp(&b.friendly_name));
    // Merge into the registry and persist it for the other processes.
    if let Ok(mut registry) = renderers().lock() {
        for renderer in &discovered {
            if let Some(existing) = registry.iter_mut().find(|r| r.udn == renderer.udn) {
                *existing = renderer.clone();
            } else {
                registry.push(renderer.clone());
            }
        }
        save_renderers(&registry);
    }
    Ok(discovered)
}

/// Find the value of an HTTP header in a datagram or response.
fn find_header(text: &str, name: &str) -> Option<String> {
    for line in text.lines() {
        if let Some((key, value)) = line.split_once(':') {
            if key.trim().eq_ignore_ascii_case(name) {
                let value = value.trim().to_owned();
                if !value.is_empty() {
                    return Some(value);
                }
            }
        }
    }
    None
}

/// GET a URL and return the complete response, header section included.
fn http_get_full(url: &str, timeout: Duration) -> R<String> {
    http_get_full_with_timeouts(url, Some(timeout), Some(timeout))
}

fn http_get_full_with_timeouts(
    url: &str,
    read_timeout: Option<Duration>,
    write_timeout: Option<Duration>,
) -> R<String> {
    use std::net::ToSocketAddrs;
    let (host, port, path) = parse_url(url)?;
    let stream = if let Some(connect_timeout) = read_timeout.or(write_timeout) {
        let addr = (host.as_str(), port)
            .to_socket_addrs()
            .map_err(|e| format!("Cannot resolve {url}: {e}"))?
            .next()
            .ok_or_else(|| format!("Cannot resolve {url}: no addresses"))?;
        TcpStream::connect_timeout(&addr, connect_timeout)
            .map_err(|e| format!("Cannot reach {url}: {e}"))?
    } else {
        TcpStream::connect((host.as_str(), port))
            .map_err(|e| format!("Cannot reach {url}: {e}"))?
    };
    let _ = stream.set_read_timeout(read_timeout);
    let _ = stream.set_write_timeout(write_timeout);
    let mut writer = std::io::BufWriter::new(stream.try_clone().map_err(|e| e.to_string())?);
    write!(
        writer,
        "GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n"
    )
    .map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())?;
    let mut reader = std::io::BufReader::new(stream);
    let mut response = String::new();
    reader.read_to_string(&mut response).map_err(|e| e.to_string())?;
    Ok(response)
}

/// Parse a renderer device description into a RendererInfo.
fn parse_renderer_description(description: &str, location: &str) -> Option<RendererInfo> {
    let udn = soap_find(description, "UDN")?;
    let friendly_name = soap_find(description, "friendlyName")
        .unwrap_or_else(|| "Renderer".into());
    let manufacturer = soap_find(description, "manufacturer").unwrap_or_default();
    let model_name = soap_find(description, "modelName").unwrap_or_default();
    let (base_host, base_port, _) = parse_url(location).ok()?;
    let base = format!("http://{}:{}", base_host, base_port);
    // Find the AVTransport and RenderingControl control URLs.
    let av_transport_control = find_control_url(description, AV_TRANSPORT_TYPE, &base)?;
    let rendering_control = find_control_url(description, RENDERING_CONTROL_TYPE, &base)
        .unwrap_or_else(|| av_transport_control.clone());
    let sink_protocols = find_all_text(description, "Sink")
        .into_iter()
        .flat_map(|sink| sink.split(',').map(|s| s.trim().to_owned()).collect::<Vec<_>>())
        .collect();
    Some(RendererInfo {
        udn,
        friendly_name,
        manufacturer,
        model_name,
        description_url: location.to_owned(),
        av_transport_control,
        rendering_control,
        sink_protocols,
    })
}

/// Find the control URL of the service element whose serviceType matches.
/// The scan reads the declared serviceType values in order, so a type named
/// inside another element cannot misdirect the lookup.
fn find_control_url(description: &str, service_type: &str, base: &str) -> Option<String> {
    let mut cursor = 0usize;
    while cursor < description.len() {
        let offset = description[cursor..].find("serviceType>")?;
        let value_start = cursor + offset + "serviceType>".len();
        let Some(value_end) = description[value_start..].find('<') else {
            return None;
        };
        let declared = description[value_start..value_start + value_end].trim();
        if declared.eq_ignore_ascii_case(service_type) {
            // The controlURL is the next sibling element of the same service.
            let window = &description[value_start..];
            let control_offset = window.find("<controlURL>")?;
            let after = &window[control_offset + "<controlURL>".len()..];
            let control_end = after.find('<')?;
            let control = after[..control_end].trim();
            if control.is_empty() {
                return None;
            }
            return Some(if control.starts_with("http://") || control.starts_with("https://") {
                control.to_owned()
            } else {
                format!("{base}{control}")
            });
        }
        cursor = value_start;
    }
    None
}

/// Find every element with the given local name.
fn find_all_text(description: &str, local_name: &str) -> Vec<String> {
    let mut results = Vec::new();
    let mut index = 0usize;
    while let Some(open) = description[index..].find('<') {
        let start = index + open + 1;
        if description[start..].starts_with('/') || description[start..].starts_with('?') {
            index = start;
            continue;
        }
        let mut end = start;
        while end < description.len()
            && description.as_bytes()[end] != b'>'
            && description.as_bytes()[end] != b' '
        {
            end += 1;
        }
        let tag: String = description[start..end].chars().collect();
        let local = tag.rsplit(':').next().unwrap_or(&tag).to_owned();
        if local == local_name {
            let mut cursor = end + 1;
            if let Some(close) = description[cursor..].find("</") {
                results.push(unescape_xml(&description[cursor..cursor + close]));
                cursor += close + local.len() + 3;
                index = cursor;
                continue;
            }
        }
        index = end + 1;
    }
    results
}

// ---------------------------------------------------------------------------
// Server lifecycle
// ---------------------------------------------------------------------------

/// Shared stop signal for a running media server: lock-free reads for loops
/// plus a condition variable so a CLI process can wait for stop without
/// holding the global server mutex.
struct StopSignal {
    stopped: AtomicBool,
    lock: Mutex<bool>,
    notify: Condvar,
}

impl StopSignal {
    fn new() -> Self {
        Self {
            stopped: AtomicBool::new(false),
            lock: Mutex::new(false),
            notify: Condvar::new(),
        }
    }

    fn trigger(&self) {
        self.stopped.store(true, Ordering::Release);
        let mut flag = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        *flag = true;
        self.notify.notify_all();
    }

    fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    fn wait(&self) {
        let mut flag = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while !*flag {
            flag = self.notify.wait(flag).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Configuration for SSDP multicast group setup, read timeout, and alive target.
#[derive(Clone, Debug)]
struct SsdpEndpoint {
    multicast_addr: std::net::Ipv4Addr,
    multicast_interface: std::net::Ipv4Addr,
    notify_target: String,
    read_timeout: Duration,
}

impl SsdpEndpoint {
    fn from_config(config: &DlnaConfig) -> Self {
        Self {
            multicast_addr: std::net::Ipv4Addr::new(239, 255, 255, 250),
            multicast_interface: std::net::Ipv4Addr::UNSPECIFIED,
            notify_target: SSDP_MULTICAST.to_owned(),
            read_timeout: config.ssdp_read_timeout,
        }
    }
}

/// Truthful runtime state of the SSDP discovery responder.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SsdpState {
    /// `"running"` when bound, multicast reception is active, read timeout is
    /// configured, and no sends have failed; `"degraded"` when multicast
    /// reception is active but one or more SSDP sends failed; `"failed"` when
    /// bind, multicast setup, read timeout, or thread spawn failed.
    status: &'static str,
    /// Whether the UDP socket is actively bound and owned by the responder.
    bound: bool,
    /// Whether `join_multicast_v4` succeeded on the bound socket.
    multicast_joined: bool,
    /// Whether multicast discovery reception is genuinely available.
    discovery_available: bool,
    /// The actual bound UDP port when active, or the configured port on failure.
    port: u16,
    /// The OS error when binding, multicast setup, timeout setup, or sending failed.
    error: Option<String>,
    /// Number of SSDP datagram send failures observed.
    send_failures: u64,
    /// The most recent SSDP datagram send error, if any.
    last_send_error: Option<String>,
}

impl SsdpState {
    fn running(port: u16) -> Self {
        Self {
            status: "running",
            bound: true,
            multicast_joined: true,
            discovery_available: true,
            port,
            error: None,
            send_failures: 0,
            last_send_error: None,
        }
    }

    fn failed(port: u16, error: String) -> Self {
        Self {
            status: "failed",
            bound: false,
            multicast_joined: false,
            discovery_available: false,
            port,
            error: Some(error),
            send_failures: 0,
            last_send_error: None,
        }
    }

    fn record_send_failure(&mut self, error: String) {
        self.send_failures = self.send_failures.saturating_add(1);
        self.last_send_error = Some(error.clone());
        self.error = Some(error);
        if self.status == "running" {
            self.status = "degraded";
        }
    }

    fn is_degraded(&self) -> bool {
        !self.discovery_available || self.send_failures > 0 || self.error.is_some()
    }
}

/// Snapshot the shared SSDP state without panicking on lock poisoning.
fn snapshot_ssdp(ssdp: &Mutex<SsdpState>) -> SsdpState {
    ssdp.lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Bind and configure the SSDP UDP socket synchronously. Neither
/// `set_multicast_loop_v4`, `join_multicast_v4`, nor `set_read_timeout` errors
/// are discarded; discovery is never marked available unless multicast
/// reception and read timeout configuration actually succeeded.
fn setup_ssdp_socket(
    ssdp_port: u16,
    endpoint: &SsdpEndpoint,
) -> Result<(UdpSocket, u16), SsdpState> {
    let socket = UdpSocket::bind(("0.0.0.0", ssdp_port)).map_err(|error| {
        SsdpState::failed(
            ssdp_port,
            format!("Cannot bind SSDP UDP port {ssdp_port}: {error}"),
        )
    })?;
    let bound_ssdp_port = socket
        .local_addr()
        .map(|addr| addr.port())
        .unwrap_or(ssdp_port);
    if let Err(error) = socket.set_multicast_loop_v4(true) {
        return Err(SsdpState::failed(
            bound_ssdp_port,
            format!("Cannot enable SSDP multicast loopback on UDP port {bound_ssdp_port}: {error}"),
        ));
    }
    if let Err(error) =
        socket.join_multicast_v4(&endpoint.multicast_addr, &endpoint.multicast_interface)
    {
        return Err(SsdpState::failed(
            bound_ssdp_port,
            format!(
                "Cannot join SSDP multicast group {} on UDP port {bound_ssdp_port}: {error}",
                endpoint.multicast_addr
            ),
        ));
    }
    if let Err(error) = socket.set_read_timeout(Some(endpoint.read_timeout)) {
        return Err(SsdpState::failed(
            bound_ssdp_port,
            format!("Cannot set SSDP read timeout on UDP port {bound_ssdp_port}: {error}"),
        ));
    }
    Ok((socket, bound_ssdp_port))
}

/// Send one SSDP datagram and record any OS send failure in `ssdp_state`.
fn send_ssdp_datagram(
    socket: &UdpSocket,
    payload: &[u8],
    target: &str,
    context: &str,
    ssdp_state: &Mutex<SsdpState>,
) -> bool {
    match socket.send_to(payload, target) {
        Ok(_) => true,
        Err(error) => {
            let mut guard = ssdp_state.lock().unwrap_or_else(|e| e.into_inner());
            guard.record_send_failure(format!("{context} to {target} failed: {error}"));
            false
        }
    }
}

/// Broadcast all UPnP alive notifications to `notify_target`, recording any
/// send failures in `ssdp_state` rather than discarding them.
fn send_ssdp_notifications(
    socket: &UdpSocket,
    notify_target: &str,
    base_url: &str,
    udn: &str,
    ssdp_state: &Mutex<SsdpState>,
) {
    for notify in ssdp_notifications(base_url, udn) {
        send_ssdp_datagram(
            socket,
            notify.as_bytes(),
            notify_target,
            "SSDP alive send",
            ssdp_state,
        );
    }
}

/// The state of a running media server.
struct RunningServer {
    /// The configuration the server runs with.
    config: DlnaConfig,
    /// The unique device name.
    udn: String,
    /// The base URL the device is reachable at.
    base_url: String,
    /// The port the HTTP listener actually bound.
    http_port: u16,
    /// Live truthful SSDP discovery state (bind, multicast, timeout, and send status).
    ssdp: Arc<Mutex<SsdpState>>,
    /// The scanned library.
    library: Arc<Library>,
    /// Shared ConnectionManager state across HTTP connection workers.
    connection_manager: Arc<Mutex<ConnectionManagerState>>,
    /// Set to stop the HTTP listener and the SSDP responder.
    stop: Arc<StopSignal>,
    /// Live connection accounting under the active resource budget.
    connections: Arc<ConnectionCounter>,
    /// The HTTP listener thread.
    http_handle: Option<thread::JoinHandle<()>>,
    /// The SSDP responder thread (absent when SSDP setup failed).
    ssdp_handle: Option<thread::JoinHandle<()>>,
}

impl RunningServer {
    /// Signal stop, wake the SSDP socket when bound, and join worker threads.
    /// Callers must never hold the global `SERVER` mutex while calling this.
    fn shutdown_and_join(&mut self) {
        self.stop.trigger();
        let ssdp = snapshot_ssdp(&self.ssdp);
        if ssdp.bound {
            wake_ssdp(ssdp.port);
        }
        if let Some(handle) = self.http_handle.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.ssdp_handle.take() {
            let _ = handle.join();
        }
    }
}

/// Wake a blocking SSDP receiver on loopback so it observes the stop flag
/// immediately.
fn wake_ssdp(ssdp_port: u16) {
    if ssdp_port == 0 {
        return;
    }
    if let Ok(socket) = UdpSocket::bind("0.0.0.0:0") {
        let _ = socket.send_to(b"stop", format!("127.0.0.1:{ssdp_port}"));
    }
}

/// The running server registry.
static SERVER: OnceLock<Mutex<Option<RunningServer>>> = OnceLock::new();

/// The running server registry.
fn server() -> &'static Mutex<Option<RunningServer>> {
    SERVER.get_or_init(|| Mutex::new(None))
}

/// Whether `udn` has the UPnP UUID UDN shape `uuid:8-4-4-4-12` (hex digits).
pub fn is_valid_udn(udn: &str) -> bool {
    let Some(uuid) = udn.strip_prefix("uuid:") else {
        return false;
    };
    let bytes = uuid.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (index, byte) in bytes.iter().enumerate() {
        if matches!(index, 8 | 13 | 18 | 23) {
            if *byte != b'-' {
                return false;
            }
        } else if !byte.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

/// Format 16 bytes as a valid RFC 4122 version-4 UUID UDN (`uuid:8-4-4-4-12`).
fn format_uuid_v4(mut bytes: [u8; 16]) -> String {
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    format!(
        "uuid:{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15],
    )
}

/// Generate or load the stable unique device name in `home`. If an existing
/// saved file holds a malformed UDN (such as an older non-UUID grouping), a
/// valid RFC 4122 UUID UDN is generated and persisted in its place.
fn device_udn_in(home: &Path) -> String {
    let path = home.join("dlna-udn.txt");
    if let Ok(saved) = std::fs::read_to_string(&path) {
        let saved = saved.trim();
        if is_valid_udn(saved) {
            return saved.to_ascii_lowercase();
        }
    }
    let mut bytes = [0u8; 16];
    if getrandom::fill(&mut bytes).is_err() {
        let mut hasher = Sha256::new();
        hasher.update(std::process::id().to_le_bytes());
        if let Ok(now) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            hasher.update(now.as_nanos().to_le_bytes());
        }
        bytes.copy_from_slice(&hasher.finalize()[..16]);
    }
    let udn = format_uuid_v4(bytes);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(&path, &udn);
    udn
}

/// Generate the stable unique device name for the server. The first start
/// saves it to disk, so a restart keeps the same identity and control
/// points keep their subscriptions.
fn device_udn() -> String {
    device_udn_in(&crate::queue::home())
}

/// The local IPv4 address the server is reachable at.
fn local_address() -> String {
    if let Some(ip) = crate::net::overlay() {
        return ip.to_string();
    }
    // Fall back to the address an outbound socket would use.
    if let Ok(socket) = UdpSocket::bind("0.0.0.0:0") {
        if socket.connect("239.255.255.250:1900").is_ok() {
            if let Ok(address) = socket.local_addr() {
                return address.ip().to_string();
            }
        }
    }
    "127.0.0.1".to_owned()
}

/// Build the truthful status JSON for a running media server, including any
/// scoped SSDP discovery setup or send failure.
fn server_status_json(
    config: &DlnaConfig,
    udn: &str,
    base_url: &str,
    http_port: u16,
    ssdp: &SsdpState,
    library: &Library,
    connections: Option<&ConnectionCounter>,
    include_renderer_count: bool,
) -> Value {
    let degraded = ssdp.is_degraded();
    let warnings: Vec<&str> = ssdp.error.as_deref().into_iter().collect();
    let mut status = json!({
        "status": if degraded { "degraded" } else { "running" },
        "degraded": degraded,
        "http_status": "running",
        "ssdp_status": ssdp.status,
        "ssdp_bound": ssdp.bound,
        "ssdp_multicast_joined": ssdp.multicast_joined,
        "ssdp_error": ssdp.error,
        "ssdp_send_failures": ssdp.send_failures,
        "ssdp_last_send_error": ssdp.last_send_error,
        "discovery_available": ssdp.discovery_available,
        "warnings": warnings,
        "server_name": config.server_name,
        "udn": udn,
        "base_url": base_url,
        "http_port": http_port,
        "ssdp_port": ssdp.port,
        "library_root": config.library_root.display().to_string(),
        "object_count": library.objects.len(),
        "transcode_enabled": config.transcode_enabled,
    });
    if include_renderer_count {
        status["renderer_count"] = json!(renderers().lock().map(|r| r.len()).unwrap_or(0));
    }
    merge_budget(&mut status, budget_report(config, connections));
    status
}

/// Build the truthful `already_running` JSON, preserving any scoped SSDP failure.
fn already_running_json(running: &RunningServer) -> Value {
    let ssdp = snapshot_ssdp(&running.ssdp);
    let degraded = ssdp.is_degraded();
    let warnings: Vec<&str> = ssdp.error.as_deref().into_iter().collect();
    json!({
        "status": "already_running",
        "degraded": degraded,
        "http_status": "running",
        "ssdp_status": ssdp.status,
        "ssdp_bound": ssdp.bound,
        "ssdp_multicast_joined": ssdp.multicast_joined,
        "ssdp_error": ssdp.error,
        "ssdp_send_failures": ssdp.send_failures,
        "ssdp_last_send_error": ssdp.last_send_error,
        "discovery_available": ssdp.discovery_available,
        "warnings": warnings,
        "server_name": running.config.server_name,
        "udn": running.udn,
        "base_url": running.base_url,
        "http_port": running.http_port,
        "ssdp_port": ssdp.port,
    })
}

/// Start the media server: bind the HTTP listener and the SSDP responder,
/// scan the library, and advertise the device. If SSDP binding, multicast
/// setup, read-timeout setup, or alive announcement fails, the failure stays
/// scoped to discovery: HTTP media serving still starts, and the returned
/// status reports `degraded` with the exact SSDP error.
pub fn start_server(override_config: Option<DlnaConfig>) -> R<Value> {
    start_server_with_ssdp(override_config, None)
}

fn start_server_with_ssdp(
    override_config: Option<DlnaConfig>,
    override_endpoint: Option<SsdpEndpoint>,
) -> R<Value> {
    let stale = {
        let mut guard = server().lock().map_err(|e| e.to_string())?;
        if let Some(running) = guard.as_ref() {
            if running.stop.is_stopped() {
                guard.take()
            } else {
                return Ok(already_running_json(running));
            }
        } else {
            None
        }
    };
    if let Some(mut stale) = stale {
        stale.shutdown_and_join();
    }

    let config = match override_config {
        Some(config) => config,
        None => DlnaConfig::load()?,
    };
    let endpoint = override_endpoint.unwrap_or_else(|| SsdpEndpoint::from_config(&config));
    let library = Arc::new(scan_library(&config.library_root)?);
    let udn = device_udn();
    let address = local_address();
    let http_port = config.http_port;
    let ssdp_port = config.ssdp_port;

    // Bind the HTTP listener so a port conflict is reported before the threads
    // start, and derive base_url from the actually bound port.
    let listener = TcpListener::bind(("0.0.0.0", http_port))
        .map_err(|e| format!("Cannot bind the media port {http_port}: {e}"))?;
    let bound_port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let base_url = format!("http://{address}:{bound_port}");

    let stop = Arc::new(StopSignal::new());
    let connections = Arc::new(ConnectionCounter::default());
    let connection_manager = Arc::new(Mutex::new(ConnectionManagerState::default()));

    // Bind and configure the SSDP UDP socket synchronously (bind + multicast
    // loop + multicast group join + read timeout + initial alive notifications)
    // so any setup or send failure is surfaced truthfully in start results,
    // status, CLI, RPC, and GUI while staying scoped to discovery (HTTP media
    // serving still starts).
    let (ssdp, ssdp_handle) = match setup_ssdp_socket(ssdp_port, &endpoint) {
        Ok((socket, bound_ssdp_port)) => {
            let ssdp_state = Arc::new(Mutex::new(SsdpState::running(bound_ssdp_port)));
            send_ssdp_notifications(
                &socket,
                &endpoint.notify_target,
                &base_url,
                &udn,
                &ssdp_state,
            );
            let ssdp_config = config.clone();
            let ssdp_base_url = base_url.clone();
            let ssdp_udn = udn.clone();
            let ssdp_target = endpoint.notify_target.clone();
            let ssdp_state_thread = Arc::clone(&ssdp_state);
            let stop_ssdp_thread = Arc::clone(&stop);
            match thread::Builder::new()
                .name("dlna-ssdp".into())
                .spawn(move || {
                    ssdp_responder_loop(
                        socket,
                        &ssdp_config,
                        &ssdp_base_url,
                        &ssdp_udn,
                        &ssdp_target,
                        &ssdp_state_thread,
                        &stop_ssdp_thread,
                    );
                }) {
                Ok(handle) => (ssdp_state, Some(handle)),
                Err(error) => (
                    Arc::new(Mutex::new(SsdpState::failed(
                        bound_ssdp_port,
                        format!(
                            "Cannot start SSDP responder on UDP port {bound_ssdp_port}: {error}"
                        ),
                    ))),
                    None,
                ),
            }
        }
        Err(failed_state) => (Arc::new(Mutex::new(failed_state)), None),
    };

    let connections_thread = Arc::clone(&connections);
    let connection_manager_thread = Arc::clone(&connection_manager);
    let library_thread = Arc::clone(&library);
    let config_thread = config.clone();
    let base_url_thread = base_url.clone();
    let udn_thread = udn.clone();
    let ssdp_http_thread = Arc::clone(&ssdp);
    let stop_http_thread = Arc::clone(&stop);
    let http_handle = match thread::Builder::new()
        .name("dlna-http".into())
        .spawn(move || {
            http_listener_loop(
                listener,
                &config_thread,
                &library_thread,
                &base_url_thread,
                &udn_thread,
                bound_port,
                ssdp_http_thread,
                connection_manager_thread,
                stop_http_thread,
                connections_thread,
            );
        }) {
        Ok(handle) => handle,
        Err(error) => {
            stop.trigger();
            let snap = snapshot_ssdp(&ssdp);
            if snap.bound {
                wake_ssdp(snap.port);
            }
            if let Some(handle) = ssdp_handle {
                let _ = handle.join();
            }
            return Err(error.to_string());
        }
    };

    let ssdp_snapshot = snapshot_ssdp(&ssdp);
    let mut status = server_status_json(
        &config,
        &udn,
        &base_url,
        bound_port,
        &ssdp_snapshot,
        &library,
        Some(&connections),
        false,
    );
    status["managed_connection_ids"] = json!(connection_manager
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .connection_ids());
    let mut new_server = RunningServer {
        config,
        udn,
        base_url,
        http_port: bound_port,
        ssdp,
        library,
        connection_manager,
        stop,
        connections,
        http_handle: Some(http_handle),
        ssdp_handle,
    };
    let mut guard = server().lock().map_err(|e| e.to_string())?;
    if let Some(existing) = guard.as_ref().filter(|r| !r.stop.is_stopped()) {
        let already = already_running_json(existing);
        drop(guard);
        new_server.shutdown_and_join();
        return Ok(already);
    }
    *guard = Some(new_server);
    Ok(status)
}

/// Wait until the server running in this process stops, then join its threads.
/// Never holds the global `SERVER` mutex while waiting or joining, so
/// same-process `stop_server`, `server_status`, and HTTP `/stop` all succeed
/// without deadlocking.
pub fn wait_for_stop() {
    let stop = {
        let guard = server().lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map(|running| Arc::clone(&running.stop))
    };
    if let Some(stop) = stop {
        stop.wait();
    }
    let running = {
        let mut guard = server().lock().unwrap_or_else(|e| e.into_inner());
        guard.take()
    };
    if let Some(mut running) = running {
        running.shutdown_and_join();
    }
}

/// Stop the media server and join its threads. When this process holds no
/// server, the configured port is asked to stop its own, so a stop from any
/// process reaches the server that is running.
pub fn stop_server() -> R<Value> {
    let running = {
        let mut guard = server().lock().map_err(|e| e.to_string())?;
        guard.take()
    };
    if let Some(mut running) = running {
        running.shutdown_and_join();
        return Ok(json!({"status": "stopped"}));
    }
    let port = DlnaConfig::load()
        .map(|config| config.http_port)
        .unwrap_or(DEFAULT_HTTP_PORT);
    match http_get_full(&format!("http://127.0.0.1:{port}/stop"), Duration::from_secs(2)) {
        Ok(response) if response.starts_with("HTTP/1.1 200") => {
            Ok(json!({"status": "stopped"}))
        }
        Ok(_) => Ok(json!({"status": "not_running"})),
        Err(_) => Ok(json!({"status": "not_running"})),
    }
}

/// The status of the running server, or a probe of the configured port that
/// reports a server running in another process (including any scoped SSDP
/// discovery failure).
pub fn server_status() -> Value {
    let stale = {
        let mut guard = server().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(running) = guard.as_ref() {
            if !running.stop.is_stopped() {
                let ssdp = snapshot_ssdp(&running.ssdp);
                let mut status = server_status_json(
                    &running.config,
                    &running.udn,
                    &running.base_url,
                    running.http_port,
                    &ssdp,
                    &running.library,
                    Some(&running.connections),
                    true,
                );
                status["managed_connection_ids"] = json!(running
                    .connection_manager
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .connection_ids());
                return status;
            }
            guard.take()
        } else {
            None
        }
    };
    if let Some(mut stale) = stale {
        stale.shutdown_and_join();
    }
    // No server in this process: probe the configured port so the status
    // reports a server running in another process along with its true SSDP
    // readiness state.
    let port = DlnaConfig::load()
        .map(|config| config.http_port)
        .unwrap_or(DEFAULT_HTTP_PORT);
    if let Ok(response) = http_get_full(
        &format!("http://127.0.0.1:{port}/status"),
        Duration::from_secs(1),
    ) {
        if response.starts_with("HTTP/1.1 200") {
            if let Some((_, body)) = response.split_once("\r\n\r\n") {
                if let Ok(mut parsed) = serde_json::from_str::<Value>(body) {
                    if parsed.is_object() {
                        let degraded = parsed["degraded"].as_bool().unwrap_or(false)
                            || matches!(
                                parsed["ssdp_status"].as_str(),
                                Some("failed" | "degraded")
                            )
                            || parsed["status"].as_str() == Some("degraded");
                        parsed["status"] = json!(if degraded {
                            "degraded_elsewhere"
                        } else {
                            "running_elsewhere"
                        });
                        return parsed;
                    }
                }
            }
        }
    }
    match http_get_full(&format!("http://127.0.0.1:{port}/description.xml"), Duration::from_secs(1))
    {
        Ok(response) if response.starts_with("HTTP/1.1 200") => json!({
            "status": "running_elsewhere",
            "http_status": "running",
            "ssdp_status": "unknown",
            "base_url": format!("http://127.0.0.1:{port}"),
            "http_port": port,
        }),
        _ => json!({"status": "stopped"}),
    }
}

/// Copy the resource budget fields into a status object.
fn merge_budget(status: &mut Value, budget: Value) {
    if let (Some(target), Value::Object(fields)) = (status.as_object_mut(), budget) {
        target.extend(fields);
    }
}

/// The HTTP listener loop: accept connections and serve each admitted one
/// on its own worker. Admission follows the active R16 resource budget:
/// Standard and Performance bound the concurrent workers and their memory
/// by measurement, and YOLO lifts both caps.
#[allow(clippy::too_many_arguments)]
fn http_listener_loop(
    listener: TcpListener,
    config: &DlnaConfig,
    library: &Library,
    base_url: &str,
    udn: &str,
    http_port: u16,
    ssdp: Arc<Mutex<SsdpState>>,
    connection_manager: Arc<Mutex<ConnectionManagerState>>,
    stop: Arc<StopSignal>,
    connections: Arc<ConnectionCounter>,
) {
    // Non-blocking accepts let the loop observe the stop flag on its own.
    if listener.set_nonblocking(true).is_err() {
        return;
    }
    loop {
        if stop.is_stopped() {
            break;
        }
        match listener.accept() {
            Ok((stream, _address)) => {
                let slot = match admit_connection(config, &connections) {
                    Ok(slot) => slot,
                    Err(reason) => {
                        connections.refused.fetch_add(1, Ordering::AcqRel);
                        refuse_connection(stream, &reason, config);
                        continue;
                    }
                };
                let refusal_stream = stream.try_clone().ok();
                let config_worker = config.clone();
                let library = library.clone();
                let base_url = base_url.to_owned();
                let udn = udn.to_owned();
                let ssdp = Arc::clone(&ssdp);
                let connection_manager = Arc::clone(&connection_manager);
                let stop = Arc::clone(&stop);
                let connections_for_worker = Arc::clone(&connections);
                let spawned = thread::Builder::new()
                    .name("dlna-http-connection".into())
                    .stack_size(config_worker.connection_stack_bytes.max(1))
                    .spawn(move || {
                        let _slot = slot;
                        let state = ContentDirectoryState::default();
                        serve_connection_stream(
                            stream,
                            &config_worker,
                            &library,
                            &state,
                            &connection_manager,
                            &base_url,
                            &udn,
                            http_port,
                            &ssdp,
                            Some(&connections_for_worker),
                            &stop,
                        );
                    });
                if let Err(error) = spawned {
                    // The host refused a worker thread: answer this one
                    // connection truthfully and keep accepting.
                    connections.refused.fetch_add(1, Ordering::AcqRel);
                    if let Some(stream) = refusal_stream {
                        refuse_connection(
                            stream,
                            &format!("Media server could not start a connection worker: {error}"),
                            config,
                        );
                    }
                }
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(50));
            }
            Err(_) => {
                if stop.is_stopped() {
                    break;
                }
                thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

/// Outcome of reading an HTTP request body incrementally.
#[derive(Debug)]
enum BodyReadError {
    /// The request body exceeded the active runtime-configurable limit.
    PayloadTooLarge,
    /// The client closed the stream early or timed out before sending the
    /// declared number of bytes.
    Incomplete,
    /// The host could not allocate the memory needed for the body.
    AllocationFailed,
    /// The body would exceed the memory the active R16 budget has left once
    /// every concurrent connection's reservation is counted.
    BudgetExhausted,
}

/// Read `content_length` body bytes incrementally in bounded chunks without
/// pre-allocating attacker-controlled sizes up front. Enforces `max_bytes`
/// when `Some` (Standard/Performance) and remains uncapped when `None` (YOLO
/// mode only), while preserving fallible allocation recovery via
/// `try_reserve`. When `lease` is given, every received chunk is charged to
/// the shared R16 ledger first, so concurrent bodies are bounded in
/// aggregate by the measured budget (YOLO records without refusing).
fn read_request_body<R: Read>(
    stream: &mut R,
    buffered: &[u8],
    content_length: u64,
    max_bytes: Option<u64>,
    chunk_bytes: usize,
    mut lease: Option<&mut crate::memory_budget::HostMemoryLease>,
) -> Result<Vec<u8>, BodyReadError> {
    if let Some(limit) = max_bytes {
        if content_length > limit {
            return Err(BodyReadError::PayloadTooLarge);
        }
    }
    if content_length == 0 {
        return Ok(Vec::new());
    }
    let mut charge = |bytes: usize| -> Result<(), BodyReadError> {
        match lease.as_deref_mut() {
            Some(lease) => lease
                .expand(bytes as u64, 0)
                .map_err(|_| BodyReadError::BudgetExhausted),
            None => Ok(()),
        }
    };
    let mut body = Vec::new();
    let initial_take = (buffered.len() as u64).min(content_length) as usize;
    if initial_take > 0 {
        charge(initial_take)?;
        body.try_reserve(initial_take)
            .map_err(|_| BodyReadError::AllocationFailed)?;
        body.extend_from_slice(&buffered[..initial_take]);
    }
    let mut remaining = content_length - initial_take as u64;
    let mut chunk =
        try_alloc_zeroed(chunk_bytes.max(1)).map_err(|_| BodyReadError::AllocationFailed)?;
    while remaining > 0 {
        let want = (remaining.min(chunk.len() as u64)) as usize;
        match stream.read(&mut chunk[..want]) {
            Ok(0) => return Err(BodyReadError::Incomplete),
            Ok(read) => {
                if let Some(limit) = max_bytes {
                    if (body.len() as u64).saturating_add(read as u64) > limit {
                        return Err(BodyReadError::PayloadTooLarge);
                    }
                }
                charge(read)?;
                body.try_reserve(read)
                    .map_err(|_| BodyReadError::AllocationFailed)?;
                body.extend_from_slice(&chunk[..read]);
                remaining -= read as u64;
            }
            Err(_) => return Err(BodyReadError::Incomplete),
        }
    }
    Ok(body)
}

/// Parse an HTTP request from `buffer` without a hard-coded header-count cap,
/// growing the header storage dynamically if a request carries more than 64
/// headers.
fn parse_http_request<'a>(
    buffer: &'a [u8],
    header_slots: &mut Vec<httparse::Header<'a>>,
) -> Result<(usize, String, String, Vec<(String, String)>), ()> {
    if header_slots.is_empty() {
        header_slots.resize(64, httparse::EMPTY_HEADER);
    }
    loop {
        let mut request = httparse::Request::new(header_slots.as_mut_slice());
        match request.parse(buffer) {
            Ok(httparse::Status::Complete(offset)) => {
                let method = request.method.unwrap_or("").to_ascii_uppercase();
                let path = request.path.unwrap_or("").to_owned();
                let headers = request
                    .headers
                    .iter()
                    .filter(|h| !h.name.is_empty())
                    .map(|h| {
                        (
                            h.name.to_owned(),
                            std::str::from_utf8(h.value).unwrap_or("").trim().to_owned(),
                        )
                    })
                    .collect();
                return Ok((offset, method, path, headers));
            }
            Err(httparse::Error::TooManyHeaders) => {
                let grow = header_slots.len();
                header_slots.try_reserve(grow).map_err(|_| ())?;
                header_slots.resize(header_slots.len() + grow, httparse::EMPTY_HEADER);
            }
            _ => return Err(()),
        }
    }
}

/// Serve one HTTP connection on a stream.
#[allow(clippy::too_many_arguments)]
fn serve_connection_stream(
    stream: TcpStream,
    config: &DlnaConfig,
    library: &Library,
    state: &ContentDirectoryState,
    connection_manager: &Mutex<ConnectionManagerState>,
    base_url: &str,
    udn: &str,
    http_port: u16,
    ssdp: &Mutex<SsdpState>,
    connections: Option<&ConnectionCounter>,
    stop: &Arc<StopSignal>,
) {
    let mut stream = stream;
    // A listener in non-blocking accept mode can hand out non-blocking
    // sockets on some platforms; the worker reads with configured timeouts.
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(config.read_timeout);
    let _ = stream.set_write_timeout(config.write_timeout);
    let policy = crate::memory_budget::shared_system_policy();
    let max_body = effective_max_request_body_bytes(config, &policy);
    let mut buffer = Vec::new();
    if buffer.try_reserve(config.request_buffer_bytes).is_err() {
        let _ = write_response(
            &mut stream,
            "503 Service Unavailable",
            "Content-Length: 0\r\nConnection: close\r\n",
            b"",
        );
        return;
    }
    let Ok(mut chunk) = try_alloc_zeroed(config.request_chunk_bytes.max(1)) else {
        let _ = write_response(
            &mut stream,
            "503 Service Unavailable",
            "Content-Length: 0\r\nConnection: close\r\n",
            b"",
        );
        return;
    };
    let mut header_too_large = false;
    // Header bytes beyond the connection's configured header working set are
    // charged to the shared R16 ledger as they arrive.
    let mut header_lease = crate::memory_budget::HostMemoryLease::empty();
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(read) => {
                let beyond_working_set = (buffer.len() + read)
                    .saturating_sub(config.header_working_set_bytes)
                    as u64;
                let charged = header_lease.bytes();
                if beyond_working_set > charged
                    && header_lease.expand(beyond_working_set - charged, 0).is_err()
                {
                    refuse_connection(
                        stream,
                        "Media server memory budget exhausted while reading request headers",
                        config,
                    );
                    return;
                }
                if buffer.try_reserve(read).is_err() {
                    let _ = write_response(
                        &mut stream,
                        "503 Service Unavailable",
                        "Content-Length: 0\r\nConnection: close\r\n",
                        b"",
                    );
                    return;
                }
                buffer.extend_from_slice(&chunk[..read]);
                if buffer.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
                if let Some(limit) = max_body {
                    let header_budget = limit.max(config.header_working_set_bytes as u64);
                    if buffer.len() as u64 > header_budget {
                        header_too_large = true;
                        break;
                    }
                }
            }
            Err(_) => return,
        }
    }
    if header_too_large {
        let _ = stream.set_nonblocking(true);
        while let Ok(read) = stream.read(&mut chunk) {
            if read == 0 {
                break;
            }
        }
        let _ = stream.set_nonblocking(false);
        let _ = write_response(
            &mut stream,
            "413 Payload Too Large",
            "Content-Length: 0\r\nConnection: close\r\n",
            b"",
        );
        let _ = stream.shutdown(std::net::Shutdown::Write);
        return;
    }
    let mut header_slots = Vec::new();
    let (status, method, path, parsed_headers) = match parse_http_request(&buffer, &mut header_slots) {
        Ok(parsed) => parsed,
        Err(()) => {
            let _ = write_response(
                &mut stream,
                "400 Bad Request",
                "Content-Length: 0\r\nConnection: close\r\n",
                b"",
            );
            return;
        }
    };
    let header = |name: &str| -> String {
        parsed_headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.clone())
            .unwrap_or_default()
    };
    let content_length_header = header("content-length");
    let content_length: u64 = if content_length_header.is_empty() {
        0
    } else {
        match content_length_header.parse::<u64>() {
            Ok(length) => length,
            Err(_) => {
                let _ = write_response(
                    &mut stream,
                    "400 Bad Request",
                    "Content-Length: 0\r\nConnection: close\r\n",
                    b"",
                );
                return;
            }
        }
    };
    if let Some(limit) = max_body {
        if content_length > limit {
            let _ = stream.set_nonblocking(true);
            while let Ok(read) = stream.read(&mut chunk) {
                if read == 0 {
                    break;
                }
            }
            let _ = stream.set_nonblocking(false);
            let _ = write_response(
                &mut stream,
                "413 Payload Too Large",
                "Content-Length: 0\r\nConnection: close\r\n",
                b"",
            );
            let _ = stream.shutdown(std::net::Shutdown::Write);
            return;
        }
    }

    // Route requests that do not consume a body before reading any body bytes.
    if path == "/description.xml" && (method == "GET" || method == "HEAD") {
        let document = device_description(config, base_url, udn);
        let body = document.as_bytes();
        let headers = format!(
            "Content-Type: application/xml\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n",
            body.len()
        );
        if method == "HEAD" {
            let _ = write_response(&mut stream, "200 OK", &headers, b"");
        } else {
            let _ = write_response(&mut stream, "200 OK", &headers, body);
        }
        return;
    }
    if path == "/scpd/ContentDirectory.xml" && (method == "GET" || method == "HEAD") {
        let document = content_directory_scpd();
        let body = document.as_bytes();
        let headers = format!(
            "Content-Type: application/xml\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        if method == "HEAD" {
            let _ = write_response(&mut stream, "200 OK", &headers, b"");
        } else {
            let _ = write_response(&mut stream, "200 OK", &headers, body);
        }
        return;
    }
    if path == "/scpd/ConnectionManager.xml" && (method == "GET" || method == "HEAD") {
        let document = connection_manager_scpd();
        let body = document.as_bytes();
        let headers = format!(
            "Content-Type: application/xml\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        if method == "HEAD" {
            let _ = write_response(&mut stream, "200 OK", &headers, b"");
        } else {
            let _ = write_response(&mut stream, "200 OK", &headers, body);
        }
        return;
    }
    if (path == "/ctl/ContentDirectory" || path == "/ctl/ConnectionManager") && method == "POST" {
        let buffered_body = &buffer[status.min(buffer.len())..];
        let mut body_lease = crate::memory_budget::HostMemoryLease::empty();
        let body = match read_request_body(
            &mut stream,
            buffered_body,
            content_length,
            max_body,
            config.request_chunk_bytes.max(1),
            Some(&mut body_lease),
        ) {
            Ok(body) => body,
            Err(BodyReadError::BudgetExhausted) => {
                refuse_connection(
                    stream,
                    "Media server memory budget exhausted while reading the request body",
                    config,
                );
                return;
            }
            Err(BodyReadError::PayloadTooLarge) => {
                let _ = write_response(
                    &mut stream,
                    "413 Payload Too Large",
                    "Content-Length: 0\r\nConnection: close\r\n",
                    b"",
                );
                return;
            }
            Err(BodyReadError::Incomplete) => {
                let _ = write_response(
                    &mut stream,
                    "400 Bad Request",
                    "Content-Length: 0\r\nConnection: close\r\n",
                    b"",
                );
                return;
            }
            Err(BodyReadError::AllocationFailed) => {
                let _ = write_response(
                    &mut stream,
                    "503 Service Unavailable",
                    "Content-Length: 0\r\nConnection: close\r\n",
                    b"",
                );
                return;
            }
        };
        let body_text = String::from_utf8(body)
            .unwrap_or_else(|invalid| String::from_utf8_lossy(invalid.as_bytes()).into_owned());
        let action = soap_action(&body_text).unwrap_or_default();
        let arguments = soap_arguments(&body_text);
        let outcome = if path == "/ctl/ContentDirectory" {
            content_directory_action(&action, &arguments, library, state, base_url)
        } else {
            connection_manager_action(&action, &arguments, connection_manager)
        };
        match outcome {
            Ok(response) => {
                let body = response.as_bytes();
                let headers = format!(
                    "Content-Type: text/xml; charset=\"utf-8\"\r\nContent-Length: {}\r\nConnection: close\r\n",
                    body.len()
                );
                let _ = write_response(&mut stream, "200 OK", &headers, body);
            }
            Err(error) => {
                let body = soap_error_body(&error);
                let headers = format!(
                    "Content-Type: text/xml; charset=\"utf-8\"\r\nContent-Length: {}\r\nConnection: close\r\n",
                    body.len()
                );
                let _ = write_response(
                    &mut stream,
                    "500 Internal Server Error",
                    &headers,
                    body.as_bytes(),
                );
            }
        }
        return;
    }
    if path == "/status" && (method == "GET" || method == "HEAD") {
        let ssdp_snapshot = snapshot_ssdp(ssdp);
        let document = server_status_json(
            config,
            udn,
            base_url,
            http_port,
            &ssdp_snapshot,
            library,
            connections,
            true,
        )
        .to_string();
        let body = document.as_bytes();
        let headers = format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        if method == "HEAD" {
            let _ = write_response(&mut stream, "200 OK", &headers, b"");
        } else {
            let _ = write_response(&mut stream, "200 OK", &headers, body);
        }
        return;
    }
    if path == "/stop" && (method == "GET" || method == "HEAD") {
        // A stop request from another process or control point.
        stop.trigger();
        let ssdp_snapshot = snapshot_ssdp(ssdp);
        if ssdp_snapshot.bound {
            wake_ssdp(ssdp_snapshot.port);
        }
        let _ = write_response(
            &mut stream,
            "200 OK",
            "Content-Length: 0\r\nConnection: close\r\n",
            b"",
        );
        return;
    }
    if path.starts_with("/evt/") {
        serve_event(&mut stream, &method, &path, &header);
        return;
    }
    if path.starts_with("/content/") && (method == "GET" || method == "HEAD") {
        let object_id = path.trim_start_matches("/content/").to_owned();
        serve_content(
            &mut stream,
            &object_id,
            method == "HEAD",
            &header("range"),
            library,
            config,
        );
        return;
    }
    let _ = write_response(
        &mut stream,
        "404 Not Found",
        "Content-Length: 0\r\nConnection: close\r\n",
        b"",
    );
}

/// The active event subscriptions, by subscription id.
static EVENT_SUBSCRIPTIONS: OnceLock<Mutex<BTreeMap<String, String>>> = OnceLock::new();

/// The event subscription registry.
fn event_subscriptions() -> &'static Mutex<BTreeMap<String, String>> {
    EVENT_SUBSCRIPTIONS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Answer a UPnP eventing request: a subscription carries an empty SID and
/// a callback, an unsubscribe carries the SID and an empty callback, and a
/// GET reports the current state.
fn serve_event(
    stream: &mut TcpStream,
    method: &str,
    path: &str,
    header: &dyn Fn(&str) -> String,
) {
    let sid = header("sid");
    let callback = header("callback");
    if method == "POST" && sid.is_empty() {
        // A subscription request.
        let service = path.trim_start_matches("/evt/").to_owned();
        let next = event_subscriptions()
            .lock()
            .map(|mut subscriptions| {
                let sid = format!("uuid:dl-{}", subscriptions.len() + 1);
                subscriptions.insert(sid.clone(), service);
                sid
            })
            .unwrap_or_else(|_| "uuid:dl-1".to_owned());
        let headers = format!(
            "SID: {next}\r\nTIMEOUT: Second-1800\r\nContent-Length: 0\r\nConnection: close\r\n",
        );
        let _ = write_response(stream, "200 OK", &headers, b"");
        return;
    }
    if method == "POST" {
        // An unsubscribe removes the subscription; a renewal keeps it.
        if callback.is_empty() {
            if let Ok(mut subscriptions) = event_subscriptions().lock() {
                subscriptions.remove(&sid);
            }
        }
        let _ = write_response(
            stream,
            "200 OK",
            "Content-Length: 0\r\nConnection: close\r\n",
            b"",
        );
        return;
    }
    if method == "GET" || method == "HEAD" {
        // A GETEVENT reports the current state of the service.
        let body = "<e:propertyset xmlns:e=\"urn:schemas-upnp-org:event-1-0\">\
                    <e:property><LastChange/></e:property>\
                    </e:propertyset>";
        let headers = format!(
            "Content-Type: text/xml; charset=\"utf-8\"\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        if method == "HEAD" {
            let _ = write_response(stream, "200 OK", &headers, b"");
        } else {
            let _ = write_response(stream, "200 OK", &headers, body.as_bytes());
        }
        return;
    }
    let _ = write_response(
        stream,
        "405 Method Not Allowed",
        "Content-Length: 0\r\nConnection: close\r\n",
        b"",
    );
}

/// Read the SOAP arguments of a request envelope into a map.
///
/// The arguments are the leaf elements the action element carries. An element
/// whose content holds other elements is a wrapper, so the scan steps into it
/// and reads its children instead of recording it.
fn soap_arguments(envelope: &str) -> Map<String, Value> {
    let mut arguments = Map::new();
    let bytes = envelope.as_bytes();
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index] != b'<' {
            index += 1;
            continue;
        }
        // A closing tag, a declaration or a comment carries no argument.
        if matches!(bytes.get(index + 1), Some(b'/') | Some(b'?') | Some(b'!')) {
            index += 1;
            continue;
        }
        // The tag name runs to the first space, slash or closing bracket.
        let mut name_end = index + 1;
        while name_end < bytes.len()
            && bytes[name_end] != b'>'
            && bytes[name_end] != b' '
            && bytes[name_end] != b'/'
        {
            name_end += 1;
        }
        let tag: String = envelope[index + 1..name_end].chars().collect();
        let local = tag.rsplit(':').next().unwrap_or(&tag).to_owned();
        // The start tag may carry attributes, so its end is the next '>'.
        let Some(relative_end) = envelope[name_end..].find('>') else {
            break;
        };
        let start_end = name_end + relative_end + 1;
        let Some(relative_close) = envelope[start_end..].find("</") else {
            break;
        };
        let close = start_end + relative_close;
        let content = &envelope[start_end..close];
        if content.contains('<') {
            // A wrapper element: read the arguments it carries.
            index = start_end;
            continue;
        }
        arguments.insert(local, Value::String(unescape_xml(content)));
        index = close;
    }
    arguments
}

/// Serve one media item, honouring a byte-range request.
fn serve_content(
    stream: &mut TcpStream,
    object_id: &str,
    head_only: bool,
    range_header: &str,
    library: &Library,
    config: &DlnaConfig,
) {
    let object = match library.objects.get(object_id) {
        Some(object) => object,
        None => {
            let _ = write_response(
                stream,
                "404 Not Found",
                "Content-Length: 0\r\nConnection: close\r\n",
                b"",
            );
            return;
        }
    };
    // A converted item is served from its deterministic cache entry when one
    // exists, so a send from any process reaches the same converted bytes.
    let (path, is_cached_transcode) = if config.transcode_enabled {
        let cached = transcode_cache_dir().join(format!("{}.mp4", transcode_key(&object.path, config)));
        if cached.is_file() {
            (cached, true)
        } else {
            (object.path.clone(), false)
        }
    } else {
        (object.path.clone(), false)
    };
    if !is_cached_transcode && !library.canonical_root.as_os_str().is_empty() {
        let inside_root = std::fs::canonicalize(&path)
            .map(|canonical| canonical.starts_with(&library.canonical_root))
            .unwrap_or(false);
        if !inside_root {
            let _ = write_response(
                stream,
                "403 Forbidden",
                "Content-Length: 0\r\nConnection: close\r\n",
                b"",
            );
            return;
        }
    }
    let metadata = std::fs::metadata(&path);
    let total = match &metadata {
        Ok(info) => info.len(),
        Err(_) => {
            let _ = write_response(
                stream,
                "404 Not Found",
                "Content-Length: 0\r\nConnection: close\r\n",
                b"",
            );
            return;
        }
    };
    let content_type = http_content_type(&path);
    let range = parse_range(range_header, total);
    // A range the file cannot satisfy (including reversed endpoints or empty
    // files) is a scoped 416; an absent range is a full body.
    if strip_bytes_prefix(range_header).is_some() && range.is_none() {
        let headers = format!(
            "Content-Range: bytes */{total}\r\nContent-Length: 0\r\nConnection: close\r\n",
        );
        let _ = write_response(stream, "416 Range Not Satisfiable", &headers, b"");
        return;
    }
    let mut file = match std::fs::File::open(&path) {
        Ok(file) => file,
        Err(_) => {
            let _ = write_response(
                stream,
                "404 Not Found",
                "Content-Length: 0\r\nConnection: close\r\n",
                b"",
            );
            return;
        }
    };
    match range {
        Some((start, end)) => {
            if start > end || end >= total {
                let headers = format!(
                    "Content-Range: bytes */{total}\r\nContent-Length: 0\r\nConnection: close\r\n",
                );
                let _ = write_response(stream, "416 Range Not Satisfiable", &headers, b"");
                return;
            }
            let length = end - start + 1;
            let headers = format!(
                "Content-Type: {content_type}\r\n\
                 Accept-Ranges: bytes\r\n\
                 Content-Range: bytes {start}-{end}/{total}\r\n\
                 Content-Length: {length}\r\n\
                 Connection: close\r\n",
            );
            if head_only {
                let _ = write_response(stream, "206 Partial Content", &headers, b"");
                return;
            }
            let Ok(mut buffer) = try_alloc_zeroed(config.connection_io_buffer_bytes.max(1)) else {
                let _ = write_response(
                    stream,
                    "503 Service Unavailable",
                    "Content-Length: 0\r\nConnection: close\r\n",
                    b"",
                );
                return;
            };
            let _ = write!(stream, "HTTP/1.1 206 Partial Content\r\n{headers}\r\n");
            let _ = file.seek(SeekFrom::Start(start));
            let mut remaining = length;
            while remaining > 0 {
                let want = remaining.min(buffer.len() as u64) as usize;
                match file.read(&mut buffer[..want]) {
                    Ok(0) => break,
                    Ok(read) => {
                        if stream.write_all(&buffer[..read]).is_err() {
                            break;
                        }
                        remaining -= read as u64;
                    }
                    Err(_) => break,
                }
            }
            let _ = stream.flush();
        }
        None => {
            let headers = format!(
                "Content-Type: {content_type}\r\n\
                 Accept-Ranges: bytes\r\n\
                 Content-Length: {total}\r\n\
                 Connection: close\r\n",
            );
            if head_only {
                let _ = write_response(stream, "200 OK", &headers, b"");
                return;
            }
            let Ok(mut buffer) = try_alloc_zeroed(config.connection_io_buffer_bytes.max(1)) else {
                let _ = write_response(
                    stream,
                    "503 Service Unavailable",
                    "Content-Length: 0\r\nConnection: close\r\n",
                    b"",
                );
                return;
            };
            let _ = write!(stream, "HTTP/1.1 200 OK\r\n{headers}\r\n");
            loop {
                match file.read(&mut buffer) {
                    Ok(0) => break,
                    Ok(read) => {
                        if stream.write_all(&buffer[..read]).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            let _ = stream.flush();
        }
    }
}

/// The SSDP responder loop: answer M-SEARCH requests and broadcast periodic
/// alive notifications on the already-bound UDP socket, surfacing any send
/// failure truthfully via `ssdp_state`.
fn ssdp_responder_loop(
    socket: UdpSocket,
    config: &DlnaConfig,
    base_url: &str,
    udn: &str,
    notify_target: &str,
    ssdp_state: &Mutex<SsdpState>,
    stop: &StopSignal,
) {
    let mut buffer = match try_alloc_zeroed(config.request_chunk_bytes.max(4096)) {
        Ok(buf) => buf,
        Err(_) => {
            let mut guard = ssdp_state.lock().unwrap_or_else(|e| e.into_inner());
            guard.record_send_failure("Cannot allocate SSDP receive buffer".to_owned());
            return;
        }
    };
    let mut next_advertise = Instant::now() + config.advertise_interval;
    loop {
        if stop.is_stopped() {
            break;
        }
        match socket.recv_from(&mut buffer) {
            Ok((size, from)) => {
                let text = String::from_utf8_lossy(&buffer[..size]).to_string();
                let upper = text.to_ascii_uppercase();
                if upper.starts_with("M-SEARCH") {
                    let st = find_header(&text, "ST").unwrap_or_default();
                    let target = from.to_string();
                    for response in ssdp_msearch_responses(&st, base_url, udn) {
                        send_ssdp_datagram(
                            &socket,
                            response.as_bytes(),
                            &target,
                            "SSDP M-SEARCH reply send",
                            ssdp_state,
                        );
                    }
                }
            }
            Err(_) => {
                // A timeout is not an error; check the stop flag and continue.
            }
        }
        if Instant::now() >= next_advertise {
            send_ssdp_notifications(&socket, notify_target, base_url, udn, ssdp_state);
            next_advertise = Instant::now() + config.advertise_interval;
        }
    }
}

// ---------------------------------------------------------------------------
// Conversion
// ---------------------------------------------------------------------------

/// The cache folder for converted items.
fn transcode_cache_dir() -> PathBuf {
    crate::queue::home().join("dlna-transcode")
}

/// The cache key of a conversion: the source path, its size and modification
/// time, and the conversion settings.
fn transcode_key(source: &Path, config: &DlnaConfig) -> String {
    let metadata = std::fs::metadata(source).ok();
    let modified = metadata
        .as_ref()
        .and_then(|m| m.modified().ok())
        .map(|t| t.duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0))
        .unwrap_or(0);
    let size = metadata.map(|m| m.len()).unwrap_or(0);
    let mut hasher = Sha256::new();
    hasher.update(source.to_string_lossy().as_bytes());
    hasher.update(size.to_le_bytes());
    hasher.update(modified.to_le_bytes());
    hasher.update(config.transcode_height.to_le_bytes());
    hasher.update(config.transcode_bitrate_kbps.to_le_bytes());
    format!("{:x}", hasher.finalize())
}

/// Whether the renderer's sink protocols carry the item's MIME type. Each
/// sink entry is a protocolInfo string whose third colon-separated field is
/// the MIME type; a `*` in that field carries every type.
fn renderer_supports(renderer: &RendererInfo, mime: &str) -> bool {
    if mime.is_empty() {
        return true;
    }
    renderer.sink_protocols.iter().any(|protocol| {
        let mut fields = protocol.split(':');
        let _ = fields.next();
        let _ = fields.next();
        match fields.next() {
            Some(advertised) => {
                let advertised = advertised.trim();
                advertised == "*" || advertised.eq_ignore_ascii_case(mime)
            }
            None => false,
        }
    })
}

/// Convert an item to a format the renderer carries, using the in-house
/// media pipeline. The converted file is cached under a key derived from the
/// source and the settings, so a repeated send from any process reuses it.
pub fn transcode_for_renderer(source: &Path, config: &DlnaConfig) -> R<PathBuf> {
    let cache_dir = transcode_cache_dir();
    std::fs::create_dir_all(&cache_dir).map_err(|e| e.to_string())?;
    let key = transcode_key(source, config);
    let cached = cache_dir.join(format!("{key}.mp4"));
    if cached.is_file() {
        return Ok(cached);
    }
    let output = cache_dir.join(format!("{key}.part.mp4"));
    let mut progress = |fraction: f32| {
        let _ = fraction;
        Ok(())
    };
    let title = source
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_owned();
    let mut request = crate::media_pipeline::EncodeRequest {
        source,
        output: &output,
        height: config.transcode_height,
        bitrate_kbps: config.transcode_bitrate_kbps,
        tags: crate::media_pipeline::MediaTags {
            title,
            ..Default::default()
        },
        chapters: Vec::new(),
        cleanup: Default::default(),
        deinterlace: None,
        resampler: crate::media_pipeline::scale::Resampler::Lanczos,
        frame_rate: None,
        target: None,
        pad: None,
        detail: false,
        grain: None,
        audio_stream: None,
        audio_out: None,
        neural: None,
        reframe: None,
        picture_hook: None,
        progress: &mut progress,
    };
    crate::media_pipeline::transcode(&mut request)?;
    std::fs::rename(&output, &cached).map_err(|e| e.to_string())?;
    Ok(cached)
}

// ---------------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------------

/// Run one DLNA action.
pub fn operation(x: &Value) -> R<Value> {
    let action = x
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or("status");
    match action {
        "status" => Ok(server_status()),
        "start" => {
            let config = DlnaConfig::load()?;
            start_server(Some(config))
        }
        "stop" => stop_server(),
        "discover" => {
            let timeout_ms = x
                .get("timeout_ms")
                .and_then(|v| v.as_u64())
                .unwrap_or(1500)
                .max(100);
            let found = discover_renderers(Duration::from_millis(timeout_ms))?;
            Ok(json!({
                "renderers": found.iter().map(renderer_json).collect::<Vec<_>>(),
                "count": found.len(),
            }))
        }
        "renderers" => {
            let registry = renderers().lock().map_err(|e| e.to_string())?;
            Ok(json!({
                "renderers": registry.iter().map(renderer_json).collect::<Vec<_>>(),
                "count": registry.len(),
            }))
        }
        "send" => send_item(x),
        "control" => control_playback(x),
        "browse" => {
            let object_id = x
                .get("object_id")
                .and_then(|v| v.as_str())
                .unwrap_or("0")
                .to_owned();
            browse_operation(&object_id)
        }
        "search" => {
            let filter = x
                .get("filter")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            search_operation(&filter)
        }
        other => Err(format!("Unknown DLNA action: {other}")),
    }
}

/// Render a renderer as JSON.
fn renderer_json(renderer: &RendererInfo) -> Value {
    json!({
        "udn": renderer.udn,
        "friendly_name": renderer.friendly_name,
        "manufacturer": renderer.manufacturer,
        "model_name": renderer.model_name,
        "description_url": renderer.description_url,
        "av_transport_control": renderer.av_transport_control,
        "rendering_control": renderer.rendering_control,
        "sink_protocols": renderer.sink_protocols,
    })
}

/// Resolve a renderer from the registry by UDN, friendly name, or index.
fn resolve_renderer(selector: &str) -> R<RendererInfo> {
    let registry = renderers().lock().map_err(|e| e.to_string())?;
    if let Ok(index) = selector.parse::<usize>() {
        return registry
            .get(index)
            .cloned()
            .ok_or_else(|| format!("No renderer at index {index}"));
    }
    registry
        .iter()
        .find(|r| r.udn == selector || r.friendly_name.eq_ignore_ascii_case(selector))
        .cloned()
        .ok_or_else(|| format!("No discovered renderer named {selector}"))
}

/// Send a library item to a discovered renderer and start playback. The
/// library context comes from the running server when this process holds
/// one, and from a fresh scan otherwise, so a send works from any process
/// that can reach the server.
fn send_item(x: &Value) -> R<Value> {
    let renderer_selector = x
        .get("renderer")
        .and_then(|v| v.as_str())
        .ok_or("Name the renderer to send to")?;
    let source = x
        .get("source")
        .and_then(|v| v.as_str())
        .ok_or("Name the library item to send")?;
    let title_override = x
        .get("title")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_owned();
    let renderer = resolve_renderer(renderer_selector)?;
    let context = {
        let guard = server().lock().map_err(|e| e.to_string())?;
        guard.as_ref().map(|running| {
            (
                Arc::clone(&running.library),
                running.config.clone(),
                running.base_url.clone(),
            )
        })
    };
    let (library, config, base_url) = match context {
        Some(context) => context,
        None => {
            let config = DlnaConfig::load()?;
            let library = Arc::new(scan_library(&config.library_root)?);
            let base_url = format!("http://{}:{}", local_address(), config.http_port);
            (library, config, base_url)
        }
    };

    // Resolve the library item by object id or by path.
    let object = resolve_library_item(&library, source)?;
    // Decide whether the renderer needs a conversion. The conversion writes
    // into the deterministic cache, which the server serves from. When a
    // cached conversion will be served, build DIDL metadata from that actual
    // served file so MIME, size, duration and DLNA profile match the bytes
    // delivered by `/content/{id}`.
    let mut converted = false;
    let served_path = if config.transcode_enabled && !renderer_supports(&renderer, &object.mime) {
        let cached = transcode_for_renderer(&object.path, &config)?;
        converted = true;
        cached
    } else if config.transcode_enabled {
        let cached = transcode_cache_dir().join(format!("{}.mp4", transcode_key(&object.path, &config)));
        if cached.is_file() {
            cached
        } else {
            object.path.clone()
        }
    } else {
        object.path.clone()
    };
    let served_is_converted = converted || served_path != object.path;
    let served_object = served_library_object(&object, &served_path);
    let url = format!("{}/content/{}", base_url, object.id);
    let metadata = didl_item_metadata(&served_object, &url, &title_override, served_is_converted);
    av_transport_action(
        &renderer,
        "SetAVTransportURI",
        &[
            ("InstanceID", "0".into()),
            ("CurrentURI", url.clone()),
            ("CurrentURIMetaData", metadata),
        ],
    )?;
    av_transport_action(
        &renderer,
        "Play",
        &[("InstanceID", "0".into()), ("Speed", "1".into())],
    )?;
    let title = if title_override.is_empty() {
        object.title.clone()
    } else {
        title_override
    };
    Ok(json!({
        "status": "playing",
        "renderer": renderer.friendly_name,
        "title": title,
        "url": url,
        "mime": served_object.mime,
        "size": served_object.size,
        "converted": converted,
    }))
}

/// Build the `LibraryObject` metadata describing the file that will actually
/// be served for `object`. When `served_path` differs from `object.path`
/// (for example a cached converted MP4), MIME, byte size, profile, duration
/// and dimensions are updated from `served_path`.
fn served_library_object(object: &LibraryObject, served_path: &Path) -> LibraryObject {
    if served_path == object.path {
        return object.clone();
    }
    let mut served = object.clone();
    served.path = served_path.to_path_buf();
    let mime = mime_for_path(served_path);
    if !mime.is_empty() {
        served.mime = mime;
    }
    if let Ok(meta) = std::fs::metadata(served_path) {
        served.size = meta.len();
    }
    let (dlna_profile, duration_ticks, width, height) = probe_object(served_path);
    served.dlna_profile = dlna_profile;
    if duration_ticks > 0 {
        served.duration_ticks = duration_ticks;
    }
    if width > 0 && height > 0 {
        served.width = width;
        served.height = height;
    }
    served
}

/// Resolve a library item by object id or file path.
fn resolve_library_item(library: &Library, source: &str) -> R<LibraryObject> {
    if let Some(object) = library.objects.get(source) {
        return Ok(object.clone());
    }
    let path = PathBuf::from(source);
    let canonical_source = std::fs::canonicalize(&path).ok();
    for object in library.objects.values() {
        if !object.is_container
            && (object.path == path
                || canonical_source
                    .as_ref()
                    .is_some_and(|canonical| &object.path == canonical))
        {
            return Ok(object.clone());
        }
    }
    Err(format!("The library holds no item named {source}"))
}

/// The DIDL-Lite metadata of one item, for SetAVTransportURI. An explicit
/// title replaces the library title for the player's display, and `<res>`
/// carries the resource URL along with the MIME type, protocol info, duration
/// and byte size of the resource actually served.
fn didl_item_metadata(
    object: &LibraryObject,
    url: &str,
    title_override: &str,
    converted: bool,
) -> String {
    let title = xml_escape(if title_override.is_empty() {
        &object.title
    } else {
        title_override
    });
    let duration = format_duration(object.duration_ticks);
    let options = protocol_options_for(object, converted);
    format!(
        "<DIDL-Lite xmlns=\"urn:schemas-upnp-org:metadata-1-0/DIDL-Lite/\" \
         xmlns:dc=\"http://purl.org/dc/elements/1.1/\" \
         xmlns:upnp=\"urn:schemas-upnp-org:metadata-1-0/upnp/\">\
         <item id=\"{id}\" parentID=\"{parent}\" restricted=\"0\">\
         <dc:title>{title}</dc:title>\
         <upnp:class>{class}</upnp:class>\
         <res protocolInfo=\"http-get:*:{mime}:{options}\" duration=\"{duration}\" size=\"{size}\" bitrate=\"0\">{url}</res>\
         </item></DIDL-Lite>",
        id = object.id,
        parent = object.parent,
        title = title,
        class = upnp_class(&object.mime),
        mime = xml_escape(&object.mime),
        options = options,
        duration = duration,
        size = object.size,
        url = xml_escape(url),
    )
}

/// Control playback on a discovered renderer.
fn control_playback(x: &Value) -> R<Value> {
    let renderer_selector = x
        .get("renderer")
        .and_then(|v| v.as_str())
        .ok_or("Name the renderer to control")?;
    let command = x
        .get("command")
        .and_then(|v| v.as_str())
        .ok_or("Name the playback command")?;
    let renderer = resolve_renderer(renderer_selector)?;
    let result = match command {
        "play" => av_transport_action(
            &renderer,
            "Play",
            &[("InstanceID", "0".into()), ("Speed", "1".into())],
        )?,
        "pause" => av_transport_action(
            &renderer,
            "Pause",
            &[("InstanceID", "0".into())],
        )?,
        "stop" => av_transport_action(
            &renderer,
            "Stop",
            &[("InstanceID", "0".into())],
        )?,
        "next" => av_transport_action(
            &renderer,
            "Next",
            &[("InstanceID", "0".into())],
        )?,
        "previous" => av_transport_action(
            &renderer,
            "Previous",
            &[("InstanceID", "0".into())],
        )?,
        "seek" => {
            let position = x
                .get("position")
                .and_then(|v| v.as_str())
                .ok_or("Name the seek position")?;
            let target = normalise_position(position)?;
            av_transport_action(
                &renderer,
                "Seek",
                &[
                    ("InstanceID", "0".into()),
                    ("Unit", "REL_TIME".into()),
                    ("Target", target),
                ],
            )?
        }
        "volume" => {
            let volume = x
                .get("volume")
                .and_then(|v| v.as_u64())
                .ok_or("Name the volume")?;
            if volume > 100 {
                return Err("The volume runs from 0 to 100".into());
            }
            rendering_control_action(
                &renderer,
                "SetVolume",
                &[
                    ("InstanceID", "0".into()),
                    ("Channel", "Master".into()),
                    ("DesiredVolume", volume.to_string()),
                ],
            )?
        }
        "transport_info" => av_transport_action(
            &renderer,
            "GetTransportInfo",
            &[("InstanceID", "0".into())],
        )?,
        "position_info" => av_transport_action(
            &renderer,
            "GetPositionInfo",
            &[("InstanceID", "0".into())],
        )?,
        other => return Err(format!("Unknown playback command: {other}")),
    };
    Ok(json!({
        "status": "ok",
        "renderer": renderer.friendly_name,
        "command": command,
        "result": result,
    }))
}

/// Normalise a position to `H:MM:SS` for a relative-time seek.
fn normalise_position(position: &str) -> R<String> {
    let position = position.trim();
    if position.chars().filter(|c| *c == ':').count() == 2 {
        return Ok(position.to_owned());
    }
    let seconds: u64 = position
        .parse()
        .map_err(|_| format!("The position {position} is not a time or a number of seconds"))?;
    let hours = seconds / 3600;
    let minutes = (seconds / 60) % 60;
    let secs = seconds % 60;
    Ok(format!("{hours}:{minutes:02}:{secs:02}"))
}

/// The library context of a browse or search: the running server when this
/// process holds one, and a fresh scan otherwise.
fn library_context() -> R<Arc<Library>> {
    let context = {
        let guard = server().lock().map_err(|e| e.to_string())?;
        guard.as_ref().map(|running| Arc::clone(&running.library))
    };
    match context {
        Some(library) => Ok(library),
        None => {
            let config = DlnaConfig::load()?;
            Ok(Arc::new(scan_library(&config.library_root)?))
        }
    }
}

/// Browse the ContentDirectory and return the objects as JSON.
fn browse_operation(object_id: &str) -> R<Value> {
    let library = library_context()?;
    let child_ids = library.children.get(object_id).cloned().unwrap_or_default();
    let objects: Vec<Value> = child_ids
        .iter()
        .filter_map(|id| library.objects.get(id))
        .map(|object| {
            json!({
                "id": object.id,
                "parent": object.parent,
                "container": object.is_container,
                "title": object.title,
                "mime": object.mime,
                "size": object.size,
                "width": object.width,
                "height": object.height,
                "duration": format_duration(object.duration_ticks),
            })
        })
        .collect();
    Ok(json!({
        "object_id": object_id,
        "count": objects.len(),
        "objects": objects,
    }))
}

/// Search the ContentDirectory and return the matches as JSON.
fn search_operation(filter: &str) -> R<Value> {
    let library = library_context()?;
    let matches: Vec<Value> = library
        .objects
        .values()
        .filter(|object| !object.is_container && matches_filter(object, filter))
        .map(|object| {
            json!({
                "id": object.id,
                "parent": object.parent,
                "title": object.title,
                "mime": object.mime,
                "size": object.size,
                "width": object.width,
                "height": object.height,
                "duration": format_duration(object.duration_ticks),
            })
        })
        .collect();
    Ok(json!({
        "filter": filter,
        "count": matches.len(),
        "objects": matches,
    }))
}

/// Validate the fields of a DLNA request against the action it names.
pub fn validate_request(action: &str, fields: &Map<String, Value>) -> R<()> {
    let allowed: &[&str] = match action {
        "status" | "start" | "stop" | "renderers" => &["action"],
        "discover" => &["action", "timeout_ms"],
        "send" => &["action", "renderer", "source", "title"],
        "control" => &["action", "renderer", "command", "position", "volume"],
        "browse" => &["action", "object_id"],
        "search" => &["action", "filter"],
        other => return Err(format!("Unknown DLNA action: {other}")),
    };
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("Unknown DLNA field: {key}"));
        }
    }
    Ok(())
}

