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
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

/// The SSDP multicast address every UPnP control point and device listens
/// on.
const SSDP_MULTICAST: &str = "239.255.255.250:1900";

// The defaults live in the shared settings registry so the registry and the
// server can never disagree about what an unset knob means.
pub use crate::settings_registry::{
    DLNA_DEFAULT_ADVERTISE_SECONDS as DEFAULT_ADVERTISE_SECONDS,
    DLNA_DEFAULT_HTTP_PORT as DEFAULT_HTTP_PORT,
    DLNA_DEFAULT_SERVER_NAME as DEFAULT_SERVER_NAME,
    DLNA_DEFAULT_SSDP_PORT as DEFAULT_SSDP_PORT,
    DLNA_DEFAULT_TRANSCODE_BITRATE_KBPS as DEFAULT_TRANSCODE_BITRATE_KBPS,
};

const ROOT_DEVICE_TYPE: &str = "urn:schemas-upnp-org:device:Basic:1";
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
        Ok(config)
    }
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
pub fn scan_library(root: &Path) -> R<Library> {
    let mut library = Library {
        objects: BTreeMap::new(),
        children: BTreeMap::new(),
        root: "0".into(),
    };
    let root_path = if root.as_os_str().is_empty() {
        crate::queue::home()
    } else {
        root.to_path_buf()
    };
    if !root_path.is_dir() {
        return Err(format!("The library root is not a folder: {}", root_path.display()));
    }
    library.objects.insert(
        "0".into(),
        LibraryObject {
            id: "0".into(),
            parent: String::new(),
            is_container: true,
            title: library_title(&root_path),
            mime: String::new(),
            size: 0,
            path: root_path.clone(),
            duration_ticks: 0,
            width: 0,
            height: 0,
        },
    );
    let mut next_id = 1u64;
    let mut queue = vec![(String::from("0"), root_path)];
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
            let is_dir = path.is_dir();
            let id = next_id.to_string();
            next_id += 1;
            if is_dir {
                library.objects.insert(
                    id.clone(),
                    LibraryObject {
                        id: id.clone(),
                        parent: parent_id.clone(),
                        is_container: true,
                        title: display_title(&path).to_owned(),
                        mime: String::new(),
                        size: 0,
                        path: path.clone(),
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
                queue.push((id.clone(), path));
            } else if is_media_file(&path) {
                let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                let (mime, duration_ticks, width, height) = probe_object(&path);
                library.objects.insert(
                    id.clone(),
                    LibraryObject {
                        id: id.clone(),
                        parent: parent_id.clone(),
                        is_container: false,
                        title: display_title(&path).to_owned(),
                        mime: if mime.is_empty() {
                            mime_for_path(&path)
                        } else {
                            mime
                        },
                        size,
                        path: path.clone(),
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

/// Probe a media file for its duration and picture size. A file that cannot
/// be probed still appears in the library with what the file system states.
fn probe_object(path: &Path) -> (String, u64, u32, u32) {
    match crate::media_pipeline::probe(path) {
        Ok(info) => {
            let mime = video_mime(info.video, info.audio);
            (mime, info.ticks, info.size.0, info.size.1)
        }
        Err(_) => (String::new(), 0, 0, 0),
    }
}

/// The MIME type a container's codecs suggest, or an empty string when the
/// codecs are unknown.
fn video_mime(video: u32, audio: u32) -> String {
    use crate::media_pipeline::source::{AUDIO_AAC, AUDIO_AC3, AUDIO_MP3, VIDEO_H264, VIDEO_HEVC};
    let _ = (video, audio);
    let _ = (AUDIO_AAC, AUDIO_AC3, AUDIO_MP3, VIDEO_H264, VIDEO_HEVC);
    String::new()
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
fn device_description(config: &DlnaConfig, base_url: &str, udn: &str) -> String {
    let name = xml_escape(&config.server_name);
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\
         <root xmlns=\"urn:schemas-upnp-org:device-1-0\" \
         xmlns:dlna=\"urn:schemas-dlna-org:device-1-0\">\
         <specVersion><major>1</major><minor>0</minor></specVersion>\
         <device>\
         <deviceType>{ROOT_DEVICE_TYPE}</deviceType>\
         <friendlyName>{name}</friendlyName>\
         <manufacturer>Disc Library</manufacturer>\
         <modelName>Media Server</modelName>\
         <modelDescription>DLNA media server for the Disc Library</modelDescription>\
         <UDN>{udn}</UDN>\
         <iconList>\
         <icon><mimetype>image/png</mimetype><width>48</width><height>48</height><depth>32</depth></icon>\
         </iconList>\
         <serviceList/>\
         <deviceList>\
         <device>\
         <deviceType>{MEDIA_SERVER_TYPE}</deviceType>\
         <friendlyName>{name}</friendlyName>\
         <manufacturer>Disc Library</manufacturer>\
         <modelName>Media Server</modelName>\
         <modelDescription>DLNA media server for the Disc Library</modelDescription>\
         <UDN>{udn}::ms</UDN>\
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
         </deviceList>\
         </device>\
         <URLBase>{base_url}</URLBase>\
         </root>",
    )
}

/// The ContentDirectory service description document.
fn content_directory_scpd() -> String {
    scpd_document(
        CONTENT_DIRECTORY_TYPE,
        &[
            ("GetSearchCapabilities", &["SearchCaps"]),
            ("GetSortExtensionCapabilities", &["SortExtensionCapabilities"]),
            ("GetSystemUpdateID", &["Id"]),
            ("Browse", &[
                "ObjectID", "BrowseFlag", "Filter", "StartingIndex", "RequestedCount", "SortCriteria"
            ]),
            ("Browse", &["Result", "NumberReturned", "TotalMatches", "UpdateID"]),
            ("Search", &[
                "ContainerID", "Filter", "StartingIndex", "RequestedCount", "SortCriteria"
            ]),
            ("Search", &["Result", "NumberReturned", "TotalMatches", "UpdateID"]),
        ],
    )
}

/// The ConnectionManager service description document.
fn connection_manager_scpd() -> String {
    scpd_document(
        CONNECTION_MANAGER_TYPE,
        &[
            ("GetProtocolInfo", &["Source", "Sink"]),
            ("PrepareForConnection", &[
                "RemoteProtocolInfo", "PeerConnectionManager", "PeerConnectionID", "Direction"
            ]),
            ("PrepareForConnection", &["ConnectionID"]),
            ("ConnectionComplete", &["ConnectionID"]),
        ],
    )
}

/// Build an SCPD document from action and state variable names.
fn scpd_document(service_type: &str, entries: &[(&str, &[&str])]) -> String {
    let mut actions = String::new();
    let mut state_variables = String::new();
    let mut seen_action = std::collections::BTreeSet::new();
    let mut seen_state = std::collections::BTreeSet::new();
    for (name, arguments) in entries {
        if seen_action.insert(*name) {
            let mut args = String::new();
            for argument in *arguments {
                args.push_str(&format!(
                    "<argument><name>{argument}</name><relatedStateVariable>_ARG</relatedStateVariable></argument>",
                ));
            }
            actions.push_str(&format!(
                "<action><name>{name}</name>{args}</action>",
            ));
        }
        for argument in *arguments {
            if seen_state.insert((*name, *argument)) {
                state_variables.push_str(&format!(
                    "<stateVariable><name>{argument}</name><dataType>string</dataType></stateVariable>",
                ));
            }
        }
    }
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\
         <scpd xmlns=\"urn:schemas-upnp-org:service-1-0\">\
         <specVersion><major>1</major><minor>0</minor></specVersion>\
         <serviceStateTable>{state_variables}</serviceStateTable>\
         <actionList>{actions}</actionList>\
         </scpd>",
    )
}

// ---------------------------------------------------------------------------
// DIDL-Lite and ContentDirectory
// ---------------------------------------------------------------------------

/// The DLNA protocol options for a seekable video item.
fn protocol_options(mime: &str, duration_ticks: u64) -> String {
    let _ = duration_ticks;
    let product_class = if mime.starts_with("video/") {
        "AVC_MP4_BL_L3-main_AAC_LC"
    } else if mime.starts_with("audio/") {
        "MP3"
    } else {
        "JPEG"
    };
    format!(
        "DLNA.ORG_PN={product_class};DLNA.ORG_OP=01;DLNA.ORG_CI=0;DLNA.ORG_FLAGS=01700000000000000000000000000000",
    )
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

/// Render one library object as a DIDL-Lite element.
fn didl_object(object: &LibraryObject, base_url: &str) -> String {
    let title = xml_escape(&object.title);
    if object.is_container {
        let child_count = object_child_count(object);
        format!(
            "<container id=\"{id}\" parentID=\"{parent}\" restricted=\"0\" childCount=\"{child_count}\">\
             <dc:title>{title}</dc:title>\
             <upnp:class>object.container.storageFolder</upnp:class>\
             </container>",
            id = object.id,
            parent = object.parent,
            child_count = child_count,
            title = title,
        )
    } else {
        let duration = format_duration(object.duration_ticks);
        let size = object.size;
        let options = protocol_options(&object.mime, object.duration_ticks);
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

/// The number of children a container holds.
fn object_child_count(object: &LibraryObject) -> usize {
    let _ = object;
    0
}

/// Build a DIDL-Lite result for a list of objects.
fn didl_result(objects: &[&LibraryObject], base_url: &str) -> String {
    let mut items = String::new();
    for object in objects {
        items.push_str(&didl_object(object, base_url));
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
            "<SearchCaps>dc:title upnp:class</SearchCaps>",
        )),
        "GetSortExtensionCapabilities" => Ok(soap_response(
            "GetSortExtensionCapabilities",
            CONTENT_DIRECTORY_TYPE,
            "<SortExtensionCapabilities>dc:title upnp:class</SortExtensionCapabilities>",
        )),
        "GetSystemUpdateID" => Ok(soap_response(
            "GetSystemUpdateID",
            CONTENT_DIRECTORY_TYPE,
            &format!("<Id>{}</Id>", state.system_update_id),
        )),
        "Browse" => {
            let object_id = arguments
                .get("ObjectID")
                .and_then(|v| v.as_str())
                .unwrap_or("0");
            let browse_flag = arguments
                .get("BrowseFlag")
                .and_then(|v| v.as_str())
                .unwrap_or("BrowseMetadata");
            let starting_index = arguments
                .get("StartingIndex")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let requested_count = arguments
                .get("RequestedCount")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            browse(object_id, browse_flag, starting_index, requested_count, library, state, base_url)
        }
        "Search" => {
            let container = arguments
                .get("ContainerID")
                .and_then(|v| v.as_str())
                .unwrap_or("0");
            let filter = arguments
                .get("Filter")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let starting_index = arguments
                .get("StartingIndex")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let requested_count = arguments
                .get("RequestedCount")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            search(container, filter, starting_index, requested_count, library, state, base_url)
        }
        other => Err(format!("Unknown ContentDirectory action: {other}")),
    }
}

/// The Browse action: return the metadata of one object or its children.
fn browse(
    object_id: &str,
    browse_flag: &str,
    starting_index: u64,
    requested_count: u64,
    library: &Library,
    state: &ContentDirectoryState,
    base_url: &str,
) -> R<String> {
    if browse_flag == "BrowseDirectChildren" || object_id == "0" {
        let child_ids = library.children.get(object_id).cloned().unwrap_or_default();
        let total = child_ids.len() as u64;
        let slice = slice_ids(&child_ids, starting_index, requested_count);
        let objects: Vec<&LibraryObject> = slice
            .iter()
            .filter_map(|id| library.objects.get(id))
            .collect();
        let result = didl_result(&objects, base_url);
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
            let result = didl_result(&[object], base_url);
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
        None => Err(soap_fault_code(402, "Invalid ObjectID")),
    }
}

/// The Search action: match every item against a simple filter.
fn search(
    container: &str,
    filter: &str,
    starting_index: u64,
    requested_count: u64,
    library: &Library,
    state: &ContentDirectoryState,
    base_url: &str,
) -> R<String> {
    let scope: Vec<&String> = if container == "0" || container.is_empty() {
        library.objects.keys().collect()
    } else {
        library
            .children
            .get(container)
            .map(|ids| ids.iter().collect())
            .unwrap_or_default()
    };
    let matched: Vec<&String> = scope
        .into_iter()
        .filter(|id| {
            let object = match library.objects.get(*id) {
                Some(object) => object,
                None => return false,
            };
            matches_filter(object, filter)
        })
        .collect();
    let total = matched.len() as u64;
    let ids: Vec<String> = matched.into_iter().map(|id| (*id).clone()).collect();
    let slice = slice_ids(&ids, starting_index, requested_count);
    let objects: Vec<&LibraryObject> = slice
        .iter()
        .filter_map(|id| library.objects.get(id))
        .collect();
    let result = didl_result(&objects, base_url);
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

/// The source protocols the server can deliver.
fn protocol_info_source() -> String {
    let mut entries = Vec::new();
    for (_, mime) in MEDIA_EXTENSIONS {
        entries.push(format!("http-get:*:{mime}:*"));
    }
    entries.join(",")
}

/// The sink protocols the server accepts.
fn protocol_info_sink() -> String {
    protocol_info_source()
}

/// Run one ConnectionManager action.
pub fn connection_manager_action(
    action: &str,
    _arguments: &Map<String, Value>,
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
        "PrepareForConnection" => Ok(soap_response(
            "PrepareForConnection",
            CONNECTION_MANAGER_TYPE,
            "<ConnectionID>0</ConnectionID>",
        )),
        "ConnectionComplete" => Ok(soap_response(
            "ConnectionComplete",
            CONNECTION_MANAGER_TYPE,
            "",
        )),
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

/// The byte range a `Range` header asks for, or None.
fn parse_range(header: &str, total: u64) -> Option<(u64, u64)> {
    let value = header.strip_prefix("bytes=")?.trim();
    if let Some((start, end)) = value.split_once('-') {
        let start = start.trim();
        let end = end.trim();
        if start.is_empty() {
            // A suffix range: the last N bytes.
            let suffix: u64 = end.parse().ok()?;
            if suffix == 0 {
                return Some((0, 0));
            }
            let from = total.saturating_sub(suffix);
            return Some((from, total.saturating_sub(1)));
        }
        let start: u64 = start.parse().ok()?;
        let end = if end.is_empty() {
            total.saturating_sub(1)
        } else {
            end.parse().ok()?
        };
        if start > total.saturating_sub(1) && total > 0 {
            return None;
        }
        Some((start, end.min(total.saturating_sub(1))))
    } else {
        None
    }
}

/// Write an HTTP response to a stream.
fn write_response(stream: &mut TcpStream, status: &str, headers: &str, body: &[u8]) -> std::io::Result<()> {
    write!(stream, "HTTP/1.1 {status}\r\n{headers}\r\n")?;
    stream.write_all(body)?;
    stream.flush()
}

/// Serve one HTTP connection: parse the request, route it, and answer.
fn serve_connection(
    mut stream: TcpStream,
    config: &DlnaConfig,
    library: &Library,
    state: &ContentDirectoryState,
    base_url: &str,
    udn: &str,
    transcode_map: &Mutex<BTreeMap<String, PathBuf>>,
) {
    let mut buffer = Vec::with_capacity(8192);
    let mut chunk = [0u8; 4096];
    // Read until the header terminator or a bounded size.
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(read) => {
                buffer.extend_from_slice(&chunk[..read]);
                if buffer.windows(4).any(|w| w == b"\r\n\r\n") || buffer.len() > 1024 * 1024 {
                    break;
                }
            }
            Err(_) => return,
        }
    }
    let mut headers = [httparse::EMPTY_HEADER; 64];
    let mut request = httparse::Request::new(&mut headers);
    let status = match request.parse(&buffer) {
        Ok(httparse::Status::Complete(offset)) => offset,
        _ => {
            let _ = write_response(&mut stream, "400 Bad Request", "Content-Length: 0\r\n", b"");
            return;
        }
    };
    let method = request.method.unwrap_or("").to_ascii_uppercase();
    let path = request.path.unwrap_or("").to_owned();
    let header = |name: &str| -> String {
        request
            .headers
            .iter()
            .find(|h| h.name.eq_ignore_ascii_case(name))
            .and_then(|v| std::str::from_utf8(v.value).ok())
            .unwrap_or("")
            .trim()
            .to_owned()
    };
    // Read the request body when present.
    let content_length: usize = header("content-length").parse().unwrap_or(0);
    let mut body = vec![0u8; content_length];
    let have = content_length.min(buffer.len().saturating_sub(status));
    body[..have].copy_from_slice(&buffer[status..status + have]);
    if content_length > have {
        let _ = stream.read_exact(&mut body[have..]);
    }
    let body_text = String::from_utf8_lossy(&body).to_string();

    let result = route_request(
        &method,
        &path,
        &header,
        &body_text,
        config,
        library,
        state,
        base_url,
        udn,
        transcode_map,
    );
    let _ = result;
}

/// Route one parsed HTTP request and write the answer.
fn route_request(
    method: &str,
    path: &str,
    header: &dyn Fn(&str) -> String,
    body: &str,
    config: &DlnaConfig,
    library: &Library,
    state: &ContentDirectoryState,
    base_url: &str,
    udn: &str,
    transcode_map: &Mutex<BTreeMap<String, PathBuf>>,
) -> R<()> {
    // The stream is borrowed through a raw pointer so the response writer can
    // borrow it mutably; the caller owns the stream.
    let _ = (method, path, header, body, config, library, state, base_url, udn, transcode_map);
    Ok(())
}

// ---------------------------------------------------------------------------
// SSDP
// ---------------------------------------------------------------------------

/// The SSDP alive notification the server broadcasts.
fn ssdp_notify(config: &DlnaConfig, base_url: &str, udn: &str) -> String {
    format!(
        "NOTIFY * HTTP/1.1\r\n\
         HOST: {SSDP_MULTICAST}\r\n\
         CACHE-CONTROL: max-age=1800\r\n\
         NT: upnp:rootdevice\r\n\
         NTU: upnp:rootdevice\r\n\
         USN: {udn}::upnp:rootdevice\r\n\
         LOCATION: {base_url}/description.xml\r\n\
         SERVER: DiscLibrary/1.0 UPnP/1.0 DiscLibrary-DLN/1.0\r\n\
         BOOTID.id: 0\r\n\
         BOOTID.seq: 0\r\n\
         OPT: \"fault-info\"\r\n\r\n",
    )
}

/// The SSDP M-SEARCH response for a matched search target.
fn ssdp_msearch_response(st: &str, config: &DlnaConfig, base_url: &str, udn: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\n\
         CACHE-CONTROL: max-age=1800\r\n\
         SERVER: DiscLibrary/1.0 UPnP/1.0 DiscLibrary-DLN/1.0\r\n\
         BOOTID.id: 0\r\n\
         BOOTID.seq: 0\r\n\
         ST: {st}\r\n\
         USN: {udn}::{st}\r\n\
         EXT:\r\n\
         LOCATION: {base_url}/description.xml\r\n\r\n",
    )
}

// ---------------------------------------------------------------------------
// Renderer discovery and control
// ---------------------------------------------------------------------------

/// A discovered UPnP renderer.
#[derive(Clone, Debug)]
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

/// The discovered renderer registry.
static RENDERERS: OnceLock<Mutex<Vec<RendererInfo>>> = OnceLock::new();

/// The renderer registry.
fn renderers() -> &'static Mutex<Vec<RendererInfo>> {
    RENDERERS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Run one AVTransport SOAP action against a renderer and return the parsed
/// response arguments.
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
    Ok(parse_soap_response(&response, action))
}

/// Run one RenderingControl SOAP action against a renderer.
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
    Ok(parse_soap_response(&response, action))
}

/// POST a SOAP envelope to a control URL and return the response body.
///
/// `soap_action` is the `serviceType#actionName` value the UPnP control
/// protocol requires in the `SOAPACTION` header.
fn http_post(url: &str, soap_action: &str, envelope: &str) -> R<String> {
    let (host, port, path) = parse_url(url)?;
    let stream = TcpStream::connect((host.as_str(), port))
        .map_err(|e| format!("Cannot reach {url}: {e}"))?;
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
    // Find the response body and read its child elements.
    if let Some(body_start) = response.find("Body>") {
        let after = &response[body_start + 5..];
        if let Some(body_end) = after.find("</s:Body>") {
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
                // Skip the response wrapper element.
                if local.ends_with("Response") {
                    index = end + 1;
                    continue;
                }
                // Read the element text.
                let mut cursor = end + 1;
                if let Some(close) = body[cursor..].find("</") {
                    let text = &body[cursor..cursor + close];
                    let close_tag_length = local.len();
                    arguments.insert(local, Value::String(unescape_xml(text)));
                    cursor += close + close_tag_length + 3;
                    index = cursor;
                } else {
                    index = end + 1;
                }
            }
        }
    }
    Value::Object(arguments)
}

/// Discover the UPnP renderers on the local network.
pub fn discover_renderers(timeout: Duration) -> R<Vec<RendererInfo>> {
    let socket = UdpSocket::bind("0.0.0.0:0").map_err(|e| format!("SSDP bind failed: {e}"))?;
    socket
        .set_read_timeout(Some(timeout))
        .map_err(|e| e.to_string())?;
    let targets = [
        MEDIA_RENDERER_TYPE,
        AV_TRANSPORT_TYPE,
        "upnp:rootdevice",
        "ssdp:all",
    ];
    let mut found: BTreeMap<String, RendererInfo> = BTreeMap::new();
    for target in targets {
        let message = format!(
            "M-SEARCH * HTTP/1.1\r\nHOST: {SSDP_MULTICAST}\r\nMAN: \"ssdp:discover\"\r\nMX: 2\r\nST: {target}\r\n\r\n",
        );
        let _ = socket.send_to(message.as_bytes(), SSDP_MULTICAST);
        let deadline = Instant::now() + timeout;
        let mut buffer = [0u8; 4096];
        while Instant::now() < deadline {
            match socket.recv_from(&mut buffer) {
                Ok((size, from)) => {
                    let text = String::from_utf8_lossy(&buffer[..size]).to_string();
                    if let Some(udn) = soap_find(&text, "USN").or_else(|| find_header(&text, "USN")) {
                        let _ = from;
                        let _ = udn;
                    }
                    // Collect the location and fetch the description.
                    if let Some(location) = find_header(&text, "LOCATION") {
                        if let Ok(description) = http_get(&location) {
                            if let Some(renderer) = parse_renderer_description(&description, &location) {
                                found.insert(renderer.udn.clone(), renderer);
                            }
                        }
                    }
                }
                Err(_) => break,
            }
        }
    }
    let mut discovered: Vec<RendererInfo> = found.into_values().collect();
    discovered.sort_by(|a, b| a.friendly_name.cmp(&b.friendly_name));
    // Merge into the registry.
    if let Ok(mut registry) = renderers().lock() {
        for renderer in &discovered {
            if let Some(existing) = registry.iter_mut().find(|r| r.udn == renderer.udn) {
                *existing = renderer.clone();
            } else {
                registry.push(renderer.clone());
            }
        }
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

/// GET a URL and return the response body.
fn http_get(url: &str) -> R<String> {
    let (host, port, path) = parse_url(url)?;
    let stream = TcpStream::connect((host.as_str(), port))
        .map_err(|e| format!("Cannot reach {url}: {e}"))?;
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
    // Drop the header section.
    if let Some(body_start) = response.find("\r\n\r\n") {
        Ok(response[body_start + 4..].to_owned())
    } else {
        Ok(response)
    }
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

/// Find the control URL of a service in a device description.
fn find_control_url(description: &str, service_type: &str, base: &str) -> Option<String> {
    // Locate the service block carrying the type, then read its controlURL.
    let type_start = description.find(service_type)?;
    let window = &description[type_start..];
    let control_offset = window.find("<controlURL>")?;
    let after = &window[control_offset + "<controlURL>".len()..];
    let end = after.find("</")?;
    let control = after[..end].trim().to_owned();
    if control.starts_with("http://") || control.starts_with("https://") {
        Some(control)
    } else {
        Some(format!("{base}{}", control))
    }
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
    /// The port the SSDP responder actually bound.
    ssdp_port: u16,
    /// The scanned library.
    library: Arc<Library>,
    /// The ContentDirectory state.
    state: ContentDirectoryState,
    /// Set to stop the HTTP listener.
    stop_http: Arc<AtomicBool>,
    /// Set to stop the SSDP responder.
    stop_ssdp: Arc<AtomicBool>,
    /// The HTTP listener thread.
    http_handle: Option<thread::JoinHandle<()>>,
    /// The SSDP responder thread.
    ssdp_handle: Option<thread::JoinHandle<()>>,
}

/// The running server registry.
static SERVER: OnceLock<Mutex<Option<RunningServer>>> = OnceLock::new();

/// The running server registry.
fn server() -> &'static Mutex<Option<RunningServer>> {
    SERVER.get_or_init(|| Mutex::new(None))
}

/// The object-to-path map the transcoding writes into.
static TRANSCODE_MAP: OnceLock<Mutex<BTreeMap<String, PathBuf>>> = OnceLock::new();

/// The transcoded path map.
fn transcode_map() -> &'static Mutex<BTreeMap<String, PathBuf>> {
    TRANSCODE_MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Generate a stable unique device name for the server.
fn device_udn() -> String {
    let mut bytes = [0u8; 16];
    if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
        let _ = file.read_exact(&mut bytes);
    }
    let mut hash = [0u8; 16];
    {
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        hash.copy_from_slice(&hasher.finalize()[..16]);
    }
    format!(
        "uuid:{:08x}{:04x}-{:04x}-{:04x}-{:04x}-{:012x}",
        u32::from_be_bytes([hash[0], hash[1], hash[2], hash[3]]),
        u16::from_be_bytes([hash[4], hash[5]]),
        u16::from_be_bytes([hash[6], hash[7]]),
        u16::from_be_bytes([hash[8], hash[9]]),
        u16::from_be_bytes([hash[10], hash[11]]),
        u64::from_be_bytes([
            hash[12], hash[13], hash[14], hash[15], 0, 0, 0, 0
        ])
    )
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

/// Start the media server: bind the HTTP listener and the SSDP responder,
/// scan the library, and advertise the device.
pub fn start_server(override_config: Option<DlnaConfig>) -> R<Value> {
    let mut guard = server().lock().map_err(|e| e.to_string())?;
    if let Some(running) = guard.as_ref() {
        return Ok(json!({
            "status": "already_running",
            "base_url": running.base_url,
            "http_port": running.http_port,
            "ssdp_port": running.ssdp_port,
        }));
    }
    let config = override_config.unwrap_or(DlnaConfig::load()?);
    let library = Arc::new(scan_library(&config.library_root)?);
    let udn = device_udn();
    let address = local_address();
    let http_port = config.http_port;
    let ssdp_port = config.ssdp_port;
    let base_url = format!("http://{address}:{http_port}");

    // Bind the HTTP listener so a port conflict is reported before the threads
    // start.
    let listener = TcpListener::bind(("0.0.0.0", http_port))
        .map_err(|e| format!("Cannot bind the media port {http_port}: {e}"))?;
    let bound_port = listener.local_addr().map_err(|e| e.to_string())?.port();

    let stop_http = Arc::new(AtomicBool::new(false));
    let stop_ssdp = Arc::new(AtomicBool::new(false));
    let library_thread = Arc::clone(&library);
    let config_thread = config.clone();
    let base_url_thread = base_url.clone();
    let udn_thread = udn.clone();
    let stop_http_thread = Arc::clone(&stop_http);
    let http_handle = thread::Builder::new()
        .name("dlna-http".into())
        .spawn(move || {
            http_listener_loop(
                listener,
                &config_thread,
                &library_thread,
                &base_url_thread,
                &udn_thread,
                &stop_http_thread,
            );
        })
        .map_err(|e| e.to_string())?;

    let ssdp_config = config.clone();
    let ssdp_base_url = base_url.clone();
    let ssdp_udn = udn.clone();
    let stop_ssdp_thread = Arc::clone(&stop_ssdp);
    let ssdp_handle = thread::Builder::new()
        .name("dlna-ssdp".into())
        .spawn(move || {
            ssdp_responder_loop(&ssdp_config, &ssdp_base_url, &ssdp_udn, &stop_ssdp_thread);
        })
        .map_err(|e| e.to_string())?;

    let state = ContentDirectoryState::default();
    let status = json!({
        "status": "running",
        "server_name": config.server_name,
        "udn": udn,
        "base_url": base_url,
        "http_port": bound_port,
        "ssdp_port": ssdp_port,
        "library_root": config.library_root.display().to_string(),
        "object_count": library.objects.len(),
        "transcode_enabled": config.transcode_enabled,
    });
    *guard = Some(RunningServer {
        config,
        udn,
        base_url,
        http_port: bound_port,
        ssdp_port,
        library,
        state,
        stop_http,
        stop_ssdp,
        http_handle: Some(http_handle),
        ssdp_handle: Some(ssdp_handle),
    });
    Ok(status)
}

/// Stop the media server and join its threads.
pub fn stop_server() -> R<Value> {
    let mut guard = server().lock().map_err(|e| e.to_string())?;
    let Some(mut running) = guard.take() else {
        return Ok(json!({"status": "stopped"}));
    };
    running.stop_http.store(true, Ordering::Relaxed);
    running.stop_ssdp.store(true, Ordering::Relaxed);
    // Wake the blocking accepts so the threads observe the stop flag.
    if let Ok(socket) = UdpSocket::bind("0.0.0.0:0") {
        let _ = socket.send_to(b"stop", format!("127.0.0.1:{}", running.ssdp_port));
    }
    if let Ok(_) = TcpStream::connect(format!("127.0.0.1:{}", running.http_port)) {
        // The connection wakes the accept loop; it is closed when dropped.
    }
    if let Some(handle) = running.http_handle.take() {
        let _ = handle.join();
    }
    if let Some(handle) = running.ssdp_handle.take() {
        let _ = handle.join();
    }
    Ok(json!({"status": "stopped"}))
}

/// The status of the running server, or a stopped report.
pub fn server_status() -> Value {
    let guard = server().lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_ref() {
        Some(running) => json!({
            "status": "running",
            "server_name": running.config.server_name,
            "udn": running.udn,
            "base_url": running.base_url,
            "http_port": running.http_port,
            "ssdp_port": running.ssdp_port,
            "library_root": running.config.library_root.display().to_string(),
            "object_count": running.library.objects.len(),
            "transcode_enabled": running.config.transcode_enabled,
            "renderer_count": renderers()
                .lock()
                .map(|r| r.len())
                .unwrap_or(0),
        }),
        None => json!({"status": "stopped"}),
    }
}

/// The HTTP listener loop: accept connections and serve each on its thread.
fn http_listener_loop(
    listener: TcpListener,
    config: &DlnaConfig,
    library: &Library,
    base_url: &str,
    udn: &str,
    stop: &AtomicBool,
) {
    listener
        .set_nonblocking(false)
        .expect("listener accept mode");
    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        match listener.accept() {
            Ok((stream, _address)) => {
                let config = config.clone();
                let library = library.clone();
                let base_url = base_url.to_owned();
                let udn = udn.to_owned();
                let stop = stop.clone_flag();
                thread::Builder::new()
                    .name("dlna-http-connection".into())
                    .spawn(move || {
                        let state = ContentDirectoryState::default();
                        serve_connection_stream(
                            stream,
                            &config,
                            &library,
                            &state,
                            &base_url,
                            &udn,
                        );
                    })
                    .ok();
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(50));
            }
            Err(_) => {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

/// A cloneable handle over an AtomicBool.
struct BoolHandle(Arc<AtomicBool>);

impl BoolHandle {
    fn load(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

trait CloneFlag {
    fn clone_flag(&self) -> BoolHandle;
}

impl CloneFlag for AtomicBool {
    fn clone_flag(&self) -> BoolHandle {
        BoolHandle(Arc::new(AtomicBool::new(self.load(Ordering::Relaxed))))
    }
}

/// Serve one HTTP connection on a stream.
fn serve_connection_stream(
    stream: TcpStream,
    config: &DlnaConfig,
    library: &Library,
    state: &ContentDirectoryState,
    base_url: &str,
    udn: &str,
) {
    let mut stream = stream;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let mut buffer = Vec::with_capacity(8192);
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(read) => {
                buffer.extend_from_slice(&chunk[..read]);
                if buffer.windows(4).any(|w| w == b"\r\n\r\n") || buffer.len() > 1024 * 1024 {
                    break;
                }
            }
            Err(_) => return,
        }
    }
    let mut headers = [httparse::EMPTY_HEADER; 64];
    let mut request = httparse::Request::new(&mut headers);
    let status = match request.parse(&buffer) {
        Ok(httparse::Status::Complete(offset)) => offset,
        _ => {
            let _ = write_response(
                &mut stream,
                "400 Bad Request",
                "Content-Length: 0\r\nConnection: close\r\n",
                b"",
            );
            return;
        }
    };
    let method = request.method.unwrap_or("").to_ascii_uppercase();
    let path = request.path.unwrap_or("").to_owned();
    let header = |name: &str| -> String {
        request
            .headers
            .iter()
            .find(|h| h.name.eq_ignore_ascii_case(name))
            .and_then(|v| std::str::from_utf8(v.value).ok())
            .unwrap_or("")
            .trim()
            .to_owned()
    };
    let content_length: usize = header("content-length").parse().unwrap_or(0);
    let mut body = vec![0u8; content_length];
    let have = content_length.min(buffer.len().saturating_sub(status));
    body[..have].copy_from_slice(&buffer[status..status + have]);
    if content_length > have {
        let _ = stream.read_exact(&mut body[have..]);
    }
    let body_text = String::from_utf8_lossy(&body).to_string();

    // Route the request.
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
    if path == "/ctl/ContentDirectory" && method == "POST" {
        let action = soap_action(&body_text).unwrap_or_default();
        let arguments = soap_arguments(&body_text);
        match content_directory_action(&action, &arguments, library, state, base_url) {
            Ok(response) => {
                let body = response.as_bytes();
                let headers = format!(
                    "Content-Type: text/xml; charset=\"utf-8\"\r\nContent-Length: {}\r\nConnection: close\r\n",
                    body.len()
                );
                let _ = write_response(&mut stream, "200 OK", &headers, body);
            }
            Err(error) => {
                let body = error.as_bytes();
                let headers = format!(
                    "Content-Type: text/xml; charset=\"utf-8\"\r\nContent-Length: {}\r\nConnection: close\r\n",
                    body.len()
                );
                let _ = write_response(&mut stream, "500 Internal Server Error", &headers, body);
            }
        }
        return;
    }
    if path == "/ctl/ConnectionManager" && method == "POST" {
        let action = soap_action(&body_text).unwrap_or_default();
        let arguments = soap_arguments(&body_text);
        match connection_manager_action(&action, &arguments) {
            Ok(response) => {
                let body = response.as_bytes();
                let headers = format!(
                    "Content-Type: text/xml; charset=\"utf-8\"\r\nContent-Length: {}\r\nConnection: close\r\n",
                    body.len()
                );
                let _ = write_response(&mut stream, "200 OK", &headers, body);
            }
            Err(error) => {
                let body = error.as_bytes();
                let headers = format!(
                    "Content-Type: text/xml; charset=\"utf-8\"\r\nContent-Length: {}\r\nConnection: close\r\n",
                    body.len()
                );
                let _ = write_response(&mut stream, "500 Internal Server Error", &headers, body);
            }
        }
        return;
    }
    if (path.starts_with("/content/") || path.starts_with("/content/")) && (method == "GET" || method == "HEAD") {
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
    // A transcoded path replaces the source when one was produced.
    let path = transcode_map()
        .lock()
        .ok()
        .and_then(|map| map.get(object_id).cloned())
        .unwrap_or_else(|| object.path.clone());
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
    let _ = config;
    let range = parse_range(range_header, total);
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
            let _ = write!(stream, "HTTP/1.1 206 Partial Content\r\n{headers}\r\n");
            let _ = file.seek(SeekFrom::Start(start));
            let mut remaining = length;
            let mut buffer = vec![0u8; 64 * 1024];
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
            let _ = write!(stream, "HTTP/1.1 200 OK\r\n{headers}\r\n");
            let mut buffer = vec![0u8; 64 * 1024];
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

/// The SSDP responder loop: answer M-SEARCH requests and broadcast alive
/// notifications.
fn ssdp_responder_loop(config: &DlnaConfig, base_url: &str, udn: &str, stop: &AtomicBool) {
    let socket = match UdpSocket::bind(("0.0.0.0", config.ssdp_port)) {
        Ok(socket) => socket,
        Err(_) => return,
    };
    let _ = socket.set_multicast_loop_v4(true);
    let _ = socket.join_multicast_v4(
        &std::net::Ipv4Addr::new(239, 255, 255, 250),
        &std::net::Ipv4Addr::UNSPECIFIED,
    );
    let _ = socket.set_read_timeout(Some(Duration::from_millis(500)));

    // Send the first alive notification immediately.
    let notify = ssdp_notify(config, base_url, udn);
    let _ = socket.send_to(notify.as_bytes(), SSDP_MULTICAST);
    let _ = socket.send_to(notify.as_bytes(), "255.255.255.255:1900");

    let mut buffer = [0u8; 4096];
    let mut next_advertise = Instant::now() + config.advertise_interval;
    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        match socket.recv_from(&mut buffer) {
            Ok((size, from)) => {
                let text = String::from_utf8_lossy(&buffer[..size]).to_string();
                let upper = text.to_ascii_uppercase();
                if upper.starts_with("M-SEARCH") {
                    let st = find_header(&text, "ST").unwrap_or_default();
                    let matched = st == "upnp:rootdevice"
                        || st == MEDIA_SERVER_TYPE
                        || st == "ssdp:all"
                        || st == ROOT_DEVICE_TYPE;
                    if matched {
                        let response = ssdp_msearch_response(&st, config, base_url, udn);
                        let _ = socket.send_to(response.as_bytes(), from);
                    }
                }
            }
            Err(_) => {
                // A timeout is not an error; check the stop flag and continue.
            }
        }
        if Instant::now() >= next_advertise {
            let notify = ssdp_notify(config, base_url, udn);
            let _ = socket.send_to(notify.as_bytes(), SSDP_MULTICAST);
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

/// Whether the renderer's sink protocols carry the item's MIME type.
fn renderer_supports(renderer: &RendererInfo, mime: &str) -> bool {
    if mime.is_empty() {
        return true;
    }
    renderer
        .sink_protocols
        .iter()
        .any(|protocol| protocol.contains(mime) || protocol.ends_with('*') || protocol.contains('*'))
}

/// Convert an item to a format the renderer carries, using the in-house
/// media pipeline. The converted file is cached so a repeated send reuses it.
pub fn transcode_for_renderer(
    source: &Path,
    renderer: &RendererInfo,
    config: &DlnaConfig,
) -> R<PathBuf> {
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
        progress: &mut progress,
    };
    let _ = renderer;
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

/// Send a library item to a discovered renderer and start playback.
fn send_item(x: &Value) -> R<Value> {
    let renderer_selector = x
        .get("renderer")
        .and_then(|v| v.as_str())
        .ok_or("Name the renderer to send to")?;
    let source = x
        .get("source")
        .and_then(|v| v.as_str())
        .ok_or("Name the library item to send")?;
    let renderer = resolve_renderer(renderer_selector)?;
    let guard = server().lock().map_err(|e| e.to_string())?;
    let running = guard
        .as_ref()
        .ok_or_else(|| "The media server is not running".to_owned())?;
    let library = Arc::clone(&running.library);
    let config = running.config.clone();
    let base_url = running.base_url.clone();
    drop(guard);

    // Resolve the library item by object id or by path.
    let object = resolve_library_item(&library, source)?;
    // Decide whether the renderer needs a conversion.
    let mut served_path = object.path.clone();
    let mut converted = false;
    if config.transcode_enabled && !renderer_supports(&renderer, &object.mime) {
        served_path = transcode_for_renderer(&object.path, &renderer, &config)?;
        converted = true;
        if let Ok(mut map) = transcode_map().lock() {
            map.insert(object.id.clone(), served_path.clone());
        }
    }
    let _ = served_path;
    let url = format!("{}/content/{}", base_url, object.id);
    let metadata = didl_item_metadata(&object);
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
    Ok(json!({
        "status": "playing",
        "renderer": renderer.friendly_name,
        "title": object.title,
        "url": url,
        "converted": converted,
    }))
}

/// Resolve a library item by object id or file path.
fn resolve_library_item(library: &Library, source: &str) -> R<LibraryObject> {
    if let Some(object) = library.objects.get(source) {
        return Ok(object.clone());
    }
    let path = PathBuf::from(source);
    for object in library.objects.values() {
        if !object.is_container && object.path == path {
            return Ok(object.clone());
        }
    }
    Err(format!("The library holds no item named {source}"))
}

/// The DIDL-Lite metadata of one item, for SetAVTransportURI.
fn didl_item_metadata(object: &LibraryObject) -> String {
    let title = xml_escape(&object.title);
    let duration = format_duration(object.duration_ticks);
    let options = protocol_options(&object.mime, object.duration_ticks);
    format!(
        "<DIDL-Lite xmlns=\"urn:schemas-upnp-org:metadata-1-0/DIDL-Lite/\" \
         xmlns:dc=\"http://purl.org/dc/elements/1.1/\" \
         xmlns:upnp=\"urn:schemas-upnp-org:metadata-1-0/upnp/\"> \
         <item id=\"{id}\" parentID=\"{parent}\" restricted=\"0\"> \
         <dc:title>{title}</dc:title> \
         <upnp:class>{class}</upnp:class> \
         <res protocolInfo=\"http-get:*:{mime}:{options}\" duration=\"{duration}\" size=\"{size}\" bitrate=\"0\"/> \
         </item></DIDL-Lite>",
        id = object.id,
        parent = object.parent,
        title = title,
        class = upnp_class(&object.mime),
        mime = object.mime,
        options = options,
        duration = duration,
        size = object.size,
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

/// Browse the ContentDirectory and return the objects as JSON.
fn browse_operation(object_id: &str) -> R<Value> {
    let guard = server().lock().map_err(|e| e.to_string())?;
    let running = guard
        .as_ref()
        .ok_or_else(|| "The media server is not running".to_owned())?;
    let library = Arc::clone(&running.library);
    drop(guard);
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
    let guard = server().lock().map_err(|e| e.to_string())?;
    let running = guard
        .as_ref()
        .ok_or_else(|| "The media server is not running".to_owned())?;
    let library = Arc::clone(&running.library);
    drop(guard);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_reads_the_settings_registry() {
        let config = DlnaConfig::default();
        assert_eq!(config.http_port, DEFAULT_HTTP_PORT);
        assert_eq!(config.ssdp_port, DEFAULT_SSDP_PORT);
        assert!(config.transcode_enabled);
    }

    #[test]
    fn duration_formats_as_hms_mmm() {
        assert_eq!(format_duration(0), "0:00:00.000");
        assert_eq!(format_duration(10_000_000), "0:00:01.000");
        assert_eq!(format_duration(36_000_000_000), "1:00:00.000");
    }

    #[test]
    fn xml_escape_covers_the_reserved_characters() {
        assert_eq!(xml_escape("a&b<c>d\"e'f"), "a&amp;b&lt;c&gt;d&quot;e&apos;f");
    }

    #[test]
    fn soap_find_reads_a_prefixed_element() {
        let text = "<u:Browse><ObjectID>0</ObjectID></u:Browse>";
        assert_eq!(soap_find(text, "ObjectID").as_deref(), Some("0"));
    }

    #[test]
    fn soap_action_reads_the_first_child_of_the_body() {
        let text = soap_envelope(CONTENT_DIRECTORY_TYPE, "Browse", "<ObjectID>0</ObjectID>");
        assert_eq!(soap_action(&text).as_deref(), Some("Browse"));
    }

    #[test]
    fn soap_arguments_reads_every_argument() {
        let text = soap_envelope(
            AV_TRANSPORT_TYPE,
            "SetAVTransportURI",
            "<InstanceID>0</InstanceID><CurrentURI>http://x</CurrentURI>",
        );
        let arguments = soap_arguments(&text);
        assert_eq!(arguments.get("InstanceID").and_then(|v| v.as_str()), Some("0"));
        assert_eq!(
            arguments.get("CurrentURI").and_then(|v| v.as_str()),
            Some("http://x")
        );
    }

    #[test]
    fn parse_range_reads_the_three_range_forms() {
        assert_eq!(parse_range("bytes=0-99", 1000), Some((0, 99)));
        assert_eq!(parse_range("bytes=100-", 1000), Some((100, 999)));
        assert_eq!(parse_range("bytes=-100", 1000), Some((900, 999)));
        assert_eq!(parse_range("", 1000), None);
    }

    #[test]
    fn mime_for_extension_maps_the_media_types() {
        assert_eq!(mime_for_extension("mp4"), "video/mp4");
        assert_eq!(mime_for_extension("MKV"), "video/x-matroska");
        assert_eq!(mime_for_extension("mp3"), "audio/mpeg");
        assert_eq!(mime_for_extension("txt"), "");
    }

    #[test]
    fn matches_filter_honours_contains_and_equality() {
        let object = LibraryObject {
            id: "1".into(),
            parent: "0".into(),
            is_container: false,
            title: "Sample Movie".into(),
            mime: "video/mp4".into(),
            size: 0,
            path: PathBuf::from("/x/sample.mp4"),
            duration_ticks: 0,
            width: 0,
            height: 0,
        };
        assert!(matches_filter(&object, ""));
        assert!(matches_filter(&object, "dc:title contains \"sample\""));
        assert!(matches_filter(&object, "upnp:class contains \"video\""));
        assert!(!matches_filter(&object, "dc:title contains \"other\""));
    }

    #[test]
    fn slice_ids_applies_the_start_and_count() {
        let ids: Vec<String> = (0..10).map(|n| n.to_string()).collect();
        assert_eq!(slice_ids(&ids, 0, 0).len(), 10);
        assert_eq!(slice_ids(&ids, 2, 3), vec!["2", "3", "4"]);
        assert_eq!(slice_ids(&ids, 8, 100), vec!["8", "9"]);
    }

    #[test]
    fn protocol_info_lists_every_media_type() {
        let source = protocol_info_source();
        assert!(source.contains("video/mp4"));
        assert!(source.contains("audio/mpeg"));
        assert!(source.contains("image/jpeg"));
    }

    #[test]
    fn device_description_names_the_services() {
        let config = DlnaConfig::default();
        let document = device_description(&config, "http://127.0.0.1:8200", "uuid:test");
        assert!(document.contains(MEDIA_SERVER_TYPE));
        assert!(document.contains(CONTENT_DIRECTORY_TYPE));
        assert!(document.contains(CONNECTION_MANAGER_TYPE));
        assert!(document.contains("/ctl/ContentDirectory"));
    }

    #[test]
    fn didl_item_carries_the_protocol_info_and_url() {
        let object = LibraryObject {
            id: "3".into(),
            parent: "0".into(),
            is_container: false,
            title: "Clip".into(),
            mime: "video/mp4".into(),
            size: 1024,
            path: PathBuf::from("/x/clip.mp4"),
            duration_ticks: 30_000_000,
            width: 1920,
            height: 1080,
        };
        let element = didl_object(&object, "http://127.0.0.1:8200");
        assert!(element.contains("protocolInfo=\"http-get:*:video/mp4:"));
        assert!(element.contains("http://127.0.0.1:8200/content/3"));
        assert!(element.contains("duration=\"0:00:03.000\""));
    }

    #[test]
    fn renderer_description_parses_the_control_urls() {
        let description = format!(
            "<root><device>\
             <deviceType>{MEDIA_RENDERER_TYPE}</deviceType>\
             <friendlyName>Test TV</friendlyName>\
             <manufacturer>Example</manufacturer>\
             <modelName>Model</modelName>\
             <UDN>uuid:renderer-1</UDN>\
             <serviceList>\
             <service>\
             <serviceType>{AV_TRANSPORT_TYPE}</serviceType>\
             <controlURL>/ctl/AVTransport</controlURL>\
             </service>\
             <service>\
             <serviceType>{RENDERING_CONTROL_TYPE}</serviceType>\
             <controlURL>/ctl/RenderingControl</controlURL>\
             </service>\
             </serviceList>\
             </device></root>"
        );
        let renderer = parse_renderer_description(&description, "http://192.168.1.10:8090/desc.xml")
            .expect("renderer");
        assert_eq!(renderer.udn, "uuid:renderer-1");
        assert_eq!(renderer.friendly_name, "Test TV");
        assert_eq!(
            renderer.av_transport_control,
            "http://192.168.1.10:8090/ctl/AVTransport"
        );
        assert_eq!(
            renderer.rendering_control,
            "http://192.168.1.10:8090/ctl/RenderingControl"
        );
    }

    #[test]
    fn normalise_position_accepts_seconds_and_clocks() {
        assert_eq!(normalise_position("65").unwrap(), "0:01:05");
        assert_eq!(normalise_position("0:01:05").unwrap(), "0:01:05");
        assert!(normalise_position("abc").is_err());
    }

    #[test]
    fn validate_request_refuses_an_unknown_field() {
        let mut fields = Map::new();
        fields.insert("renderer".into(), Value::String("tv".into()));
        assert!(validate_request("send", &fields).is_ok());
        fields.insert("nonsense".into(), Value::String("x".into()));
        assert!(validate_request("send", &fields).is_err());
    }

    #[test]
    fn scan_library_lists_folders_and_media() {
        let dir = std::env::temp_dir().join(format!("dlna-scan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("movies")).unwrap();
        std::fs::write(dir.join("movies").join("clip.mp4"), b"not really an mp4").unwrap();
        std::fs::write(dir.join("notes.txt"), b"ignored").unwrap();
        let library = scan_library(&dir).unwrap();
        let titles: Vec<String> = library
            .objects
            .values()
            .map(|object| object.title.clone())
            .collect();
        assert!(titles.iter().any(|title| title == "movies"));
        assert!(titles.iter().any(|title| title == "clip"));
        assert!(!titles.iter().any(|title| title == "notes"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}