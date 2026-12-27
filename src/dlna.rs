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
            dlna_profile: String::new(),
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
                        dlna_profile: String::new(),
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
                let (dlna_profile, duration_ticks, width, height) = probe_object(&path);
                library.objects.insert(
                    id.clone(),
                    LibraryObject {
                        id: id.clone(),
                        parent: parent_id.clone(),
                        is_container: false,
                        title: display_title(&path).to_owned(),
                        mime: mime_for_path(&path),
                        dlna_profile,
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
        &[
            ("GetSearchCapabilities", &["SearchCaps"]),
            ("GetSortExtensionCapabilities", &["SortExtensionCapabilities"]),
            ("GetSystemUpdateID", &["Id"]),
            ("GetContainerUpdateIDs", &[
                "ContainerID", "UpdateID", "ContainerUpdateIDs", "LastChange"
            ]),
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

/// Build an SCPD document from action and argument names. An action that
/// appears in several entries collects the arguments of all of them, so the
/// action list carries the inputs and the outputs together. Every argument
/// references the state variable that carries its name, so the service
/// state table and the action list agree.
fn scpd_document(entries: &[(&str, &[&str])]) -> String {
    let mut action_args: Vec<(&str, Vec<&str>)> = Vec::new();
    let mut state_variables = String::new();
    let mut seen_state = std::collections::BTreeSet::new();
    for (name, arguments) in entries {
        match action_args
            .iter_mut()
            .find(|(existing, _)| *existing == *name)
        {
            Some((_, collected)) => collected.extend_from_slice(arguments),
            None => action_args.push((*name, arguments.to_vec())),
        }
        for argument in *arguments {
            if seen_state.insert(*argument) {
                state_variables.push_str(&format!(
                    "<stateVariable><name>{argument}</name><dataType>string</dataType></stateVariable>",
                ));
            }
        }
    }
    let mut actions = String::new();
    for (name, arguments) in &action_args {
        let mut args = String::new();
        for argument in arguments {
            args.push_str(&format!(
                "<argument><name>{argument}</name><relatedStateVariable>{argument}</relatedStateVariable></argument>",
            ));
        }
        actions.push_str(&format!("<action><name>{name}</name>{args}</action>"));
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

/// The DLNA protocol options for one library item. The profile name carries
/// through when the source's codecs map onto a published profile and the
/// item is a JPEG; anything else leaves the protocol info without a
/// DLNA.ORG_PN rather than claiming a profile the renderer cannot verify.
fn protocol_options(object: &LibraryObject) -> String {
    let profile = if !object.dlna_profile.is_empty() {
        object.dlna_profile.clone()
    } else if object.mime == "image/jpeg" {
        "JPEG".to_owned()
    } else {
        String::new()
    };
    if profile.is_empty() {
        "DLNA.ORG_OP=01;DLNA.ORG_CI=0;DLNA.ORG_FLAGS=01700000000000000000000000000000".to_owned()
    } else {
        format!(
            "DLNA.ORG_PN={profile};DLNA.ORG_OP=01;DLNA.ORG_CI=0;DLNA.ORG_FLAGS=01700000000000000000000000000000",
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
                .filter(|id| !id.is_empty())
                .unwrap_or(&library.root);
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
    let scope: Vec<String> = if container == "0" || container.is_empty() {
        library_subtree(library, &library.root, true)
    } else {
        library_subtree(library, container, false)
    };
    let matched: Vec<String> = scope
        .into_iter()
        .filter(|id| {
            let object = match library.objects.get(id) {
                Some(object) => object,
                None => return false,
            };
            matches_filter(object, filter)
        })
        .collect();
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

/// The SSDP alive notification the server broadcasts.
fn ssdp_notify(base_url: &str, udn: &str) -> String {
    format!(
        "NOTIFY * HTTP/1.1\r\n\
         HOST: {SSDP_MULTICAST}\r\n\
         CACHE-CONTROL: max-age=1800\r\n\
         NT: upnp:rootdevice\r\n\
         NTU: upnp:rootdevice\r\n\
         USN: {udn}::upnp:rootdevice\r\n\
         LOCATION: {base_url}/description.xml\r\n\
         SERVER: DiscLibrary UPnP/1.0\r\n\
         BOOTID.id: 0\r\n\
         BOOTID.seq: 0\r\n\r\n",
    )
}

/// The SSDP M-SEARCH response for a matched search target.
fn ssdp_msearch_response(st: &str, base_url: &str, udn: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\n\
         CACHE-CONTROL: max-age=1800\r\n\
         SERVER: DiscLibrary UPnP/1.0\r\n\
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
/// protocol requires in the `SOAPACTION` header. A dead renderer must not
/// hang the caller, so the stream carries a bounded read and write timeout.
fn http_post(url: &str, soap_action: &str, envelope: &str) -> R<String> {
    let (host, port, path) = parse_url(url)?;
    let stream = TcpStream::connect((host.as_str(), port))
        .map_err(|e| format!("Cannot reach {url}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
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

/// Discover the UPnP renderers on the local network. Every search target
/// goes out first; the responses are then collected until the deadline, so
/// one slow device cannot hide the others. A device already in the registry
/// is replaced by its fresh description.
pub fn discover_renderers(timeout: Duration) -> R<Vec<RendererInfo>> {
    let socket = UdpSocket::bind("0.0.0.0:0").map_err(|e| format!("SSDP bind failed: {e}"))?;
    socket
        .set_read_timeout(Some(Duration::from_millis(250)))
        .map_err(|e| e.to_string())?;
    let targets = [
        MEDIA_RENDERER_TYPE,
        AV_TRANSPORT_TYPE,
        "upnp:rootdevice",
        "ssdp:all",
    ];
    for target in targets {
        let message = format!(
            "M-SEARCH * HTTP/1.1\r\nHOST: {SSDP_MULTICAST}\r\nMAN: \"ssdp:discover\"\r\nMX: 2\r\nST: {target}\r\n\r\n",
        );
        let _ = socket.send_to(message.as_bytes(), SSDP_MULTICAST);
    }
    let deadline = Instant::now() + timeout;
    let mut found: BTreeMap<String, RendererInfo> = BTreeMap::new();
    let mut seen_locations: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut buffer = [0u8; 4096];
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
                // answered.
                if !seen_locations.insert(location.clone()) {
                    continue;
                }
                if let Ok(description) = http_get(&location) {
                    if let Some(renderer) = parse_renderer_description(&description, &location) {
                        found.insert(renderer.udn.clone(), renderer);
                    }
                }
            }
            Err(_) => continue,
        }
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

/// GET a URL and return the response body, with a bounded read timeout.
fn http_get(url: &str) -> R<String> {
    http_get_full(url, Duration::from_secs(10)).map(|response| {
        // Drop the header section.
        match response.find("\r\n\r\n") {
            Some(body_start) => response[body_start + 4..].to_owned(),
            None => response,
        }
    })
}

/// GET a URL and return the complete response, header section included.
fn http_get_full(url: &str, timeout: Duration) -> R<String> {
    let (host, port, path) = parse_url(url)?;
    let stream = TcpStream::connect((host.as_str(), port))
        .map_err(|e| format!("Cannot reach {url}: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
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
    /// Set to stop the HTTP listener and the SSDP responder.
    stop: Arc<AtomicBool>,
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

/// Generate the stable unique device name for the server. The first start
/// saves it to disk, so a restart keeps the same identity and control
/// points keep their subscriptions.
fn device_udn() -> String {
    let path = crate::queue::home().join("dlna-udn.txt");
    if let Ok(saved) = std::fs::read_to_string(&path) {
        let saved = saved.trim().to_owned();
        if saved.starts_with("uuid:") && saved.len() > 5 {
            return saved;
        }
    }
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
    let udn = format!(
        "uuid:{:08x}{:04x}-{:04x}-{:04x}-{:04x}-{:012x}",
        u32::from_be_bytes([hash[0], hash[1], hash[2], hash[3]]),
        u16::from_be_bytes([hash[4], hash[5]]),
        u16::from_be_bytes([hash[6], hash[7]]),
        u16::from_be_bytes([hash[8], hash[9]]),
        u16::from_be_bytes([hash[10], hash[11]]),
        u64::from_be_bytes([
            hash[12], hash[13], hash[14], hash[15], 0, 0, 0, 0
        ])
    );
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(&path, &udn);
    udn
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

    let stop = Arc::new(AtomicBool::new(false));
    let library_thread = Arc::clone(&library);
    let config_thread = config.clone();
    let base_url_thread = base_url.clone();
    let udn_thread = udn.clone();
    let stop_http_thread = Arc::clone(&stop);
    let http_handle = thread::Builder::new()
        .name("dlna-http".into())
        .spawn(move || {
            http_listener_loop(
                listener,
                &config_thread,
                &library_thread,
                &base_url_thread,
                &udn_thread,
                stop_http_thread,
            );
        })
        .map_err(|e| e.to_string())?;

    let ssdp_config = config.clone();
    let ssdp_base_url = base_url.clone();
    let ssdp_udn = udn.clone();
    let stop_ssdp_thread = Arc::clone(&stop);
    let ssdp_handle = thread::Builder::new()
        .name("dlna-ssdp".into())
        .spawn(move || {
            ssdp_responder_loop(&ssdp_config, &ssdp_base_url, &ssdp_udn, &stop_ssdp_thread);
        })
        .map_err(|e| e.to_string())?;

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
        stop,
        http_handle: Some(http_handle),
        ssdp_handle: Some(ssdp_handle),
    });
    Ok(status)
}

/// Stop the media server and join its threads. When this process holds no
/// server, the configured port is asked to stop its own, so a stop from any
/// process reaches the server that is running.
pub fn stop_server() -> R<Value> {
    let mut guard = server().lock().map_err(|e| e.to_string())?;
    if let Some(mut running) = guard.take() {
        running.stop.store(true, Ordering::Relaxed);
        // Wake the blocking SSDP receive so the thread observes the stop
        // flag immediately.
        if let Ok(socket) = UdpSocket::bind("0.0.0.0:0") {
            let _ = socket.send_to(b"stop", format!("127.0.0.1:{}", running.ssdp_port));
        }
        if let Some(handle) = running.http_handle.take() {
            let _ = handle.join();
        }
        if let Some(handle) = running.ssdp_handle.take() {
            let _ = handle.join();
        }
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
/// reports a server running in another process.
pub fn server_status() -> Value {
    let guard = server().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(running) = guard.as_ref() {
        return json!({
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
        });
    }
    drop(guard);
    // No server in this process: probe the configured port so the status
    // does not claim a stopped server when another process runs one.
    let port = DlnaConfig::load()
        .map(|config| config.http_port)
        .unwrap_or(DEFAULT_HTTP_PORT);
    match http_get_full(&format!("http://127.0.0.1:{port}/description.xml"), Duration::from_secs(1))
    {
        Ok(response) if response.starts_with("HTTP/1.1 200") => json!({
            "status": "running_elsewhere",
            "base_url": format!("http://127.0.0.1:{port}"),
            "http_port": port,
        }),
        _ => json!({"status": "stopped"}),
    }
}

/// The HTTP listener loop: accept connections and serve each on its thread.
fn http_listener_loop(
    listener: TcpListener,
    config: &DlnaConfig,
    library: &Library,
    base_url: &str,
    udn: &str,
    stop: Arc<AtomicBool>,
) {
    // Non-blocking accepts let the loop observe the stop flag on its own.
    if listener.set_nonblocking(true).is_err() {
        return;
    }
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
                let stop = Arc::clone(&stop);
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
                            &stop,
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

/// Serve one HTTP connection on a stream.
fn serve_connection_stream(
    stream: TcpStream,
    config: &DlnaConfig,
    library: &Library,
    state: &ContentDirectoryState,
    base_url: &str,
    udn: &str,
    stop: &Arc<AtomicBool>,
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
                let body = soap_error_body(&error);
                let headers = format!(
                    "Content-Type: text/xml; charset=\"utf-8\"\r\nContent-Length: {}\r\nConnection: close\r\n",
                    body.len()
                );
                let _ = write_response(&mut stream, "500 Internal Server Error", &headers, body.as_bytes());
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
                let body = soap_error_body(&error);
                let headers = format!(
                    "Content-Type: text/xml; charset=\"utf-8\"\r\nContent-Length: {}\r\nConnection: close\r\n",
                    body.len()
                );
                let _ = write_response(&mut stream, "500 Internal Server Error", &headers, body.as_bytes());
            }
        }
        return;
    }
    if path == "/stop" && (method == "GET" || method == "HEAD") {
        // A stop request from another process or control point.
        stop.store(true, Ordering::Relaxed);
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
    let path = if config.transcode_enabled {
        let cached = transcode_cache_dir().join(format!("{}.mp4", transcode_key(&object.path, config)));
        if cached.is_file() { cached } else { object.path.clone() }
    } else {
        object.path.clone()
    };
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
    // A range the file cannot satisfy is a 416; an absent range is a full body.
    if range_header.starts_with("bytes=") && range.is_none() {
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
    let notify = ssdp_notify(base_url, udn);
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
                        let response = ssdp_msearch_response(&st, base_url, udn);
                        let _ = socket.send_to(response.as_bytes(), from);
                    }
                }
            }
            Err(_) => {
                // A timeout is not an error; check the stop flag and continue.
            }
        }
        if Instant::now() >= next_advertise {
            let notify = ssdp_notify(base_url, udn);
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
            let started = start_server(Some(config))?;
            // Hold this operation until the server stops, so a CLI process
            // keeps the server alive for as long as the command runs.
            let mut guard = server().lock().map_err(|e| e.to_string())?;
            if let Some(running) = guard.as_mut() {
                if let Some(handle) = running.http_handle.take() {
                    let _ = handle.join();
                }
                if let Some(handle) = running.ssdp_handle.take() {
                    let _ = handle.join();
                }
            }
            Ok(started)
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
    // into the deterministic cache, which the server serves from.
    let mut converted = false;
    if config.transcode_enabled && !renderer_supports(&renderer, &object.mime) {
        transcode_for_renderer(&object.path, &config)?;
        converted = true;
    }
    let url = format!("{}/content/{}", base_url, object.id);
    let metadata = didl_item_metadata(&object, &title_override);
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

/// The DIDL-Lite metadata of one item, for SetAVTransportURI. An explicit
/// title replaces the library title for the player's display.
fn didl_item_metadata(object: &LibraryObject, title_override: &str) -> String {
    let title = xml_escape(if title_override.is_empty() {
        &object.title
    } else {
        title_override
    });
    let duration = format_duration(object.duration_ticks);
    let options = protocol_options(object);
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
            dlna_profile: String::new(),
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
            dlna_profile: "AVC_MP4_BL_L3-main_AAC_LC".into(),
            size: 1024,
            path: PathBuf::from("/x/clip.mp4"),
            duration_ticks: 30_000_000,
            width: 1920,
            height: 1080,
        };
        let library = Library::default();
        let element = didl_object(&library, &object, "http://127.0.0.1:8200");
        assert!(element.contains("protocolInfo=\"http-get:*:video/mp4:"));
        assert!(element.contains("DLNA.ORG_PN=AVC_MP4_BL_L3-main_AAC_LC"));
        assert!(element.contains("http://127.0.0.1:8200/content/3"));
        assert!(element.contains("duration=\"0:00:03.000\""));
    }

    #[test]
    fn codec_profile_maps_the_published_profiles() {
        use crate::media_pipeline::source::{AUDIO_MP3, VIDEO_H264};
        assert_eq!(
            codec_profile(VIDEO_H264, AUDIO_MP3),
            "AVC_MP4_BL_L3-main_AAC_LC"
        );
        assert_eq!(codec_profile(0, AUDIO_MP3), "MP3");
        assert_eq!(codec_profile(9999, 0), "");
        assert_eq!(codec_profile(0, 0), "");
    }

    #[test]
    fn protocol_options_carry_the_profile_or_none() {
        let mut item = LibraryObject {
            id: "1".into(),
            parent: "0".into(),
            is_container: false,
            title: "Clip".into(),
            mime: "video/mp4".into(),
            dlna_profile: "MP3".into(),
            size: 0,
            path: PathBuf::new(),
            duration_ticks: 0,
            width: 0,
            height: 0,
        };
        assert!(protocol_options(&item).contains("DLNA.ORG_PN=MP3;"));
        item.dlna_profile = String::new();
        let without = protocol_options(&item);
        assert!(!without.contains("DLNA.ORG_PN"));
        assert!(without.contains("DLNA.ORG_OP=01"));
        item.mime = "image/jpeg".into();
        assert!(protocol_options(&item).contains("DLNA.ORG_PN=JPEG;"));
    }

    #[test]
    fn soap_error_body_renders_the_fault_codes() {
        let fault = soap_error_body("SOAPFAULT:402:Invalid BrowseFlag");
        assert!(fault.contains("<errorCode>402</errorCode>"));
        assert!(fault.contains("Invalid BrowseFlag"));
        let generic = soap_error_body("something broke");
        assert!(generic.contains("<errorCode>500</errorCode>"));
        assert!(generic.contains("something broke"));
    }

    #[test]
    fn renderer_supports_reads_the_protocol_info_fields() {
        let renderer = RendererInfo {
            udn: "uuid:r".into(),
            friendly_name: "Test".into(),
            manufacturer: String::new(),
            model_name: String::new(),
            description_url: String::new(),
            av_transport_control: String::new(),
            rendering_control: String::new(),
            sink_protocols: vec![
                "http-get:*:video/mp4:*".into(),
                "http-get:*:audio/mpeg:*".into(),
            ],
        };
        assert!(renderer_supports(&renderer, "video/mp4"));
        assert!(renderer_supports(&renderer, "audio/mpeg"));
        assert!(!renderer_supports(&renderer, "video/x-matroska"));
        assert!(renderer_supports(&renderer, ""));
        let wildcard = RendererInfo {
            sink_protocols: vec!["http-get:*:*:*".into()],
            ..renderer
        };
        assert!(renderer_supports(&wildcard, "video/x-matroska"));
    }

    #[test]
    fn find_control_url_reads_the_declared_service() {
        // The AVTransport type is named in the model description before the
        // service list, so a plain substring scan would read the wrong
        // controlURL.
        let description = format!(
            "<root><device>\
             <modelDescription>Speaks {AV_TRANSPORT_TYPE} and more</modelDescription>\
             <serviceList>\
             <service>\
             <serviceType>{RENDERING_CONTROL_TYPE}</serviceType>\
             <controlURL>/ctl/RenderingControl</controlURL>\
             </service>\
             <service>\
             <serviceType>{AV_TRANSPORT_TYPE}</serviceType>\
             <controlURL>/ctl/AVTransport</controlURL>\
             </service>\
             </serviceList>\
             </device></root>"
        );
        assert_eq!(
            find_control_url(&description, AV_TRANSPORT_TYPE, "http://10.0.0.1:8090").as_deref(),
            Some("http://10.0.0.1:8090/ctl/AVTransport")
        );
        assert_eq!(
            find_control_url(&description, "urn:schemas-upnp-org:service:Nothing:1", "http://x")
                .as_deref(),
            None
        );
    }

    #[test]
    fn library_subtree_walks_every_depth() {
        let mut library = Library::default();
        library.root = "0".into();
        library.children.insert("0".into(), vec!["1".into(), "3".into()]);
        library.children.insert("1".into(), vec!["2".into()]);
        // The walk appends each container's children in order, so the id of
        // a deep child follows its parent's whole sibling list.
        assert_eq!(library_subtree(&library, "0", false), vec!["1", "3", "2"]);
        assert_eq!(library_subtree(&library, "0", true), vec!["0", "1", "3", "2"]);
        assert_eq!(library_subtree(&library, "1", true), vec!["1", "2"]);
        assert_eq!(library_subtree(&library, "9", true), vec!["9"]);
    }

    #[test]
    fn get_container_update_ids_lists_the_scoped_updates() {
        let mut library = Library::default();
        library.root = "0".into();
        library.children.insert("0".into(), vec!["1".into()]);
        library.children.insert("1".into(), vec!["2".into()]);
        let mut state = ContentDirectoryState::default();
        state.container_update_ids.insert("2".into(), 7);
        state.container_update_ids.insert("5".into(), 9);
        let mut arguments = Map::new();
        arguments.insert("ContainerID".into(), Value::String("0".into()));
        let response = content_directory_action(
            "GetContainerUpdateIDs",
            &arguments,
            &library,
            &state,
            "http://127.0.0.1:8200",
        )
        .expect("response");
        assert!(response.contains("2:7"), "{response}");
        assert!(!response.contains("5:9"), "{response}");
    }

    #[test]
    fn browse_refuses_an_unknown_flag() {
        let library = Library::default();
        let state = ContentDirectoryState::default();
        let mut arguments = Map::new();
        arguments.insert("ObjectID".into(), Value::String("0".into()));
        arguments.insert("BrowseFlag".into(), Value::String("BrowseSideways".into()));
        let error = content_directory_action(
            "Browse",
            &arguments,
            &library,
            &state,
            "http://127.0.0.1:8200",
        )
        .expect_err("fault");
        assert_eq!(error, "SOAPFAULT:402:Invalid BrowseFlag");
    }

    #[test]
    fn device_udn_is_stable_across_calls() {
        assert_eq!(device_udn(), device_udn());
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