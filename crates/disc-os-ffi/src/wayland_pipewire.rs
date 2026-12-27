//! Native Linux Wayland desktop/window capture via `xdg-desktop-portal`
//! (`org.freedesktop.portal.ScreenCast`) and PipeWire (`libpipewire-0.3.so.0`).
//!
//! Pure-Rust white-room implementation with zero external CLI processes and
//! zero link-time dependencies:
//! - **D-Bus 1.0 Binary Wire Protocol** (`dbus`): speaks directly over the
//!   session bus Unix domain socket (`DBUS_SESSION_BUS_ADDRESS`) with SASL
//!   `EXTERNAL` auth, `NEGOTIATE_UNIX_FD`, and `SCM_RIGHTS` file-descriptor
//!   passing to drive `CreateSession` -> `SelectSources` -> `Start` ->
//!   `OpenPipeWireRemote`.
//! - **PipeWire SPA Pod Codec** (`spa`): builds `SPA_PARAM_EnumFormat` pods
//!   and parses negotiated `SPA_PARAM_Format` pods (`BGRx`, `BGRA`, `RGBx`,
//!   `RGBA`) to deliver top-down opaque BGRA frames.
//! - **Dynamic `libpipewire-0.3.so.0` Session** (`WaylandPipeWireSession` on
//!   Linux): connects using the portal's PipeWire FD, attaches to the granted
//!   `node_id`, and maintains a thread-safe latest-frame buffer for real-time
//!   Studio and Basic capture loops.

use crate::capture_devices::{CaptureRect, R};

/// Format an absolute filesystem path as a percent-encoded RFC 8089 `file://` URI
/// for `org.freedesktop.FileManager1.ShowFolders`.
pub fn file_uri_from_path(path: &std::path::Path) -> String {
    let raw = path.to_string_lossy();
    let mut out = String::with_capacity(7 + raw.len());
    out.push_str("file://");
    for b in raw.as_bytes() {
        let keep = b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~');
        if keep {
            out.push(*b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

/// `org.freedesktop.portal.ScreenCast` `cursor_mode` bitflag:
/// `1` = Hidden (cursor omitted), `2` = Embedded (cursor composited in video).
pub const PORTAL_CURSOR_MODE_HIDDEN: u32 = 1;
pub const PORTAL_CURSOR_MODE_EMBEDDED: u32 = 2;

/// Map runtime cursor capture boolean to the portal `cursor_mode` u32 value.
pub fn portal_cursor_mode(capture_cursor: bool) -> u32 {
    if capture_cursor {
        PORTAL_CURSOR_MODE_EMBEDDED
    } else {
        PORTAL_CURSOR_MODE_HIDDEN
    }
}

/// Returns `true` when the active desktop environment advertises Wayland.
pub fn is_wayland_session() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty())
        || std::env::var("XDG_SESSION_TYPE")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case("wayland"))
}

// ---------------------------------------------------------------------------
// Pure-Rust D-Bus 1.0 Binary Wire Protocol (Spec v0.41, Little-Endian)
// ---------------------------------------------------------------------------

pub mod dbus {
    use super::R;

    pub const MSG_METHOD_CALL: u8 = 1;
    pub const MSG_METHOD_RETURN: u8 = 2;
    pub const MSG_ERROR: u8 = 3;
    pub const MSG_SIGNAL: u8 = 4;

    pub const HDR_PATH: u8 = 1;
    pub const HDR_INTERFACE: u8 = 2;
    pub const HDR_MEMBER: u8 = 3;
    pub const HDR_ERROR_NAME: u8 = 4;
    pub const HDR_REPLY_SERIAL: u8 = 5;
    pub const HDR_DESTINATION: u8 = 6;
    pub const HDR_SENDER: u8 = 7;
    pub const HDR_SIGNATURE: u8 = 8;
    pub const HDR_UNIX_FDS: u8 = 9;

    /// Parsed Unix socket endpoint extracted from `DBUS_SESSION_BUS_ADDRESS`.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum BusSocketAddr {
        Path(String),
        Abstract(String),
    }

    /// Parse `DBUS_SESSION_BUS_ADDRESS` (e.g. `unix:path=/run/user/1000/bus` or
    /// `unix:abstract=/tmp/dbus-xxxx,guid=...`) into a connectable Unix address.
    pub fn parse_bus_address(addr: &str) -> R<BusSocketAddr> {
        for entry in addr.split(';') {
            let trimmed = entry.trim();
            let Some(rest) = trimmed.strip_prefix("unix:") else {
                continue;
            };
            for kv in rest.split(',') {
                if let Some(p) = kv.strip_prefix("path=") {
                    return Ok(BusSocketAddr::Path(percent_decode(p)));
                }
                if let Some(a) = kv.strip_prefix("abstract=") {
                    return Ok(BusSocketAddr::Abstract(percent_decode(a)));
                }
            }
        }
        Err(format!("Unsupported DBUS_SESSION_BUS_ADDRESS: {addr}"))
    }

    fn percent_decode(s: &str) -> String {
        let bytes = s.as_bytes();
        let mut out = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'%' && i + 2 < bytes.len() {
                if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                    if let Ok(val) = u8::from_str_radix(hex, 16) {
                        out.push(val);
                        i += 3;
                        continue;
                    }
                }
            }
            out.push(bytes[i]);
            i += 1;
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    /// Little-endian D-Bus wire writer with exact spec alignment rules.
    #[derive(Default)]
    pub struct Writer {
        pub buf: Vec<u8>,
    }

    impl Writer {
        pub fn new() -> Self {
            Self { buf: Vec::new() }
        }

        pub fn align(&mut self, boundary: usize) {
            let rem = self.buf.len() % boundary;
            if rem != 0 {
                self.buf.resize(self.buf.len() + (boundary - rem), 0);
            }
        }

        pub fn byte(&mut self, v: u8) {
            self.buf.push(v);
        }

        pub fn bool_val(&mut self, v: bool) {
            self.u32_val(u32::from(v));
        }

        pub fn u32_val(&mut self, v: u32) {
            self.align(4);
            self.buf.extend_from_slice(&v.to_le_bytes());
        }

        pub fn string(&mut self, s: &str) {
            self.u32_val(s.len() as u32);
            self.buf.extend_from_slice(s.as_bytes());
            self.buf.push(0);
        }

        pub fn signature(&mut self, sig: &str) {
            self.byte(sig.len() as u8);
            self.buf.extend_from_slice(sig.as_bytes());
            self.buf.push(0);
        }

        pub fn variant_str(&mut self, s: &str) {
            self.signature("s");
            self.string(s);
        }

        pub fn variant_u32(&mut self, v: u32) {
            self.signature("u");
            self.u32_val(v);
        }

        pub fn variant_bool(&mut self, v: bool) {
            self.signature("b");
            self.bool_val(v);
        }

        /// Write a D-Bus array `a...` whose element alignment is `elem_align`.
        pub fn array(&mut self, elem_align: usize, f: impl FnOnce(&mut Self)) {
            self.align(4);
            let len_pos = self.buf.len();
            self.buf.extend_from_slice(&0u32.to_le_bytes());
            self.align(elem_align);
            let start = self.buf.len();
            f(self);
            let byte_len = (self.buf.len() - start) as u32;
            self.buf[len_pos..len_pos + 4].copy_from_slice(&byte_len.to_le_bytes());
        }

        /// Write a `a{sv}` dictionary of string -> variant entries.
        pub fn vardict(&mut self, entries: &[(&str, VarVal<'_>)]) {
            self.array(8, |w| {
                for (k, v) in entries {
                    w.align(8);
                    w.string(k);
                    match *v {
                        VarVal::Str(s) => w.variant_str(s),
                        VarVal::U32(n) => w.variant_u32(n),
                        VarVal::Bool(b) => w.variant_bool(b),
                    }
                }
            });
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub enum VarVal<'a> {
        Str(&'a str),
        U32(u32),
        Bool(bool),
    }

    /// Build a complete little-endian D-Bus v1 `METHOD_CALL` frame.
    pub fn build_method_call(
        serial: u32,
        destination: &str,
        path: &str,
        interface: &str,
        member: &str,
        signature: &str,
        body: &[u8],
    ) -> Vec<u8> {
        build_method_call_with_fds(serial, destination, path, interface, member, signature, body, 0)
    }

    /// Build a complete little-endian D-Bus v1 `METHOD_CALL` frame carrying
    /// `unix_fds` ancillary file descriptors (`HDR_UNIX_FDS`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_method_call_with_fds(
        serial: u32,
        destination: &str,
        path: &str,
        interface: &str,
        member: &str,
        signature: &str,
        body: &[u8],
        unix_fds: u32,
    ) -> Vec<u8> {
        let mut w = Writer::new();
        w.byte(b'l'); // Little-endian
        w.byte(MSG_METHOD_CALL);
        w.byte(0); // flags
        w.byte(1); // protocol version 1
        w.u32_val(body.len() as u32);
        w.u32_val(serial);
        w.array(8, |h| {
            // PATH (1) -> o
            h.align(8);
            h.byte(HDR_PATH);
            h.signature("o");
            h.string(path);
            // INTERFACE (2) -> s
            h.align(8);
            h.byte(HDR_INTERFACE);
            h.signature("s");
            h.string(interface);
            // MEMBER (3) -> s
            h.align(8);
            h.byte(HDR_MEMBER);
            h.signature("s");
            h.string(member);
            // DESTINATION (6) -> s
            h.align(8);
            h.byte(HDR_DESTINATION);
            h.signature("s");
            h.string(destination);
            if !signature.is_empty() {
                h.align(8);
                h.byte(HDR_SIGNATURE);
                h.signature("g");
                h.signature(signature);
            }
            if unix_fds > 0 {
                h.align(8);
                h.byte(HDR_UNIX_FDS);
                h.signature("u");
                h.u32_val(unix_fds);
            }
        });
        w.align(8);
        w.buf.extend_from_slice(body);
        w.buf
    }

    /// Decoded D-Bus message header + raw body bytes.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct DecodedMessage {
        pub msg_type: u8,
        pub serial: u32,
        pub reply_serial: Option<u32>,
        pub path: Option<String>,
        pub interface: Option<String>,
        pub member: Option<String>,
        pub error_name: Option<String>,
        pub signature: String,
        pub unix_fds: u32,
        pub body: Vec<u8>,
    }

    /// Cursor for reading little-endian or big-endian D-Bus payloads.
    pub struct Reader<'a> {
        data: &'a [u8],
        pos: usize,
        le: bool,
    }

    impl<'a> Reader<'a> {
        pub fn new(data: &'a [u8], le: bool) -> Self {
            Self { data, pos: 0, le }
        }

        pub fn pos(&self) -> usize {
            self.pos
        }

        pub fn align(&mut self, boundary: usize) -> R<()> {
            let rem = self.pos % boundary;
            if rem != 0 {
                let next = self.pos + (boundary - rem);
                if next > self.data.len() {
                    return Err("D-Bus alignment past end of buffer".into());
                }
                self.pos = next;
            }
            Ok(())
        }

        pub fn byte(&mut self) -> R<u8> {
            let b = *self.data.get(self.pos).ok_or("D-Bus EOF reading byte")?;
            self.pos += 1;
            Ok(b)
        }

        pub fn u32_val(&mut self) -> R<u32> {
            self.align(4)?;
            let slice = self
                .data
                .get(self.pos..self.pos + 4)
                .ok_or("D-Bus EOF reading u32")?;
            self.pos += 4;
            let arr: [u8; 4] = slice.try_into().unwrap();
            Ok(if self.le {
                u32::from_le_bytes(arr)
            } else {
                u32::from_be_bytes(arr)
            })
        }

        pub fn i32_val(&mut self) -> R<i32> {
            Ok(self.u32_val()? as i32)
        }

        pub fn u64_val(&mut self) -> R<u64> {
            self.align(8)?;
            let slice = self
                .data
                .get(self.pos..self.pos + 8)
                .ok_or("D-Bus EOF reading u64")?;
            self.pos += 8;
            let arr: [u8; 8] = slice.try_into().unwrap();
            Ok(if self.le {
                u64::from_le_bytes(arr)
            } else {
                u64::from_be_bytes(arr)
            })
        }

        pub fn string(&mut self) -> R<String> {
            let len = self.u32_val()? as usize;
            let end = self
                .pos
                .checked_add(len)
                .ok_or("D-Bus string length overflow")?;
            let bytes = self.data.get(self.pos..end).ok_or("D-Bus EOF reading string")?;
            self.pos = end + 1; // skip NUL terminator
            if self.pos > self.data.len() {
                return Err("D-Bus missing string NUL terminator".into());
            }
            Ok(String::from_utf8_lossy(bytes).into_owned())
        }

        pub fn signature(&mut self) -> R<String> {
            let len = self.byte()? as usize;
            let end = self.pos + len;
            let bytes = self
                .data
                .get(self.pos..end)
                .ok_or("D-Bus EOF reading signature")?;
            self.pos = end + 1;
            if self.pos > self.data.len() {
                return Err("D-Bus missing signature NUL".into());
            }
            Ok(String::from_utf8_lossy(bytes).into_owned())
        }

        /// Skip one complete D-Bus value matching the single-complete-type signature `sig`.
        pub fn skip_type(&mut self, sig: &str) -> R<()> {
            let bytes = sig.as_bytes();
            if bytes.is_empty() {
                return Ok(());
            }
            match bytes[0] {
                b'y' => {
                    let _ = self.byte()?;
                }
                b'n' | b'q' => {
                    self.align(2)?;
                    self.pos = (self.pos + 2).min(self.data.len());
                }
                b'b' | b'i' | b'u' | b'h' => {
                    let _ = self.u32_val()?;
                }
                b'x' | b't' | b'd' => {
                    let _ = self.u64_val()?;
                }
                b's' | b'o' => {
                    let _ = self.string()?;
                }
                b'g' => {
                    let _ = self.signature()?;
                }
                b'v' => {
                    let inner = self.signature()?;
                    self.skip_type(&inner)?;
                }
                b'a' => {
                    let byte_len = self.u32_val()? as usize;
                    let elem_align = match bytes.get(1).copied() {
                        Some(b'(' | b'{' | b'x' | b't' | b'd') => 8,
                        Some(b'n' | b'q') => 2,
                        Some(b'y' | b'g' | b'v') => 1,
                        _ => 4,
                    };
                    self.align(elem_align)?;
                    let end = self
                        .pos
                        .checked_add(byte_len)
                        .filter(|&e| e <= self.data.len())
                        .ok_or("D-Bus array exceeds buffer")?;
                    self.pos = end;
                }
                b'(' => {
                    self.align(8)?;
                    let mut inner = &sig[1..];
                    while !inner.is_empty() && !inner.starts_with(')') {
                        let part = next_complete_type(inner)?;
                        self.skip_type(part)?;
                        inner = &inner[part.len()..];
                    }
                }
                _ => return Err(format!("Unsupported D-Bus type signature: {sig}")),
            }
            Ok(())
        }
    }

    fn next_complete_type(sig: &str) -> R<&str> {
        let bytes = sig.as_bytes();
        if bytes.is_empty() {
            return Err("Empty D-Bus type".into());
        }
        match bytes[0] {
            b'a' => {
                let rest = next_complete_type(&sig[1..])?;
                Ok(&sig[..1 + rest.len()])
            }
            b'(' | b'{' => {
                let open = bytes[0];
                let close = if open == b'(' { b')' } else { b'}' };
                let mut depth = 0usize;
                for (idx, &ch) in bytes.iter().enumerate() {
                    if ch == open {
                        depth += 1;
                    } else if ch == close {
                        depth -= 1;
                        if depth == 0 {
                            return Ok(&sig[..=idx]);
                        }
                    }
                }
                Err(format!("Unterminated D-Bus container in {sig}"))
            }
            _ => Ok(&sig[..1]),
        }
    }

    /// Decode a complete D-Bus message (header + body) from `raw`.
    pub fn decode_message(raw: &[u8]) -> R<DecodedMessage> {
        if raw.len() < 16 {
            return Err("D-Bus message shorter than 16-byte fixed header".into());
        }
        let le = match raw[0] {
            b'l' => true,
            b'B' => false,
            other => return Err(format!("Invalid D-Bus endianness byte 0x{other:02X}")),
        };
        let msg_type = raw[1];
        let mut r = Reader::new(raw, le);
        r.pos = 4;
        let body_len = r.u32_val()? as usize;
        let serial = r.u32_val()?;
        let fields_len = r.u32_val()? as usize;
        let fields_end = r
            .pos()
            .checked_add(fields_len)
            .filter(|&e| e <= raw.len())
            .ok_or("D-Bus header fields extend past message")?;

        let mut reply_serial = None;
        let mut path = None;
        let mut interface = None;
        let mut member = None;
        let mut error_name = None;
        let mut signature = String::new();
        let mut unix_fds = 0u32;

        while r.pos() < fields_end {
            r.align(8)?;
            if r.pos() >= fields_end {
                break;
            }
            let code = r.byte()?;
            let var_sig = r.signature()?;
            match (code, var_sig.as_str()) {
                (HDR_PATH, "o") => path = Some(r.string()?),
                (HDR_INTERFACE, "s") => interface = Some(r.string()?),
                (HDR_MEMBER, "s") => member = Some(r.string()?),
                (HDR_ERROR_NAME, "s") => error_name = Some(r.string()?),
                (HDR_REPLY_SERIAL, "u") => reply_serial = Some(r.u32_val()?),
                (HDR_SIGNATURE, "g") => signature = r.signature()?,
                (HDR_UNIX_FDS, "u") => unix_fds = r.u32_val()?,
                _ => r.skip_type(&var_sig)?,
            }
        }
        r.pos = fields_end;
        r.align(8)?;
        let body_start = r.pos();
        let body_end = body_start
            .checked_add(body_len)
            .filter(|&e| e <= raw.len())
            .ok_or("D-Bus body extends past message")?;
        Ok(DecodedMessage {
            msg_type,
            serial,
            reply_serial,
            path,
            interface,
            member,
            error_name,
            signature,
            unix_fds,
            body: raw[body_start..body_end].to_vec(),
        })
    }

    /// Compute total D-Bus message length from its first 16 bytes.
    pub fn message_total_len(prefix16: &[u8; 16]) -> R<usize> {
        let le = match prefix16[0] {
            b'l' => true,
            b'B' => false,
            other => return Err(format!("Bad D-Bus endian byte 0x{other:02X}")),
        };
        let body_len = if le {
            u32::from_le_bytes(prefix16[4..8].try_into().unwrap())
        } else {
            u32::from_be_bytes(prefix16[4..8].try_into().unwrap())
        } as usize;
        let fields_len = if le {
            u32::from_le_bytes(prefix16[12..16].try_into().unwrap())
        } else {
            u32::from_be_bytes(prefix16[12..16].try_into().unwrap())
        } as usize;
        let header_unpadded = 16usize
            .checked_add(fields_len)
            .ok_or("D-Bus header size overflow")?;
        let header_padded = (header_unpadded + 7) & !7;
        header_padded
            .checked_add(body_len)
            .ok_or_else(|| "D-Bus message size overflow".into())
    }

    /// Parsed `org.freedesktop.portal.Request.Response` payload for ScreenCast.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct PortalScreenCastResponse {
        pub response_code: u32,
        pub session_handle: Option<String>,
        pub streams: Vec<PortalStreamNode>,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct PortalStreamNode {
        pub node_id: u32,
        pub width: Option<u32>,
        pub height: Option<u32>,
    }

    /// Parse a `org.freedesktop.portal.Request.Response` signal body (`u a{sv}`).
    pub fn parse_portal_response(body: &[u8], le: bool) -> R<PortalScreenCastResponse> {
        let mut r = Reader::new(body, le);
        let response_code = r.u32_val()?;
        let dict_len = r.u32_val()? as usize;
        r.align(8)?;
        let dict_end = (r.pos() + dict_len).min(body.len());

        let mut session_handle = None;
        let mut streams = Vec::new();
        while r.pos() < dict_end {
            r.align(8)?;
            if r.pos() >= dict_end {
                break;
            }
            let key = r.string()?;
            let vsig = r.signature()?;
            if key == "session_handle" && (vsig == "s" || vsig == "o") {
                session_handle = Some(r.string()?);
            } else if key == "streams" && vsig == "a(ua{sv})" {
                let arr_len = r.u32_val()? as usize;
                r.align(8)?;
                let arr_end = (r.pos() + arr_len).min(body.len());
                while r.pos() < arr_end {
                    r.align(8)?;
                    if r.pos() >= arr_end {
                        break;
                    }
                    let node_id = r.u32_val()?;
                    let props_len = r.u32_val()? as usize;
                    r.align(8)?;
                    let props_end = (r.pos() + props_len).min(body.len());
                    let mut width = None;
                    let mut height = None;
                    while r.pos() < props_end {
                        r.align(8)?;
                        if r.pos() >= props_end {
                            break;
                        }
                        let pk = r.string()?;
                        let psig = r.signature()?;
                        if pk == "size" && psig == "(ii)" {
                            r.align(8)?;
                            let w = r.i32_val()?;
                            let h = r.i32_val()?;
                            if w > 0 && h > 0 {
                                width = Some(w as u32);
                                height = Some(h as u32);
                            }
                        } else {
                            r.skip_type(&psig)?;
                        }
                    }
                    r.pos = props_end;
                    streams.push(PortalStreamNode {
                        node_id,
                        width,
                        height,
                    });
                }
                r.pos = arr_end;
            } else {
                r.skip_type(&vsig)?;
            }
        }
        Ok(PortalScreenCastResponse {
            response_code,
            session_handle,
            streams,
        })
    }

    /// Format a unique D-Bus sender name (e.g. `:1.42`) into the portal request
    /// object path component (`1_42`) per XDG Desktop Portal specification.
    pub fn portal_request_path(sender_unique_name: &str, token: &str) -> String {
        let clean = sender_unique_name
            .trim_start_matches(':')
            .replace('.', "_");
        format!("/org/freedesktop/portal/desktop/request/{clean}/{token}")
    }
}

// ---------------------------------------------------------------------------
// PipeWire SPA Pod Builder & Negotiated Video Format Parser
// ---------------------------------------------------------------------------

pub mod spa {
    use super::CaptureRect;

    pub const SPA_TYPE_NONE: u32 = 1;
    pub const SPA_TYPE_ID: u32 = 3;
    pub const SPA_TYPE_INT: u32 = 4;
    pub const SPA_TYPE_RECTANGLE: u32 = 10;
    pub const SPA_TYPE_FRACTION: u32 = 11;
    pub const SPA_TYPE_CHOICE: u32 = 19;
    pub const SPA_TYPE_OBJECT: u32 = 15;

    pub const SPA_CHOICE_RANGE: u32 = 2;
    pub const SPA_CHOICE_ENUM: u32 = 4;

    pub const SPA_OBJECT_PARAM_FORMAT: u32 = 0x40003;
    pub const SPA_PARAM_ENUM_FORMAT: u32 = 3;
    pub const SPA_PARAM_FORMAT: u32 = 4;

    pub const SPA_FORMAT_MEDIA_TYPE: u32 = 1;
    pub const SPA_FORMAT_MEDIA_SUBTYPE: u32 = 2;
    pub const SPA_FORMAT_VIDEO_FORMAT: u32 = 0x20001;
    pub const SPA_FORMAT_VIDEO_SIZE: u32 = 0x20003;
    pub const SPA_FORMAT_VIDEO_FRAMERATE: u32 = 0x20004;

    pub const SPA_MEDIA_TYPE_VIDEO: u32 = 2;
    pub const SPA_MEDIA_SUBTYPE_RAW: u32 = 1;

    // `enum spa_video_format` IDs from PipeWire `spa/param/video/raw.h`.
    pub const SPA_VIDEO_FORMAT_BGRX: u32 = 8;
    pub const SPA_VIDEO_FORMAT_RGBX: u32 = 7;
    pub const SPA_VIDEO_FORMAT_RGBA: u32 = 11;
    pub const SPA_VIDEO_FORMAT_BGRA: u32 = 12;

    fn pad8(buf: &mut Vec<u8>) {
        let rem = buf.len() % 8;
        if rem != 0 {
            buf.resize(buf.len() + (8 - rem), 0);
        }
    }

    fn push_prop_header(buf: &mut Vec<u8>, key: u32) {
        buf.extend_from_slice(&key.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // flags = 0
    }

    fn push_pod_id(buf: &mut Vec<u8>, val: u32) {
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&SPA_TYPE_ID.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
        pad8(buf);
    }

    /// Build a PipeWire `SPA_PARAM_EnumFormat` object pod advertising raw video
    /// in `BGRx`, `BGRA`, `RGBx`, and `RGBA` across `16x16..8192x8192` at `0..240` fps.
    /// The returned `Vec<u8>` is 8-byte aligned and starts with `struct spa_pod`.
    pub fn build_video_enum_format_pod() -> Vec<u8> {
        let mut body = Vec::with_capacity(256);
        body.extend_from_slice(&SPA_OBJECT_PARAM_FORMAT.to_le_bytes());
        body.extend_from_slice(&SPA_PARAM_ENUM_FORMAT.to_le_bytes());

        // mediaType = video
        push_prop_header(&mut body, SPA_FORMAT_MEDIA_TYPE);
        push_pod_id(&mut body, SPA_MEDIA_TYPE_VIDEO);

        // mediaSubtype = raw
        push_prop_header(&mut body, SPA_FORMAT_MEDIA_SUBTYPE);
        push_pod_id(&mut body, SPA_MEDIA_SUBTYPE_RAW);

        // video.format = ENUM { default=BGRx, BGRx, BGRA, RGBx, RGBA }
        push_prop_header(&mut body, SPA_FORMAT_VIDEO_FORMAT);
        let formats = [
            SPA_VIDEO_FORMAT_BGRX,
            SPA_VIDEO_FORMAT_BGRX,
            SPA_VIDEO_FORMAT_BGRA,
            SPA_VIDEO_FORMAT_RGBX,
            SPA_VIDEO_FORMAT_RGBA,
        ];
        // Choice body = (choice_type: u32, choice_flags: u32, child_size: u32, child_type: u32, items...)
        let choice_body_size = 16u32 + (formats.len() as u32) * 4;
        body.extend_from_slice(&choice_body_size.to_le_bytes());
        body.extend_from_slice(&SPA_TYPE_CHOICE.to_le_bytes());
        body.extend_from_slice(&SPA_CHOICE_ENUM.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&4u32.to_le_bytes());
        body.extend_from_slice(&SPA_TYPE_ID.to_le_bytes());
        for f in formats {
            body.extend_from_slice(&f.to_le_bytes());
        }
        pad8(&mut body);

        // video.size = RANGE { default=1920x1080, min=16x16, max=8192x8192 }
        push_prop_header(&mut body, SPA_FORMAT_VIDEO_SIZE);
        let rect_choice_size = 16u32 + 3 * 8;
        body.extend_from_slice(&rect_choice_size.to_le_bytes());
        body.extend_from_slice(&SPA_TYPE_CHOICE.to_le_bytes());
        body.extend_from_slice(&SPA_CHOICE_RANGE.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&8u32.to_le_bytes());
        body.extend_from_slice(&SPA_TYPE_RECTANGLE.to_le_bytes());
        for (w, h) in [(1920u32, 1080u32), (16u32, 16u32), (8192u32, 8192u32)] {
            body.extend_from_slice(&w.to_le_bytes());
            body.extend_from_slice(&h.to_le_bytes());
        }
        pad8(&mut body);

        // video.framerate = RANGE { default=60/1, min=0/1, max=240/1 }
        push_prop_header(&mut body, SPA_FORMAT_VIDEO_FRAMERATE);
        let fps_choice_size = 16u32 + 3 * 8;
        body.extend_from_slice(&fps_choice_size.to_le_bytes());
        body.extend_from_slice(&SPA_TYPE_CHOICE.to_le_bytes());
        body.extend_from_slice(&SPA_CHOICE_RANGE.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&8u32.to_le_bytes());
        body.extend_from_slice(&SPA_TYPE_FRACTION.to_le_bytes());
        for (num, den) in [(60u32, 1u32), (0u32, 1u32), (240u32, 1u32)] {
            body.extend_from_slice(&num.to_le_bytes());
            body.extend_from_slice(&den.to_le_bytes());
        }
        pad8(&mut body);

        let mut pod = Vec::with_capacity(8 + body.len());
        pod.extend_from_slice(&(body.len() as u32).to_le_bytes());
        pod.extend_from_slice(&SPA_TYPE_OBJECT.to_le_bytes());
        pod.extend_from_slice(&body);
        pod
    }

    /// Negotiated raw video format parsed from a `SPA_PARAM_Format` object pod.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct NegotiatedVideoFormat {
        pub format: u32,
        pub width: u32,
        pub height: u32,
    }

    /// Parse a PipeWire `SPA_PARAM_Format` `spa_pod_object` buffer.
    pub fn parse_video_format_pod(pod: &[u8]) -> Option<NegotiatedVideoFormat> {
        if pod.len() < 16 {
            return None;
        }
        let body_size = u32::from_le_bytes(pod[0..4].try_into().ok()?) as usize;
        let pod_type = u32::from_le_bytes(pod[4..8].try_into().ok()?);
        if pod_type != SPA_TYPE_OBJECT || 8 + body_size > pod.len() || body_size < 8 {
            return None;
        }
        let obj_type = u32::from_le_bytes(pod[8..12].try_into().ok()?);
        if obj_type != SPA_OBJECT_PARAM_FORMAT {
            return None;
        }
        let mut cursor = 16usize;
        let end = 8 + body_size;
        let mut format = None;
        let mut width = None;
        let mut height = None;

        while cursor + 16 <= end {
            let key = u32::from_le_bytes(pod[cursor..cursor + 4].try_into().ok()?);
            let val_size = u32::from_le_bytes(pod[cursor + 8..cursor + 12].try_into().ok()?) as usize;
            let val_type = u32::from_le_bytes(pod[cursor + 12..cursor + 16].try_into().ok()?);
            let val_start = cursor + 16;
            let val_end = val_start.checked_add(val_size)?;
            if val_end > end {
                break;
            }
            let payload = &pod[val_start..val_end];
            match (key, val_type) {
                (SPA_FORMAT_VIDEO_FORMAT, SPA_TYPE_ID | SPA_TYPE_INT) if payload.len() >= 4 => {
                    format = Some(u32::from_le_bytes(payload[0..4].try_into().ok()?));
                }
                (SPA_FORMAT_VIDEO_FORMAT, SPA_TYPE_CHOICE) if payload.len() >= 20 => {
                    format = Some(u32::from_le_bytes(payload[16..20].try_into().ok()?));
                }
                (SPA_FORMAT_VIDEO_SIZE, SPA_TYPE_RECTANGLE) if payload.len() >= 8 => {
                    width = Some(u32::from_le_bytes(payload[0..4].try_into().ok()?));
                    height = Some(u32::from_le_bytes(payload[4..8].try_into().ok()?));
                }
                (SPA_FORMAT_VIDEO_SIZE, SPA_TYPE_CHOICE) if payload.len() >= 24 => {
                    width = Some(u32::from_le_bytes(payload[16..20].try_into().ok()?));
                    height = Some(u32::from_le_bytes(payload[20..24].try_into().ok()?));
                }
                _ => {}
            }
            let padded_val = (val_size + 7) & !7;
            cursor = val_start + padded_val;
        }

        Some(NegotiatedVideoFormat {
            format: format?,
            width: width?,
            height: height?,
        })
    }

    /// Convert a PipeWire raw video plane (`BGRx`, `BGRA`, `RGBx`, `RGBA`) into
    /// tightly-packed opaque top-down BGRA (`width * height * 4` bytes).
    pub fn convert_pipewire_frame_to_bgra(
        format: u32,
        width: usize,
        height: usize,
        stride: usize,
        src: &[u8],
    ) -> Option<Vec<u8>> {
        let min_stride = width.checked_mul(4)?;
        let eff_stride = if stride >= min_stride { stride } else { min_stride };
        let needed = eff_stride.checked_mul(height)?;
        if src.len() < needed || width == 0 || height == 0 {
            return None;
        }
        let swap_rb = matches!(format, SPA_VIDEO_FORMAT_RGBX | SPA_VIDEO_FORMAT_RGBA);
        let supported = swap_rb || matches!(format, SPA_VIDEO_FORMAT_BGRX | SPA_VIDEO_FORMAT_BGRA);
        if !supported {
            return None;
        }
        let mut out = vec![0u8; width * height * 4];
        for y in 0..height {
            let srow = &src[y * eff_stride..y * eff_stride + min_stride];
            let drow = &mut out[y * min_stride..(y + 1) * min_stride];
            if swap_rb {
                for (sp, dp) in srow.chunks_exact(4).zip(drow.chunks_exact_mut(4)) {
                    dp[0] = sp[2];
                    dp[1] = sp[1];
                    dp[2] = sp[0];
                    dp[3] = 0xFF;
                }
            } else {
                drow.copy_from_slice(srow);
                for dp in drow.chunks_exact_mut(4) {
                    dp[3] = 0xFF;
                }
            }
        }
        Some(out)
    }

    /// Crop a full PipeWire BGRA frame to `rect` when `rect` selects a sub-region
    /// within `(frame_w, frame_h)`, returning the full frame if `rect` matches
    /// or exceeds it. Dimensions are always kept even.
    pub fn crop_bgra_frame(
        frame_w: usize,
        frame_h: usize,
        bgra: &[u8],
        rect: CaptureRect,
    ) -> (usize, usize, Vec<u8>) {
        let sx = rect.x.max(0) as usize;
        let sy = rect.y.max(0) as usize;
        let rw = rect.width as usize;
        let rh = rect.height as usize;
        if sx == 0 && sy == 0 && (rw >= frame_w || rw == 0) && (rh >= frame_h || rh == 0) {
            return (frame_w, frame_h, bgra.to_vec());
        }
        if sx >= frame_w || sy >= frame_h {
            return (frame_w, frame_h, bgra.to_vec());
        }
        let cw = (rw.min(frame_w - sx) & !1).max(2).min(frame_w - sx);
        let ch = (rh.min(frame_h - sy) & !1).max(2).min(frame_h - sy);
        if cw == frame_w && ch == frame_h && sx == 0 && sy == 0 {
            return (frame_w, frame_h, bgra.to_vec());
        }
        let mut out = vec![0u8; cw * ch * 4];
        for y in 0..ch {
            let src_off = ((sy + y) * frame_w + sx) * 4;
            let dst_off = y * cw * 4;
            out[dst_off..dst_off + cw * 4].copy_from_slice(&bgra[src_off..src_off + cw * 4]);
        }
        (cw, ch, out)
    }
}

// ---------------------------------------------------------------------------
// Linux Runtime Implementation: Portal D-Bus + Dynamic `libpipewire-0.3.so.0`
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::dbus::{self, BusSocketAddr, DecodedMessage, VarVal, Writer};
    use super::spa::{self, NegotiatedVideoFormat};
    use super::{CaptureRect, R};
    use std::ffi::{c_char, c_int, c_void, CString};
    use std::os::fd::RawFd;
    use std::ptr::null_mut;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    type P = *mut c_void;

    const AF_UNIX: c_int = 1;
    const SOCK_STREAM: c_int = 1;
    const SOL_SOCKET: c_int = 1;
    const SCM_RIGHTS: c_int = 1;
    const PROT_READ: c_int = 1;
    const MAP_SHARED: c_int = 1;
    const MAP_FAILED: P = !0usize as P;

    #[repr(C)]
    struct SockAddrUn {
        sun_family: u16,
        sun_path: [u8; 108],
    }

    #[repr(C)]
    struct IoVec {
        iov_base: P,
        iov_len: usize,
    }

    #[repr(C)]
    struct MsgHdr {
        msg_name: P,
        msg_namelen: u32,
        _pad0: u32,
        msg_iov: *mut IoVec,
        msg_iovlen: usize,
        msg_control: P,
        msg_controllen: usize,
        msg_flags: c_int,
        _pad1: c_int,
    }

    #[repr(C)]
    struct CMsgHdr {
        cmsg_len: usize,
        cmsg_level: c_int,
        cmsg_type: c_int,
    }

    #[link(name = "c")]
    extern "C" {
        fn socket(domain: c_int, ty: c_int, protocol: c_int) -> c_int;
        fn connect(fd: c_int, addr: *const SockAddrUn, len: u32) -> c_int;
        fn send(fd: c_int, buf: *const c_void, len: usize, flags: c_int) -> isize;
        fn sendmsg(fd: c_int, msg: *const MsgHdr, flags: c_int) -> isize;
        fn recvmsg(fd: c_int, msg: *mut MsgHdr, flags: c_int) -> isize;
        fn close(fd: c_int) -> c_int;
        fn geteuid() -> u32;
        fn mmap(
            addr: P,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> P;
        fn munmap(addr: P, len: usize) -> c_int;
    }

    #[link(name = "dl")]
    extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> P;
        fn dlsym(lib: P, symbol: *const u8) -> P;
    }

    fn dl_open(name: &str) -> Option<P> {
        let c = CString::new(name).ok()?;
        // SAFETY: `c` is NUL-terminated; RTLD_LAZY (1) loads shared object cleanly.
        let h = unsafe { dlopen(c.as_ptr(), 1) };
        (!h.is_null()).then_some(h)
    }

    fn dl_sym(lib: P, name: &str) -> Option<P> {
        let c = CString::new(name).ok()?;
        // SAFETY: `lib` came from `dlopen` and `c` is NUL-terminated.
        let s = unsafe { dlsym(lib, c.as_ptr().cast()) };
        (!s.is_null()).then_some(s)
    }

    struct OwnedFd(RawFd);
    impl Drop for OwnedFd {
        fn drop(&mut self) {
            if self.0 >= 0 {
                // SAFETY: `self.0` is an owned Unix/PipeWire file descriptor.
                unsafe { close(self.0) };
            }
        }
    }

    struct DbusClient {
        fd: OwnedFd,
        next_serial: u32,
        rx_buf: Vec<u8>,
        rx_fds: Vec<RawFd>,
        unique_name: String,
    }

    impl DbusClient {
        fn connect_session() -> R<Self> {
            let addr_str = std::env::var("DBUS_SESSION_BUS_ADDRESS").or_else(|_| {
                std::env::var("XDG_RUNTIME_DIR").map(|d| format!("unix:path={d}/bus"))
            }).map_err(|_| "DBUS_SESSION_BUS_ADDRESS and XDG_RUNTIME_DIR are unset".to_string())?;
            let parsed = dbus::parse_bus_address(&addr_str)?;
            // SAFETY: create Unix domain stream socket.
            let raw_fd = unsafe { socket(AF_UNIX, SOCK_STREAM, 0) };
            if raw_fd < 0 {
                return Err("socket(AF_UNIX) failed for session D-Bus".into());
            }
            let fd = OwnedFd(raw_fd);
            let mut sun = SockAddrUn {
                sun_family: AF_UNIX as u16,
                sun_path: [0u8; 108],
            };
            let sock_len = match parsed {
                BusSocketAddr::Path(p) => {
                    let b = p.as_bytes();
                    if b.len() >= 107 {
                        return Err("D-Bus Unix socket path too long".into());
                    }
                    sun.sun_path[..b.len()].copy_from_slice(b);
                    (2 + b.len() + 1) as u32
                }
                BusSocketAddr::Abstract(a) => {
                    let b = a.as_bytes();
                    if b.len() >= 107 {
                        return Err("D-Bus abstract socket name too long".into());
                    }
                    sun.sun_path[0] = 0;
                    sun.sun_path[1..1 + b.len()].copy_from_slice(b);
                    (2 + 1 + b.len()) as u32
                }
            };
            // SAFETY: valid sockaddr_un matching `sock_len`.
            if unsafe { connect(fd.0, &sun, sock_len) } != 0 {
                return Err(format!("Could not connect to session D-Bus at {addr_str}"));
            }

            let mut client = Self {
                fd,
                next_serial: 1,
                rx_buf: Vec::new(),
                rx_fds: Vec::new(),
                unique_name: String::new(),
            };
            client.sasl_auth()?;
            let hello = client.call(
                "org.freedesktop.DBus",
                "/org/freedesktop/DBus",
                "org.freedesktop.DBus",
                "Hello",
                "",
                &[],
            )?;
            let mut r = dbus::Reader::new(&hello.0.body, true);
            client.unique_name = r.string()?;
            Ok(client)
        }

        fn send_all(&self, bytes: &[u8]) -> R<()> {
            let mut off = 0usize;
            while off < bytes.len() {
                // SAFETY: `self.fd.0` is an open connected AF_UNIX socket.
                let n = unsafe {
                    send(
                        self.fd.0,
                        bytes.as_ptr().add(off).cast(),
                        bytes.len() - off,
                        0,
                    )
                };
                if n <= 0 {
                    return Err("Session D-Bus write failed".into());
                }
                off += n as usize;
            }
            Ok(())
        }

        fn recv_chunk(&mut self) -> R<()> {
            let mut tmp = [0u8; 4096];
            let mut cbuf = [0u64; 16];
            let mut iov = IoVec {
                iov_base: tmp.as_mut_ptr().cast(),
                iov_len: tmp.len(),
            };
            let mut msg = MsgHdr {
                msg_name: null_mut(),
                msg_namelen: 0,
                _pad0: 0,
                msg_iov: &mut iov,
                msg_iovlen: 1,
                msg_control: cbuf.as_mut_ptr().cast(),
                msg_controllen: std::mem::size_of_val(&cbuf),
                msg_flags: 0,
                _pad1: 0,
            };
            // SAFETY: `self.fd.0` is an open Unix stream socket with valid iovec and aligned control buffer.
            let n = unsafe { recvmsg(self.fd.0, &mut msg, 0) };
            if n <= 0 {
                return Err("Session D-Bus connection closed".into());
            }
            self.rx_buf.extend_from_slice(&tmp[..n as usize]);
            // Parse any SCM_RIGHTS ancillary file descriptors attached to this message.
            let ctrl_len = msg.msg_controllen;
            let base = cbuf.as_ptr().cast::<u8>();
            let mut off = 0usize;
            let hdr_size = std::mem::size_of::<CMsgHdr>();
            while off + hdr_size <= ctrl_len {
                // SAFETY: `base + off` is aligned and within `ctrl_len`.
                let chdr = unsafe { &*(base.add(off) as *const CMsgHdr) };
                if chdr.cmsg_len < hdr_size || off + chdr.cmsg_len > ctrl_len {
                    break;
                }
                if chdr.cmsg_level == SOL_SOCKET && chdr.cmsg_type == SCM_RIGHTS {
                    let data_len = chdr.cmsg_len - hdr_size;
                    let fd_count = data_len / std::mem::size_of::<RawFd>();
                    let fd_ptr = unsafe { base.add(off + hdr_size) as *const RawFd };
                    for i in 0..fd_count {
                        // SAFETY: `i < fd_count` stays within ancillary payload bounds.
                        self.rx_fds.push(unsafe { *fd_ptr.add(i) });
                    }
                }
                let step = (chdr.cmsg_len + std::mem::size_of::<usize>() - 1)
                    & !(std::mem::size_of::<usize>() - 1);
                if step == 0 {
                    break;
                }
                off += step;
            }
            Ok(())
        }

        fn read_line(&mut self) -> R<String> {
            loop {
                if let Some(pos) = self.rx_buf.windows(2).position(|w| w == b"\r\n") {
                    let line = String::from_utf8_lossy(&self.rx_buf[..pos]).into_owned();
                    self.rx_buf.drain(..pos + 2);
                    return Ok(line);
                }
                self.recv_chunk()?;
            }
        }

        fn sasl_auth(&mut self) -> R<()> {
            // SAFETY: geteuid has no preconditions.
            let uid_str = unsafe { geteuid() }.to_string();
            let mut uid_hex = String::with_capacity(uid_str.len() * 2);
            for b in uid_str.as_bytes() {
                uid_hex.push_str(&format!("{b:02x}"));
            }
            let auth = format!("\0AUTH EXTERNAL {uid_hex}\r\n");
            self.send_all(auth.as_bytes())?;
            let resp = self.read_line()?;
            if !resp.starts_with("OK ") {
                return Err(format!("D-Bus SASL EXTERNAL rejected: {resp}"));
            }
            self.send_all(b"NEGOTIATE_UNIX_FD\r\n")?;
            let fd_resp = self.read_line()?;
            if !fd_resp.starts_with("AGREE_UNIX_FD") {
                return Err(format!("D-Bus daemon refused UNIX FD passing: {fd_resp}"));
            }
            self.send_all(b"BEGIN\r\n")?;
            Ok(())
        }

        fn read_message(&mut self) -> R<(DecodedMessage, Vec<RawFd>)> {
            while self.rx_buf.len() < 16 {
                self.recv_chunk()?;
            }
            let prefix: [u8; 16] = self.rx_buf[..16].try_into().unwrap();
            let total = dbus::message_total_len(&prefix)?;
            while self.rx_buf.len() < total {
                self.recv_chunk()?;
            }
            let raw: Vec<u8> = self.rx_buf.drain(..total).collect();
            let msg = dbus::decode_message(&raw)?;
            let want_fds = (msg.unix_fds as usize).min(self.rx_fds.len());
            let fds: Vec<RawFd> = self.rx_fds.drain(..want_fds).collect();
            Ok((msg, fds))
        }

        fn call(
            &mut self,
            dest: &str,
            path: &str,
            iface: &str,
            member: &str,
            sig: &str,
            body: &[u8],
        ) -> R<(DecodedMessage, Vec<RawFd>)> {
            let serial = self.next_serial;
            self.next_serial = self.next_serial.wrapping_add(1).max(1);
            let frame = dbus::build_method_call(serial, dest, path, iface, member, sig, body);
            self.send_all(&frame)?;
            for _ in 0..128 {
                let (msg, fds) = self.read_message()?;
                if msg.reply_serial == Some(serial) {
                    if msg.msg_type == dbus::MSG_ERROR {
                        for fd in fds {
                            unsafe { close(fd) };
                        }
                        return Err(format!(
                            "D-Bus {iface}.{member} error: {}",
                            msg.error_name.as_deref().unwrap_or("unknown")
                        ));
                    }
                    return Ok((msg, fds));
                }
                for fd in fds {
                    unsafe { close(fd) };
                }
            }
            Err(format!("D-Bus {iface}.{member} timed out waiting for reply"))
        }

        fn send_all_with_fd(&self, bytes: &[u8], attach_fd: RawFd) -> R<()> {
            if bytes.is_empty() {
                return Ok(());
            }
            let hdr_size = std::mem::size_of::<CMsgHdr>();
            let data_len = std::mem::size_of::<RawFd>();
            let cmsg_len = hdr_size + data_len;
            let align = std::mem::size_of::<usize>();
            let space = (cmsg_len + align - 1) & !(align - 1);
            let mut cbuf = [0u64; 8];
            debug_assert!(space <= std::mem::size_of_val(&cbuf));
            let base = cbuf.as_mut_ptr().cast::<u8>();
            // SAFETY: `cbuf` is 8-byte aligned and larger than `space`.
            unsafe {
                *(base as *mut CMsgHdr) = CMsgHdr {
                    cmsg_len,
                    cmsg_level: SOL_SOCKET,
                    cmsg_type: SCM_RIGHTS,
                };
                *(base.add(hdr_size) as *mut RawFd) = attach_fd;
            }
            let mut iov = IoVec {
                iov_base: bytes.as_ptr() as P,
                iov_len: bytes.len(),
            };
            let msg = MsgHdr {
                msg_name: null_mut(),
                msg_namelen: 0,
                _pad0: 0,
                msg_iov: &mut iov,
                msg_iovlen: 1,
                msg_control: cbuf.as_mut_ptr().cast(),
                msg_controllen: space,
                msg_flags: 0,
                _pad1: 0,
            };
            // SAFETY: `self.fd.0` is an open connected AF_UNIX socket with valid iovec and SCM_RIGHTS control buffer.
            let n = unsafe { sendmsg(self.fd.0, &msg, 0) };
            if n <= 0 {
                return Err("Session D-Bus sendmsg(SCM_RIGHTS) failed".into());
            }
            let sent = n as usize;
            if sent < bytes.len() {
                self.send_all(&bytes[sent..])?;
            }
            Ok(())
        }

        fn call_with_fd(
            &mut self,
            dest: &str,
            path: &str,
            iface: &str,
            member: &str,
            sig: &str,
            body: &[u8],
            attach_fd: RawFd,
        ) -> R<(DecodedMessage, Vec<RawFd>)> {
            let serial = self.next_serial;
            self.next_serial = self.next_serial.wrapping_add(1).max(1);
            let frame =
                dbus::build_method_call_with_fds(serial, dest, path, iface, member, sig, body, 1);
            self.send_all_with_fd(&frame, attach_fd)?;
            for _ in 0..128 {
                let (msg, fds) = self.read_message()?;
                if msg.reply_serial == Some(serial) {
                    if msg.msg_type == dbus::MSG_ERROR {
                        for fd in fds {
                            unsafe { close(fd) };
                        }
                        return Err(format!(
                            "D-Bus {iface}.{member} error: {}",
                            msg.error_name.as_deref().unwrap_or("unknown")
                        ));
                    }
                    return Ok((msg, fds));
                }
                for fd in fds {
                    unsafe { close(fd) };
                }
            }
            Err(format!("D-Bus {iface}.{member} timed out waiting for reply"))
        }

        fn wait_portal_response(&mut self, request_path: &str) -> R<dbus::PortalScreenCastResponse> {
            for _ in 0..256 {
                let (msg, fds) = self.read_message()?;
                for fd in fds {
                    unsafe { close(fd) };
                }
                if msg.msg_type == dbus::MSG_SIGNAL
                    && msg.interface.as_deref() == Some("org.freedesktop.portal.Request")
                    && msg.member.as_deref() == Some("Response")
                    && msg.path.as_deref() == Some(request_path)
                {
                    let parsed = dbus::parse_portal_response(&msg.body, true)?;
                    if parsed.response_code != 0 {
                        return Err(format!(
                            "Wayland ScreenCast portal request canceled or denied (code={})",
                            parsed.response_code
                        ));
                    }
                    return Ok(parsed);
                }
            }
            Err("Timed out waiting for xdg-desktop-portal ScreenCast response".into())
        }
    }

    struct PortalGrant {
        dbus: DbusClient,
        session_handle: String,
        node_id: u32,
        pw_fd: RawFd,
    }

    impl Drop for PortalGrant {
        fn drop(&mut self) {
            // Best-effort org.freedesktop.portal.Session.Close.
            let _ = self.dbus.call(
                "org.freedesktop.portal.Desktop",
                &self.session_handle,
                "org.freedesktop.portal.Session",
                "Close",
                "",
                &[],
            );
        }
    }

    fn request_portal_screencast(capture_cursor: bool) -> R<PortalGrant> {
        let mut dbus = DbusClient::connect_session()?;
        let pid = std::process::id();
        // Subscribe to org.freedesktop.portal.Request.Response signals.
        let mut match_body = Writer::new();
        match_body.string(
            "type='signal',interface='org.freedesktop.portal.Request',member='Response'",
        );
        let _ = dbus.call(
            "org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
            "AddMatch",
            "s",
            &match_body.buf,
        )?;

        const PORTAL_DEST: &str = "org.freedesktop.portal.Desktop";
        const PORTAL_PATH: &str = "/org/freedesktop/portal/desktop";
        const SC_IFACE: &str = "org.freedesktop.portal.ScreenCast";

        // 1. CreateSession
        let cs_tok = format!("disc_cs_{pid}");
        let sess_tok = format!("disc_sess_{pid}");
        let cs_req_path = dbus::portal_request_path(&dbus.unique_name, &cs_tok);
        let mut cs_body = Writer::new();
        cs_body.vardict(&[
            ("handle_token", VarVal::Str(&cs_tok)),
            ("session_handle_token", VarVal::Str(&sess_tok)),
        ]);
        let _ = dbus.call(PORTAL_DEST, PORTAL_PATH, SC_IFACE, "CreateSession", "a{sv}", &cs_body.buf)?;
        let cs_resp = dbus.wait_portal_response(&cs_req_path)?;
        let session_handle = cs_resp
            .session_handle
            .ok_or("ScreenCast CreateSession returned no session_handle")?;

        // 2. SelectSources (MONITOR | WINDOW = 3, cursor_mode = Embedded(2) or Hidden(1))
        let ss_tok = format!("disc_ss_{pid}");
        let ss_req_path = dbus::portal_request_path(&dbus.unique_name, &ss_tok);
        let mut ss_body = Writer::new();
        ss_body.string(&session_handle);
        ss_body.vardict(&[
            ("handle_token", VarVal::Str(&ss_tok)),
            ("types", VarVal::U32(3)),
            ("multiple", VarVal::Bool(false)),
            ("cursor_mode", VarVal::U32(super::portal_cursor_mode(capture_cursor))),
        ]);
        let _ = dbus.call(PORTAL_DEST, PORTAL_PATH, SC_IFACE, "SelectSources", "oa{sv}", &ss_body.buf)?;
        let _ = dbus.wait_portal_response(&ss_req_path)?;

        // 3. Start
        let st_tok = format!("disc_st_{pid}");
        let st_req_path = dbus::portal_request_path(&dbus.unique_name, &st_tok);
        let mut st_body = Writer::new();
        st_body.string(&session_handle);
        st_body.string(""); // parent_window
        st_body.vardict(&[("handle_token", VarVal::Str(&st_tok))]);
        let _ = dbus.call(PORTAL_DEST, PORTAL_PATH, SC_IFACE, "Start", "osa{sv}", &st_body.buf)?;
        let st_resp = dbus.wait_portal_response(&st_req_path)?;
        let node = st_resp
            .streams
            .first()
            .ok_or("ScreenCast Start returned no PipeWire video streams")?;

        // 4. OpenPipeWireRemote -> receives PipeWire FD via SCM_RIGHTS
        let mut op_body = Writer::new();
        op_body.string(&session_handle);
        op_body.vardict(&[]);
        let (_reply, fds) = dbus.call(
            PORTAL_DEST,
            PORTAL_PATH,
            SC_IFACE,
            "OpenPipeWireRemote",
            "oa{sv}",
            &op_body.buf,
        )?;
        let pw_fd = *fds
            .first()
            .ok_or("OpenPipeWireRemote did not deliver a PipeWire file descriptor")?;

        Ok(PortalGrant {
            dbus,
            session_handle,
            node_id: node.node_id,
            pw_fd,
        })
    }

    /// Open a local directory in the desktop file manager natively over the
    /// Linux session D-Bus without spawning `xdg-open`:
    /// 1. `org.freedesktop.FileManager1.ShowFolders`
    /// 2. Fallback: `org.freedesktop.portal.OpenURI.OpenDirectory` with an
    ///    `SCM_RIGHTS` directory file descriptor.
    pub fn open_folder_via_dbus(path: &std::path::Path) -> R<()> {
        use std::os::unix::io::AsRawFd;

        if !path.is_dir() {
            return Err(format!("Folder does not exist: {}", path.display()));
        }
        let canon = path
            .canonicalize()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let mut dbus = DbusClient::connect_session()?;

        // Primary: org.freedesktop.FileManager1.ShowFolders(as uris, s startup_id)
        let uri = super::file_uri_from_path(&canon);
        let mut fm_body = Writer::new();
        fm_body.array(4, |a| {
            a.string(&uri);
        });
        fm_body.string("");
        if let Ok((_, fds)) = dbus.call(
            "org.freedesktop.FileManager1",
            "/org/freedesktop/FileManager1",
            "org.freedesktop.FileManager1",
            "ShowFolders",
            "ass",
            &fm_body.buf,
        ) {
            for fd in fds {
                unsafe { close(fd) };
            }
            return Ok(());
        }

        // Fallback: org.freedesktop.portal.OpenURI.OpenDirectory(s parent_window, h fd, a{sv} options)
        let dir_file = std::fs::File::open(&canon)
            .map_err(|e| format!("Could not open {}: {e}", canon.display()))?;
        let mut portal_body = Writer::new();
        portal_body.string("");
        portal_body.u32_val(0); // UNIX_FD index 0 in attached SCM_RIGHTS array
        portal_body.vardict(&[]);
        let (_, fds) = dbus.call_with_fd(
            "org.freedesktop.portal.Desktop",
            "/org/freedesktop/portal/desktop",
            "org.freedesktop.portal.OpenURI",
            "OpenDirectory",
            "sha{sv}",
            &portal_body.buf,
            dir_file.as_raw_fd(),
        )?;
        for fd in fds {
            unsafe { close(fd) };
        }
        Ok(())
    }

    // ---- Dynamic `libpipewire-0.3.so.0` C ABI ----

    const PW_DIRECTION_INPUT: u32 = 0;
    const PW_STREAM_FLAG_AUTOCONNECT: u32 = 1 << 0;
    const PW_STREAM_FLAG_MAP_BUFFERS: u32 = 1 << 2;
    const SPA_DATA_MEMPTR: u32 = 1;
    const SPA_DATA_MEMFD: u32 = 2;

    #[repr(C)]
    struct SpaHook {
        link_next: P,
        link_prev: P,
        cb_funcs: P,
        cb_data: P,
        removed: P,
        priv_: P,
    }

    #[repr(C)]
    struct PwStreamEvents {
        version: u32,
        _pad: u32,
        destroy: P,
        state_changed: P,
        control_info: P,
        io_changed: P,
        param_changed: Option<unsafe extern "C" fn(data: P, id: u32, param: *const u8)>,
        add_buffer: P,
        remove_buffer: P,
        process: Option<unsafe extern "C" fn(data: P)>,
        drained: P,
        command: P,
        trigger_done: P,
    }

    #[repr(C)]
    struct SpaChunk {
        offset: u32,
        size: u32,
        stride: i32,
        flags: i32,
    }

    #[repr(C)]
    struct SpaData {
        ty: u32,
        flags: u32,
        fd: i64,
        mapoffset: u32,
        maxsize: u32,
        data: *mut u8,
        chunk: *mut SpaChunk,
    }

    #[repr(C)]
    struct SpaBuffer {
        n_metas: u32,
        n_datas: u32,
        metas: P,
        datas: *mut SpaData,
    }

    #[repr(C)]
    struct PwBuffer {
        buffer: *mut SpaBuffer,
        user_data: P,
        size: u64,
        requested: u64,
    }

    type PwInit = unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char);
    type PwThreadLoopNew = unsafe extern "C" fn(*const c_char, P) -> P;
    type PwThreadLoopGetLoop = unsafe extern "C" fn(P) -> P;
    type PwThreadLoopStart = unsafe extern "C" fn(P) -> c_int;
    type PwThreadLoopStop = unsafe extern "C" fn(P);
    type PwThreadLoopLock = unsafe extern "C" fn(P);
    type PwThreadLoopUnlock = unsafe extern "C" fn(P);
    type PwThreadLoopDestroy = unsafe extern "C" fn(P);
    type PwContextNew = unsafe extern "C" fn(P, P, usize) -> P;
    type PwContextConnectFd = unsafe extern "C" fn(P, c_int, P, usize) -> P;
    type PwContextDestroy = unsafe extern "C" fn(P);
    type PwCoreDisconnect = unsafe extern "C" fn(P) -> c_int;
    type PwStreamNew = unsafe extern "C" fn(P, *const c_char, P) -> P;
    type PwStreamAddListener =
        unsafe extern "C" fn(P, *mut SpaHook, *const PwStreamEvents, P);
    type PwStreamConnect = unsafe extern "C" fn(
        P,
        u32,
        u32,
        u32,
        *const *const u8,
        u32,
    ) -> c_int;
    type PwStreamDequeueBuffer = unsafe extern "C" fn(P) -> *mut PwBuffer;
    type PwStreamQueueBuffer = unsafe extern "C" fn(P, *mut PwBuffer) -> c_int;
    type PwStreamDisconnect = unsafe extern "C" fn(P) -> c_int;
    type PwStreamDestroy = unsafe extern "C" fn(P);

    struct PipeWireApi {
        init: PwInit,
        loop_new: PwThreadLoopNew,
        loop_get: PwThreadLoopGetLoop,
        loop_start: PwThreadLoopStart,
        loop_stop: PwThreadLoopStop,
        loop_lock: PwThreadLoopLock,
        loop_unlock: PwThreadLoopUnlock,
        loop_destroy: PwThreadLoopDestroy,
        ctx_new: PwContextNew,
        ctx_connect_fd: PwContextConnectFd,
        ctx_destroy: PwContextDestroy,
        core_disconnect: PwCoreDisconnect,
        stream_new: PwStreamNew,
        stream_add_listener: PwStreamAddListener,
        stream_connect: PwStreamConnect,
        stream_dequeue: PwStreamDequeueBuffer,
        stream_queue: PwStreamQueueBuffer,
        stream_disconnect: PwStreamDisconnect,
        stream_destroy: PwStreamDestroy,
    }

    fn load_pipewire() -> R<PipeWireApi> {
        let lib = dl_open("libpipewire-0.3.so.0")
            .ok_or("libpipewire-0.3.so.0 is not installed on this Linux host")?;
        macro_rules! sym {
            ($name:literal, $ty:ty) => {
                unsafe {
                    std::mem::transmute::<P, $ty>(
                        dl_sym(lib, $name).ok_or(concat!("Missing PipeWire symbol ", $name))?,
                    )
                }
            };
        }
        Ok(PipeWireApi {
            init: sym!("pw_init", PwInit),
            loop_new: sym!("pw_thread_loop_new", PwThreadLoopNew),
            loop_get: sym!("pw_thread_loop_get_loop", PwThreadLoopGetLoop),
            loop_start: sym!("pw_thread_loop_start", PwThreadLoopStart),
            loop_stop: sym!("pw_thread_loop_stop", PwThreadLoopStop),
            loop_lock: sym!("pw_thread_loop_lock", PwThreadLoopLock),
            loop_unlock: sym!("pw_thread_loop_unlock", PwThreadLoopUnlock),
            loop_destroy: sym!("pw_thread_loop_destroy", PwThreadLoopDestroy),
            ctx_new: sym!("pw_context_new", PwContextNew),
            ctx_connect_fd: sym!("pw_context_connect_fd", PwContextConnectFd),
            ctx_destroy: sym!("pw_context_destroy", PwContextDestroy),
            core_disconnect: sym!("pw_core_disconnect", PwCoreDisconnect),
            stream_new: sym!("pw_stream_new", PwStreamNew),
            stream_add_listener: sym!("pw_stream_add_listener", PwStreamAddListener),
            stream_connect: sym!("pw_stream_connect", PwStreamConnect),
            stream_dequeue: sym!("pw_stream_dequeue_buffer", PwStreamDequeueBuffer),
            stream_queue: sym!("pw_stream_queue_buffer", PwStreamQueueBuffer),
            stream_disconnect: sym!("pw_stream_disconnect", PwStreamDisconnect),
            stream_destroy: sym!("pw_stream_destroy", PwStreamDestroy),
        })
    }

    struct CallbackState {
        stream: P,
        dequeue: PwStreamDequeueBuffer,
        queue: PwStreamQueueBuffer,
        format: Mutex<Option<NegotiatedVideoFormat>>,
        latest_frame: Arc<Mutex<Option<(usize, usize, Vec<u8>)>>>,
    }

    unsafe extern "C" fn on_param_changed(data: P, id: u32, param: *const u8) {
        if data.is_null() || param.is_null() || id != spa::SPA_PARAM_FORMAT {
            return;
        }
        let state = &*(data as *const CallbackState);
        // First 4 bytes of spa_pod are body_size; total pod size is 8 + body_size.
        let body_size = u32::from_le_bytes(*(param as *const [u8; 4])) as usize;
        if body_size > 16_384 {
            return;
        }
        let pod_slice = std::slice::from_raw_parts(param, 8 + body_size);
        if let Some(fmt) = spa::parse_video_format_pod(pod_slice) {
            if let Ok(mut guard) = state.format.lock() {
                *guard = Some(fmt);
            }
        }
    }

    unsafe extern "C" fn on_process(data: P) {
        if data.is_null() {
            return;
        }
        let state = &*(data as *const CallbackState);
        if state.stream.is_null() {
            return;
        }
        let pw_buf = (state.dequeue)(state.stream);
        if pw_buf.is_null() {
            return;
        }
        let fmt_opt = state.format.lock().ok().and_then(|g| *g);
        if let Some(fmt) = fmt_opt {
            let spa_buf = (*pw_buf).buffer;
            if !spa_buf.is_null() && (*spa_buf).n_datas > 0 && !(*spa_buf).datas.is_null() {
                let d0 = &*(*spa_buf).datas;
                let (offset, size, stride) = if !d0.chunk.is_null() {
                    let c = &*d0.chunk;
                    (c.offset as usize, c.size as usize, c.stride.max(0) as usize)
                } else {
                    (0, d0.maxsize as usize, fmt.width as usize * 4)
                };
                let converted = if !d0.data.is_null() && size > 0 {
                    let slice = std::slice::from_raw_parts(d0.data.add(offset), size);
                    spa::convert_pipewire_frame_to_bgra(
                        fmt.format,
                        fmt.width as usize,
                        fmt.height as usize,
                        stride,
                        slice,
                    )
                } else if (d0.ty == SPA_DATA_MEMFD || d0.ty == SPA_DATA_MEMPTR)
                    && d0.fd >= 0
                    && d0.maxsize > 0
                {
                    let map_len = d0.mapoffset as usize + d0.maxsize as usize;
                    let mapped = mmap(null_mut(), map_len, PROT_READ, MAP_SHARED, d0.fd as c_int, 0);
                    if mapped != MAP_FAILED && !mapped.is_null() {
                        let start = d0.mapoffset as usize + offset;
                        let avail = map_len.saturating_sub(start).min(size);
                        let slice = std::slice::from_raw_parts(
                            (mapped as *const u8).add(start),
                            avail,
                        );
                        let out = spa::convert_pipewire_frame_to_bgra(
                            fmt.format,
                            fmt.width as usize,
                            fmt.height as usize,
                            stride,
                            slice,
                        );
                        munmap(mapped, map_len);
                        out
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(bgra) = converted {
                    if let Ok(mut slot) = state.latest_frame.lock() {
                        *slot = Some((fmt.width as usize, fmt.height as usize, bgra));
                    }
                }
            }
        }
        let _ = (state.queue)(state.stream, pw_buf);
    }

    /// Active Wayland PipeWire ScreenCast capture session delivering live
    /// top-down opaque BGRA frames without spawning external capture tools.
    pub struct WaylandPipeWireSession {
        api: PipeWireApi,
        thread_loop: P,
        context: P,
        core: P,
        stream: P,
        _hook: Box<SpaHook>,
        _events: Box<PwStreamEvents>,
        _cb_state: Box<CallbackState>,
        latest_frame: Arc<Mutex<Option<(usize, usize, Vec<u8>)>>>,
        _grant: PortalGrant,
    }

    // SAFETY: PipeWire handles are guarded by `pw_thread_loop_lock`/`unlock` and owned exclusively.
    unsafe impl Send for WaylandPipeWireSession {}

    impl WaylandPipeWireSession {
        /// Open a Wayland ScreenCast session via `xdg-desktop-portal` + PipeWire
        /// with cursor embedded by default.
        pub fn open() -> R<Self> {
            Self::open_with_cursor(true)
        }

        /// Open a Wayland ScreenCast session via `xdg-desktop-portal` + PipeWire
        /// honoring runtime cursor capture (`cursor_mode = Embedded` vs `Hidden`).
        pub fn open_with_cursor(capture_cursor: bool) -> R<Self> {
            if !super::is_wayland_session() {
                return Err("Not running inside a Wayland session".into());
            }
            let api = load_pipewire()?;
            let grant = request_portal_screencast(capture_cursor)?;

            // SAFETY: initialize PipeWire library once (idempotent in libpipewire).
            unsafe { (api.init)(null_mut(), null_mut()) };
            let loop_name = CString::new("disc-library-pw").unwrap();
            let thread_loop = unsafe { (api.loop_new)(loop_name.as_ptr(), null_mut()) };
            if thread_loop.is_null() {
                unsafe { close(grant.pw_fd) };
                return Err("pw_thread_loop_new failed".into());
            }
            let raw_loop = unsafe { (api.loop_get)(thread_loop) };
            let context = unsafe { (api.ctx_new)(raw_loop, null_mut(), 0) };
            if context.is_null() {
                unsafe {
                    (api.loop_destroy)(thread_loop);
                    close(grant.pw_fd);
                }
                return Err("pw_context_new failed".into());
            }
            // `pw_context_connect_fd` takes ownership of `grant.pw_fd`.
            let core = unsafe { (api.ctx_connect_fd)(context, grant.pw_fd, null_mut(), 0) };
            if core.is_null() {
                unsafe {
                    (api.ctx_destroy)(context);
                    (api.loop_destroy)(thread_loop);
                }
                return Err("pw_context_connect_fd failed".into());
            }
            let stream_name = CString::new("Disc Library ScreenCast").unwrap();
            let stream = unsafe { (api.stream_new)(core, stream_name.as_ptr(), null_mut()) };
            if stream.is_null() {
                unsafe {
                    (api.core_disconnect)(core);
                    (api.ctx_destroy)(context);
                    (api.loop_destroy)(thread_loop);
                }
                return Err("pw_stream_new failed".into());
            }

            let latest_frame = Arc::new(Mutex::new(None));
            let mut cb_state = Box::new(CallbackState {
                stream,
                dequeue: api.stream_dequeue,
                queue: api.stream_queue,
                format: Mutex::new(None),
                latest_frame: latest_frame.clone(),
            });
            let mut hook = Box::new(SpaHook {
                link_next: null_mut(),
                link_prev: null_mut(),
                cb_funcs: null_mut(),
                cb_data: null_mut(),
                removed: null_mut(),
                priv_: null_mut(),
            });
            let events = Box::new(PwStreamEvents {
                version: 2, // PW_VERSION_STREAM_EVENTS
                _pad: 0,
                destroy: null_mut(),
                state_changed: null_mut(),
                control_info: null_mut(),
                io_changed: null_mut(),
                param_changed: Some(on_param_changed),
                add_buffer: null_mut(),
                remove_buffer: null_mut(),
                process: Some(on_process),
                drained: null_mut(),
                command: null_mut(),
                trigger_done: null_mut(),
            });

            let pod = spa::build_video_enum_format_pod();
            let pod_ptrs = [pod.as_ptr()];
            // SAFETY: `hook`, `events`, and `cb_state` are heap-pinned in `Box` for the lifetime of `Self`.
            unsafe {
                (api.stream_add_listener)(
                    stream,
                    &mut *hook,
                    &*events,
                    (&mut *cb_state as *mut CallbackState).cast(),
                );
                let rc = (api.stream_connect)(
                    stream,
                    PW_DIRECTION_INPUT,
                    grant.node_id,
                    PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS,
                    pod_ptrs.as_ptr(),
                    1,
                );
                if rc < 0 || (api.loop_start)(thread_loop) < 0 {
                    (api.stream_destroy)(stream);
                    (api.core_disconnect)(core);
                    (api.ctx_destroy)(context);
                    (api.loop_destroy)(thread_loop);
                    return Err(format!("pw_stream_connect/start failed ({rc})"));
                }
            }

            Ok(Self {
                api,
                thread_loop,
                context,
                core,
                stream,
                _hook: hook,
                _events: events,
                _cb_state: cb_state,
                latest_frame,
                _grant: grant,
            })
        }

        /// Return the latest captured PipeWire BGRA frame (cropped to `rect` if requested),
        /// waiting up to 1,500 ms for the very first compositor frame to arrive.
        pub fn capture_region_bgra(&mut self, rect: CaptureRect) -> R<(usize, usize, Vec<u8>)> {
            let deadline = Instant::now() + Duration::from_millis(1_500);
            loop {
                if let Ok(guard) = self.latest_frame.lock() {
                    if let Some((w, h, ref bgra)) = *guard {
                        return Ok(spa::crop_bgra_frame(w, h, bgra, rect));
                    }
                }
                if Instant::now() >= deadline {
                    return Err("Wayland PipeWire stream delivered no frames within 1.5s".into());
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }

        /// Bounds reported by the negotiated PipeWire stream (or 1920x1080 before first frame).
        pub fn bounds(&self) -> CaptureRect {
            if let Ok(guard) = self.latest_frame.lock() {
                if let Some((w, h, _)) = *guard {
                    return CaptureRect::new(0, 0, w as u32, h as u32).even();
                }
            }
            CaptureRect::new(0, 0, 1920, 1080)
        }
    }

    impl Drop for WaylandPipeWireSession {
        fn drop(&mut self) {
            // SAFETY: lock thread loop, tear down stream/core/context, then stop and destroy loop.
            unsafe {
                (self.api.loop_lock)(self.thread_loop);
                let _ = (self.api.stream_disconnect)(self.stream);
                (self.api.stream_destroy)(self.stream);
                let _ = (self.api.core_disconnect)(self.core);
                (self.api.ctx_destroy)(self.context);
                (self.api.loop_unlock)(self.thread_loop);
                (self.api.loop_stop)(self.thread_loop);
                (self.api.loop_destroy)(self.thread_loop);
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux_impl::{open_folder_via_dbus, WaylandPipeWireSession};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dbus_session_address_parser_handles_path_abstract_and_escapes() {
        assert_eq!(
            dbus::parse_bus_address("unix:path=/run/user/1000/bus").unwrap(),
            dbus::BusSocketAddr::Path("/run/user/1000/bus".into())
        );
        assert_eq!(
            dbus::parse_bus_address("unix:abstract=/tmp/dbus-abc%201,guid=deadbeef").unwrap(),
            dbus::BusSocketAddr::Abstract("/tmp/dbus-abc 1".into())
        );
        assert!(dbus::parse_bus_address("tcp:host=127.0.0.1,port=1234").is_err());
        assert_eq!(
            dbus::portal_request_path(":1.234", "disc_cs"),
            "/org/freedesktop/portal/desktop/request/1_234/disc_cs"
        );
    }

    #[test]
    fn dbus_method_call_and_portal_screencast_response_roundtrip() {
        let mut body = dbus::Writer::new();
        body.vardict(&[
            ("handle_token", dbus::VarVal::Str("tok1")),
            ("types", dbus::VarVal::U32(3)),
            ("multiple", dbus::VarVal::Bool(false)),
        ]);
        let msg_bytes = dbus::build_method_call(
            7,
            "org.freedesktop.portal.Desktop",
            "/org/freedesktop/portal/desktop",
            "org.freedesktop.portal.ScreenCast",
            "SelectSources",
            "a{sv}",
            &body.buf,
        );
        let prefix: [u8; 16] = msg_bytes[..16].try_into().unwrap();
        assert_eq!(dbus::message_total_len(&prefix).unwrap(), msg_bytes.len());
        let decoded = dbus::decode_message(&msg_bytes).unwrap();
        assert_eq!(decoded.msg_type, dbus::MSG_METHOD_CALL);
        assert_eq!(decoded.serial, 7);
        assert_eq!(
            decoded.interface.as_deref(),
            Some("org.freedesktop.portal.ScreenCast")
        );
        assert_eq!(decoded.member.as_deref(), Some("SelectSources"));
        assert_eq!(decoded.signature, "a{sv}");

        // Construct a realistic xdg-desktop-portal Start Response (`u a{sv}`) with streams `a(ua{sv})`.
        let mut resp = dbus::Writer::new();
        resp.u32_val(0); // response_code = 0 (Success)
        resp.array(8, |d| {
            d.align(8);
            d.string("session_handle");
            d.variant_str("/org/freedesktop/portal/desktop/session/1_42/disc_sess");

            d.align(8);
            d.string("streams");
            d.signature("a(ua{sv})");
            d.array(8, |arr| {
                arr.align(8);
                arr.u32_val(91); // PipeWire node_id = 91
                arr.array(8, |props| {
                    props.align(8);
                    props.string("size");
                    props.signature("(ii)");
                    props.align(8);
                    props.u32_val(2560);
                    props.u32_val(1440);
                });
            });
        });
        let parsed = dbus::parse_portal_response(&resp.buf, true).unwrap();
        assert_eq!(parsed.response_code, 0);
        assert_eq!(
            parsed.session_handle.as_deref(),
            Some("/org/freedesktop/portal/desktop/session/1_42/disc_sess")
        );
        assert_eq!(parsed.streams.len(), 1);
        assert_eq!(parsed.streams[0].node_id, 91);
        assert_eq!(parsed.streams[0].width, Some(2560));
        assert_eq!(parsed.streams[0].height, Some(1440));
    }

    #[test]
    fn spa_enum_format_pod_roundtrips_and_converts_bgra_and_rgba() {
        let pod = spa::build_video_enum_format_pod();
        assert_eq!(pod.len() % 8, 0);
        let parsed = spa::parse_video_format_pod(&pod).expect("SPA pod must parse");
        assert_eq!(parsed.format, spa::SPA_VIDEO_FORMAT_BGRX);
        assert_eq!((parsed.width, parsed.height), (1920, 1080));

        // Verify RGBx -> opaque BGRA channel swap with row stride padding.
        let src = vec![
            10, 20, 30, 0, 40, 50, 60, 0, 99, 99, 99, 99, // row 0 (stride=12 for 2px)
            70, 80, 90, 0, 100, 110, 120, 0, 99, 99, 99, 99, // row 1
        ];
        let bgra = spa::convert_pipewire_frame_to_bgra(spa::SPA_VIDEO_FORMAT_RGBX, 2, 2, 12, &src)
            .expect("RGBx conversion");
        assert_eq!(&bgra[0..4], &[30, 20, 10, 255]);
        assert_eq!(&bgra[4..8], &[60, 50, 40, 255]);
        assert_eq!(&bgra[8..12], &[90, 80, 70, 255]);
        assert_eq!(&bgra[12..16], &[120, 110, 100, 255]);

        // Verify sub-region cropping preserves pixel coordinates.
        let mut full = vec![0u8; 4 * 4 * 4];
        for y in 0..4usize {
            for x in 0..4usize {
                let p = (y * 4 + x) * 4;
                full[p] = (x * 10) as u8;
                full[p + 1] = (y * 10) as u8;
                full[p + 2] = 200;
                full[p + 3] = 255;
            }
        }
        let (cw, ch, cropped) =
            spa::crop_bgra_frame(4, 4, &full, CaptureRect::new(2, 2, 2, 2));
        assert_eq!((cw, ch), (2, 2));
        assert_eq!(&cropped[0..4], &[20, 20, 200, 255]);
        assert_eq!(&cropped[12..16], &[30, 30, 200, 255]);
    }

    #[test]
    fn file_uri_encoding_and_dbus_unix_fd_header_roundtrip() {
        let uri = file_uri_from_path(std::path::Path::new("/media/My Movies #1/100% Real"));
        assert_eq!(uri, "file:///media/My%20Movies%20%231/100%25%20Real");

        let mut body = dbus::Writer::new();
        body.string("");
        body.u32_val(0);
        body.vardict(&[]);
        let frame = dbus::build_method_call_with_fds(
            11,
            "org.freedesktop.portal.Desktop",
            "/org/freedesktop/portal/desktop",
            "org.freedesktop.portal.OpenURI",
            "OpenDirectory",
            "sha{sv}",
            &body.buf,
            1,
        );
        let decoded = dbus::decode_message(&frame).unwrap();
        assert_eq!(decoded.serial, 11);
        assert_eq!(decoded.unix_fds, 1);
        assert_eq!(decoded.member.as_deref(), Some("OpenDirectory"));
        assert_eq!(decoded.signature, "sha{sv}");
    }
}
