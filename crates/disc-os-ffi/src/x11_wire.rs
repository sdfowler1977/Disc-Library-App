//! Pure-Rust X11R6 wire protocol encoder/decoder and `.Xauthority` parser.
//!
//! Speaks the standard X11 core protocol and RandR monitor-query extension
//! directly over a Unix domain socket with zero `dlopen` calls and zero runtime
//! dependency on `libX11`, `libXrandr`, `libgtk`, `libcairo`, or `libpango`.

use std::ffi::{c_char, c_int, c_long, c_ulong, c_void};

pub type P = *mut c_void;
pub type H = isize;

/// Parsed `$DISPLAY` target for connecting to a local X11/XWayland server.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplayAddress {
    /// Filesystem path of the Unix domain socket (e.g. `/tmp/.X11-unix/X0`).
    pub socket_path: String,
    /// Abstract Unix socket name on Linux (e.g. `\0/tmp/.X11-unix/X0`) when
    /// the server listens on the abstract namespace.
    pub abstract_name: Option<String>,
    /// Display number string (e.g. `"0"`), used for `.Xauthority` lookup.
    pub display_num: String,
    /// Screen index from `$DISPLAY` (default `0`).
    pub screen: usize,
}

impl DisplayAddress {
    /// Parse an X11 `$DISPLAY` value such as `:0`, `:1.0`, `unix:0`, or a
    /// direct Unix socket path.
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        if s.is_empty() {
            return None;
        }
        // Direct Unix socket path (e.g. `/tmp/launch-xxxx/org.x:0` or `/tmp/.X11-unix/X0`).
        if s.starts_with('/') {
            let display_num = s
                .rsplit_once(":X")
                .or_else(|| s.rsplit_once('X'))
                .or_else(|| s.rsplit_once(':'))
                .map(|(_, n)| n.split('.').next().unwrap_or("0"))
                .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
                .unwrap_or("0")
                .to_owned();
            return Some(Self {
                socket_path: s.to_owned(),
                abstract_name: None,
                display_num,
                screen: 0,
            });
        }
        let rest = s
            .strip_prefix("unix:")
            .or_else(|| s.strip_prefix("localhost:"))
            .or_else(|| s.strip_prefix(':'))?;
        let (num_str, screen) = match rest.split_once('.') {
            Some((n, sc)) => (n, sc.parse::<usize>().ok()?),
            None => (rest, 0),
        };
        if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let socket_path = format!("/tmp/.X11-unix/X{num_str}");
        Some(Self {
            abstract_name: Some(socket_path.clone()),
            socket_path,
            display_num: num_str.to_owned(),
            screen,
        })
    }
}

/// Parse an `.Xauthority` binary file and return `(auth_name, auth_data)` for
/// the given local display number and optional hostname.
pub fn parse_xauthority(
    data: &[u8],
    display_num: &str,
    hostname: Option<&str>,
) -> Option<(Vec<u8>, Vec<u8>)> {
    const FAMILY_LOCAL: u16 = 256;
    const FAMILY_WILD: u16 = 65535;

    let mut pos = 0usize;
    let read_u16 = |buf: &[u8], p: &mut usize| -> Option<u16> {
        let bytes = buf.get(*p..*p + 2)?;
        *p += 2;
        Some(u16::from_be_bytes([bytes[0], bytes[1]]))
    };
    let read_counted = |buf: &[u8], p: &mut usize| -> Option<Vec<u8>> {
        let len = usize::from(read_u16(buf, p)?);
        let slice = buf.get(*p..*p + len)?;
        *p += len;
        Some(slice.to_vec())
    };

    let mut fallback: Option<(Vec<u8>, Vec<u8>)> = None;
    while pos < data.len() {
        let Some(family) = read_u16(data, &mut pos) else {
            break;
        };
        let Some(addr) = read_counted(data, &mut pos) else {
            break;
        };
        let Some(num) = read_counted(data, &mut pos) else {
            break;
        };
        let Some(name) = read_counted(data, &mut pos) else {
            break;
        };
        let Some(auth) = read_counted(data, &mut pos) else {
            break;
        };
        let num_matches = num.is_empty() || num.as_slice() == display_num.as_bytes();
        if !num_matches {
            continue;
        }
        if family == FAMILY_LOCAL {
            if let Some(host) = hostname {
                if addr.as_slice() == host.as_bytes() {
                    return Some((name, auth));
                }
            }
            if fallback.is_none() {
                fallback = Some((name, auth));
            }
        } else if family == FAMILY_WILD && fallback.is_none() {
            fallback = Some((name, auth));
        }
    }
    fallback
}

/// Round `len` up to the next 4-byte X11 wire boundary.
#[inline]
pub const fn pad4(len: usize) -> usize {
    (4 - (len & 3)) & 3
}

/// Build the initial X11R6 client connection setup message (little-endian).
pub fn encode_setup_request(auth_name: &[u8], auth_data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + auth_name.len() + 3 + auth_data.len() + 3);
    out.push(b'l'); // LSB-first byte order
    out.push(0); // unused
    out.extend_from_slice(&11u16.to_le_bytes()); // major protocol version 11
    out.extend_from_slice(&0u16.to_le_bytes()); // minor protocol version 0
    out.extend_from_slice(&(auth_name.len() as u16).to_le_bytes());
    out.extend_from_slice(&(auth_data.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // unused
    out.extend_from_slice(auth_name);
    out.resize(out.len() + pad4(auth_name.len()), 0);
    out.extend_from_slice(auth_data);
    out.resize(out.len() + pad4(auth_data.len()), 0);
    out
}

/// Visual details extracted from the X11 connection setup reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WireVisual {
    pub visual_id: u32,
    pub class: u8,
    pub bits_per_rgb: u8,
    pub colormap_entries: u16,
    pub red_mask: u32,
    pub green_mask: u32,
    pub blue_mask: u32,
}

impl Default for WireVisual {
    fn default() -> Self {
        Self {
            visual_id: 0,
            class: 4, // TrueColor
            bits_per_rgb: 8,
            colormap_entries: 256,
            red_mask: 0x00ff_0000,
            green_mask: 0x0000_ff00,
            blue_mask: 0x0000_00ff,
        }
    }
}

/// Parsed X11 screen record from the connection setup reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireScreen {
    pub root: u32,
    pub default_colormap: u32,
    pub white_pixel: u32,
    pub black_pixel: u32,
    pub width_in_pixels: u16,
    pub height_in_pixels: u16,
    pub root_visual_id: u32,
    pub root_depth: u8,
    pub root_visual: WireVisual,
}

/// Parsed X11 connection setup reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetupReply {
    pub resource_id_base: u32,
    pub resource_id_mask: u32,
    pub maximum_request_length: u32,
    pub image_byte_order: u8,
    pub bitmap_bit_order: u8,
    pub bitmap_scanline_unit: u8,
    pub bitmap_scanline_pad: u8,
    pub min_keycode: u8,
    pub max_keycode: u8,
    pub screens: Vec<WireScreen>,
    pub default_screen: usize,
}

fn r_u16(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn r_u32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn r_i16(b: &[u8], off: usize) -> Option<i16> {
    let s = b.get(off..off + 2)?;
    Some(i16::from_le_bytes([s[0], s[1]]))
}

/// Parse the body of a successful (`header[0] == 1`) X11 setup reply.
pub fn parse_setup_reply(
    header: &[u8; 8],
    body: &[u8],
    requested_screen: usize,
) -> Result<SetupReply, String> {
    if header[0] != 1 {
        let reason_len = usize::from(header[1]).min(body.len());
        let reason = String::from_utf8_lossy(&body[..reason_len]);
        return Err(format!("X11 server refused connection: {reason}"));
    }
    if body.len() < 32 {
        return Err("X11 setup reply truncated".into());
    }
    let resource_id_base = r_u32(body, 4).ok_or("truncated resource_id_base")?;
    let resource_id_mask = r_u32(body, 8).ok_or("truncated resource_id_mask")?;
    let vendor_len = usize::from(r_u16(body, 16).ok_or("truncated vendor_len")?);
    let maximum_request_length = u32::from(r_u16(body, 18).ok_or("truncated max_req")?).max(4096);
    let num_screens = usize::from(body[20]);
    let num_formats = usize::from(body[21]);
    let image_byte_order = body[22];
    let bitmap_bit_order = body[23];
    let bitmap_scanline_unit = body[24];
    let bitmap_scanline_pad = body[25];
    let min_keycode = body[26];
    let max_keycode = body[27];

    let mut pos = 32usize
        .checked_add(vendor_len)
        .and_then(|p| p.checked_add(pad4(vendor_len)))
        .and_then(|p| p.checked_add(num_formats * 8))
        .ok_or("X11 setup reply offset overflow")?;
    if pos > body.len() {
        return Err("X11 setup reply truncated before screens".into());
    }
    let mut screens = Vec::with_capacity(num_screens);
    for _ in 0..num_screens {
        if pos + 40 > body.len() {
            return Err("X11 setup reply truncated in screen header".into());
        }
        let root = r_u32(body, pos).unwrap();
        let default_colormap = r_u32(body, pos + 4).unwrap();
        let white_pixel = r_u32(body, pos + 8).unwrap();
        let black_pixel = r_u32(body, pos + 12).unwrap();
        let width_in_pixels = r_u16(body, pos + 20).unwrap();
        let height_in_pixels = r_u16(body, pos + 22).unwrap();
        let root_visual_id = r_u32(body, pos + 32).unwrap();
        let root_depth = body[pos + 38];
        let num_depths = usize::from(body[pos + 39]);
        pos += 40;

        let mut root_visual = WireVisual {
            visual_id: root_visual_id,
            ..WireVisual::default()
        };
        for _ in 0..num_depths {
            if pos + 8 > body.len() {
                return Err("X11 setup reply truncated in depth header".into());
            }
            let num_visuals = usize::from(r_u16(body, pos + 2).unwrap());
            pos += 8;
            for _ in 0..num_visuals {
                if pos + 24 > body.len() {
                    return Err("X11 setup reply truncated in visual entry".into());
                }
                let vid = r_u32(body, pos).unwrap();
                if vid == root_visual_id {
                    root_visual = WireVisual {
                        visual_id: vid,
                        class: body[pos + 4],
                        bits_per_rgb: body[pos + 5],
                        colormap_entries: r_u16(body, pos + 6).unwrap(),
                        red_mask: r_u32(body, pos + 8).unwrap(),
                        green_mask: r_u32(body, pos + 12).unwrap(),
                        blue_mask: r_u32(body, pos + 16).unwrap(),
                    };
                }
                pos += 24;
            }
        }
        screens.push(WireScreen {
            root,
            default_colormap,
            white_pixel,
            black_pixel,
            width_in_pixels,
            height_in_pixels,
            root_visual_id,
            root_depth,
            root_visual,
        });
    }
    if screens.is_empty() {
        return Err("X11 server reported zero screens".into());
    }
    let default_screen = requested_screen.min(screens.len() - 1);
    Ok(SetupReply {
        resource_id_base,
        resource_id_mask,
        maximum_request_length,
        image_byte_order,
        bitmap_bit_order,
        bitmap_scanline_unit,
        bitmap_scanline_pad,
        min_keycode,
        max_keycode,
        screens,
        default_screen,
    })
}

/// Allocate resource IDs from the server's `(resource_id_base, resource_id_mask)`.
#[derive(Clone, Debug)]
pub struct XidAllocator {
    base: u32,
    mask: u32,
    shift: u32,
    next: u32,
}

impl XidAllocator {
    pub fn new(base: u32, mask: u32) -> Self {
        let shift = mask.trailing_zeros();
        Self {
            base,
            mask,
            shift,
            next: 1,
        }
    }

    pub fn next_id(&mut self) -> u32 {
        let max_val = if self.mask == 0 {
            1
        } else {
            self.mask >> self.shift
        };
        let id = self.base | ((self.next & max_val) << self.shift);
        self.next = self.next.wrapping_add(1).max(1);
        id
    }
}

/// Core X11 request builders. Every builder returns a 4-byte-aligned request
/// packet with its length field encoded in 4-byte units.
pub fn encode_create_window(
    depth: u8,
    wid: u32,
    parent: u32,
    x: i16,
    y: i16,
    width: u16,
    height: u16,
    border_width: u16,
    class: u16,
    visual: u32,
    value_mask: u32,
    values: &[u32],
) -> Vec<u8> {
    let words = 8 + values.len();
    let mut out = Vec::with_capacity(words * 4);
    out.push(1); // CreateWindow
    out.push(depth);
    out.extend_from_slice(&(words as u16).to_le_bytes());
    out.extend_from_slice(&wid.to_le_bytes());
    out.extend_from_slice(&parent.to_le_bytes());
    out.extend_from_slice(&x.to_le_bytes());
    out.extend_from_slice(&y.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&border_width.to_le_bytes());
    out.extend_from_slice(&class.to_le_bytes());
    out.extend_from_slice(&visual.to_le_bytes());
    out.extend_from_slice(&value_mask.to_le_bytes());
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn encode_change_window_attributes(wid: u32, value_mask: u32, values: &[u32]) -> Vec<u8> {
    let words = 3 + values.len();
    let mut out = Vec::with_capacity(words * 4);
    out.push(2); // ChangeWindowAttributes
    out.push(0);
    out.extend_from_slice(&(words as u16).to_le_bytes());
    out.extend_from_slice(&wid.to_le_bytes());
    out.extend_from_slice(&value_mask.to_le_bytes());
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn encode_simple_u32_req(opcode: u8, data: u8, arg: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(8);
    out.push(opcode);
    out.push(data);
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&arg.to_le_bytes());
    out
}

pub fn encode_configure_window(wid: u32, value_mask: u16, values: &[u32]) -> Vec<u8> {
    let words = 3 + values.len();
    let mut out = Vec::with_capacity(words * 4);
    out.push(12); // ConfigureWindow
    out.push(0);
    out.extend_from_slice(&(words as u16).to_le_bytes());
    out.extend_from_slice(&wid.to_le_bytes());
    out.extend_from_slice(&value_mask.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn encode_intern_atom(only_if_exists: bool, name: &[u8]) -> Vec<u8> {
    let pad = pad4(name.len());
    let words = 2 + (name.len() + pad) / 4;
    let mut out = Vec::with_capacity(words * 4);
    out.push(16); // InternAtom
    out.push(u8::from(only_if_exists));
    out.extend_from_slice(&(words as u16).to_le_bytes());
    out.extend_from_slice(&(name.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(name);
    out.resize(out.len() + pad, 0);
    out
}

pub fn encode_change_property(
    mode: u8,
    window: u32,
    property: u32,
    prop_type: u32,
    format: u8,
    data: &[u8],
) -> Vec<u8> {
    let nitems = match format {
        8 => data.len() as u32,
        16 => (data.len() / 2) as u32,
        32 => (data.len() / 4) as u32,
        _ => 0,
    };
    let pad = pad4(data.len());
    let words = 6 + (data.len() + pad) / 4;
    let mut out = Vec::with_capacity(words * 4);
    out.push(18); // ChangeProperty
    out.push(mode);
    out.extend_from_slice(&(words as u16).to_le_bytes());
    out.extend_from_slice(&window.to_le_bytes());
    out.extend_from_slice(&property.to_le_bytes());
    out.extend_from_slice(&prop_type.to_le_bytes());
    out.push(format);
    out.extend_from_slice(&[0u8; 3]);
    out.extend_from_slice(&nitems.to_le_bytes());
    out.extend_from_slice(data);
    out.resize(out.len() + pad, 0);
    out
}

pub fn encode_get_property(
    delete: bool,
    window: u32,
    property: u32,
    req_type: u32,
    long_offset: u32,
    long_length: u32,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(24);
    out.push(20); // GetProperty
    out.push(u8::from(delete));
    out.extend_from_slice(&6u16.to_le_bytes());
    out.extend_from_slice(&window.to_le_bytes());
    out.extend_from_slice(&property.to_le_bytes());
    out.extend_from_slice(&req_type.to_le_bytes());
    out.extend_from_slice(&long_offset.to_le_bytes());
    out.extend_from_slice(&long_length.to_le_bytes());
    out
}

pub fn encode_set_selection_owner(owner: u32, selection: u32, time: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    out.push(22); // SetSelectionOwner
    out.push(0);
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&owner.to_le_bytes());
    out.extend_from_slice(&selection.to_le_bytes());
    out.extend_from_slice(&time.to_le_bytes());
    out
}

pub fn encode_convert_selection(
    requestor: u32,
    selection: u32,
    target: u32,
    property: u32,
    time: u32,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(24);
    out.push(24); // ConvertSelection
    out.push(0);
    out.extend_from_slice(&6u16.to_le_bytes());
    out.extend_from_slice(&requestor.to_le_bytes());
    out.extend_from_slice(&selection.to_le_bytes());
    out.extend_from_slice(&target.to_le_bytes());
    out.extend_from_slice(&property.to_le_bytes());
    out.extend_from_slice(&time.to_le_bytes());
    out
}

pub fn encode_send_event(
    propagate: bool,
    destination: u32,
    event_mask: u32,
    event: &[u8; 32],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(44);
    out.push(25); // SendEvent
    out.push(u8::from(propagate));
    out.extend_from_slice(&11u16.to_le_bytes());
    out.extend_from_slice(&destination.to_le_bytes());
    out.extend_from_slice(&event_mask.to_le_bytes());
    out.extend_from_slice(event);
    out
}

pub fn encode_grab_key(
    owner_events: bool,
    grab_window: u32,
    modifiers: u16,
    keycode: u8,
    pointer_mode: u8,
    keyboard_mode: u8,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    out.push(33); // GrabKey
    out.push(u8::from(owner_events));
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&grab_window.to_le_bytes());
    out.extend_from_slice(&modifiers.to_le_bytes());
    out.push(keycode);
    out.push(pointer_mode);
    out.push(keyboard_mode);
    out.extend_from_slice(&[0u8; 3]);
    out
}

pub fn encode_ungrab_key(keycode: u8, grab_window: u32, modifiers: u16) -> Vec<u8> {
    let mut out = Vec::with_capacity(12);
    out.push(34); // UngrabKey
    out.push(keycode);
    out.extend_from_slice(&3u16.to_le_bytes());
    out.extend_from_slice(&grab_window.to_le_bytes());
    out.extend_from_slice(&modifiers.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

pub fn encode_translate_coordinates(src_window: u32, dst_window: u32, x: i16, y: i16) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    out.push(40); // TranslateCoordinates
    out.push(0);
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&src_window.to_le_bytes());
    out.extend_from_slice(&dst_window.to_le_bytes());
    out.extend_from_slice(&x.to_le_bytes());
    out.extend_from_slice(&y.to_le_bytes());
    out
}

pub fn encode_get_input_focus() -> [u8; 4] {
    [43, 0, 1, 0] // GetInputFocus
}

pub fn encode_open_font(fid: u32, name: &[u8]) -> Vec<u8> {
    let pad = pad4(name.len());
    let words = 3 + (name.len() + pad) / 4;
    let mut out = Vec::with_capacity(words * 4);
    out.push(45); // OpenFont
    out.push(0);
    out.extend_from_slice(&(words as u16).to_le_bytes());
    out.extend_from_slice(&fid.to_le_bytes());
    out.extend_from_slice(&(name.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(name);
    out.resize(out.len() + pad, 0);
    out
}

pub fn encode_create_pixmap(
    depth: u8,
    pid: u32,
    drawable: u32,
    width: u16,
    height: u16,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    out.push(53); // CreatePixmap
    out.push(depth);
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&pid.to_le_bytes());
    out.extend_from_slice(&drawable.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out
}

pub fn encode_create_gc(cid: u32, drawable: u32, value_mask: u32, values: &[u32]) -> Vec<u8> {
    let words = 4 + values.len();
    let mut out = Vec::with_capacity(words * 4);
    out.push(55); // CreateGC
    out.push(0);
    out.extend_from_slice(&(words as u16).to_le_bytes());
    out.extend_from_slice(&cid.to_le_bytes());
    out.extend_from_slice(&drawable.to_le_bytes());
    out.extend_from_slice(&value_mask.to_le_bytes());
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn encode_put_image(
    format: u8,
    drawable: u32,
    gc: u32,
    width: u16,
    height: u16,
    dst_x: i16,
    dst_y: i16,
    left_pad: u8,
    depth: u8,
    data: &[u8],
) -> Vec<u8> {
    let pad = pad4(data.len());
    let words = 6 + (data.len() + pad) / 4;
    let mut out = Vec::with_capacity(words * 4);
    out.push(72); // PutImage
    out.push(format);
    out.extend_from_slice(&(words as u16).to_le_bytes());
    out.extend_from_slice(&drawable.to_le_bytes());
    out.extend_from_slice(&gc.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&dst_x.to_le_bytes());
    out.extend_from_slice(&dst_y.to_le_bytes());
    out.push(left_pad);
    out.push(depth);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(data);
    out.resize(out.len() + pad, 0);
    out
}

/// Split a ZPixmap PutImage transfer into row bands that fit safely within
/// the server's `maximum_request_length` (in 4-byte units).
pub fn put_image_bands(
    height: usize,
    row_bytes: usize,
    max_request_words: u32,
) -> Vec<(usize, usize)> {
    if height == 0 || row_bytes == 0 {
        return Vec::new();
    }
    let max_bytes = (max_request_words.min(65535) as usize)
        .saturating_mul(4)
        .saturating_sub(32)
        .max(row_bytes);
    let rows_per_band = (max_bytes / row_bytes).max(1);
    let mut bands = Vec::new();
    let mut y = 0usize;
    while y < height {
        let h = rows_per_band.min(height - y);
        bands.push((y, h));
        y += h;
    }
    bands
}

pub fn encode_get_image(
    format: u8,
    drawable: u32,
    x: i16,
    y: i16,
    width: u16,
    height: u16,
    plane_mask: u32,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(20);
    out.push(73); // GetImage
    out.push(format);
    out.extend_from_slice(&5u16.to_le_bytes());
    out.extend_from_slice(&drawable.to_le_bytes());
    out.extend_from_slice(&x.to_le_bytes());
    out.extend_from_slice(&y.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&plane_mask.to_le_bytes());
    out
}

pub fn encode_create_colormap(alloc: u8, mid: u32, window: u32, visual: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    out.push(78); // CreateColormap
    out.push(alloc);
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&mid.to_le_bytes());
    out.extend_from_slice(&window.to_le_bytes());
    out.extend_from_slice(&visual.to_le_bytes());
    out
}

pub fn encode_create_cursor(
    cid: u32,
    source: u32,
    mask: u32,
    fore_rgb: (u16, u16, u16),
    back_rgb: (u16, u16, u16),
    x: u16,
    y: u16,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    out.push(93); // CreateCursor
    out.push(0);
    out.extend_from_slice(&8u16.to_le_bytes());
    out.extend_from_slice(&cid.to_le_bytes());
    out.extend_from_slice(&source.to_le_bytes());
    out.extend_from_slice(&mask.to_le_bytes());
    out.extend_from_slice(&fore_rgb.0.to_le_bytes());
    out.extend_from_slice(&fore_rgb.1.to_le_bytes());
    out.extend_from_slice(&fore_rgb.2.to_le_bytes());
    out.extend_from_slice(&back_rgb.0.to_le_bytes());
    out.extend_from_slice(&back_rgb.1.to_le_bytes());
    out.extend_from_slice(&back_rgb.2.to_le_bytes());
    out.extend_from_slice(&x.to_le_bytes());
    out.extend_from_slice(&y.to_le_bytes());
    out
}

pub fn encode_create_glyph_cursor(
    cid: u32,
    source_font: u32,
    mask_font: u32,
    source_char: u16,
    mask_char: u16,
    fore_rgb: (u16, u16, u16),
    back_rgb: (u16, u16, u16),
) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    out.push(94); // CreateGlyphCursor
    out.push(0);
    out.extend_from_slice(&8u16.to_le_bytes());
    out.extend_from_slice(&cid.to_le_bytes());
    out.extend_from_slice(&source_font.to_le_bytes());
    out.extend_from_slice(&mask_font.to_le_bytes());
    out.extend_from_slice(&source_char.to_le_bytes());
    out.extend_from_slice(&mask_char.to_le_bytes());
    out.extend_from_slice(&fore_rgb.0.to_le_bytes());
    out.extend_from_slice(&fore_rgb.1.to_le_bytes());
    out.extend_from_slice(&fore_rgb.2.to_le_bytes());
    out.extend_from_slice(&back_rgb.0.to_le_bytes());
    out.extend_from_slice(&back_rgb.1.to_le_bytes());
    out.extend_from_slice(&back_rgb.2.to_le_bytes());
    out
}

pub fn encode_query_extension(name: &[u8]) -> Vec<u8> {
    let pad = pad4(name.len());
    let words = 2 + (name.len() + pad) / 4;
    let mut out = Vec::with_capacity(words * 4);
    out.push(98); // QueryExtension
    out.push(0);
    out.extend_from_slice(&(words as u16).to_le_bytes());
    out.extend_from_slice(&(name.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(name);
    out.resize(out.len() + pad, 0);
    out
}

pub fn encode_get_keyboard_mapping(first_keycode: u8, count: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(8);
    out.push(101); // GetKeyboardMapping
    out.push(0);
    out.extend_from_slice(&2u16.to_le_bytes());
    out.push(first_keycode);
    out.push(count);
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

pub fn encode_randr_get_monitors(randr_opcode: u8, window: u32, get_active: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(12);
    out.push(randr_opcode);
    out.push(42); // RRGetMonitors
    out.extend_from_slice(&3u16.to_le_bytes());
    out.extend_from_slice(&window.to_le_bytes());
    out.push(u8::from(get_active));
    out.extend_from_slice(&[0u8; 3]);
    out
}

/// Decoded RandR `MonitorInfo` entry from an `RRGetMonitors` wire reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireMonitorRecord {
    pub name_atom: u32,
    pub primary: bool,
    pub automatic: bool,
    pub noutput: u16,
    pub x: i16,
    pub y: i16,
    pub width: u16,
    pub height: u16,
}

/// Parse the extra payload of an `RRGetMonitors` wire reply.
pub fn parse_randr_monitors_reply(header: &[u8; 32], extra: &[u8]) -> Vec<WireMonitorRecord> {
    let nmonitors = r_u32(header, 12).unwrap_or(0) as usize;
    let mut pos = 0usize;
    let mut out = Vec::with_capacity(nmonitors);
    for _ in 0..nmonitors {
        if pos + 24 > extra.len() {
            break;
        }
        let name_atom = r_u32(extra, pos).unwrap();
        let primary = extra[pos + 4] != 0;
        let automatic = extra[pos + 5] != 0;
        let noutput = r_u16(extra, pos + 6).unwrap();
        let x = r_i16(extra, pos + 8).unwrap();
        let y = r_i16(extra, pos + 10).unwrap();
        let width = r_u16(extra, pos + 12).unwrap();
        let height = r_u16(extra, pos + 14).unwrap();
        pos += 24;
        let outputs_bytes = usize::from(noutput) * 4;
        if pos + outputs_bytes > extra.len() {
            break;
        }
        pos += outputs_bytes;
        out.push(WireMonitorRecord {
            name_atom,
            primary,
            automatic,
            noutput,
            x,
            y,
            width,
            height,
        });
    }
    out
}

/// Keyboard mapping table fetched via `GetKeyboardMapping`.
#[derive(Clone, Debug, Default)]
pub struct KeyboardMap {
    pub min_keycode: u8,
    pub keysyms_per_keycode: usize,
    pub keysyms: Vec<u32>,
}

impl KeyboardMap {
    /// Translate a hardware keycode + X11 modifier mask to a keysym.
    pub fn lookup_keysym(&self, keycode: u8, state: u32) -> u32 {
        if self.keysyms_per_keycode == 0 || keycode < self.min_keycode {
            return 0;
        }
        let idx = usize::from(keycode - self.min_keycode) * self.keysyms_per_keycode;
        if idx >= self.keysyms.len() {
            return 0;
        }
        let shift = (state & 1) != 0;
        let lock = (state & 2) != 0;
        let base = self.keysyms[idx];
        let shifted = if self.keysyms_per_keycode > 1 {
            let s = self.keysyms[idx + 1];
            if s != 0 {
                s
            } else {
                base
            }
        } else {
            base
        };
        if shift {
            shifted
        } else if lock && (0x0061..=0x007a).contains(&base) {
            base - 32
        } else {
            base
        }
    }

    /// Find the first keycode mapped to `keysym`.
    pub fn keysym_to_keycode(&self, keysym: u32) -> u8 {
        if self.keysyms_per_keycode == 0 || keysym == 0 {
            return 0;
        }
        let count = self.keysyms.len() / self.keysyms_per_keycode;
        for i in 0..count {
            let base = i * self.keysyms_per_keycode;
            for col in 0..self.keysyms_per_keycode.min(2) {
                if self.keysyms[base + col] == keysym {
                    return self.min_keycode.saturating_add(i as u8);
                }
            }
        }
        0
    }
}

/// Convert an X11 keysym + modifier mask into printable UTF-8/ASCII bytes for
/// `safe_XLookupString`.
pub fn keysym_to_bytes(keysym: u32, state: u32) -> Vec<u8> {
    let ctrl = (state & 4) != 0;
    match keysym {
        0xff08 => vec![8],              // BackSpace
        0xff09 => vec![b'\t'],          // Tab
        0xff0d | 0xff8d => vec![b'\r'], // Return
        0xff1b => vec![0x1b],           // Escape
        0x0020..=0x007e => {
            let b = keysym as u8;
            if ctrl {
                vec![b & 0x1f]
            } else {
                vec![b]
            }
        }
        0x00a0..=0x00ff => {
            let ch = char::from(keysym as u8);
            ch.to_string().into_bytes()
        }
        0x0100_0000..=0x0110_ffff => char::from_u32(keysym - 0x0100_0000)
            .map(|ch| ch.to_string().into_bytes())
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// C-compatible `XConfigureEvent` matching LP64 `<X11/Xlib.h>` layout used by
/// `xconfigure_event_geometry`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WireXConfigureEvent {
    pub event_type: c_int,
    pub serial: c_ulong,
    pub send_event: c_int,
    pub display: P,
    pub event: c_ulong,
    pub window: c_ulong,
    pub x: c_int,
    pub y: c_int,
    pub width: c_int,
    pub height: c_int,
    pub border_width: c_int,
    pub above: c_ulong,
    pub override_redirect: c_int,
}

/// C-compatible `XClientMessageEvent` matching LP64 `<X11/Xlib.h>` layout used
/// by `xclient_message_atom0`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WireXClientMessageEvent {
    pub event_type: c_int,
    pub serial: c_ulong,
    pub send_event: c_int,
    pub display: P,
    pub window: c_ulong,
    pub message_type: c_ulong,
    pub format: c_int,
    pub data_l: [c_long; 5],
}

/// Convert a 32-byte X11 wire event packet into the `[i64; 24]` XEvent buffer
/// expected by `linux_platform.rs` and `projector_window.rs`.
pub fn wire_event_to_xevent(raw: &[u8; 32], display_ptr: P) -> [i64; 24] {
    let mut out = [0i64; 24];
    let code = raw[0] & 0x7f;
    let send_event = i32::from((raw[0] & 0x80) != 0);
    let serial = u64::from(r_u16(raw, 2).unwrap_or(0));

    match code {
        2 | 3 | 4 | 5 | 6 => {
            // KeyPress, KeyRelease, ButtonPress, ButtonRelease, MotionNotify
            let detail = u64::from(raw[1]);
            let time = u64::from(r_u32(raw, 4).unwrap_or(0));
            let root = u64::from(r_u32(raw, 8).unwrap_or(0));
            let event_win = u64::from(r_u32(raw, 12).unwrap_or(0));
            let child = u64::from(r_u32(raw, 16).unwrap_or(0));
            let root_x = i32::from(r_i16(raw, 20).unwrap_or(0)) as u32 as u64;
            let root_y = i32::from(r_i16(raw, 22).unwrap_or(0)) as u32 as u64;
            let ev_x = i32::from(r_i16(raw, 24).unwrap_or(0)) as u32 as u64;
            let ev_y = i32::from(r_i16(raw, 26).unwrap_or(0)) as u32 as u64;
            let state = u64::from(r_u16(raw, 28).unwrap_or(0));
            let same_screen = u64::from(raw[30]);

            out[0] = i64::from(code);
            out[1] = serial as i64;
            out[2] = i64::from(send_event);
            out[3] = display_ptr as usize as i64;
            out[4] = event_win as i64;
            out[5] = root as i64;
            out[6] = child as i64;
            out[7] = time as i64;
            out[8] = (ev_x | (ev_y << 32)) as i64;
            out[9] = (root_x | (root_y << 32)) as i64;
            out[10] = (state | (detail << 32)) as i64;
            out[11] = same_screen as i64;
        }
        9 | 10 => {
            // FocusIn / FocusOut
            let event_win = u64::from(r_u32(raw, 4).unwrap_or(0));
            out[0] = i64::from(code);
            out[1] = serial as i64;
            out[2] = i64::from(send_event);
            out[3] = display_ptr as usize as i64;
            out[4] = event_win as i64;
        }
        12 => {
            // Expose
            let window = u64::from(r_u32(raw, 4).unwrap_or(0));
            let x = u64::from(r_u16(raw, 8).unwrap_or(0));
            let y = u64::from(r_u16(raw, 10).unwrap_or(0));
            let w = u64::from(r_u16(raw, 12).unwrap_or(0));
            let h = u64::from(r_u16(raw, 14).unwrap_or(0));
            let count = u64::from(r_u16(raw, 16).unwrap_or(0));
            out[0] = 12;
            out[1] = serial as i64;
            out[2] = i64::from(send_event);
            out[3] = display_ptr as usize as i64;
            out[4] = window as i64;
            out[5] = (x | (y << 32)) as i64;
            out[6] = (w | (h << 32)) as i64;
            out[7] = count as i64;
        }
        17 => {
            // DestroyNotify
            let event_win = u64::from(r_u32(raw, 4).unwrap_or(0));
            let window = u64::from(r_u32(raw, 8).unwrap_or(0));
            out[0] = 17;
            out[1] = serial as i64;
            out[2] = i64::from(send_event);
            out[3] = display_ptr as usize as i64;
            out[4] = event_win as i64;
            out[5] = window as i64;
        }
        22 => {
            // ConfigureNotify
            let ev = WireXConfigureEvent {
                event_type: 22,
                serial: serial as c_ulong,
                send_event,
                display: display_ptr,
                event: r_u32(raw, 4).unwrap_or(0) as c_ulong,
                window: r_u32(raw, 8).unwrap_or(0) as c_ulong,
                above: r_u32(raw, 12).unwrap_or(0) as c_ulong,
                x: i32::from(r_i16(raw, 16).unwrap_or(0)) as c_int,
                y: i32::from(r_i16(raw, 18).unwrap_or(0)) as c_int,
                width: i32::from(r_u16(raw, 20).unwrap_or(0)) as c_int,
                height: i32::from(r_u16(raw, 22).unwrap_or(0)) as c_int,
                border_width: i32::from(r_u16(raw, 24).unwrap_or(0)) as c_int,
                override_redirect: i32::from(raw[26]) as c_int,
            };
            // SAFETY: WireXConfigureEvent is smaller than [i64; 24] (192 bytes).
            let src = unsafe {
                std::slice::from_raw_parts(
                    (&ev as *const WireXConfigureEvent).cast::<u8>(),
                    std::mem::size_of::<WireXConfigureEvent>(),
                )
            };
            let dst =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), src.len()) };
            dst.copy_from_slice(src);
        }
        33 => {
            // ClientMessage
            let format = raw[1];
            let window = r_u32(raw, 4).unwrap_or(0) as c_ulong;
            let msg_type = r_u32(raw, 8).unwrap_or(0) as c_ulong;
            let mut data_l = [0 as c_long; 5];
            for (i, slot) in data_l.iter_mut().enumerate() {
                *slot = r_u32(raw, 12 + i * 4).unwrap_or(0) as c_long;
            }
            let ev = WireXClientMessageEvent {
                event_type: 33,
                serial: serial as c_ulong,
                send_event,
                display: display_ptr,
                window,
                message_type: msg_type,
                format: i32::from(format),
                data_l,
            };
            // SAFETY: WireXClientMessageEvent is smaller than [i64; 24] (192 bytes).
            let src = unsafe {
                std::slice::from_raw_parts(
                    (&ev as *const WireXClientMessageEvent).cast::<u8>(),
                    std::mem::size_of::<WireXClientMessageEvent>(),
                )
            };
            let dst =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), src.len()) };
            dst.copy_from_slice(src);
        }
        _ => {
            out[0] = i64::from(code);
            out[1] = serial as i64;
            out[2] = i64::from(send_event);
            out[3] = display_ptr as usize as i64;
            out[4] = u64::from(r_u32(raw, 4).unwrap_or(0)) as i64;
        }
    }
    out
}

/// Build an X11 `SelectionNotify` 32-byte wire event for clipboard replies.
pub fn encode_selection_notify_event(
    time: u32,
    requestor: u32,
    selection: u32,
    target: u32,
    property: u32,
) -> [u8; 32] {
    let mut ev = [0u8; 32];
    ev[0] = 31; // SelectionNotify
    ev[4..8].copy_from_slice(&time.to_le_bytes());
    ev[8..12].copy_from_slice(&requestor.to_le_bytes());
    ev[12..16].copy_from_slice(&selection.to_le_bytes());
    ev[16..20].copy_from_slice(&target.to_le_bytes());
    ev[20..24].copy_from_slice(&property.to_le_bytes());
    ev
}

/// Silence unused import warnings on platforms where only wire helpers are used.
pub const _CHAR_SIZE_CHECK: usize = std::mem::size_of::<c_char>();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_address_parses_local_and_screen_forms() {
        let a = DisplayAddress::parse(":0").unwrap();
        assert_eq!(a.socket_path, "/tmp/.X11-unix/X0");
        assert_eq!(a.display_num, "0");
        assert_eq!(a.screen, 0);

        let b = DisplayAddress::parse("unix:12.1").unwrap();
        assert_eq!(b.socket_path, "/tmp/.X11-unix/X12");
        assert_eq!(b.display_num, "12");
        assert_eq!(b.screen, 1);

        assert!(DisplayAddress::parse("").is_none());
    }

    #[test]
    fn xauthority_parser_selects_matching_local_cookie() {
        let mut raw = Vec::new();
        let push_str = |buf: &mut Vec<u8>, s: &[u8]| {
            buf.extend_from_slice(&(s.len() as u16).to_be_bytes());
            buf.extend_from_slice(s);
        };
        raw.extend_from_slice(&256u16.to_be_bytes());
        push_str(&mut raw, b"workstation");
        push_str(&mut raw, b"0");
        push_str(&mut raw, b"MIT-MAGIC-COOKIE-1");
        push_str(
            &mut raw,
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        );

        let (name, cookie) = parse_xauthority(&raw, "0", Some("workstation")).unwrap();
        assert_eq!(name, b"MIT-MAGIC-COOKIE-1");
        assert_eq!(cookie.len(), 16);
        assert!(parse_xauthority(&raw, "9", Some("workstation")).is_none());
    }

    #[test]
    fn setup_request_and_reply_round_trip() {
        let req = encode_setup_request(b"MIT-MAGIC-COOKIE-1", &[0xAA; 16]);
        assert_eq!(req[0], b'l');
        assert_eq!(req.len() % 4, 0);

        // Synthetic minimal X11 setup reply with 1 screen, 1 depth, 1 TrueColor visual.
        let mut body = vec![0u8; 32];
        body[4..8].copy_from_slice(&0x0040_0000u32.to_le_bytes()); // base
        body[8..12].copy_from_slice(&0x001f_ffffu32.to_le_bytes()); // mask
        body[16..18].copy_from_slice(&4u16.to_le_bytes()); // vendor len
        body[18..20].copy_from_slice(&65535u16.to_le_bytes()); // max req
        body[20] = 1; // 1 screen
        body[21] = 0; // 0 formats
        body[26] = 8; // min keycode
        body[27] = 255; // max keycode
        body.extend_from_slice(b"Pure"); // vendor
        let mut screen = vec![0u8; 40];
        screen[0..4].copy_from_slice(&0x0000_0100u32.to_le_bytes()); // root
        screen[20..22].copy_from_slice(&1920u16.to_le_bytes());
        screen[22..24].copy_from_slice(&1080u16.to_le_bytes());
        screen[32..36].copy_from_slice(&0x21u32.to_le_bytes()); // root_visual
        screen[38] = 24; // depth
        screen[39] = 1; // 1 depth entry
        body.extend_from_slice(&screen);
        // Depth header (8 bytes): depth=24, pad, nvisuals=1, pad[4]
        body.extend_from_slice(&[24, 0, 1, 0, 0, 0, 0, 0]);
        // VisualType (24 bytes)
        let mut vis = vec![0u8; 24];
        vis[0..4].copy_from_slice(&0x21u32.to_le_bytes());
        vis[4] = 4; // TrueColor
        vis[5] = 8;
        vis[6..8].copy_from_slice(&256u16.to_le_bytes());
        vis[8..12].copy_from_slice(&0x00ff_0000u32.to_le_bytes());
        vis[12..16].copy_from_slice(&0x0000_ff00u32.to_le_bytes());
        vis[16..20].copy_from_slice(&0x0000_00ffu32.to_le_bytes());
        body.extend_from_slice(&vis);

        let header = [1, 0, 11, 0, 0, 0, (body.len() / 4) as u8, 0];
        let parsed = parse_setup_reply(&header, &body, 0).unwrap();
        assert_eq!(parsed.screens[0].root, 0x100);
        assert_eq!(parsed.screens[0].width_in_pixels, 1920);
        assert_eq!(parsed.screens[0].height_in_pixels, 1080);
        assert_eq!(parsed.screens[0].root_visual.red_mask, 0x00ff_0000);
        assert_eq!(parsed.screens[0].root_visual.green_mask, 0x0000_ff00);
        assert_eq!(parsed.screens[0].root_visual.blue_mask, 0x0000_00ff);
    }

    #[test]
    fn put_image_bands_split_large_4k_frames_within_request_limit() {
        let bands = put_image_bands(2160, 3840 * 4, 65535);
        assert!(bands.len() > 1);
        let total_rows: usize = bands.iter().map(|(_, h)| *h).sum();
        assert_eq!(total_rows, 2160);
        for &(_, h) in &bands {
            assert!(h * 3840 * 4 + 24 <= 65535 * 4);
        }
    }

    #[test]
    fn wire_events_and_keyboard_map_decode_cleanly() {
        let mut raw = [0u8; 32];
        raw[0] = 22; // ConfigureNotify
        raw[4..8].copy_from_slice(&0x100u32.to_le_bytes());
        raw[8..12].copy_from_slice(&0x200u32.to_le_bytes());
        raw[16..18].copy_from_slice(&(-40i16).to_le_bytes());
        raw[18..20].copy_from_slice(&25i16.to_le_bytes());
        raw[20..22].copy_from_slice(&1280u16.to_le_bytes());
        raw[22..24].copy_from_slice(&720u16.to_le_bytes());
        let ev = wire_event_to_xevent(&raw, std::ptr::null_mut());
        let cfg = unsafe { &*(ev.as_ptr() as *const WireXConfigureEvent) };
        assert_eq!((cfg.x, cfg.y, cfg.width, cfg.height), (-40, 25, 1280, 720));

        let kmap = KeyboardMap {
            min_keycode: 8,
            keysyms_per_keycode: 2,
            keysyms: vec![b'a' as u32, b'A' as u32, 0xff1b, 0xff1b],
        };
        assert_eq!(kmap.lookup_keysym(8, 0), b'a' as u32);
        assert_eq!(kmap.lookup_keysym(8, 1), b'A' as u32);
        assert_eq!(kmap.keysym_to_keycode(0xff1b), 9);
        assert_eq!(keysym_to_bytes(b'A' as u32, 1), b"A");
        assert_eq!(keysym_to_bytes(0xff0d, 0), b"\r");
    }

    #[test]
    fn randr_monitors_reply_decodes_multiple_outputs() {
        let mut header = [0u8; 32];
        header[12..16].copy_from_slice(&2u32.to_le_bytes());
        let mut extra = Vec::new();
        // Monitor 1: primary, 1 output, (0,0,1920x1080)
        extra.extend_from_slice(&42u32.to_le_bytes());
        extra.extend_from_slice(&[1, 1]);
        extra.extend_from_slice(&1u16.to_le_bytes());
        extra.extend_from_slice(&0i16.to_le_bytes());
        extra.extend_from_slice(&0i16.to_le_bytes());
        extra.extend_from_slice(&1920u16.to_le_bytes());
        extra.extend_from_slice(&1080u16.to_le_bytes());
        extra.extend_from_slice(&[0u8; 8]); // mm
        extra.extend_from_slice(&77u32.to_le_bytes()); // output id
                                                       // Monitor 2: secondary at negative X (-1280, 0, 1280x720)
        extra.extend_from_slice(&43u32.to_le_bytes());
        extra.extend_from_slice(&[0, 1]);
        extra.extend_from_slice(&1u16.to_le_bytes());
        extra.extend_from_slice(&(-1280i16).to_le_bytes());
        extra.extend_from_slice(&0i16.to_le_bytes());
        extra.extend_from_slice(&1280u16.to_le_bytes());
        extra.extend_from_slice(&720u16.to_le_bytes());
        extra.extend_from_slice(&[0u8; 8]);
        extra.extend_from_slice(&78u32.to_le_bytes());

        let mons = parse_randr_monitors_reply(&header, &extra);
        assert_eq!(mons.len(), 2);
        assert!(mons[0].primary);
        assert_eq!((mons[0].x, mons[0].width, mons[0].height), (0, 1920, 1080));
        assert_eq!(
            (mons[1].x, mons[1].width, mons[1].height),
            (-1280, 1280, 720)
        );
    }
}
