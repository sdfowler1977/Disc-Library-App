// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Local desktop windows for process audio targeting. The desktop service is
//! optional. A missing session or a closed window cannot disable audio by PID.

type Window = (u32, String, String, String);

/// A fresh snapshot of (PID, title, class or app ID, executable basename).
/// Compositors that don't publish PID associations still permit Xwayland
/// discovery. Never guess a PID from a shared app ID or a window title.
pub fn windows() -> Vec<Window> {
    let mut rows = Vec::new();
    x11::collect(&mut rows);
    compositor::collect(&mut rows);
    rows.sort_unstable();
    rows.dedup();
    rows
}

fn window(pid: u32, title: String, class: String) -> Option<Window> {
    if pid == 0 || (title.is_empty() && class.is_empty()) {
        return None;
    }
    let path = std::fs::read_link(format!("/proc/{pid}/exe")).ok()?;
    let executable = path.file_name()?.to_string_lossy().into_owned();
    Some((pid, title, class, executable))
}

// Xlib error hooks are process-global. Use an independent XCB connection and
// checked requests instead, so a racing BadWindow never reaches the UI.
mod x11 {
    use super::{window, Window};
    use crate::platform_linux::{library, symbol, P};
    use std::{ffi::c_char, ptr, sync::OnceLock};

    #[repr(C)]
    struct Screens {
        data: *const u32, // The first field of xcb_screen_t is the root window.
        remaining: i32,
        index: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Cookie {
        sequence: u32,
    }

    type QueryPid = unsafe extern "C" fn(P, u32, *const [u32; 2]) -> Cookie;
    struct Api {
        connect: unsafe extern "C" fn(*const c_char, *mut i32) -> P,
        disconnect: unsafe extern "C" fn(P),
        error: unsafe extern "C" fn(P) -> i32,
        setup: unsafe extern "C" fn(P) -> P,
        screens: unsafe extern "C" fn(P) -> Screens,
        next: unsafe extern "C" fn(*mut Screens),
        intern: unsafe extern "C" fn(P, u8, u16, *const c_char) -> Cookie,
        property: unsafe extern "C" fn(P, u8, u32, u32, u32, u32, u32) -> Cookie,
        tree: unsafe extern "C" fn(P, u32) -> Cookie,
        extension: unsafe extern "C" fn(P, u16, *const c_char) -> Cookie,
        reply: unsafe extern "C" fn(P, u32, *mut P) -> P,
        query_pid: Option<QueryPid>,
    }

    impl Api {
        fn load() -> Option<&'static Self> {
            static API: OnceLock<Option<Api>> = OnceLock::new();
            API.get_or_init(|| {
                // SAFETY: fixed system sonames, held for the life of the table.
                let lib = unsafe { library("libxcb.so.1") };
                if lib.is_null() {
                    return None;
                }
                macro_rules! entry {
                    ($name:literal) => {{
                        // SAFETY: NUL-terminated symbol, exact XCB ABI above.
                        let address = unsafe { symbol(lib, concat!("xcb_", $name, "\0").as_ptr()) };
                        if address.is_null() {
                            return None;
                        }
                        // SAFETY: the result type is the corresponding function pointer.
                        unsafe { std::mem::transmute_copy(&address) }
                    }};
                }
                // SAFETY: optional system extension for server-reported client PIDs.
                let res = unsafe { library("libxcb-res.so.0") };
                let query_pid = if res.is_null() {
                    None
                } else {
                    // SAFETY: valid handle, symbol and ABI for QueryClientIds.
                    let address =
                        unsafe { symbol(res, c"xcb_res_query_client_ids".as_ptr().cast()) };
                    (!address.is_null())
                        .then(|| unsafe { std::mem::transmute::<P, QueryPid>(address) })
                };
                Some(Api {
                    connect: entry!("connect"),
                    disconnect: entry!("disconnect"),
                    error: entry!("connection_has_error"),
                    setup: entry!("get_setup"),
                    screens: entry!("setup_roots_iterator"),
                    next: entry!("screen_next"),
                    intern: entry!("intern_atom"),
                    property: entry!("get_property"),
                    tree: entry!("query_tree"),
                    extension: entry!("query_extension"),
                    reply: entry!("wait_for_reply"),
                    query_pid,
                })
            })
            .as_ref()
        }
    }

    struct Connection(&'static Api, P);
    impl Drop for Connection {
        fn drop(&mut self) {
            // SAFETY: this owns one non-null xcb_connect result.
            unsafe { (self.0.disconnect)(self.1) };
        }
    }

    // Every X11 reply has a 32-byte header. XCB delivers host-endian fields
    // and the trailing length (word 1) in four-byte units, even on LP64.
    struct Reply(*mut [u8; 32]);
    impl Drop for Reply {
        fn drop(&mut self) {
            extern "C" {
                fn free(p: P);
            }
            // SAFETY: each non-null xcb_wait_for_reply allocation is owned once.
            unsafe { free(self.0.cast()) };
        }
    }
    impl Reply {
        fn header(&self) -> &[u8; 32] {
            // SAFETY: the reply lives until Drop and includes its full header.
            unsafe { &*self.0 }
        }
        fn word(&self, index: usize) -> u32 {
            let offset = index * 4;
            u32::from_ne_bytes(self.header()[offset..offset + 4].try_into().unwrap())
        }
        fn bytes(&self, count: usize) -> Option<&[u8]> {
            let length = (self.word(1) as usize).checked_mul(4)?;
            if count > length || count > isize::MAX as usize {
                return None;
            }
            // SAFETY: XCB allocates the header and the wire payload together.
            // Only read the items, excluding unused alignment padding.
            Some(unsafe { std::slice::from_raw_parts(self.0.add(1).cast(), count) })
        }
    }

    impl Connection {
        fn reply(&self, cookie: Cookie) -> Option<Reply> {
            if cookie.sequence == 0 {
                return None;
            }
            // SAFETY: this connection issued the cookie. A null error slot
            // discards per-request errors and returns a null reply on failure.
            let p = unsafe { (self.0.reply)(self.1, cookie.sequence, ptr::null_mut()) };
            (!p.is_null()).then(|| Reply(p.cast()))
        }

        fn atom(&self, name: &str) -> u32 {
            // SAFETY: the protocol uses a length-delimited, borrowed name.
            let cookie =
                unsafe { (self.0.intern)(self.1, 1, name.len() as u16, name.as_ptr().cast()) };
            self.reply(cookie).map_or(0, |r| r.word(2))
        }

        fn property(&self, id: u32, atom: u32, kind: u32, words: u32) -> Cookie {
            if atom == 0 {
                return Cookie { sequence: 0 };
            }
            // SAFETY: no caller memory is retained. The request is read-only.
            unsafe { (self.0.property)(self.1, 0, id, atom, kind, 0, words) }
        }

        fn value(&self, cookie: Cookie, bits: u8) -> Option<Vec<u8>> {
            let r = self.reply(cookie)?;
            if r.header()[1] != bits || r.word(3) != 0 {
                return None; // Missing, mistyped, or truncated.
            }
            let size = (r.word(4) as usize).checked_mul(usize::from(bits) / 8)?;
            Some(r.bytes(size)?.to_vec())
        }

        fn clients(&self, root: u32, lists: [u32; 2]) -> Vec<u32> {
            for atom in lists {
                let cookie = self.property(root, atom, 33, 65536);
                if let Some(data) = self.value(cookie, 32) {
                    return words(&data).collect();
                }
            }
            // A bare X server has no window manager to publish EWMH lists.
            // SAFETY: root came from this display's setup.
            let cookie = unsafe { (self.0.tree)(self.1, root) };
            let Some(r) = self.reply(cookie) else {
                return Vec::new();
            };
            let count = u16::from_ne_bytes([r.header()[16], r.header()[17]]);
            words(r.bytes(usize::from(count) * 4).unwrap_or_default()).collect()
        }

        fn pid_extension(&self) -> Option<QueryPid> {
            let query = self.0.query_pid?;
            let name = b"X-Resource";
            // SAFETY: the extension name spans the advertised byte length.
            let cookie =
                unsafe { (self.0.extension)(self.1, name.len() as u16, name.as_ptr().cast()) };
            (self.reply(cookie)?.header()[8] != 0).then_some(query)
        }

        fn owner(&self, cookie: Cookie) -> Option<u32> {
            let reply = self.reply(cookie)?;
            let mut values = words(reply.bytes(16)?);
            values.next()?; // client XID
            let mask = values.next()?;
            let length = values.next()?;
            if reply.word(2) != 1 || mask != 2 || length != 4 {
                return None;
            }
            values.next().filter(|pid| *pid != 0)
        }

        fn snapshot(&self, rows: &mut Vec<Window>) {
            let lists = [
                self.atom("_NET_CLIENT_LIST"),
                self.atom("_NET_CLIENT_LIST_STACKING"),
            ];
            let pid_atom = self.atom("_NET_WM_PID");
            let name_atom = self.atom("_NET_WM_NAME");
            let extension = self.pid_extension();
            // SAFETY: setup and its screens are borrowed from a live connection.
            let setup = unsafe { (self.0.setup)(self.1) };
            if setup.is_null() {
                return;
            }
            let mut screens = unsafe { (self.0.screens)(setup) };
            while screens.remaining > 0 && !screens.data.is_null() {
                // SAFETY: iterator is non-empty, remains owned by the connection.
                let root = unsafe { *screens.data };
                let clients = self.clients(root, lists);
                // Pipeline the property requests in bounded batches.
                for group in clients.chunks(32) {
                    let pending: Vec<_> = group
                        .iter()
                        .map(|&id| {
                            (
                                // SAFETY: one XRes ClientIdSpec requesting a local PID.
                                extension.map(|query| unsafe { query(self.1, 1, &[id, 2]) }),
                                self.property(id, pid_atom, 6, 1),
                                self.property(id, name_atom, 0, 16384),
                                self.property(id, 39, 0, 16384), // WM_NAME
                                self.property(id, 67, 31, 16384), // WM_CLASS
                            )
                        })
                        .collect();
                    for (owner, pid, name, legacy, class) in pending {
                        // Prefer the server's client credentials over client-supplied
                        // properties, which may also use a different PID namespace.
                        let owner = owner.and_then(|cookie| self.owner(cookie));
                        let pid = self.value(pid, 32).and_then(|data| words(&data).next());
                        let name = self.value(name, 8).unwrap_or_default();
                        let legacy = self.value(legacy, 8).unwrap_or_default();
                        let class = self.value(class, 8).unwrap_or_default();
                        let title = text(if name.is_empty() { &legacy } else { &name });
                        let class = class_name(&class);
                        if title.is_empty() && class.is_empty() {
                            continue;
                        }
                        if let Some(row) = owner.or(pid).and_then(|p| window(p, title, class)) {
                            rows.push(row);
                        }
                    }
                }
                // SAFETY: advance the borrowed iterator while non-empty.
                unsafe { (self.0.next)(&mut screens) };
            }
        }
    }

    fn words(data: &[u8]) -> impl Iterator<Item = u32> + '_ {
        data.chunks_exact(4)
            .map(|word| u32::from_ne_bytes(word.try_into().unwrap()))
    }

    fn text(data: &[u8]) -> String {
        let bytes = data.split(|&b| b == 0).next().unwrap_or_default();
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .unwrap_or_else(|_| bytes.iter().copied().map(char::from).collect())
    }

    fn class_name(bytes: &[u8]) -> String {
        let mut parts = bytes.split(|&b| b == 0);
        let instance = parts.next().unwrap_or_default();
        text(parts.next().filter(|p| !p.is_empty()).unwrap_or(instance))
    }

    pub(super) fn collect(rows: &mut Vec<Window>) {
        let Ok(display) = std::env::var("DISPLAY") else {
            return;
        };
        // A remote X server's PID is not a local audio session identity.
        if !(display.starts_with(':')
            || display.starts_with("unix:")
            || display.starts_with("unix/:"))
        {
            return;
        }
        let Some(api) = Api::load() else { return };
        // SAFETY: null selects the current display and all of its screens.
        let p = unsafe { (api.connect)(ptr::null(), ptr::null_mut()) };
        if p.is_null() {
            return;
        }
        let connection = Connection(api, p);
        // SAFETY: xcb_connect may return an allocated error connection.
        if unsafe { (api.error)(p) } == 0 {
            connection.snapshot(rows);
        }
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn class_is_second_field_and_legacy_names_can_be_latin1() {
            assert_eq!(super::class_name(b"instance\0Viewer\0"), "Viewer");
            assert_eq!(super::class_name(b"Player\0"), "Player");
            assert_eq!(super::text(b"caf\xe9\0"), "café");
        }
    }
}

// The standard foreign-toplevel protocol has no PID field. Only consult a
// session's own compositor socket when it exposes that association directly.
mod compositor {
    use super::{window, Window};
    use std::{
        io::{Read, Write},
        os::unix::net::UnixStream,
        path::{Path, PathBuf},
        time::{Duration, Instant},
    };

    const MAX_REPLY: usize = 16 * 1024 * 1024;
    const TIMEOUT: Duration = Duration::from_millis(250);

    pub(super) fn collect(rows: &mut Vec<Window>) {
        if let Some(path) = std::env::var_os("SWAYSOCK") {
            if let Some(tree) = request(Path::new(&path), true) {
                rows.extend(decode(&tree).unwrap_or_default());
            }
        }
        if let (Some(dir), Ok(id)) = (
            std::env::var_os("XDG_RUNTIME_DIR"),
            std::env::var("HYPRLAND_INSTANCE_SIGNATURE"),
        ) {
            if !id.is_empty()
                && id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            {
                let path = PathBuf::from(dir)
                    .join("hypr")
                    .join(id)
                    .join(".socket.sock");
                if let Some(clients) = request(&path, false) {
                    rows.extend(decode(&clients).unwrap_or_default());
                }
            }
        }
    }

    fn request(path: &Path, tree: bool) -> Option<String> {
        if !path.is_absolute() {
            return None;
        }
        exchange(UnixStream::connect(path).ok()?, tree)
    }

    fn exchange(mut socket: UnixStream, tree: bool) -> Option<String> {
        socket.set_write_timeout(Some(TIMEOUT)).ok()?;
        let deadline = Instant::now() + TIMEOUT;
        let size = if tree {
            // GET_TREE is type 4 with an empty body. The IPC length and
            // message type both use host byte order.
            let mut header = *b"i3-ipc\0\0\0\0\0\0\0\0";
            header[10..].copy_from_slice(&4u32.to_ne_bytes());
            socket.write_all(&header).ok()?;
            socket.set_read_timeout(Some(TIMEOUT)).ok()?;
            socket.read_exact(&mut header).ok()?;
            if &header[..6] != b"i3-ipc" || header[10..] != 4u32.to_ne_bytes() {
                return None;
            }
            let len = u32::from_ne_bytes(header[6..10].try_into().ok()?) as usize;
            if len > MAX_REPLY {
                return None;
            }
            Some(len)
        } else {
            socket.write_all(b"j/clients").ok()?;
            None // one JSON document framed by EOF
        };
        let mut data = Vec::new();
        let mut buf = [0; 8192];
        while size != Some(data.len()) {
            socket
                .set_read_timeout(Some(deadline.checked_duration_since(Instant::now())?))
                .ok()?;
            let n = socket.read(&mut buf).ok()?;
            if n == 0 {
                if size.is_some() {
                    return None;
                }
                break;
            }
            if n + data.len() > size.unwrap_or(MAX_REPLY) {
                return None;
            }
            data.try_reserve(n).ok()?;
            data.extend_from_slice(&buf[..n]);
        }
        String::from_utf8(data).ok()
    }

    // A streaming traversal lets nested containers and floating windows
    // retain their own fields. In particular, JSON-like text in a title can
    // never assign a process to another window.
    fn decode(json: &str) -> Option<Vec<Window>> {
        let mut input = Input(json.chars().peekable());
        let mut rows = Vec::new();
        input.value(0, &mut rows)?;
        input.space();
        input.0.next().is_none().then_some(rows)
    }

    struct Input<'a>(std::iter::Peekable<std::str::Chars<'a>>);

    impl Input<'_> {
        fn space(&mut self) {
            while self.0.next_if(|c| c.is_ascii_whitespace()).is_some() {}
        }

        fn take(&mut self, c: char) -> bool {
            self.space();
            self.0.next_if_eq(&c).is_some()
        }

        fn hex(&mut self) -> Option<u16> {
            let mut unit = 0u16;
            for _ in 0..4 {
                unit = (unit << 4) | self.0.next()?.to_digit(16)? as u16;
            }
            Some(unit)
        }

        fn string(&mut self) -> Option<String> {
            self.take('"').then_some(())?;
            let mut text = String::new();
            loop {
                text.push(match self.0.next()? {
                    '"' => return Some(text),
                    '\\' => match self.0.next()? {
                        c @ ('"' | '/' | '\\') => c,
                        't' => '\t',
                        'n' => '\n',
                        'r' => '\r',
                        'f' => '\x0c',
                        'b' => '\x08',
                        'u' => {
                            let first = self.hex()?;
                            if (0xd800..=0xdbff).contains(&first) {
                                if self.0.next()? != '\\' || self.0.next()? != 'u' {
                                    return None;
                                }
                                char::decode_utf16([first, self.hex()?]).next()?.ok()?
                            } else {
                                char::from_u32(first.into())?
                            }
                        }
                        _ => return None,
                    },
                    c if c < ' ' => return None,
                    c => c,
                });
            }
        }

        fn value(&mut self, depth: u8, rows: &mut Vec<Window>) -> Option<()> {
            if depth >= 128 {
                return None;
            }
            if self.take('{') {
                if self.take('}') {
                    return Some(());
                }
                let (mut pid, mut title, mut class) = (0, String::new(), String::new());
                loop {
                    let key = self.string()?;
                    self.take(':').then_some(())?;
                    self.space();
                    match (key.as_str(), self.0.peek().copied()?) {
                        ("pid", '0'..='9') => {
                            let mut number = String::new();
                            while let Some(c) = self.0.next_if(char::is_ascii_digit) {
                                number.push(c);
                            }
                            pid = number.parse().unwrap_or_default();
                        }
                        ("name" | "title", '"') => title = self.string()?,
                        ("app_id" | "class", '"') => class = self.string()?,
                        _ => self.value(depth + 1, rows)?,
                    }
                    if self.take('}') {
                        break;
                    }
                    self.take(',').then_some(())?;
                }
                if let Some(row) = window(pid, title, class) {
                    rows.push(row);
                }
            } else if self.take('[') {
                if self.take(']') {
                    return Some(());
                }
                loop {
                    self.value(depth + 1, rows)?;
                    if self.take(']') {
                        break;
                    }
                    self.take(',').then_some(())?;
                }
            } else if self.0.peek() == Some(&'"') {
                self.string()?;
            } else {
                let mut scalar = String::new();
                while let Some(c) = self
                    .0
                    .next_if(|c| !c.is_ascii_whitespace() && !matches!(c, ',' | '}' | ']'))
                {
                    scalar.push(c);
                }
                if !matches!(scalar.as_str(), "null" | "true" | "false")
                    && scalar.parse::<f64>().is_err()
                {
                    return None;
                }
            }
            Some(())
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn compositor_requests_handle_split_replies_and_disconnects() {
            for tree in [false, true] {
                let (client, mut server) = UnixStream::pair().unwrap();
                let worker = std::thread::spawn(move || {
                    if tree {
                        let mut header = [0; 14];
                        server.read_exact(&mut header).unwrap();
                        assert_eq!(&header[..10], b"i3-ipc\0\0\0\0");
                        assert_eq!(header[10..], 4u32.to_ne_bytes());
                        header[6..10].copy_from_slice(&2u32.to_ne_bytes());
                        server.write_all(&header).unwrap();
                    } else {
                        let mut client_list = [0; 9];
                        server.read_exact(&mut client_list).unwrap();
                        assert_eq!(&client_list, b"j/clients");
                    }
                    server.write_all(b"[").unwrap();
                    server.write_all(b"]").unwrap();
                });
                assert_eq!(exchange(client, tree).as_deref(), Some("[]"));
                worker.join().unwrap();
                let (client, peer) = UnixStream::pair().unwrap();
                drop(peer);
                assert!(exchange(client, tree).is_none());
            }
        }

        #[test]
        fn nested_and_floating_windows_use_only_their_own_pid() {
            let pid = std::process::id();
            let json = r#"{"name":"workspace","nodes":[{"pid":PID,"app_id":"music","name":"\ud834\udd1e \"pid\":17"}],"floating_nodes":[{"name":"Notes","pid":PID,"app_id":"editor"}]}"#
                .replace("PID", &pid.to_string());
            let rows = decode(&json).unwrap();
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0].0, pid);
            assert_eq!(rows[0].1, "𝄞 \"pid\":17");
            assert_eq!(rows[0].2, "music");
            assert_eq!(rows[1].1, "Notes");
            assert_eq!(rows[1].2, "editor");
            assert!(!rows[0].3.is_empty());
        }

        #[test]
        fn invalid_or_incomplete_snapshot_never_publishes_partial_rows() {
            let json = format!(
                r#"[{{"class":"Editor","title":"Doc","pid":{}}}]"#,
                std::process::id()
            );
            assert_eq!(decode(&json).unwrap()[0].1, "Doc");
            assert!(decode(&json[..json.len() - 1]).is_none());
            assert!(
                decode(r#"[{"pid":0,"title":"bad"},{"pid":4294967296,"title":"bad"}]"#)
                    .unwrap()
                    .is_empty()
            );
            assert!(decode(&"[".repeat(150)).is_none());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform_linux as x;

    #[test]
    fn unreachable_desktop_yields_no_invented_window() {
        if std::env::var("DISPLAY").unwrap_or_default().is_empty()
            && std::env::var_os("SWAYSOCK").is_none()
            && std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_none()
        {
            assert!(windows().is_empty());
        }
        assert!(window(0, "title".into(), String::new()).is_none());
        assert!(window(std::process::id(), String::new(), String::new()).is_none());
    }

    #[test]
    #[ignore = "set DISC_WINDOW_TEST_DISPLAY and DISPLAY to the same isolated X server"]
    fn window_properties_and_disappearing_client() {
        let display = std::env::var("DISC_WINDOW_TEST_DISPLAY").unwrap();
        assert!(!display.is_empty());
        assert_eq!(std::env::var("DISPLAY").unwrap(), display);
        x::init_threads();
        let d = x::safe_XOpenDisplay(std::ptr::null_mut());
        assert!(!d.is_null());
        let root = x::safe_XDefaultRootWindow(d);
        let id = x::safe_XCreateSimpleWindow(d, root, 0, 0, 80, 60, 0, 0, 0);
        let pid = std::process::id() as usize;
        let class = b"instance\0Player\0";
        x::safe_XStoreName(d, id, c"Legacy".as_ptr());
        x::safe_XChangeProperty(d, id, 67, 31, 8, 0, class.as_ptr(), class.len() as i32);
        x::safe_XMapWindow(d, id);
        x::safe_XSync(d, 0);
        let exe = std::env::current_exe()
            .unwrap()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let legacy = (pid as u32, "Legacy".into(), "Player".into(), exe.clone());
        // The isolated server also exercises XRes ownership without a PID property.
        assert!(windows().contains(&legacy));
        let pid_atom = x::safe_XInternAtom(d, c"_NET_WM_PID".as_ptr(), 0);
        x::safe_XChangeProperty(d, id, pid_atom, 6, 32, 0, (&pid as *const usize).cast(), 1);
        let list = x::safe_XInternAtom(d, c"_NET_CLIENT_LIST".as_ptr(), 0);
        let utf8 = x::safe_XInternAtom(d, c"UTF8_STRING".as_ptr(), 0);
        let name = x::safe_XInternAtom(d, c"_NET_WM_NAME".as_ptr(), 0);
        let title = "Now playing ♫";
        x::safe_XChangeProperty(d, id, name, utf8, 8, 0, title.as_ptr(), title.len() as i32);
        let stale = x::safe_XCreateSimpleWindow(d, root, 0, 0, 80, 60, 0, 0, 0);
        x::safe_XDestroyWindow(d, stale);
        x::safe_XChangeProperty(d, root, list, 33, 32, 0, [stale, id].as_ptr().cast(), 2);
        x::safe_XSync(d, 0);
        assert_eq!(
            windows(),
            vec![(pid as u32, title.into(), "Player".into(), exe)]
        );
        x::safe_XDestroyWindow(d, id);
        x::safe_XSync(d, 0);
        assert!(windows().is_empty());
        x::safe_XCloseDisplay(d);
    }
}
