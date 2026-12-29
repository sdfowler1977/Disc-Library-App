//! End-to-end coverage for the game capture source.
//!
//! Every case drives the real shipped binary over the command line and over
//! the served JSON-RPC MCP surface against real windows. On Linux, an isolated
//! Xvfb display with real painted X11 windows (including one client with
//! `_NET_WM_PID` and one client omitting `_NET_WM_PID`) guarantees that every
//! capture case exercises real pixel capture instead of skipping vacuously,
//! while a dedicated unbacked-display check verifies honest scoped
//! unavailability.
//!
//! Nothing is mocked: the windows are real X11/Win32 windows, the pictures are
//! the product's own PNG files, and the served catalog is the one the product
//! hands out.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, SystemTime};

use disc_library::settings_registry::OPERATIONS;

/// The operation the game capture surface is reached through everywhere.
const OPERATION: &str = "game_capture";

/// Every capture route the engine declares, in the order it advertises them.
const METHODS: [&str; 4] = ["auto", "graphics", "hook", "window"];

/// The settings the operation reads at runtime, and the values the product
/// starts with before an operator has configured any of them.
const BUILT_IN: [(&str, &str); 6] = [
    ("cursor", "false"),
    ("fallback", "true"),
    ("follow", "true"),
    ("method", "auto"),
    ("poll_ms", "33"),
    ("target", ""),
];

#[cfg(target_os = "linux")]
mod test_x11_fixture {
    use std::fs;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::os::unix::io::AsRawFd;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::os::unix::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command, Stdio};
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{mpsc, Arc, Mutex, OnceLock};
    use std::time::Duration;

    const DISPLAY_RANGE_START: u32 = 96;
    const DISPLAY_RANGE_LEN: u32 = 144; // 96..240 (keeps :253 permanently unbacked)

    static DISPLAY_ALLOC_LOCK: Mutex<()> = Mutex::new(());
    static NEXT_DISPLAY_NUM: AtomicU32 = AtomicU32::new(DISPLAY_RANGE_START);

    pub const PRIMARY_TITLE: &str = "Arena Game Window";
    pub const NOPID_TITLE: &str = "Utility Overlay";

    /// Resolve the lane-local temporary root (`$TMPDIR`, or `<cwd>/bloat/tmp`)
    /// so every X11 socket, lock file, and helper artifact lives strictly
    /// inside bloat instead of `/tmp`.
    pub fn x11_tmp_root() -> PathBuf {
        let root = std::env::var_os("TMPDIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::current_dir().unwrap().join("bloat/tmp"));
        let _ = fs::create_dir_all(root.join(".X11-unix"));
        root
    }

    fn bind_unix_listener(sock: &Path) -> std::io::Result<UnixListener> {
        let s = sock.to_string_lossy();
        if s.len() < 100 {
            return UnixListener::bind(sock);
        }
        let parent = sock
            .parent()
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "no parent"))?;
        let name = sock
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "no name"))?;
        let dir = fs::File::open(parent)?;
        UnixListener::bind(format!("/proc/self/fd/{}/{name}", dir.as_raw_fd()))
    }

    fn connect_unix_stream(sock: &Path) -> std::io::Result<UnixStream> {
        let s = sock.to_string_lossy();
        if s.len() < 100 {
            return UnixStream::connect(sock);
        }
        let parent = sock
            .parent()
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "no parent"))?;
        let name = sock
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "no name"))?;
        let dir = fs::File::open(parent)?;
        UnixStream::connect(format!("/proc/self/fd/{}/{name}", dir.as_raw_fd()))
    }

    /// Build a small pure-Rust `cdylib` inside `TMPDIR` that redirects
    /// `Xvfb`'s compiled-in `/tmp/.X*` and `/tmp/.tX*` lock paths to
    /// `$X11_TEST_TMPDIR`. Combined with systemd socket activation
    /// (`LISTEN_FDS=1` + `-nolisten tcp -nolisten local`), neither X11 sockets
    /// nor X11 lock files ever touch `/tmp`.
    fn lock_redirect_so(tmp_root: &Path) -> Option<PathBuf> {
        static SO_PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
        SO_PATH
            .get_or_init(|| {
                let dir = tmp_root.join(format!("x11-lock-redir-{}", std::process::id()));
                fs::create_dir_all(&dir).ok()?;
                let src_path = dir.join("x11_lock_redir.rs");
                let so_path = dir.join("libx11_lock_redir.so");
                let src = r#"#![allow(non_camel_case_types)]
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};

const RTLD_NEXT: *mut c_void = (-1isize) as *mut c_void;

extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn getenv(name: *const c_char) -> *const c_char;
}

unsafe fn rewrite_path(path: *const c_char) -> Option<CString> {
    if path.is_null() {
        return None;
    }
    let bytes = CStr::from_ptr(path).to_bytes();
    let (prefix, rest) = if let Some(r) = bytes.strip_prefix(b"/tmp/.X") {
        (b".X".as_slice(), r)
    } else if let Some(r) = bytes.strip_prefix(b"/tmp/.tX") {
        (b".tX".as_slice(), r)
    } else {
        return None;
    };
    let base_ptr = getenv(c"X11_TEST_TMPDIR".as_ptr());
    if base_ptr.is_null() {
        return None;
    }
    let base = CStr::from_ptr(base_ptr).to_bytes();
    if base.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(base.len() + 1 + prefix.len() + rest.len());
    out.extend_from_slice(base);
    if !out.ends_with(b"/") {
        out.push(b'/');
    }
    out.extend_from_slice(prefix);
    out.extend_from_slice(rest);
    CString::new(out).ok()
}

#[no_mangle]
pub unsafe extern "C" fn open(path: *const c_char, flags: c_int, mode: c_uint) -> c_int {
    type OpenFn = unsafe extern "C" fn(*const c_char, c_int, c_uint) -> c_int;
    let real: OpenFn = std::mem::transmute(dlsym(RTLD_NEXT, c"open".as_ptr()));
    match rewrite_path(path) {
        Some(rewritten) => real(rewritten.as_ptr(), flags, mode),
        None => real(path, flags, mode),
    }
}

#[no_mangle]
pub unsafe extern "C" fn open64(path: *const c_char, flags: c_int, mode: c_uint) -> c_int {
    type OpenFn = unsafe extern "C" fn(*const c_char, c_int, c_uint) -> c_int;
    let real: OpenFn = std::mem::transmute(dlsym(RTLD_NEXT, c"open64".as_ptr()));
    match rewrite_path(path) {
        Some(rewritten) => real(rewritten.as_ptr(), flags, mode),
        None => real(path, flags, mode),
    }
}

#[no_mangle]
pub unsafe extern "C" fn link(oldpath: *const c_char, newpath: *const c_char) -> c_int {
    type LinkFn = unsafe extern "C" fn(*const c_char, *const c_char) -> c_int;
    let real: LinkFn = std::mem::transmute(dlsym(RTLD_NEXT, c"link".as_ptr()));
    let r_old = rewrite_path(oldpath);
    let r_new = rewrite_path(newpath);
    real(
        r_old.as_ref().map_or(oldpath, |s| s.as_ptr()),
        r_new.as_ref().map_or(newpath, |s| s.as_ptr()),
    )
}

#[no_mangle]
pub unsafe extern "C" fn unlink(path: *const c_char) -> c_int {
    type UnlinkFn = unsafe extern "C" fn(*const c_char) -> c_int;
    let real: UnlinkFn = std::mem::transmute(dlsym(RTLD_NEXT, c"unlink".as_ptr()));
    match rewrite_path(path) {
        Some(rewritten) => real(rewritten.as_ptr()),
        None => real(path),
    }
}
"#;
                fs::write(&src_path, src).ok()?;
                let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_owned());
                let status = Command::new(rustc)
                    .args(["--edition", "2021", "--crate-type=cdylib"])
                    .arg(&src_path)
                    .arg("-o")
                    .arg(&so_path)
                    .status()
                    .ok()?;
                status.success().then_some(so_path)
            })
            .clone()
    }

    fn push_u16(buf: &mut Vec<u8>, v: u16) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_i16(buf: &mut Vec<u8>, v: i16) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn intern_atom(sock: &mut UnixStream, name: &[u8]) -> Option<u32> {
        let pad = (4 - (name.len() % 4)) % 4;
        let len_words = (2 + (name.len() + pad) / 4) as u16;
        let mut req = Vec::with_capacity(len_words as usize * 4);
        req.push(16); // InternAtom
        req.push(0); // only_if_exists = false
        push_u16(&mut req, len_words);
        push_u16(&mut req, name.len() as u16);
        push_u16(&mut req, 0);
        req.extend_from_slice(name);
        req.resize(req.len() + pad, 0);
        sock.write_all(&req).ok()?;
        sock.flush().ok()?;
        let mut reply = [0u8; 32];
        loop {
            sock.read_exact(&mut reply).ok()?;
            if reply[0] == 1 {
                return Some(u32::from_le_bytes([
                    reply[8], reply[9], reply[10], reply[11],
                ]));
            }
            if reply[0] == 0 {
                return None;
            }
        }
    }

    fn change_property_bytes(
        buf: &mut Vec<u8>,
        window: u32,
        property: u32,
        prop_type: u32,
        format: u8,
        num_elements: u32,
        data: &[u8],
    ) {
        let pad = (4 - (data.len() % 4)) % 4;
        let len_words = (6 + (data.len() + pad) / 4) as u16;
        buf.push(18); // ChangeProperty
        buf.push(0); // Replace
        push_u16(buf, len_words);
        push_u32(buf, window);
        push_u32(buf, property);
        push_u32(buf, prop_type);
        buf.push(format);
        buf.extend_from_slice(&[0, 0, 0]);
        push_u32(buf, num_elements);
        buf.extend_from_slice(data);
        buf.resize(buf.len() + pad, 0);
    }

    fn fill_rect(
        buf: &mut Vec<u8>,
        drawable: u32,
        gc: u32,
        color: u32,
        x: i16,
        y: i16,
        w: u16,
        h: u16,
    ) {
        // ChangeGC foreground
        buf.push(56);
        buf.push(0);
        push_u16(buf, 4);
        push_u32(buf, gc);
        push_u32(buf, 4); // GCForeground
        push_u32(buf, color);
        // PolyFillRectangle
        buf.push(70);
        buf.push(0);
        push_u16(buf, 5);
        push_u32(buf, drawable);
        push_u32(buf, gc);
        push_i16(buf, x);
        push_i16(buf, y);
        push_u16(buf, w);
        push_u16(buf, h);
    }

    pub struct IsolatedTestDisplay {
        pub display: String,
        pub lock_path: PathBuf,
        pub display_num: u32,
        xvfb_guard: Child,
        stop: Arc<AtomicBool>,
        worker: Option<std::thread::JoinHandle<()>>,
    }

    impl IsolatedTestDisplay {
        pub fn start() -> Option<Self> {
            extern "C" {
                fn dup2(oldfd: i32, newfd: i32) -> i32;
                fn fcntl(fd: i32, cmd: i32, ...) -> i32;
            }
            const F_SETFD: i32 = 2;

            let tmp_root = x11_tmp_root();
            let unix_dir = tmp_root.join(".X11-unix");
            fs::create_dir_all(&unix_dir).ok()?;
            let so_path = lock_redirect_so(&tmp_root)?;

            let mut chosen_display = None;
            let mut chosen_sock: Option<PathBuf> = None;
            let mut chosen_lock: Option<PathBuf> = None;
            let mut chosen_num = 0u32;
            let mut guard_child = None;
            {
                let _alloc_guard = DISPLAY_ALLOC_LOCK
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                for _ in 0..DISPLAY_RANGE_LEN {
                    let seq = NEXT_DISPLAY_NUM.fetch_add(1, Ordering::SeqCst);
                    let num =
                        DISPLAY_RANGE_START + ((seq - DISPLAY_RANGE_START) % DISPLAY_RANGE_LEN);
                    let sock = unix_dir.join(format!("X{num}"));
                    let lock = tmp_root.join(format!(".X{num}-lock"));
                    if sock.exists() || lock.exists() {
                        continue;
                    }
                    let Ok(listener) = bind_unix_listener(&sock) else {
                        continue;
                    };
                    let listener_fd = listener.as_raw_fd();
                    let redir_dir = so_path
                        .parent()
                        .map(Path::to_path_buf)
                        .unwrap_or_else(|| tmp_root.clone());
                    let disp_arg = format!(":{num}");
                    let script = r#"
so="$1"
x11_tmp="$2"
disp="$3"
sock="$4"
lock="$5"
redir_dir="$6"
cleanup() {
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  rm -f "$sock" "$lock" 2>/dev/null || true
  rm -rf "$redir_dir" 2>/dev/null || true
}
(
  exec sh -c 'LISTEN_FDS=1 LISTEN_PID=$$ LD_PRELOAD="$1" X11_TEST_TMPDIR="$2" exec Xvfb "$3" -screen 0 1920x1080x24 -nolisten tcp -nolisten local -ac >/dev/null 2>&1' _ "$so" "$x11_tmp" "$disp"
) &
pid=$!
exec 3>&-
trap cleanup EXIT INT TERM HUP
i=0
while [ $i -lt 80 ]; do
  if ! kill -0 "$pid" 2>/dev/null; then echo FAIL; exit 1; fi
  if [ -S "$sock" ] && [ -f "$lock" ]; then
    sleep 0.05
    if kill -0 "$pid" 2>/dev/null; then echo READY; break; else echo FAIL; exit 1; fi
  fi
  sleep 0.025
  i=$((i + 1))
done
if ! kill -0 "$pid" 2>/dev/null || [ ! -S "$sock" ] || [ ! -f "$lock" ]; then echo FAIL; exit 1; fi
cat >/dev/null
cleanup
trap - EXIT INT TERM HUP
"#;
                    let mut cmd = Command::new("sh");
                    cmd.args(["-c", script, "_"])
                        .arg(&so_path)
                        .arg(&tmp_root)
                        .arg(&disp_arg)
                        .arg(&sock)
                        .arg(&lock)
                        .arg(&redir_dir)
                        .stdin(Stdio::piped())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::null());
                    // SAFETY: Only async-signal-safe `dup2`/`fcntl` are invoked
                    // between `fork` and `exec` to pass the bound Unix socket
                    // as FD 3 for systemd socket activation (`LISTEN_FDS=1`).
                    unsafe {
                        cmd.pre_exec(move || {
                            if listener_fd != 3 {
                                if dup2(listener_fd, 3) < 0 {
                                    return Err(std::io::Error::last_os_error());
                                }
                            }
                            if fcntl(3, F_SETFD, 0) < 0 {
                                return Err(std::io::Error::last_os_error());
                            }
                            Ok(())
                        });
                    }
                    let spawned = cmd.spawn();
                    drop(listener);
                    if let Ok(mut child) = spawned {
                        let ready = child
                            .stdout
                            .take()
                            .and_then(|out| {
                                let mut line = String::new();
                                BufReader::new(out).read_line(&mut line).ok()?;
                                Some(line.trim() == "READY")
                            })
                            .unwrap_or(false);
                        let alive = matches!(child.try_wait(), Ok(None));
                        if ready && alive && sock.exists() && lock.exists() {
                            chosen_display = Some(sock.to_string_lossy().into_owned());
                            chosen_sock = Some(sock);
                            chosen_lock = Some(lock);
                            chosen_num = num;
                            guard_child = Some(child);
                            break;
                        } else {
                            drop(child.stdin.take());
                            let _ = child.kill();
                            let _ = child.wait();
                            let _ = fs::remove_file(&sock);
                            let _ = fs::remove_file(&lock);
                        }
                    } else {
                        let _ = fs::remove_file(&sock);
                        let _ = fs::remove_file(&lock);
                    }
                }
            }
            let display = chosen_display?;
            let sock_path = chosen_sock?;
            let lock_path = chosen_lock?;
            let mut guard = guard_child?;
            let stop = Arc::new(AtomicBool::new(false));
            let stop_c = stop.clone();
            let (tx, rx) = mpsc::channel();
            let worker = std::thread::spawn(move || {
                let Ok(mut sock) = connect_unix_stream(&sock_path) else {
                    let _ = tx.send(false);
                    return;
                };
                let _ = sock.set_read_timeout(Some(Duration::from_secs(3)));
                if sock
                    .write_all(&[b'l', 0, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0])
                    .is_err()
                {
                    let _ = tx.send(false);
                    return;
                }
                let mut hdr = [0u8; 8];
                if sock.read_exact(&mut hdr).is_err() || hdr[0] != 1 {
                    let _ = tx.send(false);
                    return;
                }
                let words = u16::from_le_bytes([hdr[6], hdr[7]]) as usize;
                let mut setup = vec![0u8; words * 4];
                if sock.read_exact(&mut setup).is_err() || setup.len() < 72 {
                    let _ = tx.send(false);
                    return;
                }
                let rid_base = u32::from_le_bytes([setup[4], setup[5], setup[6], setup[7]]);
                let vendor_len = u16::from_le_bytes([setup[16], setup[17]]) as usize;
                let num_formats = setup[21] as usize;
                let screen_off = 32 + ((vendor_len + 3) & !3) + num_formats * 8;
                if setup.len() < screen_off + 40 {
                    let _ = tx.send(false);
                    return;
                }
                let root = u32::from_le_bytes([
                    setup[screen_off],
                    setup[screen_off + 1],
                    setup[screen_off + 2],
                    setup[screen_off + 3],
                ]);
                let sw =
                    u16::from_le_bytes([setup[screen_off + 20], setup[screen_off + 21]]).max(1280);
                let sh =
                    u16::from_le_bytes([setup[screen_off + 22], setup[screen_off + 23]]).max(720);
                let root_depth = setup[screen_off + 38];

                let Some(atom_net_wm_name) = intern_atom(&mut sock, b"_NET_WM_NAME") else {
                    let _ = tx.send(false);
                    return;
                };
                let Some(atom_utf8) = intern_atom(&mut sock, b"UTF8_STRING") else {
                    let _ = tx.send(false);
                    return;
                };
                let Some(atom_net_wm_pid) = intern_atom(&mut sock, b"_NET_WM_PID") else {
                    let _ = tx.send(false);
                    return;
                };
                let Some(atom_client_list) = intern_atom(&mut sock, b"_NET_CLIENT_LIST") else {
                    let _ = tx.send(false);
                    return;
                };

                let backdrop = rid_base | 1;
                let client_primary = rid_base | 2;
                let client_nopid = rid_base | 3;
                let gc = rid_base | 4;
                let (pw, ph) = (640u16, 420u16);
                let (nw, nh) = (320u16, 240u16);

                let mut batch = Vec::new();
                // Backdrop (override-redirect = 1)
                batch.extend_from_slice(&[1, root_depth, 10, 0]);
                push_u32(&mut batch, backdrop);
                push_u32(&mut batch, root);
                push_i16(&mut batch, 0);
                push_i16(&mut batch, 0);
                push_u16(&mut batch, sw);
                push_u16(&mut batch, sh);
                push_u16(&mut batch, 0);
                push_u16(&mut batch, 1);
                push_u32(&mut batch, 0);
                push_u32(&mut batch, 0x0000_0202);
                push_u32(&mut batch, 0x001c_3654);
                push_u32(&mut batch, 1);

                // Primary game window (with _NET_WM_PID and WM_CLASS)
                batch.extend_from_slice(&[1, root_depth, 9, 0]);
                push_u32(&mut batch, client_primary);
                push_u32(&mut batch, root);
                push_i16(&mut batch, 160);
                push_i16(&mut batch, 140);
                push_u16(&mut batch, pw);
                push_u16(&mut batch, ph);
                push_u16(&mut batch, 0);
                push_u16(&mut batch, 1);
                push_u32(&mut batch, 0);
                push_u32(&mut batch, 0x0000_0002);
                push_u32(&mut batch, 0x0027_4f73);

                let ptitle = PRIMARY_TITLE.as_bytes();
                // XA_WM_NAME = 39, XA_STRING = 31, XA_WM_CLASS = 67
                change_property_bytes(
                    &mut batch,
                    client_primary,
                    39,
                    31,
                    8,
                    ptitle.len() as u32,
                    ptitle,
                );
                change_property_bytes(
                    &mut batch,
                    client_primary,
                    atom_net_wm_name,
                    atom_utf8,
                    8,
                    ptitle.len() as u32,
                    ptitle,
                );
                let pclass = b"arena\0ArenaGame\0";
                change_property_bytes(
                    &mut batch,
                    client_primary,
                    67,
                    31,
                    8,
                    pclass.len() as u32,
                    pclass,
                );
                let pid_bytes = std::process::id().to_le_bytes();
                change_property_bytes(
                    &mut batch,
                    client_primary,
                    atom_net_wm_pid,
                    6,
                    32,
                    1,
                    &pid_bytes,
                );

                // Second window intentionally WITHOUT _NET_WM_PID (tests F3 on real X11)
                batch.extend_from_slice(&[1, root_depth, 9, 0]);
                push_u32(&mut batch, client_nopid);
                push_u32(&mut batch, root);
                push_i16(&mut batch, 900);
                push_i16(&mut batch, 140);
                push_u16(&mut batch, nw);
                push_u16(&mut batch, nh);
                push_u16(&mut batch, 0);
                push_u16(&mut batch, 1);
                push_u32(&mut batch, 0);
                push_u32(&mut batch, 0x0000_0002);
                push_u32(&mut batch, 0x004a_2c66);

                let ntitle = NOPID_TITLE.as_bytes();
                change_property_bytes(
                    &mut batch,
                    client_nopid,
                    39,
                    31,
                    8,
                    ntitle.len() as u32,
                    ntitle,
                );
                change_property_bytes(
                    &mut batch,
                    client_nopid,
                    atom_net_wm_name,
                    atom_utf8,
                    8,
                    ntitle.len() as u32,
                    ntitle,
                );
                let nclass = b"utility\0Utility\0";
                change_property_bytes(
                    &mut batch,
                    client_nopid,
                    67,
                    31,
                    8,
                    nclass.len() as u32,
                    nclass,
                );

                // Publish both client windows in _NET_CLIENT_LIST on root.
                let mut client_list = Vec::with_capacity(8);
                client_list.extend_from_slice(&client_primary.to_le_bytes());
                client_list.extend_from_slice(&client_nopid.to_le_bytes());
                change_property_bytes(&mut batch, root, atom_client_list, 33, 32, 2, &client_list);

                // Map backdrop, primary client, and no-PID client.
                for win in [backdrop, client_primary, client_nopid] {
                    batch.extend_from_slice(&[8, 0, 2, 0]);
                    push_u32(&mut batch, win);
                }

                // CreateGC
                batch.extend_from_slice(&[55, 0, 5, 0]);
                push_u32(&mut batch, gc);
                push_u32(&mut batch, backdrop);
                push_u32(&mut batch, 4);
                push_u32(&mut batch, 0x001f_476e);

                if sock.write_all(&batch).is_err() || sock.flush().is_err() {
                    let _ = tx.send(false);
                    return;
                }

                // Paint a high-detail tiled pattern across both client windows so
                // captured PNGs carry unmistakable real rendered pixel content.
                let build_paint = || {
                    let mut p = Vec::with_capacity(16384);
                    let mut seed: u32 = 0x1357_9bdf;
                    let mut next_color = || {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        let r = ((seed >> 16) & 0xdf) + 0x20;
                        let g = ((seed >> 8) & 0xdf) + 0x20;
                        let b = (seed & 0xdf) + 0x20;
                        (r << 16) | (g << 8) | b
                    };
                    for row in 0..14u16 {
                        let y = (row * 30) as i16;
                        for col in 0..20u16 {
                            let x = (col * 32) as i16;
                            fill_rect(&mut p, client_primary, gc, next_color(), x, y, 32, 30);
                        }
                    }
                    for row in 0..12u16 {
                        let y = (row * 20) as i16;
                        for col in 0..16u16 {
                            let x = (col * 20) as i16;
                            fill_rect(&mut p, client_nopid, gc, next_color(), x, y, 20, 20);
                        }
                    }
                    p
                };
                let paint_cmds = build_paint();
                if sock.write_all(&paint_cmds).is_err() || sock.flush().is_err() {
                    let _ = tx.send(false);
                    return;
                }
                let _ = intern_atom(&mut sock, b"WM_NAME");
                let _ = tx.send(true);
                while !stop_c.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(120));
                    if sock.write_all(&paint_cmds).is_err() || sock.flush().is_err() {
                        break;
                    }
                }
            });
            match rx.recv_timeout(Duration::from_secs(3)) {
                Ok(true) => Some(Self {
                    display,
                    lock_path,
                    display_num: chosen_num,
                    xvfb_guard: guard,
                    stop,
                    worker: Some(worker),
                }),
                _ => {
                    stop.store(true, Ordering::Relaxed);
                    let _ = worker.join();
                    drop(guard.stdin.take());
                    let _ = guard.wait();
                    None
                }
            }
        }
    }

    impl Drop for IsolatedTestDisplay {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(w) = self.worker.take() {
                let _ = w.join();
            }
            drop(self.xvfb_guard.stdin.take());
            let _ = self.xvfb_guard.wait();
        }
    }

    pub fn shared_fixture() -> Option<&'static IsolatedTestDisplay> {
        static CTX: OnceLock<Option<IsolatedTestDisplay>> = OnceLock::new();
        CTX.get_or_init(IsolatedTestDisplay::start).as_ref()
    }

    pub fn shared_display() -> Option<&'static str> {
        shared_fixture().map(|ctx| ctx.display.as_str())
    }
}

fn scratch(name: &str) -> PathBuf {
    let base = std::env::var_os("TMPDIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap().join("bloat/tmp"));
    let root = base.join(format!(
        "{name}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    root
}

/// One scratch folder that removes itself, so a finished run leaves nothing
/// behind for the next lane to trip over.
struct Scratch {
    dir: PathBuf,
    display_override: Option<String>,
}

impl Scratch {
    fn new(name: &str) -> Self {
        #[cfg(target_os = "linux")]
        let display_override = test_x11_fixture::shared_display().map(str::to_owned);
        #[cfg(not(target_os = "linux"))]
        let display_override = None;
        Self {
            dir: scratch(name),
            display_override,
        }
    }

    #[cfg(target_os = "linux")]
    fn with_display(name: &str, display: &str) -> Self {
        Self {
            dir: scratch(name),
            display_override: Some(display.to_owned()),
        }
    }

    fn path(&self) -> &Path {
        &self.dir
    }

    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .env("DISC_LIBRARY_DATA", &self.dir)
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("LIBVA_DRIVERS_PATH", "/nonexistent")
            .current_dir(&self.dir);
        if let Some(ref display) = self.display_override {
            command.env("DISPLAY", display);
        }
        command
    }

    fn run(&self, arguments: Value) -> Run {
        let output = self
            .command()
            .arg(format!("--{OPERATION}"))
            .arg(arguments.to_string())
            .output()
            .expect("the shipped binary runs");
        Run {
            status: output.status,
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        }
    }

    fn cleanup(&self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if std::env::var_os("KEEP_GAME_CAPTURE_E2E").is_none() {
            self.cleanup();
        }
    }
}

struct Run {
    status: std::process::ExitStatus,
    stdout: String,
    stderr: String,
}

impl Run {
    fn ok(&self) -> Value {
        assert!(
            self.status.success(),
            "the operation failed: {}",
            self.stderr.trim()
        );
        serde_json::from_str(&self.stdout)
            .unwrap_or_else(|e| panic!("the operation reports JSON: {e}: {}", self.stdout))
    }

    fn error(&self) -> String {
        assert!(
            !self.status.success(),
            "the operation was expected to be refused, and reported {}",
            self.stdout.trim()
        );
        let text = if self.stderr.trim().is_empty() {
            self.stdout.trim()
        } else {
            self.stderr.trim()
        };
        assert!(!text.is_empty(), "the refusal carries a reason");
        text.to_owned()
    }
}

fn require_live_targets(data: &Scratch) -> Value {
    let report = data.run(json!({"action": "list_targets"})).ok();
    let targets = report["targets"].as_array().expect("the targets array");
    assert!(
        !targets.is_empty(),
        "real game capture tests require at least one live window (report={report})"
    );
    report
}

/// The honest sentence a desktop with no window must report.
#[cfg(target_os = "linux")]
fn assert_scoped_unavailable(text: &str) {
    assert!(
        text.contains("No game or application window"),
        "the unavailability is scoped to the game capture source: {text}"
    );
    assert!(
        !text.contains("settings") && !text.contains("encoder"),
        "the unavailability names no unrelated subsystem: {text}"
    );
}

/// The decoded header fields of one PNG the product wrote.
struct Picture {
    width: u32,
    height: u32,
    colour_type: u8,
    bytes: usize,
    idat_bytes: usize,
}

fn read_picture(path: &Path) -> Picture {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{} is written: {e}", path.display()));
    assert!(
        bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]),
        "the capture carries the PNG signature"
    );
    assert!(
        bytes.len() > 8 + 25,
        "the capture carries a header and a closed body"
    );
    assert_eq!(
        &bytes[12..16],
        b"IHDR",
        "the first chunk after the signature is the header"
    );
    let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    let colour_type = bytes[25];
    assert!(
        bytes.ends_with(&[0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82]),
        "the capture ends with the PNG close"
    );
    let mut idat_bytes = 0usize;
    let mut cursor = 8usize;
    while cursor + 12 <= bytes.len() {
        let chunk_len = u32::from_be_bytes(bytes[cursor..cursor + 4].try_into().unwrap()) as usize;
        let kind = &bytes[cursor + 4..cursor + 8];
        if kind == b"IDAT" {
            idat_bytes += chunk_len;
        }
        cursor = cursor.saturating_add(12).saturating_add(chunk_len);
    }
    assert!(idat_bytes > 0, "the PNG carries pixel data in IDAT chunks");
    Picture {
        width,
        height,
        colour_type,
        bytes: bytes.len(),
        idat_bytes,
    }
}

fn assert_carries_detail(picture: &Picture) {
    assert!(
        picture.idat_bytes > 512 && picture.bytes > 1024,
        "the captured picture carries real pixel detail (bytes={}, idat={})",
        picture.bytes,
        picture.idat_bytes
    );
}

fn even_dim(value: u32) -> u32 {
    value.max(2) & !1
}

// ---------------------------------------------------------------------------
// The command line surface
// ---------------------------------------------------------------------------

#[test]
fn the_game_capture_operation_enumerates_the_real_windows() {
    let data = Scratch::new("game-capture-targets");
    let report = require_live_targets(&data);
    let targets = report["targets"].as_array().expect("the target list");
    assert_eq!(
        report["count"],
        json!(targets.len()),
        "the count is the list"
    );
    assert!(
        report.get("available").is_none(),
        "the enumeration reports the windows and leaves availability to the status report: {report}"
    );

    let mut previous: Option<(u32, u32)> = None;
    for target in targets {
        for key in ["id", "title"] {
            assert!(
                target[key].as_str().is_some_and(|v| !v.is_empty()),
                "every window names itself: {target}"
            );
        }
        assert!(
            target["class"].is_string(),
            "class is always a string: {target}"
        );
        // F3: missing _NET_WM_PID reports null, never fake 0.
        assert!(
            target["pid"].is_null() || target["pid"].as_u64().is_some_and(|pid| pid > 0),
            "every reported pid is either null or positive, never fake 0: {target}"
        );
        assert!(
            target["x"].as_i64().is_some() && target["y"].as_i64().is_some(),
            "every window is placed on the desktop: {target}"
        );
        let width = target["width"].as_u64().expect("the window width");
        let height = target["height"].as_u64().expect("the window height");
        assert!(
            width > 0 && height > 0,
            "a reported window has a picture: {target}"
        );
        assert!(
            matches!(target["visible"], json!(true) | json!(false)),
            "visibility is a fact, not an omission: {target}"
        );
        assert!(
            matches!(target["fullscreen"], json!(true) | json!(false)),
            "fullscreen state is a fact, not an omission: {target}"
        );
        assert!(
            matches!(target["focused"], json!(true) | json!(false)),
            "focus is a fact, not an omission: {target}"
        );

        let methods = target["methods"].as_array().expect("the methods");
        assert!(
            !methods.is_empty(),
            "a window is reachable by some route: {target}"
        );
        for method in methods {
            let label = method.as_str().unwrap_or_default();
            assert!(
                METHODS.contains(&label),
                "a route is one the engine declares: {method}"
            );
        }

        let area = width * height;
        if let Some((previous_width, previous_height)) = previous {
            assert!(
                area <= previous_width as u64 * previous_height as u64,
                "the windows are ordered largest first: {target} followed {previous_width}x{previous_height}"
            );
        }
        previous = Some((width as u32, height as u32));
    }

    #[cfg(target_os = "linux")]
    if test_x11_fixture::shared_display().is_some() {
        let primary = targets
            .iter()
            .find(|t| t["title"] == json!(test_x11_fixture::PRIMARY_TITLE))
            .expect("the primary X11 test window is enumerated");
        assert_eq!(
            primary["pid"].as_u64(),
            Some(u64::from(std::process::id())),
            "window with _NET_WM_PID reports its positive PID: {primary}"
        );
        let nopid = targets
            .iter()
            .find(|t| t["title"] == json!(test_x11_fixture::NOPID_TITLE))
            .expect("the X11 window without _NET_WM_PID is enumerated");
        assert!(
            nopid["pid"].is_null(),
            "window without _NET_WM_PID reports null instead of fake 0: {nopid}"
        );
    }
}

#[test]
fn missing_pid_targets_never_match_zero_and_still_capture() {
    let data = Scratch::new("game-capture-nopid");
    let _live = require_live_targets(&data);

    // F3: "0" must never match a window that lacks _NET_WM_PID.
    let status_zero = data.run(json!({"action": "status", "target": "0"})).ok();
    assert_eq!(
        status_zero["available"],
        json!(false),
        "target '0' must not resolve to a PID-less window: {status_zero}"
    );
    let capture_zero = data
        .run(json!({
            "action": "capture",
            "target": "0",
            "output": "zero.png",
        }))
        .error();
    assert!(
        capture_zero.contains("0"),
        "capture refusal names the unmatched target '0': {capture_zero}"
    );
    assert!(
        !data.path().join("zero.png").exists(),
        "a refused capture writes no file"
    );

    #[cfg(target_os = "linux")]
    if test_x11_fixture::shared_display().is_some() {
        let output = data.path().join("nopid-window.png");
        let captured = data
            .run(json!({
                "action": "capture",
                "target": test_x11_fixture::NOPID_TITLE,
                "output": output,
            }))
            .ok();
        assert_eq!(
            captured["target"]["title"],
            json!(test_x11_fixture::NOPID_TITLE)
        );
        assert!(
            captured["target"]["pid"].is_null(),
            "captured PID-less window reports null pid: {captured}"
        );
        let pic = read_picture(&output);
        assert_eq!((pic.width, pic.height), (320, 240));
        assert_carries_detail(&pic);
    }
}

#[test]
fn the_game_capture_operation_reports_what_it_is_following() {
    let data = Scratch::new("game-capture-status");
    let live = require_live_targets(&data);

    let report = data.run(json!({"action": "status"})).ok();
    assert_eq!(report["available"], json!(true));
    assert!(
        report["reason"].is_null(),
        "a followed window leaves no reason behind: {report}"
    );

    let target = &report["target"];
    let id = target["id"].as_str().expect("the followed window id");
    assert!(
        live["targets"]
            .as_array()
            .unwrap()
            .iter()
            .any(|found| found["id"] == json!(id)),
        "the followed window is one the desktop reported: {report}"
    );
    let methods = target["methods"].as_array().expect("the methods");
    assert!(
        METHODS.contains(&report["method"].as_str().unwrap_or_default()),
        "the engine uses a route it declares: {report}"
    );
    assert!(
        report["requested"] == json!("auto") || methods.contains(&report["requested"]),
        "the report names the route the request asked for: {report}"
    );

    let preferences = &report["preferences"];
    for (key, value) in BUILT_IN {
        assert_eq!(
            preferences[key],
            match key {
                "poll_ms" => json!(value.parse::<i64>().unwrap()),
                "cursor" | "fallback" | "follow" => json!(value == "true"),
                _ => json!(value),
            },
            "the built-in starting values are the ones the report carries"
        );
    }
    assert_eq!(
        preferences.as_object().map(|o| o.len()),
        Some(BUILT_IN.len()),
        "the report carries every setting the operation reads and nothing else"
    );

    let title = live["targets"][0]["title"].as_str().unwrap().to_owned();
    let fragment: String = title.chars().take(4).collect();
    let named = data
        .run(json!({"action": "status", "target": fragment}))
        .ok();
    assert_eq!(
        named["available"],
        json!(true),
        "a title fragment resolves: {named}"
    );
    assert!(
        named["target"]["title"]
            .as_str()
            .unwrap_or_default()
            .to_lowercase()
            .contains(&fragment.to_lowercase()),
        "the fragment resolves to the window whose title carries it: {named}"
    );
}

#[test]
fn the_capture_writes_the_followed_window_at_its_own_size() {
    let data = Scratch::new("game-capture-write");
    let _live = require_live_targets(&data);

    let status = data.run(json!({"action": "status"})).ok();
    let followed = &status["target"];
    let id = followed["id"].as_str().expect("the followed window id");
    let width = even_dim(followed["width"].as_u64().expect("the window width") as u32);
    let height = even_dim(followed["height"].as_u64().expect("the window height") as u32);

    let output = data.path().join("followed.png");
    let report = data
        .run(json!({"action": "capture", "target": id, "output": output}))
        .ok();
    assert_eq!(
        report["target"]["id"],
        json!(id),
        "the report names the window it captured"
    );
    assert!(
        METHODS.contains(&report["method"].as_str().unwrap_or_default()),
        "the report names the route it used: {report}"
    );
    assert_eq!(
        report["width"],
        json!(width),
        "the report names the picture width"
    );
    assert_eq!(
        report["height"],
        json!(height),
        "the report names the picture height"
    );
    assert_eq!(
        report["output"],
        json!(output.to_str().expect("the output path")),
        "the report names the file it wrote"
    );

    let picture = read_picture(&output);
    assert_eq!(picture.width, width, "the picture is the whole window");
    assert_eq!(picture.height, height, "the picture is the whole window");
    assert_eq!(picture.colour_type, 2, "the picture carries RGB colour");
    assert_eq!(
        report["bytes"].as_u64().expect("the reported byte count") as usize,
        picture.bytes,
        "the reported size is the size on disk"
    );
    assert_carries_detail(&picture);
}

#[test]
fn the_capture_follows_the_requested_route_and_cursor() {
    let data = Scratch::new("game-capture-routes");
    let _live = require_live_targets(&data);

    let status = data.run(json!({"action": "status"})).ok();
    let id = status["target"]["id"]
        .as_str()
        .expect("the window id")
        .to_owned();
    let expected_w = even_dim(status["target"]["width"].as_u64().unwrap() as u32);
    let expected_h = even_dim(status["target"]["height"].as_u64().unwrap() as u32);
    let available: Vec<String> = status["target"]["methods"]
        .as_array()
        .expect("available methods")
        .iter()
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect();

    // Every route the target itself declares produces a real picture and
    // reports the exact route used (or a truthful runtime fallback to window).
    for method in &available {
        let output = data.path().join(format!("{method}.png"));
        let report = data
            .run(json!({
                "action": "capture",
                "target": &id,
                "method": method,
                "output": output,
            }))
            .ok();
        let used = report["method"].as_str().unwrap_or_default();
        if report["fallback_used"] == json!(true) {
            assert_eq!(
                used, "window",
                "a runtime fallback must report the window path actually used: {report}"
            );
            assert!(
                report["note"].as_str().is_some_and(|n| !n.is_empty()),
                "a runtime fallback must explain why: {report}"
            );
        } else {
            assert_eq!(used, method.as_str(), "the named route is used: {report}");
        }
        let picture = read_picture(&output);
        assert_eq!(picture.width, expected_w, "{method} captures the window");
        assert_eq!(picture.height, expected_h, "{method} captures the window");
        assert_carries_detail(&picture);
    }

    // F2: On platforms where `graphics` is not available (such as Linux X11),
    // requesting `graphics` must never falsely claim `method: "graphics"`:
    // fallback=true must report `window` + `fallback_used: true` + `note`, and
    // fallback=false must refuse honestly without writing any file.
    if !available.iter().any(|m| m == "graphics") {
        let fb_out = data.path().join("graphics-fallback.png");
        let fb_report = data
            .run(json!({
                "action": "capture",
                "target": &id,
                "method": "graphics",
                "fallback": true,
                "output": fb_out,
            }))
            .ok();
        assert_eq!(
            fb_report["method"],
            json!("window"),
            "unavailable graphics with fallback=true must report window: {fb_report}"
        );
        assert_eq!(fb_report["requested"], json!("graphics"));
        assert_eq!(fb_report["fallback_used"], json!(true));
        assert!(
            fb_report["note"]
                .as_str()
                .is_some_and(|n| n.contains("graphics") && n.contains("window")),
            "fallback note explains the route substitution: {fb_report}"
        );
        let fb_pic = read_picture(&fb_out);
        assert_eq!((fb_pic.width, fb_pic.height), (expected_w, expected_h));
        assert_carries_detail(&fb_pic);

        let no_fb_status = data
            .run(json!({
                "action": "status",
                "target": &id,
                "method": "graphics",
                "fallback": false,
            }))
            .ok();
        assert_eq!(
            no_fb_status["available"],
            json!(false),
            "status with unavailable graphics and fallback=false must report unavailable: {no_fb_status}"
        );
        assert!(
            no_fb_status["reason"]
                .as_str()
                .is_some_and(|r| r.contains("fallback is off")),
            "status reason explains fallback is off: {no_fb_status}"
        );

        let refused_out = data.path().join("graphics-refused.png");
        let refused = data
            .run(json!({
                "action": "capture",
                "target": &id,
                "method": "graphics",
                "fallback": false,
                "output": refused_out,
            }))
            .error();
        assert!(
            refused.contains("fallback is off"),
            "refusal explains fallback is off: {refused}"
        );
        assert!(
            !refused_out.exists(),
            "refused capture writes no output file"
        );
    }

    let cursorless = data.path().join("no-cursor.png");
    data.run(json!({
        "action": "capture",
        "target": &id,
        "cursor": false,
        "output": cursorless,
    }))
    .ok();
    let with_cursor = data.path().join("with-cursor.png");
    data.run(json!({
        "action": "capture",
        "target": &id,
        "cursor": true,
        "output": with_cursor,
    }))
    .ok();
    let plain = read_picture(&cursorless);
    let drawn = read_picture(&with_cursor);
    assert_eq!(
        plain.width, drawn.width,
        "the cursor does not resize the picture"
    );
    assert_eq!(
        plain.height, drawn.height,
        "the cursor does not resize the picture"
    );
}

#[test]
fn the_capture_scales_the_window_it_follows() {
    let data = Scratch::new("game-capture-scale");
    let _live = require_live_targets(&data);

    let status = data.run(json!({"action": "status"})).ok();
    let id = status["target"]["id"]
        .as_str()
        .expect("the window id")
        .to_owned();
    let width = status["target"]["width"].as_u64().expect("the width") as u32;
    let height = status["target"]["height"].as_u64().expect("the height") as u32;
    let target_w = even_dim(width / 2);
    let target_h = even_dim(height / 2);

    let output = data.path().join("scaled.png");
    data.run(json!({
        "action": "capture",
        "target": &id,
        "width": target_w,
        "height": target_h,
        "output": output,
    }))
    .ok();
    let picture = read_picture(&output);
    assert_eq!(
        picture.width, target_w,
        "the requested width is the picture width"
    );
    assert_eq!(
        picture.height, target_h,
        "the requested height is the picture height"
    );
    assert_carries_detail(&picture);
}

#[test]
fn a_missing_window_is_reported_by_the_game_capture_alone() {
    let data = Scratch::new("game-capture-missing");
    let _live = require_live_targets(&data);

    let report = data
        .run(json!({"action": "status", "target": "no-window-carries-this-name"}))
        .ok();
    assert_eq!(
        report["available"],
        json!(false),
        "nothing is being followed"
    );
    let reason = report["reason"].as_str().expect("the reason").to_owned();
    assert!(
        reason.contains("no-window-carries-this-name"),
        "the reason names the window that was asked for: {reason}"
    );

    let capture = data
        .run(json!({
            "action": "capture",
            "target": "no-window-carries-this-name",
            "output": "missing.png",
        }))
        .error();
    assert!(
        capture.contains("no-window-carries-this-name"),
        "a refused capture names the window too: {capture}"
    );
    assert!(
        !data.path().join("missing.png").exists(),
        "a refused capture writes no file"
    );

    // An unreachable display reports scoped unavailability without affecting
    // unrelated operations.
    #[cfg(target_os = "linux")]
    {
        let unbacked = test_x11_fixture::x11_tmp_root()
            .join(".X11-unix/X253-unbacked")
            .to_string_lossy()
            .into_owned();
        let empty = Scratch::with_display("game-capture-empty-display", &unbacked);
        let empty_status = empty.run(json!({"action": "status"})).ok();
        assert_eq!(empty_status["available"], json!(false));
        assert_scoped_unavailable(empty_status["reason"].as_str().unwrap_or_default());
        assert_eq!(empty_status["targets"], json!([]));

        let empty_capture = empty
            .run(json!({"action": "capture", "output": "empty.png"}))
            .error();
        assert_scoped_unavailable(&empty_capture);
        assert!(!empty.path().join("empty.png").exists());
    }

    let other = data
        .command()
        .arg("--per_app_audio")
        .arg(r#"{"action":"status"}"#)
        .output()
        .expect("the shipped binary runs");
    assert!(
        other.status.success(),
        "another operation still runs: {}",
        String::from_utf8_lossy(&other.stderr)
    );
    let other_json: Value =
        serde_json::from_slice(&other.stdout).expect("per_app_audio status json");
    assert_eq!(other_json["status"], json!("idle"));
}

#[test]
fn the_game_capture_settings_are_configured_at_runtime() {
    let data = Scratch::new("game-capture-settings");
    let live = require_live_targets(&data);
    let target_title = live["targets"][0]["title"]
        .as_str()
        .expect("live window title")
        .to_owned();
    let fragment: String = target_title.chars().take(5).collect();

    // Write all 6 game-capture overrides to studio.json and verify both CLI
    // status/capture and Studio recording honor them.
    let saved_json = json!({
        "overrides": {
            "capture.game_capture_method": "window",
            "capture.game_capture_cursor": true,
            "capture.game_capture_fallback": false,
            "capture.game_capture_follow": false,
            "capture.game_capture_poll_ms": 66,
            "capture.game_capture_target": fragment,
        }
    });
    fs::write(data.path().join("studio.json"), saved_json.to_string())
        .expect("the saved settings are written");

    let report = data.run(json!({"action": "status"})).ok();
    let preferences = &report["preferences"];
    assert_eq!(
        preferences["method"],
        json!("window"),
        "the saved route is used"
    );
    assert_eq!(report["method"], json!("window"), "the engine follows it");
    assert_eq!(
        preferences["cursor"],
        json!(true),
        "the saved cursor is used"
    );
    assert_eq!(
        preferences["fallback"],
        json!(false),
        "the saved fallback is used"
    );
    assert_eq!(
        preferences["follow"],
        json!(false),
        "the saved follow is used"
    );
    assert_eq!(
        preferences["poll_ms"],
        json!(66),
        "the saved interval is used"
    );
    assert_eq!(
        preferences["target"],
        json!(fragment),
        "the saved window is used"
    );

    let captured_out = data.path().join("from-saved-settings.png");
    let captured = data
        .run(json!({"action": "capture", "output": captured_out}))
        .ok();
    assert_eq!(captured["method"], json!("window"));
    let pic = read_picture(&captured_out);
    assert_carries_detail(&pic);

    // F1: Verify Studio recording honors saved game-capture settings on a bare
    // `game_capture` layer (`source_switch` with no explicit `id`).
    // First save a nonexistent target with fallback=false: Studio capture_start
    // must honor both overrides and refuse instead of silently falling back.
    fs::write(
        data.path().join("studio.json"),
        json!({
            "overrides": {
                "capture.game_capture_method": "window",
                "capture.game_capture_target": "missing-saved-studio-target",
                "capture.game_capture_fallback": false,
                "capture.game_capture_follow": false,
                "capture.game_capture_poll_ms": 50
            }
        })
        .to_string(),
    )
    .expect("write missing-target studio.json");
    {
        let server = Server::start(&data);
        server.handshake();
        let added = server.rpc(
            "tools/call",
            json!({
                "name": "source_switch",
                "arguments": {"kind": "game_capture"}
            }),
        );
        assert_eq!(
            added["isError"],
            json!(false),
            "source_switch adds game_capture layer: {added}"
        );
        let refused_start = server.rpc(
            "tools/call",
            json!({
                "name": "capture_start",
                "arguments": {"name": "saved-settings-refused"}
            }),
        );
        let refusal_text = if refused_start["isError"] == json!(true) {
            refused_start["content"][0]["text"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        } else {
            let refused_stop = server.rpc(
                "tools/call",
                json!({
                    "name": "capture_stop",
                    "arguments": {}
                }),
            );
            assert_eq!(
                refused_stop["isError"],
                json!(true),
                "Studio recording must honor saved target and fallback=false: start={refused_start} stop={refused_stop}"
            );
            refused_stop["content"][0]["text"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        };
        assert!(
            refusal_text.contains("missing-saved-studio-target"),
            "Studio refusal names the saved registry target: {refusal_text}"
        );
    }

    // Now point studio.json at the real live window with saved settings and
    // verify Studio recording starts, records frames, and stops cleanly.
    fs::write(data.path().join("studio.json"), saved_json.to_string())
        .expect("restore valid live-target studio.json");
    {
        let server = Server::start(&data);
        server.handshake();
        let started = server.rpc(
            "tools/call",
            json!({
                "name": "capture_start",
                "arguments": {"name": "saved-settings-live"}
            }),
        );
        assert_eq!(
            started["isError"],
            json!(false),
            "Studio recording with valid saved game-capture settings starts: {started}"
        );
        std::thread::sleep(Duration::from_millis(250));
        let stopped = server.rpc(
            "tools/call",
            json!({
                "name": "capture_stop",
                "arguments": {}
            }),
        );
        assert_eq!(
            stopped["isError"],
            json!(false),
            "Studio recording stops cleanly: {stopped}"
        );
    }

    // The registry enforces bounds on a saved value.
    fs::write(
        data.path().join("studio.json"),
        r#"{"overrides":{"capture.game_capture_poll_ms":0}}"#,
    )
    .expect("the out-of-range settings are written");
    let refused = data.run(json!({"action": "status"})).error();
    assert!(
        refused.contains("capture.game_capture_poll_ms") && refused.contains("larger than zero"),
        "the registry refuses the out-of-range value where it was written: {refused}"
    );
}

#[test]
fn the_request_surface_is_strict_about_actions_and_fields() {
    let data = Scratch::new("game-capture-strict");

    let unknown_action = data.run(json!({"action": "replay", "target": "x"})).error();
    assert!(
        unknown_action.contains("Unknown game_capture action"),
        "an undeclared action is refused: {unknown_action}"
    );

    let unknown_field = data
        .run(json!({"action": "status", "colour_space": "rec709"}))
        .error();
    assert!(
        unknown_field.contains("Unknown game_capture field"),
        "an undeclared field is refused: {unknown_field}"
    );

    let wrong_action = data
        .run(json!({"action": "status", "output": "x.png"}))
        .error();
    assert!(
        wrong_action.contains("Unknown game_capture field"),
        "a capture-only field is refused for the status action: {wrong_action}"
    );

    assert!(
        OPERATIONS.iter().any(|(name, _, _)| *name == OPERATION),
        "the operation is registered in the shared catalog"
    );
}

// ---------------------------------------------------------------------------
// The served surface
// ---------------------------------------------------------------------------

fn seed_settings(data: &Path) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Scratch) -> Self {
        seed_settings(data.path());
        let port = free_port();
        let mut child = data
            .command()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout
            .read_line(&mut line)
            .expect("the address line arrives");
        let address = line.trim().to_string();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "the server serves on loopback: {address:?}"
        );
        let key = fs::read_to_string(data.path().join("server.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server answers");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port, self.key, payload.len()
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request head is sent");
        stream
            .write_all(payload.as_bytes())
            .expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        let body = &raw[split + 4..];
        let value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(body).unwrap_or_else(|e| {
                panic!(
                    "the response parses: {e}: {}",
                    String::from_utf8_lossy(body)
                )
            })
        };
        (status, value)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, value) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "the {method} request is answered");
        value
            .get("result")
            .unwrap_or_else(|| panic!("the {method} request returns a result: {value}"))
            .clone()
    }

    fn handshake(&self) -> Value {
        self.rpc(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "clientInfo": { "name": "game-capture-e2e", "version": "1.0" },
                "capabilities": {},
            }),
        );
        let (status, _) = self.post(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }));
        assert_eq!(status, 202, "the initialized notification is accepted");
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, arguments: Value) -> Value {
        let result = self.rpc(
            "tools/call",
            json!({"name": OPERATION, "arguments": arguments}),
        );
        assert_eq!(result["isError"], false, "{OPERATION}: {result}");
        result
            .get("structuredContent")
            .expect("the operation payload is structured")
            .clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_served_surface_carries_the_game_capture_tool() {
    let data = Scratch::new("game-capture-served");
    let live = require_live_targets(&data);
    let server = Server::start(&data);
    let catalog = server.handshake();
    let tools = catalog["tools"].as_array().expect("the tools array");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!(OPERATION))
        .unwrap_or_else(|| panic!("the {OPERATION} tool is served"));

    let schema = &tool["inputSchema"];
    assert_eq!(
        schema["additionalProperties"],
        json!(false),
        "the tool is strict about the fields it declares"
    );
    let props = &schema["properties"];
    assert_eq!(
        props["action"]["enum"],
        json!(["list_targets", "status", "capture"]),
        "the tool declares every action the engine answers"
    );
    assert_eq!(
        props["method"]["enum"],
        json!(METHODS),
        "the tool declares every capture route"
    );
    for key in ["cursor", "fallback", "follow"] {
        assert_eq!(props[key]["type"], json!("boolean"), "{key} is a switch");
    }
    assert_eq!(props["poll_ms"]["type"], json!("integer"));
    assert_eq!(
        props["poll_ms"]["minimum"],
        json!(1),
        "the poll interval the tool advertises is the one the engine enforces"
    );
    for key in ["target", "output"] {
        assert_eq!(props[key]["type"], json!("string"));
        assert_eq!(
            props[key]["minLength"],
            json!(1),
            "{key} the tool advertises is the one the engine enforces"
        );
    }
    for key in ["width", "height"] {
        assert_eq!(props[key]["type"], json!("integer"));
        assert_eq!(
            props[key]["minimum"],
            json!(1),
            "{key} the tool advertises is the one the engine enforces"
        );
        assert_eq!(
            props[key]["maximum"],
            json!(disc_library::projector_limits::MAX_PICTURE_EDGE),
            "{key} the tool advertises carries the maximum picture edge bound"
        );
    }

    let listed = server.call(json!({"action": "list_targets"}));
    let targets = listed["targets"]
        .as_array()
        .expect("the served target list");
    assert_eq!(listed["count"], json!(targets.len()));
    assert_eq!(
        listed["targets"], live["targets"],
        "the served surface reports the same windows as the command line"
    );

    let status = server.call(json!({"action": "status"}));
    assert_eq!(
        status["available"],
        json!(true),
        "the served source follows a window"
    );
    let id = status["target"]["id"]
        .as_str()
        .expect("the window id")
        .to_owned();
    let expected_w = even_dim(status["target"]["width"].as_u64().expect("the width") as u32);
    let expected_h = even_dim(status["target"]["height"].as_u64().expect("the height") as u32);
    let output = data.path().join("served.png");
    let captured = server.call(json!({
        "action": "capture",
        "target": id,
        "output": output.to_str().expect("the output path"),
    }));
    assert_eq!(
        captured["target"]["id"],
        json!(id),
        "the served capture names the window it followed"
    );
    let picture = read_picture(&output);
    assert_eq!(
        picture.width, expected_w,
        "the served capture is the followed window"
    );
    assert_eq!(
        picture.height, expected_h,
        "the served capture is the followed window"
    );
    assert_carries_detail(&picture);

    // An undeclared field is refused before the operation runs, and the next
    // request still works, so one bad request does not poison the session.
    let refused = server.rpc(
        "tools/call",
        json!({"name": OPERATION, "arguments": {"action": "status", "colour_space": "rec709"}}),
    );
    assert_eq!(
        refused["isError"],
        json!(true),
        "an undeclared field is refused"
    );
    let message = refused["content"][0]["text"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    assert!(
        message.contains("Unknown"),
        "the refusal says what was refused: {message}"
    );

    // Oversized dimensions that would overflow u32 must fail explicitly on both
    // CLI and MCP without writing a truncated PNG, and must not poison the session.
    let overflow_cli_out = data.path().join("overflow-cli.png");
    let overflow_cli_err = data
        .run(json!({
            "action": "capture",
            "target": id,
            "width": 4_294_967_296u64,
            "height": 400,
            "output": overflow_cli_out.to_str().expect("the output path"),
        }))
        .error();
    assert!(
        overflow_cli_err.contains("width") && overflow_cli_err.contains("4294967296"),
        "oversized CLI width must return an explicit bounds error: {overflow_cli_err}"
    );
    assert!(
        !overflow_cli_out.exists(),
        "oversized CLI width must not write an output file"
    );

    let overflow_mcp_out = data.path().join("overflow-mcp.png");
    let overflow_mcp = server.rpc(
        "tools/call",
        json!({
            "name": OPERATION,
            "arguments": {
                "action": "capture",
                "target": id,
                "width": 4_294_967_296u64,
                "height": 400,
                "output": overflow_mcp_out.to_str().expect("the output path"),
            }
        }),
    );
    assert_eq!(
        overflow_mcp["isError"],
        json!(true),
        "oversized MCP width must be refused: {overflow_mcp}"
    );
    assert!(
        !overflow_mcp_out.exists(),
        "oversized MCP width must not write an output file"
    );

    #[cfg(target_os = "linux")]
    if let Some(fixture) = test_x11_fixture::shared_fixture() {
        let tmp_root = test_x11_fixture::x11_tmp_root();
        assert!(
            Path::new(&fixture.display).starts_with(&tmp_root),
            "X11 socket must live under TMPDIR ({}): {}",
            tmp_root.display(),
            fixture.display
        );
        assert!(
            fixture.lock_path.starts_with(&tmp_root) && fixture.lock_path.exists(),
            "X11 lock file must live under TMPDIR ({}): {}",
            tmp_root.display(),
            fixture.lock_path.display()
        );
        assert!(
            !Path::new(&format!("/tmp/.X11-unix/X{}", fixture.display_num)).exists(),
            "test fixture must not create a socket under /tmp"
        );
        assert!(
            !Path::new(&format!("/tmp/.X{}-lock", fixture.display_num)).exists(),
            "test fixture must not create a lock file under /tmp"
        );
    }

    server.call(json!({"action": "list_targets"}));
}
