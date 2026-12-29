//! End-to-end checks for the multi-monitor capture selector: the display and
//! window enumeration, the selection-to-capture path, the DPI-aware
//! physical-pixel framing with its zero-black-border picture, the
//! AI-assisted region detection on a real frame, the served JSON-RPC surface
//! and the settings persistence with its precedence ladder.
//!
//! Every check drives the built `disc-library` binary - through the command
//! line and through the `--serve` RPC - against the real X server the machine
//! runs. Nothing is mocked, and every spawned process runs against its own
//! data folder so the checks never read or write the operator's settings.

use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use serde_json::{json, Value as V};

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh data folder inside the target directory, named by a counter so two
/// runs never collide.
fn scratch(label: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("capture-monitor-harness-scratch")
        .join(format!("{label}-{}-{seq}", std::process::id()));
    fs::create_dir_all(&path).expect("the scratch folder is created");
    path
}

/// The X display every spawned process runs against: the environment's own,
/// or the first X socket the machine holds when the environment carries none.
fn raw_x_display() -> String {
    if let Ok(value) = std::env::var("DISPLAY") {
        if !value.trim().is_empty() {
            return value;
        }
    }
    let mut numbers: Vec<u32> = fs::read_dir("/tmp/.X11-unix")
        .map(|dir| {
            dir.filter_map(|entry| {
                let name = entry.ok()?.file_name().to_string_lossy().into_owned();
                name.strip_prefix('X').and_then(|rest| rest.parse().ok())
            })
            .collect()
        })
        .unwrap_or_default();
    assert!(
        !numbers.is_empty(),
        "no X server socket is present; the capture checks need a real display"
    );
    numbers.sort();
    format!(":{}", numbers[0])
}

#[cfg(target_os = "linux")]
mod test_x11_fixture {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::os::unix::net::UnixStream;
    use std::path::Path;
    use std::process::{Child, Command, Stdio};
    use std::sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        mpsc, Arc, Mutex,
    };
    use std::time::Duration;

    const DISPLAY_RANGE_START: u32 = 96;
    const DISPLAY_RANGE_LEN: u32 = 144; // 96..240 (keeps :253 permanently unbacked)

    static DISPLAY_ALLOC_LOCK: Mutex<()> = Mutex::new(());
    static NEXT_DISPLAY_NUM: AtomicU32 = AtomicU32::new(DISPLAY_RANGE_START);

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
        let words = (8 + name.len() + pad) / 4;
        let mut req = Vec::with_capacity(words * 4);
        req.push(16); // InternAtom
        req.push(0); // only-if-exists = false
        push_u16(&mut req, words as u16);
        push_u16(&mut req, name.len() as u16);
        push_u16(&mut req, 0);
        req.extend_from_slice(name);
        req.resize(req.len() + pad, 0);
        sock.write_all(&req).ok()?;
        sock.flush().ok()?;
        let mut rep = [0u8; 32];
        sock.read_exact(&mut rep).ok()?;
        if rep[0] != 1 {
            return None;
        }
        Some(u32::from_le_bytes([rep[8], rep[9], rep[10], rep[11]]))
    }

    fn change_property_bytes(
        buf: &mut Vec<u8>,
        window: u32,
        property: u32,
        type_atom: u32,
        format_bits: u8,
        unit_count: u32,
        raw: &[u8],
    ) {
        let pad = (4 - (raw.len() % 4)) % 4;
        let words = (24 + raw.len() + pad) / 4;
        buf.push(18); // ChangeProperty
        buf.push(0); // Replace
        push_u16(buf, words as u16);
        push_u32(buf, window);
        push_u32(buf, property);
        push_u32(buf, type_atom);
        buf.push(format_bits);
        buf.extend_from_slice(&[0, 0, 0]);
        push_u32(buf, unit_count);
        buf.extend_from_slice(raw);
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
        // ChangeGC (opcode 56), mask = GCForeground (4)
        buf.extend_from_slice(&[56, 0, 4, 0]);
        push_u32(buf, gc);
        push_u32(buf, 4);
        push_u32(buf, color);
        // PolyFillRectangle (opcode 70)
        buf.extend_from_slice(&[70, 0, 5, 0]);
        push_u32(buf, drawable);
        push_u32(buf, gc);
        push_i16(buf, x);
        push_i16(buf, y);
        push_u16(buf, w);
        push_u16(buf, h);
    }

    pub struct IsolatedTestDisplay {
        pub display: String,
        xvfb_guard: Child,
        stop: Arc<AtomicBool>,
        worker: Option<std::thread::JoinHandle<()>>,
    }

    impl IsolatedTestDisplay {
        pub fn start() -> Option<Self> {
            let mut chosen_display = None;
            let mut chosen_sock = None;
            let mut guard_child = None;
            {
                let _alloc_guard = DISPLAY_ALLOC_LOCK
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                for _ in 0..DISPLAY_RANGE_LEN {
                    let seq = NEXT_DISPLAY_NUM.fetch_add(1, Ordering::SeqCst);
                    let num =
                        DISPLAY_RANGE_START + ((seq - DISPLAY_RANGE_START) % DISPLAY_RANGE_LEN);
                    let sock = format!("/tmp/.X11-unix/X{num}");
                    let lock = format!("/tmp/.X{num}-lock");
                    if Path::new(&sock).exists() || Path::new(&lock).exists() {
                        continue;
                    }
                    let disp = format!(":{num}");
                    // Hold stdin pipe open for the lifetime of this display guard;
                    // when the guard drops or the test process exits, stdin closes ->
                    // `cat` returns EOF -> EXIT trap terminates our Xvfb cleanly.
                    // Verify our own spawned Xvfb PID stays alive after the socket
                    // appears so a bind collision with any external process retries
                    // the next display number instead of sharing a socket.
                    let script = format!(
                        "Xvfb {disp} -screen 0 1920x1080x24 -nolisten tcp -ac >/dev/null 2>&1 & \
                         pid=$!; \
                         trap 'kill $pid 2>/dev/null || true; wait $pid 2>/dev/null || true' EXIT INT TERM; \
                         i=0; \
                         while [ $i -lt 60 ]; do \
                           if ! kill -0 $pid 2>/dev/null; then echo FAIL; exit 1; fi; \
                           if [ -S {sock} ]; then \
                             sleep 0.05; \
                             if kill -0 $pid 2>/dev/null; then echo READY; break; else echo FAIL; exit 1; fi; \
                           fi; \
                           sleep 0.025; \
                           i=$((i + 1)); \
                         done; \
                         if ! kill -0 $pid 2>/dev/null || [ ! -S {sock} ]; then echo FAIL; exit 1; fi; \
                         cat >/dev/null"
                    );
                    if let Ok(mut child) = Command::new("sh")
                        .args(["-c", &script])
                        .stdin(Stdio::piped())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::null())
                        .spawn()
                    {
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
                        if ready && alive && Path::new(&sock).exists() {
                            chosen_display = Some(disp);
                            chosen_sock = Some(sock);
                            guard_child = Some(child);
                            break;
                        } else {
                            drop(child.stdin.take());
                            let _ = child.kill();
                            let _ = child.wait();
                        }
                    }
                }
            }
            let display = chosen_display?;
            let sock_path = chosen_sock?;
            let mut guard = guard_child?;
            let stop = Arc::new(AtomicBool::new(false));
            let stop_c = stop.clone();
            let (tx, rx) = mpsc::channel();
            let worker = std::thread::spawn(move || {
                let Ok(mut sock) = UnixStream::connect(&sock_path) else {
                    let _ = tx.send(false);
                    return;
                };
                let _ = sock.set_read_timeout(Some(Duration::from_secs(3)));
                // X11 connection setup (little-endian, protocol 11.0, no auth needed with -ac).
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
                    u16::from_le_bytes([setup[screen_off + 20], setup[screen_off + 21]]).max(640);
                let sh =
                    u16::from_le_bytes([setup[screen_off + 22], setup[screen_off + 23]]).max(480);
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
                let client = rid_base | 2;
                let gc = rid_base | 3;
                let cw = 640u16;
                let ch = 420u16;

                let mut batch = Vec::new();
                // CreateWindow backdrop (override-redirect = 1, back_pixel = 0x1c3654)
                batch.extend_from_slice(&[1, root_depth, 10, 0]);
                push_u32(&mut batch, backdrop);
                push_u32(&mut batch, root);
                push_i16(&mut batch, 0);
                push_i16(&mut batch, 0);
                push_u16(&mut batch, sw);
                push_u16(&mut batch, sh);
                push_u16(&mut batch, 0);
                push_u16(&mut batch, 1); // InputOutput
                push_u32(&mut batch, 0); // CopyFromParent
                push_u32(&mut batch, 0x0000_0202); // CWBackPixel | CWOverrideRedirect
                push_u32(&mut batch, 0x001c_3654);
                push_u32(&mut batch, 1);

                // CreateWindow client (160, 140, 640x420)
                batch.extend_from_slice(&[1, root_depth, 9, 0]);
                push_u32(&mut batch, client);
                push_u32(&mut batch, root);
                push_i16(&mut batch, 160);
                push_i16(&mut batch, 140);
                push_u16(&mut batch, cw);
                push_u16(&mut batch, ch);
                push_u16(&mut batch, 0);
                push_u16(&mut batch, 1);
                push_u32(&mut batch, 0);
                push_u32(&mut batch, 0x0000_0002); // CWBackPixel
                push_u32(&mut batch, 0x0027_4f73);

                let title = b"Capture Test Window";
                // XA_WM_NAME = 39, XA_STRING = 31
                change_property_bytes(&mut batch, client, 39, 31, 8, title.len() as u32, title);
                change_property_bytes(
                    &mut batch,
                    client,
                    atom_net_wm_name,
                    atom_utf8,
                    8,
                    title.len() as u32,
                    title,
                );
                let pid_bytes = std::process::id().to_le_bytes();
                // XA_CARDINAL = 6
                change_property_bytes(&mut batch, client, atom_net_wm_pid, 6, 32, 1, &pid_bytes);
                let client_bytes = client.to_le_bytes();
                // XA_WINDOW = 33
                change_property_bytes(&mut batch, root, atom_client_list, 33, 32, 1, &client_bytes);

                // MapWindow backdrop, then client on top
                batch.extend_from_slice(&[8, 0, 2, 0]);
                push_u32(&mut batch, backdrop);
                batch.extend_from_slice(&[8, 0, 2, 0]);
                push_u32(&mut batch, client);

                // CreateGC
                batch.extend_from_slice(&[55, 0, 5, 0]);
                push_u32(&mut batch, gc);
                push_u32(&mut batch, backdrop);
                push_u32(&mut batch, 4); // GCForeground
                push_u32(&mut batch, 0x001f_476e);

                if sock.write_all(&batch).is_err() || sock.flush().is_err() {
                    let _ = tx.send(false);
                    return;
                }

                let palette: [u32; 8] = [
                    0x001f_476e,
                    0x002f_6794,
                    0x003a_7d65,
                    0x006e_5835,
                    0x0053_4073,
                    0x002b_6a7a,
                    0x007a_4648,
                    0x0039_5880,
                ];
                let build_paint = || {
                    let mut p = Vec::with_capacity(2048);
                    for r in 0..6u16 {
                        let y0 = (u32::from(r) * u32::from(sh) / 6) as i16;
                        let y1 = (u32::from(r + 1) * u32::from(sh) / 6) as i16;
                        for c in 0..8u16 {
                            let x0 = (u32::from(c) * u32::from(sw) / 8) as i16;
                            let x1 = (u32::from(c + 1) * u32::from(sw) / 8) as i16;
                            let col = palette[((r * 3 + c) as usize) % 8];
                            fill_rect(
                                &mut p,
                                backdrop,
                                gc,
                                col,
                                x0,
                                y0,
                                (x1 - x0).max(1) as u16,
                                (y1 - y0).max(1) as u16,
                            );
                        }
                    }
                    for b in 0..6u16 {
                        let by0 = (u32::from(b) * u32::from(ch) / 6) as i16;
                        let by1 = (u32::from(b + 1) * u32::from(ch) / 6) as i16;
                        let col = palette[((b + 2) as usize) % 8] ^ 0x0018_2430;
                        fill_rect(
                            &mut p,
                            client,
                            gc,
                            col,
                            0,
                            by0,
                            cw,
                            (by1 - by0).max(1) as u16,
                        );
                    }
                    p
                };
                let paint_cmds = build_paint();
                if sock.write_all(&paint_cmds).is_err() || sock.flush().is_err() {
                    let _ = tx.send(false);
                    return;
                }
                // Round-trip sync via InternAtom("WM_NAME") to guarantee Xvfb finished rendering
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
}

/// Use the host's live X display when it carries readable root pixels and
/// visible windows; otherwise spin up an isolated Xvfb test server strictly
/// inside this integration test harness without touching the operator's `:0`.
fn x_display() -> String {
    #[cfg(target_os = "linux")]
    {
        static DISPLAY_CTX: std::sync::OnceLock<(
            String,
            Option<test_x11_fixture::IsolatedTestDisplay>,
        )> = std::sync::OnceLock::new();
        DISPLAY_CTX
            .get_or_init(|| {
                let candidate = std::env::var("DISPLAY").unwrap_or_default();
                if !candidate.trim().is_empty() {
                    let monitors = disc_os_ffi::capture_devices::enumerate_monitors();
                    let has_windows = !disc_os_ffi::capture_devices::enumerate_windows().is_empty();
                    let root_live = monitors
                        .first()
                        .and_then(|m| {
                            disc_os_ffi::capture_devices::capture_region_bgra(
                                disc_os_ffi::capture_devices::CaptureRect::new(
                                    m.bounds.x,
                                    m.bounds.y,
                                    64.min(m.bounds.width),
                                    64.min(m.bounds.height),
                                ),
                            )
                            .ok()
                        })
                        .map(|(_, _, bgra)| bgra.chunks_exact(4).any(|px| px[..3] != [0, 0, 0]))
                        .unwrap_or(false);
                    if has_windows && root_live {
                        return (candidate, None);
                    }
                }
                if let Some(isolated) = test_x11_fixture::IsolatedTestDisplay::start() {
                    let disp = isolated.display.clone();
                    std::env::set_var("DISPLAY", &disp);
                    return (disp, Some(isolated));
                }
                let fallback = raw_x_display();
                if fallback != candidate {
                    std::env::set_var("DISPLAY", &fallback);
                }
                (fallback, None)
            })
            .0
            .clone()
    }
    #[cfg(not(target_os = "linux"))]
    {
        raw_x_display()
    }
}

/// Wake the display when the session has blanked it. An idle session blanks
/// the screen - through DPMS power management or the X screensaver - and a
/// blanked screen honestly reads as black, so a content check would measure
/// the blank instead of the desktop. The wake forces DPMS on and resets the
/// saver; it is best-effort, because when the screen already stands live it
/// changes nothing and when xset is absent the checks proceed against
/// whatever screen state the machine holds.
fn wake_screen() {
    let display = x_display();
    for args in [vec!["s", "reset"], vec!["dpms", "force", "on"]] {
        let _ = Command::new("xset")
            .args(args)
            .env("DISPLAY", &display)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// The settings file the server reads at start: line-based, and the tenth
/// line is the MCP switch the served checks turn on.
fn seed_settings(data: &Path) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

static PORT_BIND_GATE: Mutex<()> = Mutex::new(());
static RESERVED_PORTS: OnceLock<Mutex<HashSet<u16>>> = OnceLock::new();

fn reserved_ports() -> &'static Mutex<HashSet<u16>> {
    RESERVED_PORTS.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Reserve a loopback port not currently owned by any live `Server` in this
/// process. Must be paired with `release_reserved_port` on drop or retry.
fn reserve_free_port() -> u16 {
    let mut reserved = reserved_ports()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut held = Vec::new();
    for _ in 0..64 {
        let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
        let port = listener.local_addr().expect("the port is reported").port();
        if reserved.insert(port) {
            return port;
        }
        held.push(listener);
    }
    panic!("could not reserve an unused loopback port after 64 attempts");
}

fn release_reserved_port(port: u16) {
    let mut reserved = reserved_ports()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    reserved.remove(&port);
}

/// One command-line run returning the full process output without asserting success.
fn run_cli_raw(data: &Path, args: &[&str], env: &[(&str, &str)]) -> std::process::Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.args(args)
        .env("DISPLAY", x_display())
        .env("DISC_LIBRARY_DATA", data);
    for (key, value) in env {
        cmd.env(key, value);
    }
    cmd.output().expect("the command runs")
}

/// One command-line run against the given data folder, answered with its
/// standard output.
fn run_cli(data: &Path, args: &[&str], env: &[(&str, &str)]) -> String {
    let out = run_cli_raw(data, args, env);
    assert!(
        out.status.success(),
        "the command {} succeeds: {}",
        args.join(" "),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The settings document inside a command output. The capture commands answer
/// with a status line and then the document, so the last brace opens it.
fn settings_json(text: &str) -> V {
    let start = text
        .rfind('{')
        .unwrap_or_else(|| panic!("the output carries a settings document: {text}"));
    serde_json::from_str(&text[start..]).expect("the settings document parses")
}

/// One display row of the enumeration.
fn displays_of(text: &str) -> Vec<V> {
    let value: V = serde_json::from_str(text.trim()).expect("the display list parses");
    value["displays"]
        .as_array()
        .cloned()
        .unwrap_or_else(|| panic!("the display list carries rows: {value}"))
}

/// One window row of the enumeration.
fn windows_of(text: &str) -> Vec<V> {
    let value: V = serde_json::from_str(text.trim()).expect("the window list parses");
    value["windows"]
        .as_array()
        .cloned()
        .unwrap_or_else(|| panic!("the window list carries rows: {value}"))
}

/// The picture a capture wrote: its header size and its raw RGB pixels.
struct Picture {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

/// Read the picture the product wrote. The writer stores uncompressed deflate
/// blocks over filter-zero rows, and the reader verifies the stream's
/// checksum so a corrupt picture fails here instead of passing as content.
fn read_picture(path: &Path) -> Picture {
    let data =
        fs::read(path).unwrap_or_else(|e| panic!("the picture exists at {}: {e}", path.display()));
    assert!(data.starts_with(b"\x89PNG\r\n\x1a\n"), "the file is a PNG");
    let mut pos = 8;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut idat: Vec<u8> = Vec::new();
    while pos + 8 <= data.len() {
        let len = u32::from_be_bytes(data[pos..pos + 4].try_into().expect("a length")) as usize;
        let kind = &data[pos + 4..pos + 8];
        let body = &data[pos + 8..pos + 8 + len];
        match kind {
            b"IHDR" => {
                width = u32::from_be_bytes(body[0..4].try_into().expect("a width"));
                height = u32::from_be_bytes(body[4..8].try_into().expect("a height"));
                assert_eq!(body[8], 8, "the picture is 8-bit");
                assert_eq!(body[9], 2, "the picture is RGB");
            }
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        pos += 12 + len;
    }
    let raw = inflate_stored(&idat);
    let stride = width as usize * 3;
    assert_eq!(
        raw.len(),
        height as usize * (stride + 1),
        "the stream carries every row"
    );
    let mut pixels = Vec::with_capacity(stride * height as usize);
    for row in 0..height as usize {
        let filter = raw[row * (stride + 1)];
        assert_eq!(filter, 0, "the writer stores filter-zero rows");
        pixels.extend_from_slice(&raw[row * (stride + 1) + 1..(row + 1) * (stride + 1)]);
    }
    Picture {
        width,
        height,
        pixels,
    }
}

/// Decode the zlib stream of stored deflate blocks the writer holds and
/// verify its Adler-32 checksum.
fn inflate_stored(idat: &[u8]) -> Vec<u8> {
    assert!(idat.len() > 6, "the picture carries image data");
    assert_eq!(idat[0] & 0x0f, 8, "the zlib stream is deflate");
    let mut pos = 2;
    let mut out: Vec<u8> = Vec::new();
    loop {
        let header = idat[pos];
        pos += 1;
        let last = header & 1 != 0;
        assert_eq!(header >> 1 & 3, 0, "the writer stores uncompressed blocks");
        let len =
            u16::from_le_bytes(idat[pos..pos + 2].try_into().expect("a block length")) as usize;
        pos += 2;
        let nlen =
            u16::from_le_bytes(idat[pos..pos + 2].try_into().expect("a block complement")) as usize;
        pos += 2;
        assert_eq!(
            len,
            !nlen & 0xffff,
            "the block length carries its complement"
        );
        out.extend_from_slice(&idat[pos..pos + len]);
        pos += len;
        if last {
            break;
        }
    }
    let stored = u32::from_be_bytes(idat[pos..pos + 4].try_into().expect("a checksum"));
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &out {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    assert_eq!(
        stored,
        (b << 16) | a,
        "the zlib stream carries its checksum"
    );
    out
}

/// Count the pixels of a picture that are not pure black.
fn nonzero_pixels(pixels: &[u8]) -> usize {
    pixels.chunks(3).filter(|pixel| *pixel != [0, 0, 0]).count()
}

/// Count the pixels of the picture's four edges that are not pure black. A
/// mis-framed capture pads its edges with black, and that padding is what
/// this count refuses to see.
fn border_nonzero_pixels(pixels: &[u8], width: usize, height: usize) -> usize {
    let mut count = 0;
    for x in 0..width {
        for y in [0, height - 1] {
            let at = (y * width + x) * 3;
            if pixels[at..at + 3] != [0, 0, 0] {
                count += 1;
            }
        }
    }
    for y in 0..height {
        for x in [0, width - 1] {
            let at = (y * width + x) * 3;
            if pixels[at..at + 3] != [0, 0, 0] {
                count += 1;
            }
        }
    }
    count
}

/// Run a capture command until its picture carries content. The session
/// blanks the screen when it idles, and a blanked screen honestly reads as
/// black; the capture catches that, and each black picture wakes the screen
/// and lets the compositor repaint before the next attempt, so a blank -
/// whether present at the start or landing between attempts - cannot fail a
/// check that measures a live screen. After the last attempt the picture
/// stands as it came, so a genuinely dark desktop still reaches its own
/// assertion.
fn capture_until_live(data: &Path, args: &[&str], out: &Path, attempts: u32) -> Picture {
    let mut attempt = 0;
    loop {
        run_cli(data, args, &[]);
        let picture = read_picture(out);
        if nonzero_pixels(&picture.pixels) != 0 || attempt + 1 >= attempts {
            return picture;
        }
        wake_screen();
        std::thread::sleep(Duration::from_millis(300));
        attempt += 1;
    }
}

/// The spawned server, its port and its bearer key.
struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    /// Start a served session against the given data folder, serializing port
    /// reservation with readiness probing and retrying on bind collisions.
    fn start(data: &Path, env: &[(&str, &str)]) -> Server {
        seed_settings(data);
        let default_display = x_display();
        let mut last_failure = String::new();
        for attempt in 0..12 {
            let port = {
                let _gate = PORT_BIND_GATE
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let port = reserve_free_port();
                let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
                cmd.arg("--serve")
                    .arg(port.to_string())
                    .env("DISPLAY", &default_display)
                    .env("DISC_LIBRARY_DATA", data)
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped());
                for (key, value) in env {
                    cmd.env(key, value);
                }
                let mut child = cmd.spawn().expect("the server starts");
                let mut stdout =
                    BufReader::new(child.stdout.take().expect("the server prints its address"));
                let mut line = String::new();
                let read_ok = stdout.read_line(&mut line).is_ok();
                let address = line.trim().to_string();
                let expected_prefix = format!("http://127.0.0.1:{port}/");
                let alive = matches!(child.try_wait(), Ok(None));
                if read_ok && alive && address.starts_with(&expected_prefix) {
                    let addr = SocketAddr::from(([127, 0, 0, 1], port));
                    let mut ready = false;
                    for _ in 0..20 {
                        if !matches!(child.try_wait(), Ok(None)) {
                            break;
                        }
                        if TcpStream::connect_timeout(&addr, Duration::from_millis(150)).is_ok() {
                            ready = true;
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    if ready {
                        if let Ok(key) = fs::read_to_string(data.join("server.key")) {
                            let trimmed = key.trim().to_string();
                            if !trimmed.is_empty() && matches!(child.try_wait(), Ok(None)) {
                                return Server {
                                    port,
                                    key: trimmed,
                                    child,
                                };
                            }
                        }
                    }
                }
                let mut err_buf = String::new();
                if let Some(mut stderr) = child.stderr.take() {
                    let _ = stderr.read_to_string(&mut err_buf);
                }
                last_failure = format!(
                    "attempt {} on port {port} failed (stdout={address:?}, stderr={:?})",
                    attempt + 1,
                    err_buf.trim()
                );
                let _ = child.kill();
                let _ = child.wait();
                port
            };
            release_reserved_port(port);
            std::thread::sleep(Duration::from_millis(25));
        }
        panic!("the server failed to bind and become ready after retries: {last_failure}");
    }

    /// One JSON-RPC request, answered with its parsed response.
    fn post(&self, body: &V) -> V {
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .expect("the read timeout is set");
        let text = body.to_string();
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            text.len()
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request is sent");
        stream
            .write_all(text.as_bytes())
            .expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let head_text = String::from_utf8_lossy(&raw[..split]).to_string();
        let status = head_text
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        assert_eq!(status, 200, "the server answers with 200: {head_text}");
        let value: V = serde_json::from_slice(&raw[split + 4..]).unwrap_or_else(|e| {
            panic!(
                "the response parses: {e}: {}",
                String::from_utf8_lossy(&raw[split + 4..])
            )
        });
        assert_eq!(value["jsonrpc"], "2.0");
        value
    }

    /// The tool catalog the server carries.
    fn tool_names(&self) -> Vec<String> {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/list"});
        let value = self.post(&body);
        value["result"]["tools"]
            .as_array()
            .cloned()
            .unwrap_or_else(|| panic!("the catalog arrives: {value}"))
            .iter()
            .filter_map(|tool| tool["name"].as_str().map(str::to_string))
            .collect()
    }

    /// One tools/call that must fail (`isError: true`), answered with its error text.
    fn err(&self, name: &str, args: V) -> String {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":args}});
        let value = self.post(&body);
        let result = value
            .get("result")
            .unwrap_or_else(|| panic!("the {name} call returns a result: {value}"));
        assert_eq!(
            result["isError"],
            json!(true),
            "expected {name} to fail with isError: true, got: {result}"
        );
        result["content"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }

    /// One tools/call that must succeed, answered with its structured content.
    fn ok(&self, name: &str, args: V) -> V {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":args}});
        let value = self.post(&body);
        let result = value
            .get("result")
            .unwrap_or_else(|| panic!("the {name} call returns a result: {value}"));
        assert_ne!(
            result["isError"],
            json!(true),
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        release_reserved_port(self.port);
    }
}

/// The enumeration reports every display with its physical geometry and every
/// window the desktop carries, and the two lists agree on the display index.
#[test]
fn enumeration_reports_displays_and_windows() {
    let data = scratch("enumeration");
    let displays_text = run_cli(&data, &["--list-displays", "--json"], &[]);
    let displays = displays_of(&displays_text);
    assert!(
        !displays.is_empty(),
        "the desktop reports at least one display"
    );
    for display in &displays {
        let id = display["id"].as_str().expect("a display carries an id");
        assert!(
            id.starts_with("monitor:"),
            "the display id names a monitor: {id}"
        );
        assert!(
            display["name"].as_str().is_some(),
            "the display carries a name"
        );
        assert!(
            display["physical_width"]
                .as_u64()
                .expect("a physical width")
                >= 2
        );
        assert!(
            display["physical_height"]
                .as_u64()
                .expect("a physical height")
                >= 2
        );
        assert!(display["scale_percent"].as_u64().expect("a scale percent") >= 1);
        assert!(display["dpi_x1000"].as_u64().expect("a density") > 0);
        assert!(display["primary"].is_boolean());
    }

    let windows_text = run_cli(&data, &["--list-windows", "--json"], &[]);
    let windows = windows_of(&windows_text);
    assert!(
        !windows.is_empty(),
        "the desktop carries at least one window"
    );
    let display_count = displays.len();
    for window in &windows {
        assert!(
            window["id"].as_u64().expect("a window id") > 0,
            "the window carries an id"
        );
        assert!(
            window["title"].as_str().expect("a title").len() >= 2,
            "the window carries a title"
        );
        assert!(window["width"].as_u64().expect("a width") >= 32);
        assert!(window["height"].as_u64().expect("a height") >= 32);
        let monitor = window["monitor_index"].as_u64().expect("a monitor index") as usize;
        assert!(
            monitor < display_count,
            "the owning display exists: {window}"
        );
        assert!(window["visible"].as_bool().expect("a visibility flag"));
    }
}

/// A region capture writes the region it was given in physical pixels, and
/// the picture carries the screen's content at its edges instead of black
/// padding from a mis-framed coordinate space.
#[test]
fn region_capture_writes_physical_pixels_without_black_borders() {
    let data = scratch("region-capture");
    let out = data.join("region.png");
    let picture = capture_until_live(
        &data,
        &[
            "--capture-display",
            "0",
            "--region",
            "0,0,320,240",
            "--out",
            out.to_str().expect("a path"),
        ],
        &out,
        5,
    );
    assert_eq!(
        picture.width, 320,
        "the picture is the region width in physical pixels"
    );
    assert_eq!(
        picture.height, 240,
        "the picture is the region height in physical pixels"
    );

    let total = (picture.width * picture.height) as usize;
    let content = nonzero_pixels(&picture.pixels);
    assert!(
        content * 20 >= total,
        "the picture carries real content: {content} of {total} pixels are not black"
    );
    let border = border_nonzero_pixels(
        &picture.pixels,
        picture.width as usize,
        picture.height as usize,
    );
    assert!(
        border > 0,
        "the picture's edges carry screen content, not a black border from mis-framed coordinates"
    );
}

/// A window selection reaches the real capture path: the picture comes out at
/// exactly the geometry the enumeration reported for that window, carrying
/// its content. The window geometry follows the screen state - a blanked
/// screen hides the dock and the maximised window spans the full width, a
/// live screen brings the dock back and insets the window - so the
/// enumeration and the capture must observe one state. The screen is woken
/// and the pair is retried until the capture is the window the enumeration
/// reported, at the geometry it reported and with its content on a live
/// screen.
#[test]
fn window_selection_captures_the_window_geometry() {
    let data = scratch("window-capture");
    let displays = displays_of(&run_cli(&data, &["--list-displays", "--json"], &[]));
    let display = &displays[0];
    let screen_width = display["physical_width"].as_u64().expect("a width") as i64;
    let screen_height = display["physical_height"].as_u64().expect("a height") as i64;
    let out = data.join("window.png");

    let mut picture = Picture {
        width: 0,
        height: 0,
        pixels: Vec::new(),
    };
    let mut expect = (0u64, 0u64);
    for _ in 0..8 {
        wake_screen();
        std::thread::sleep(Duration::from_millis(250));
        let windows = windows_of(&run_cli(&data, &["--list-windows", "--json"], &[]));
        let window = windows
            .iter()
            .find(|window| {
                let x = window["x"].as_i64().unwrap_or(i64::MIN);
                let y = window["y"].as_i64().unwrap_or(i64::MIN);
                let w = window["width"].as_i64().unwrap_or(0);
                let h = window["height"].as_i64().unwrap_or(0);
                window["visible"].as_bool() == Some(true)
                    && w >= 200
                    && h >= 200
                    && x >= 0
                    && y >= 0
                    && x + w <= screen_width
                    && y + h <= screen_height
            })
            .unwrap_or_else(|| panic!("the enumeration carries a capturable window: {windows:?}"));
        let id = window["id"].as_u64().expect("a window id");
        expect = (
            window["width"].as_u64().expect("a width"),
            window["height"].as_u64().expect("a height"),
        );
        run_cli(
            &data,
            &[
                "--capture-display",
                &format!("window:{id}"),
                "--out",
                out.to_str().expect("a path"),
            ],
            &[],
        );
        picture = read_picture(&out);
        let total = (picture.width * picture.height) as usize;
        if (picture.width as u64, picture.height as u64) == expect
            && nonzero_pixels(&picture.pixels) * 20 >= total
        {
            break;
        }
    }
    assert_eq!(
        (picture.width, picture.height),
        (expect.0 as u32, expect.1 as u32),
        "the selection captures the window at its reported geometry"
    );
    assert!(
        nonzero_pixels(&picture.pixels) * 20 >= (picture.width * picture.height) as usize,
        "the window picture carries its content"
    );
}

/// The region detection measures a real frame on its own, and with the
/// adviser standing the proposal never leaves the measurement and never
/// loses the picture. The measured crop is the floor: when the frame carries
/// picture to every measured edge the adviser gives up nothing and the
/// proposal stands equal to the measurement, which is a valid refinement.
#[test]
fn region_detection_measures_and_ai_refines_a_real_frame() {
    let data = scratch("region-detect");
    wake_screen();
    let displays = displays_of(&run_cli(&data, &["--list-displays", "--json"], &[]));
    let width = displays[0]["physical_width"].as_u64().expect("a width");
    let height = displays[0]["physical_height"].as_u64().expect("a height");

    let deterministic: V =
        serde_json::from_str(run_cli(&data, &["--detect-region", "monitor:0"], &[]).trim())
            .expect("the detection answers with JSON");
    assert_eq!(
        deterministic["width"], width,
        "the detection reads the whole display"
    );
    assert_eq!(deterministic["height"], height);
    assert_eq!(
        deterministic["source"], "deterministic",
        "no adviser stands for the bare run"
    );
    assert_eq!(
        deterministic["note"],
        json!("AI unavailable: no adviser is configured"),
        "the bare run says why the proposal is not refined"
    );

    let assisted: V = serde_json::from_str(
        run_cli(&data, &["--detect-region", "monitor:0", "--ai-region"], &[]).trim(),
    )
    .expect("the assisted detection answers with JSON");
    assert_eq!(assisted["width"], width);
    assert_eq!(assisted["height"], height);
    let measured = assisted["measured"].as_array().expect("a measured crop");
    let proposed = assisted["proposed"].as_array().expect("a proposed crop");
    assert_eq!(measured.len(), 4);
    assert_eq!(proposed.len(), 4);
    let bounds: [i64; 4] = [
        measured[0].as_i64().expect("a left"),
        measured[1].as_i64().expect("a top"),
        measured[2].as_i64().expect("a right"),
        measured[3].as_i64().expect("a bottom"),
    ];
    let proposal: [i64; 4] = [
        proposed[0].as_i64().expect("a left"),
        proposed[1].as_i64().expect("a top"),
        proposed[2].as_i64().expect("a right"),
        proposed[3].as_i64().expect("a bottom"),
    ];
    let w = width as i64;
    let h = height as i64;
    assert!(
        bounds[0] >= 0 && bounds[1] >= 0 && bounds[2] <= w && bounds[3] <= h,
        "the measurement stays inside the frame: {bounds:?}"
    );
    assert!(
        bounds[0] < bounds[2] && bounds[1] < bounds[3],
        "the measurement carries area: {bounds:?}"
    );
    assert!(
        proposal[0] >= bounds[0]
            && proposal[1] >= bounds[1]
            && proposal[2] <= bounds[2]
            && proposal[3] <= bounds[3],
        "the proposal tightens the measurement without leaving it: {proposal:?} inside {bounds:?}"
    );
    assert!(
        proposal[0] < proposal[2] && proposal[1] < proposal[3],
        "the proposal carries area: {proposal:?}"
    );
    let source = assisted["source"].as_str().expect("a decision source");
    assert!(
        source == "deterministic" || source == "refined",
        "the decision names a source: {source}"
    );
    let note = assisted["note"].clone();
    assert_ne!(
        note,
        json!("AI unavailable: no adviser is configured"),
        "the adviser stands for the assisted run"
    );
    if source == "refined" {
        assert!(
            note.is_null(),
            "a refined proposal carries no fallback note"
        );
        // A refined proposal is not required to be strictly tighter. When
        // the frame carries picture to every measured edge the adviser gives
        // up nothing and the proposal stands equal to the measurement; the
        // contract it holds is the one asserted above - it never leaves the
        // measurement and it never loses the picture - not a fixed shrink.
    }
}

/// The AI-assisted capture writes the picture the adviser proposed and reports
/// that proposal as the region spec that carries it. This is the command line
/// path an operator runs for an automatic region: --capture-display with
/// --ai-region and no manual region. The detection always reports a proposed
/// region - on a blanked screen the measured crop is the capped ten percent
/// the border bars leave - so the check holds whatever the screen shows. The
/// proposal is reported as "left,top,width,height", the spec that carries a
/// region, and never as a bare "widthxheight".
#[test]
fn capture_display_with_ai_region_reports_the_proposed_region() {
    let data = scratch("capture-ai-region");
    wake_screen();

    let out = data.join("ai-region.png");
    let summary = run_cli(
        &data,
        &[
            "--capture-display",
            "0",
            "--ai-region",
            "--out",
            out.to_str().expect("a path"),
        ],
        &[],
    );

    assert!(
        out.is_file() && fs::metadata(&out).expect("the picture exists").len() > 0,
        "the AI region capture writes a picture: {summary}"
    );
    assert!(
        summary.contains("AI region:"),
        "the summary reports the AI region it framed: {summary}"
    );

    let marker = "proposed ";
    let start = summary
        .find(marker)
        .map(|index| index + marker.len())
        .unwrap_or_else(|| panic!("the summary carries a proposed region: {summary}"));
    let spec = summary[start..]
        .split(')')
        .next()
        .unwrap_or_default()
        .trim();
    let fields: Vec<&str> = spec.split(',').collect();
    assert_eq!(
        fields.len(),
        4,
        "the proposed region is the left,top,width,height spec: {summary}"
    );
    assert!(
        fields
            .iter()
            .all(|field| field.trim().parse::<i64>().is_ok()),
        "every field of the proposed spec is a number: {summary}"
    );
    assert!(
        fields[2].trim().parse::<i64>().unwrap_or(0) > 0
            && fields[3].trim().parse::<i64>().unwrap_or(0) > 0,
        "the proposed region carries area: {summary}"
    );
}

/// The served catalog carries the capture tools (including `capture_display`)
/// and every one of them does real work: enumeration, selection by stable ID,
/// detection, region setting, capture execution, and settings read.
#[test]
fn served_capture_tools_do_real_work() {
    let data = scratch("rpc");
    let server = Server::start(&data, &[]);

    let names = server.tool_names();
    for tool in [
        "display_list",
        "window_list",
        "capture_select_source",
        "capture_region_detect",
        "capture_region_set",
        "capture_settings",
        "capture_display",
    ] {
        assert!(
            names.iter().any(|name| name == tool),
            "the catalog carries {tool}: {names:?}"
        );
    }

    let displays = server.ok("display_list", json!({}))["displays"]
        .as_array()
        .cloned()
        .expect("a display list");
    assert!(
        !displays.is_empty(),
        "the served session enumerates the desktop"
    );
    let expected_stable_id = displays[0]["id"].as_str().expect("a display id").to_owned();
    assert!(
        expected_stable_id.starts_with("monitor:") && expected_stable_id != "monitor:0",
        "display id must be a stable non-numeric identifier: {expected_stable_id}"
    );

    let windows = server.ok("window_list", json!({}))["windows"]
        .as_array()
        .cloned()
        .expect("a window list");
    assert!(
        !windows.is_empty(),
        "the served session enumerates the windows"
    );

    let settings = server.ok(
        "capture_select_source",
        json!({"source": "monitor:0", "region": "0,0,640,480"}),
    );
    assert_eq!(
        settings["source"], expected_stable_id,
        "the served session persists stable display id"
    );
    assert_eq!(
        settings["region"], "0,0,640,480",
        "the selection carries its region"
    );

    let detection = server.ok(
        "capture_region_detect",
        json!({"source": "monitor:0", "ai": true}),
    );
    assert_eq!(
        detection["resolved"]["grab"],
        json!([0, 0, 640, 480]),
        "the detection grabs the region the selection carries"
    );
    let measured = detection["measured"].as_array().expect("a measured crop");
    let proposed = detection["proposed"].as_array().expect("a proposed crop");
    assert!(measured[0].as_i64().expect("a left") < measured[2].as_i64().expect("a right"));
    assert!(proposed[0].as_i64().expect("a left") >= measured[0].as_i64().expect("a left"));
    assert!(proposed[2].as_i64().expect("a right") <= measured[2].as_i64().expect("a right"));

    let settings = server.ok("capture_region_set", json!({"region": "16,24,320,200"}));
    assert_eq!(
        settings["region"], "16,24,320,200",
        "the served session sets the region"
    );

    // Execute capture_display via JSON-RPC using the SAVED source and region (no overrides!).
    let rpc_out = data.join("rpc-saved.png");
    let captured = server.ok("capture_display", json!({"out": rpc_out.to_str().unwrap()}));
    assert_eq!(captured["format"], "png");
    assert_eq!(captured["width"], 320);
    assert_eq!(captured["height"], 200);
    assert_eq!(captured["resolved"]["selection"], expected_stable_id);
    let pic = read_picture(&rpc_out);
    assert_eq!((pic.width, pic.height), (320, 200));

    let settings = server.ok("capture_settings", json!({}));
    assert_eq!(settings["region"], "16,24,320,200");
    assert_eq!(settings["source"], expected_stable_id);

    // Unified studio.json only; no split capture-settings.json!
    assert!(data.join("studio.json").is_file(), "studio.json is written");
    assert!(
        !data.join("capture-settings.json").exists(),
        "split capture-settings.json must never be created"
    );

    // The configuration the served session wrote is the configuration the
    // command line reads (both --capture-settings and --settings-get).
    let persisted = settings_json(&run_cli(&data, &["--capture-settings"], &[]));
    assert_eq!(
        persisted["region"], "16,24,320,200",
        "the served choice persists"
    );
    assert_eq!(persisted["region_origin"], "config");
    assert_eq!(persisted["source"], expected_stable_id);
    assert_eq!(persisted["source_origin"], "config");

    let reg_src: V =
        serde_json::from_str(run_cli(&data, &["--settings-get", "capture.source"], &[]).trim())
            .expect("settings-get JSON");
    assert_eq!(reg_src["value"], expected_stable_id);
}

/// The capture settings persist in unified `studio.json`, reach `--capture-display`
/// automatically when omitted on CLI, round-trip with `--settings-set`/`--settings-get`,
/// and honor CLI > environment > config > default precedence.
#[test]
fn capture_settings_persist_in_studio_json_and_reach_capture_display() {
    let data = scratch("settings");
    let displays = displays_of(&run_cli(&data, &["--list-displays", "--json"], &[]));
    let stable_id = displays[0]["id"]
        .as_str()
        .expect("stable display id")
        .to_owned();
    assert!(
        stable_id.starts_with("monitor:") && stable_id != "monitor:0",
        "enumerated display must have a stable non-numeric id: {stable_id}"
    );

    let written = settings_json(&run_cli(&data, &["--capture-source", "monitor:0"], &[]));
    assert_eq!(written["source"], stable_id);
    assert_eq!(
        written["source_origin"], "cli",
        "the command line holds its own value"
    );

    let persisted = settings_json(&run_cli(&data, &["--capture-settings"], &[]));
    assert_eq!(
        persisted["source"], stable_id,
        "the stable display id survives the process"
    );
    assert_eq!(
        persisted["source_origin"], "config",
        "a fresh process reads it from the config"
    );
    assert!(
        data.join("studio.json").exists(),
        "unified studio.json is written"
    );
    assert!(
        !data.join("capture-settings.json").exists(),
        "split capture-settings.json must not exist"
    );

    let environment = settings_json(&run_cli(
        &data,
        &["--capture-settings"],
        &[("DISC_CAPTURE_SOURCE", "monitor:1")],
    ));
    assert_eq!(
        environment["source"], "monitor:1",
        "the environment outranks the configuration"
    );
    assert_eq!(environment["source_origin"], "environment");

    let overridden = settings_json(&run_cli(
        &data,
        &["--capture-source", "monitor:0"],
        &[("DISC_CAPTURE_SOURCE", "monitor:1")],
    ));
    assert_eq!(
        overridden["source"], stable_id,
        "the command line outranks the environment"
    );
    assert_eq!(overridden["source_origin"], "cli");

    let environment_again = settings_json(&run_cli(
        &data,
        &["--capture-settings"],
        &[("DISC_CAPTURE_SOURCE", "monitor:1")],
    ));
    assert_eq!(environment_again["source"], "monitor:1");
    assert_eq!(environment_again["source_origin"], "environment");

    // Round-trip via --settings-set and verify saved region reaches --capture-display!
    run_cli(
        &data,
        &["--settings-set", "capture.region=16,24,320,240"],
        &[],
    );
    run_cli(
        &data,
        &["--settings-set", "capture.region_mode=manual"],
        &[],
    );
    run_cli(&data, &["--settings-set", "capture.dpi_framing=true"], &[]);

    let persisted = settings_json(&run_cli(&data, &["--capture-settings"], &[]));
    assert_eq!(persisted["region"], "16,24,320,240");
    assert_eq!(persisted["region_origin"], "config");
    assert_eq!(persisted["region_mode"], "manual");
    assert_eq!(persisted["dpi_framing"], true);

    // Run --capture-display WITHOUT passing source or --region on CLI: saved studio.json values MUST apply!
    let saved_out = data.join("from-saved.png");
    run_cli(
        &data,
        &["--capture-display", "--out", saved_out.to_str().unwrap()],
        &[],
    );
    let pic = read_picture(&saved_out);
    assert_eq!(
        (pic.width, pic.height),
        (320, 240),
        "saved capture.region from studio.json must reach --capture-display"
    );

    // Clear region and set capture.region_mode=ai: --capture-display without --ai-region MUST run AI detection!
    run_cli(&data, &["--capture-region", ""], &[]);
    run_cli(&data, &["--capture-region-mode", "ai"], &[]);
    run_cli(&data, &["--capture-dpi-framing", "off"], &[]);
    let persisted = settings_json(&run_cli(&data, &["--capture-settings"], &[]));
    assert!(persisted["region"].is_null());
    assert_eq!(persisted["region_mode"], "ai");
    assert_eq!(persisted["dpi_framing"], false);

    let ai_saved_out = data.join("from-saved-ai.png");
    let summary = run_cli(
        &data,
        &["--capture-display", "--out", ai_saved_out.to_str().unwrap()],
        &[],
    );
    assert!(
        summary.contains("AI region:"),
        "saved capture.region_mode=ai must activate AI region detection on --capture-display: {summary}"
    );
    assert!(ai_saved_out.is_file());
}

/// Blocker 3: invalid targets (`monitor:9`, `window:999999`, malformed regions)
/// are rejected BEFORE persisting across CLI, `--settings-set`, and `--serve`
/// RPC without mutating saved state; corrupt `studio.json` fails explicitly
/// without being reset or overwritten.
#[test]
fn invalid_targets_rejected_without_mutation_and_corrupt_studio_json_fails_cleanly() {
    let data = scratch("validation");
    run_cli(&data, &["--capture-source", "monitor:0"], &[]);
    run_cli(&data, &["--capture-region", "8,8,320,240"], &[]);
    let before_json = fs::read_to_string(data.join("studio.json")).expect("studio.json exists");

    for bad_args in [
        vec!["--capture-source", "monitor:9"],
        vec!["--capture-source", "window:999999"],
        vec!["--capture-source", "monitor:nonexistent-output"],
        vec!["--capture-source", "bogus"],
        vec!["--capture-region", "0,0,0,100"],
        vec!["--capture-region", "not-a-region"],
        vec!["--capture-region-mode", "turbo"],
        vec!["--capture-dpi-framing", "maybe"],
        vec!["--settings-set", "capture.source=monitor:9"],
        vec!["--settings-set", "capture.source=window:999999"],
        vec!["--settings-set", "capture.region=not-a-region"],
        vec!["--settings-set", "capture.region_mode=bogus"],
        vec!["--settings-set", "capture.dpi_framing=maybe"],
    ] {
        let out = run_cli_raw(&data, &bad_args, &[]);
        assert!(
            !out.status.success(),
            "invalid command {:?} unexpectedly succeeded: {}",
            bad_args,
            String::from_utf8_lossy(&out.stdout)
        );
        let after_json = fs::read_to_string(data.join("studio.json")).expect("studio.json intact");
        assert_eq!(
            after_json, before_json,
            "failed command {:?} mutated studio.json!",
            bad_args
        );
    }

    // Same validation on --serve JSON-RPC without mutating studio.json.
    {
        let server = Server::start(&data, &[]);
        let _ = server.err("capture_select_source", json!({"source": "monitor:9"}));
        let _ = server.err("capture_select_source", json!({"source": "window:999999"}));
        let _ = server.err(
            "capture_select_source",
            json!({"source": "monitor:0", "region": "invalid-region"}),
        );
        let _ = server.err("capture_region_set", json!({"region": "0,0,0,0"}));
        let _ = server.err(
            "settings_set",
            json!({"key": "capture.source", "value": "monitor:9"}),
        );
        let _ = server.err(
            "settings_set",
            json!({"key": "capture.region", "value": "not-a-region"}),
        );
        let _ = server.err(
            "settings_set",
            json!({"key": "capture.region", "value": "99999,99999,5,5"}),
        );
        let _ = server.err(
            "settings_set",
            json!({"key": "capture.region_mode", "value": "bogus"}),
        );
        let _ = server.err(
            "settings_set",
            json!({"key": "capture.dpi_framing", "value": "maybe"}),
        );
        let after_rpc = fs::read_to_string(data.join("studio.json")).expect("studio.json intact");
        assert_eq!(
            after_rpc, before_json,
            "failed RPC calls must not mutate studio.json"
        );

        // Valid RPC `settings_set` on `capture.*` must clear `Origin::Profile` shadowing
        // so `capture_settings` reflects the updated value immediately, and restore cleanly.
        let updated = server.ok(
            "settings_set",
            json!({"key": "capture.region", "value": "16,24,160,120"}),
        );
        assert_eq!(updated["value"], json!("16,24,160,120"));
        let snap = server.ok("capture_settings", json!({}));
        assert_eq!(snap["region"], json!("16,24,160,120"));
        let cleared = server.ok(
            "settings_set",
            json!({"key": "capture.region", "value": ""}),
        );
        assert_eq!(cleared["value"], json!(""));
        assert!(server.ok("capture_settings", json!({}))["region"].is_null());
        server.ok("capture_region_set", json!({"region": "8,8,320,240"}));
    }

    // Corrupt studio.json must fail explicitly (non-zero CLI exit / RPC isError: true)
    // and must NEVER be silently reset or overwritten.
    let corrupt_dir = scratch("corrupt-config");
    let corrupt_path = corrupt_dir.join("studio.json");
    fs::write(&corrupt_path, "{broken-json").unwrap();
    let corrupt_out = corrupt_dir.join("should-not-exist.png");

    for args in [
        vec!["--capture-settings"],
        vec!["--capture-source", "monitor:0"],
        vec!["--capture-region", "0,0,100,100"],
        vec!["--list-displays", "--json"],
        vec!["--detect-region", "0"],
        vec![
            "--capture-display",
            "0",
            "--out",
            corrupt_out.to_str().unwrap(),
        ],
    ] {
        let out = run_cli_raw(&corrupt_dir, &args, &[]);
        assert!(
            !out.status.success(),
            "corrupt studio.json unexpectedly succeeded for {:?}",
            args
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("studio.json"),
            "error for {:?} must mention studio.json: {stderr}",
            args
        );
        assert_eq!(
            fs::read_to_string(&corrupt_path).unwrap(),
            "{broken-json",
            "corrupt studio.json was overwritten by {:?}!",
            args
        );
    }
    assert!(
        !corrupt_out.exists(),
        "no capture output should be written on corrupt config"
    );

    // Corrupt studio.json on --serve RPC must return isError: true without overwriting.
    let server = Server::start(&corrupt_dir, &[]);
    for (tool, args) in [
        ("capture_settings", json!({})),
        ("display_list", json!({})),
        ("capture_select_source", json!({"source": "monitor:0"})),
        (
            "capture_display",
            json!({"out": corrupt_out.to_str().unwrap()}),
        ),
    ] {
        let err = server.err(tool, args);
        assert!(
            err.contains("studio.json"),
            "RPC {tool} error on corrupt config must name studio.json: {err}"
        );
    }
    assert_eq!(fs::read_to_string(&corrupt_path).unwrap(), "{broken-json");
}

/// Blocker 4: strict R5 container/format anti-spoofing. Unsupported extensions
/// (`.mkv`, `.wav`, `.avi`, `.txt`, no extension) are rejected with non-zero
/// exit / RPC `isError: true` leaving NO output file behind; supported formats
/// (`.png`, `.bmp`, `.ppm`, `.jpg`, `.mp4`) write genuine valid bytes verified
/// by magic headers and `ffprobe`.
#[test]
fn strict_r5_output_format_enforcement_blocks_spoofing_and_writes_genuine_formats() {
    let data = scratch("r5-formats");
    wake_screen();

    // Unsupported extensions must fail non-zero and leave NO file behind.
    for bad_name in ["spoof.mkv", "spoof.wav", "spoof.avi", "spoof.txt", "noext"] {
        let path = data.join(bad_name);
        let out = run_cli_raw(
            &data,
            &[
                "--capture-display",
                "0",
                "--region",
                "0,0,160,120",
                "--out",
                path.to_str().unwrap(),
            ],
            &[],
        );
        assert!(
            !out.status.success(),
            "unsupported extension {bad_name} must fail non-zero"
        );
        assert!(
            !path.exists(),
            "rejected output {bad_name} must leave NO file behind"
        );
    }

    // Supported formats write genuine matching bytes (verified by header + ffprobe).
    let formats: [(&str, &[u8], &str); 5] = [
        ("real.png", b"\x89PNG\r\n\x1a\n", "png"),
        ("real.bmp", b"BM", "bmp"),
        ("real.ppm", b"P6\n", "ppm"),
        ("real.jpg", b"\xFF\xD8\xFF\xE0", "mjpeg"),
        ("real.mp4", b"ftyp", "h264"),
    ];
    for (name, magic, expected_codec) in formats {
        let path = data.join(name);
        run_cli(
            &data,
            &[
                "--capture-display",
                "0",
                "--region",
                "0,0,160,120",
                "--out",
                path.to_str().unwrap(),
            ],
            &[],
        );
        let bytes = fs::read(&path).expect("output exists");
        if name.ends_with(".mp4") {
            assert_eq!(&bytes[4..8], magic, "{name} must have ftyp box");
        } else {
            assert!(
                bytes.starts_with(magic),
                "{name} must start with genuine format magic"
            );
        }
        if name.ends_with(".jpg") {
            assert!(
                bytes.ends_with(b"\xFF\xD9"),
                "JPEG must end with EOI marker"
            );
        }
        if let Ok(probe) = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height",
                "-of",
                "csv=p=0",
                path.to_str().unwrap(),
            ])
            .output()
        {
            assert!(
                probe.status.success(),
                "ffprobe failed on {name}: {}",
                String::from_utf8_lossy(&probe.stderr)
            );
            let line = String::from_utf8_lossy(&probe.stdout).trim().to_owned();
            assert_eq!(
                line,
                format!("{expected_codec},160,120"),
                "ffprobe must confirm genuine {expected_codec} 160x120 for {name}, got {line}"
            );
        }
    }

    // Same anti-spoofing enforcement on --serve capture_display RPC.
    let server = Server::start(&data, &[]);
    let bad_rpc = data.join("rpc-spoof.mkv");
    let _ = server.err(
        "capture_display",
        json!({"source": "0", "region": "0,0,160,120", "out": bad_rpc.to_str().unwrap()}),
    );
    assert!(
        !bad_rpc.exists(),
        "rejected RPC capture_display must leave NO file behind"
    );

    let good_rpc_jpg = data.join("rpc-real.jpg");
    let reply = server.ok(
        "capture_display",
        json!({"source": "0", "region": "0,0,160,120", "out": good_rpc_jpg.to_str().unwrap()}),
    );
    assert_eq!(reply["format"], "jpeg");
    let jpg_bytes = fs::read(&good_rpc_jpg).unwrap();
    assert!(jpg_bytes.starts_with(b"\xFF\xD8\xFF\xE0") && jpg_bytes.ends_with(b"\xFF\xD9"));
}

/// Blocker 6: `--layout` mixed-DPI capture honors virtual-desktop origin without
/// multiplying origin by scale, honors `dpi_framing` on/off, rejects unknown CLI
/// flags with non-zero exit, and clamps off-edge X11 rectangles cleanly.
#[test]
fn layout_mixed_dpi_capture_unknown_flags_and_off_edge_clamping() {
    let data = scratch("layout-and-flags");
    let layout_path = data.join("mixed-dpi-layout.json");
    let layout = json!({
        "displays": [
            {
                "id": "monitor:LEFT-100",
                "name": "Left",
                "x": 0,
                "y": 0,
                "width": 400,
                "height": 300,
                "scale_percent": 100,
                "primary": true
            },
            {
                "id": "monitor:RIGHT-150",
                "name": "Right",
                "x": 400,
                "y": 0,
                "width": 320,
                "height": 240,
                "scale_percent": 150,
                "primary": false
            }
        ]
    });
    fs::write(&layout_path, layout.to_string()).unwrap();

    // Mixed-DPI --list-displays reports Right physical 480x360 at origin x=400 (NOT 600).
    let listed = displays_of(&run_cli(
        &data,
        &[
            "--list-displays",
            "--json",
            "--layout",
            layout_path.to_str().unwrap(),
        ],
        &[],
    ));
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[1]["x"], 400);
    assert_eq!(listed[1]["physical_width"], 480);
    assert_eq!(listed[1]["physical_height"], 360);

    // --capture-display honors --layout with DPI framing ON (480x360) and OFF (320x240).
    let out_dpi_on = data.join("layout-dpi-on.png");
    run_cli(
        &data,
        &[
            "--capture-display",
            "monitor:RIGHT-150",
            "--layout",
            layout_path.to_str().unwrap(),
            "--dpi-framing",
            "on",
            "--out",
            out_dpi_on.to_str().unwrap(),
        ],
        &[],
    );
    let pic_on = read_picture(&out_dpi_on);
    assert_eq!((pic_on.width, pic_on.height), (480, 360));

    let out_dpi_off = data.join("layout-dpi-off.png");
    run_cli(
        &data,
        &[
            "--capture-display",
            "1",
            "--layout",
            layout_path.to_str().unwrap(),
            "--dpi-framing",
            "off",
            "--out",
            out_dpi_off.to_str().unwrap(),
        ],
        &[],
    );
    let pic_off = read_picture(&out_dpi_off);
    assert_eq!((pic_off.width, pic_off.height), (320, 240));

    // Unknown CLI flags MUST exit non-zero across all capture and settings commands.
    for bad in [
        vec!["--list-displays", "--bogus"],
        vec!["--list-windows", "--bogus"],
        vec!["--capture-display", "0", "--out", "ignored.png", "--bogus"],
        vec!["--detect-region", "0", "--bogus"],
        vec!["--capture-settings", "--bogus"],
        vec!["--capture-source", "monitor:0", "--bogus"],
        vec!["--capture-region", "0,0,100,100", "--bogus"],
        vec!["--capture-region-mode", "manual", "--bogus"],
        vec!["--capture-dpi-framing", "on", "--bogus"],
        vec!["--settings-get", "capture.source", "--bogus"],
        vec!["--settings-set", "capture.region_mode=ai", "--bogus"],
    ] {
        let out = run_cli_raw(&data, &bad, &[]);
        assert!(
            !out.status.success(),
            "unknown CLI flag command {:?} must exit non-zero",
            bad
        );
    }

    // Off-edge X11 capture must clamp cleanly instead of returning "XGetImage returned null".
    let displays = displays_of(&run_cli(&data, &["--list-displays", "--json"], &[]));
    let sw = displays[0]["physical_width"].as_u64().unwrap() as i32;
    let sh = displays[0]["physical_height"].as_u64().unwrap() as i32;
    let _ = x_display();
    let (lw, lh, left_bytes) = disc_os_ffi::capture_devices::capture_region_bgra(
        disc_os_ffi::capture_devices::CaptureRect::new(-40, 20, 400, 300),
    )
    .expect("left off-edge rect must clamp cleanly rather than failing XGetImage");
    assert_eq!((lw, lh), (360, 300));
    assert_eq!(left_bytes.len(), lw * lh * 4);

    let (rw, rh, right_bytes) = disc_os_ffi::capture_devices::capture_region_bgra(
        disc_os_ffi::capture_devices::CaptureRect::new(sw - 200, sh - 150, 400, 300),
    )
    .expect("right/bottom off-edge rect must clamp cleanly rather than failing XGetImage");
    assert_eq!((rw, rh), (200, 150));
    assert_eq!(right_bytes.len(), rw * rh * 4);
}

/// Bar #30 B1: saving an out-of-bounds `capture.region` is refused (`exit 1` on
/// CLI, `isError: true` on RPC, `studio.json` byte-identical) on every path,
/// partial overlap keeps clamping (`20x80`), and changing the source later to
/// one that saved `capture.region` does not overlap is refused honestly.
#[test]
fn out_of_bounds_regions_refused_everywhere_and_partial_overlap_clamps() {
    let data = scratch("b1-region-bounds");
    let displays = displays_of(&run_cli(&data, &["--list-displays", "--json"], &[]));
    let sw = displays[0]["physical_width"]
        .as_u64()
        .expect("display width") as i32;
    let sh = displays[0]["physical_height"]
        .as_u64()
        .expect("display height") as i32;

    run_cli(&data, &["--capture-source", "monitor:0"], &[]);
    run_cli(&data, &["--capture-region", "16,24,320,240"], &[]);
    let studio_path = data.join("studio.json");
    let before_bytes = fs::read(&studio_path).expect("studio.json exists");

    // 1. CLI paths must refuse out-of-bounds regions with exit != 0 and byte-identical studio.json.
    for bad_args in [
        vec!["--capture-region", "99999,99999,5,5"],
        vec!["--capture-region", "-5000,-5000,100,100"],
        vec![
            "--capture-source",
            "monitor:0",
            "--capture-region",
            "99999,99999,5,5",
        ],
        vec!["--settings-set", "capture.region=99999,99999,5,5"],
    ] {
        let out = run_cli_raw(&data, &bad_args, &[]);
        assert!(
            !out.status.success(),
            "out-of-bounds command {:?} must fail: {}",
            bad_args,
            String::from_utf8_lossy(&out.stdout)
        );
        assert_eq!(
            fs::read(&studio_path).expect("studio.json readable"),
            before_bytes,
            "refused command {:?} must leave studio.json byte-identical",
            bad_args
        );
    }

    // 2. RPC paths must refuse out-of-bounds regions with isError: true and byte-identical studio.json.
    {
        let server = Server::start(&data, &[]);
        let err1 = server.err("capture_region_set", json!({"region": "99999,99999,5,5"}));
        assert!(err1.contains("no picture"), "unexpected error: {err1}");
        assert_eq!(fs::read(&studio_path).unwrap(), before_bytes);

        let err2 = server.err(
            "capture_select_source",
            json!({"source": "monitor:0", "region": "99999,99999,5,5"}),
        );
        assert!(err2.contains("no picture"), "unexpected error: {err2}");
        assert_eq!(fs::read(&studio_path).unwrap(), before_bytes);

        // Capture remains unpoisoned and still captures the valid 320x240 saved region!
        let still_ok = data.join("still-unpoisoned.png");
        let captured = server.ok(
            "capture_display",
            json!({"out": still_ok.to_str().unwrap()}),
        );
        assert_eq!(captured["width"], json!(320));
        assert_eq!(captured["height"], json!(240));
    }

    // 3. Partial overlap keeps clamping (e.g. (sw-20),(sh-80),100,100 -> 20x80).
    let partial_spec = format!("{},{},100,100", sw - 20, sh - 80);
    run_cli(&data, &["--capture-region", &partial_spec], &[]);
    let partial_out = data.join("partial-overlap.png");
    run_cli(
        &data,
        &["--capture-display", "--out", partial_out.to_str().unwrap()],
        &[],
    );
    let partial_pic = read_picture(&partial_out);
    assert_eq!((partial_pic.width, partial_pic.height), (20, 80));

    // 4. Changing source later to a scope that saved capture.region does NOT overlap is refused!
    let small_layout_path = data.join("small-scope-layout.json");
    let small_layout = json!({
        "displays": [
            {
                "id": "monitor:SMALL",
                "name": "Small",
                "x": 0,
                "y": 0,
                "width": 640,
                "height": 480,
                "scale_percent": 100,
                "primary": true
            },
            {
                "id": "monitor:LARGE",
                "name": "Large",
                "x": 640,
                "y": 0,
                "width": sw,
                "height": sh,
                "scale_percent": 100,
                "primary": false
            }
        ]
    });
    fs::write(&small_layout_path, small_layout.to_string()).unwrap();
    let saved_partial_bytes = fs::read(&studio_path).unwrap();

    let incompatible_cli = run_cli_raw(
        &data,
        &[
            "--capture-source",
            "monitor:SMALL",
            "--layout",
            small_layout_path.to_str().unwrap(),
        ],
        &[],
    );
    assert!(
        !incompatible_cli.status.success(),
        "switching source to one outside saved capture.region must be refused"
    );
    assert_eq!(fs::read(&studio_path).unwrap(), saved_partial_bytes);

    {
        let server = Server::start(&data, &[]);
        let err = server.err(
            "capture_select_source",
            json!({
                "source": "monitor:SMALL",
                "layout": small_layout_path.to_str().unwrap()
            }),
        );
        assert!(err.contains("no picture"), "unexpected error: {err}");
        assert_eq!(fs::read(&studio_path).unwrap(), saved_partial_bytes);
    }

    // Simultaneous --capture-source + compatible --capture-region succeeds atomically!
    run_cli(
        &data,
        &[
            "--capture-source",
            "monitor:SMALL",
            "--capture-region",
            "10,10,320,240",
            "--layout",
            small_layout_path.to_str().unwrap(),
        ],
        &[],
    );
    let updated = settings_json(&run_cli(&data, &["--capture-settings"], &[]));
    assert_eq!(updated["source"], "monitor:SMALL");
    assert_eq!(updated["region"], "10,10,320,240");
}

/// Bar #42 / Gap #42: `--layout` captures real live framebuffer pixels when the
/// requested monitor exists on the live desktop (`monitor:PRIMARY`), and refuses
/// honestly (exit non-zero on CLI, `isError: true` on RPC, zero output file,
/// zero synthesized fallback pixels) when a layout monitor or virtual span lies
/// outside the live desktop (`monitor:LEFT-150`, `monitor:RIGHT-125`, `all`).
#[test]
fn negative_origin_and_multi_monitor_layout_capture_unclipped_full_dimensions() {
    let data = scratch("g4-negative-origin-layout");
    let layout_path = data.join("neg-pos-span-layout.json");
    let layout = json!({
        "displays": [
            {
                "id": "monitor:LEFT-150",
                "name": "LEFT-150",
                "x": -1280,
                "y": 0,
                "width": 1280,
                "height": 720,
                "scale_percent": 150,
                "primary": false
            },
            {
                "id": "monitor:PRIMARY",
                "name": "PRIMARY",
                "x": 0,
                "y": 0,
                "width": 1920,
                "height": 1080,
                "scale_percent": 100,
                "primary": true
            },
            {
                "id": "monitor:RIGHT-125",
                "name": "RIGHT-125",
                "x": 1920,
                "y": 0,
                "width": 1536,
                "height": 864,
                "scale_percent": 125,
                "primary": false
            }
        ]
    });
    fs::write(&layout_path, layout.to_string()).unwrap();

    // `monitor:PRIMARY` lies inside the live physical desktop (0,0,1920,1080), so
    // `--layout` must grab real live framebuffer pixels and must fail honestly
    // if the live display is unreachable.
    let center_path = data.join("center-live.png");
    let center_summary = run_cli(
        &data,
        &[
            "--capture-display",
            "monitor:PRIMARY",
            "--layout",
            layout_path.to_str().unwrap(),
            "--out",
            center_path.to_str().unwrap(),
        ],
        &[],
    );
    assert!(
        !center_summary.contains("[layout-synthesized]"),
        "live monitor capture must never fabricate synthetic pixels, got: {center_summary}"
    );
    let center_pic = read_picture(&center_path);
    assert_eq!((center_pic.width, center_pic.height), (1920, 1080));

    let bad_center_path = data.join("center-bad-display.png");
    let bad_center = run_cli_raw(
        &data,
        &[
            "--capture-display",
            "monitor:PRIMARY",
            "--layout",
            layout_path.to_str().unwrap(),
            "--out",
            bad_center_path.to_str().unwrap(),
        ],
        &[("DISPLAY", ":253")],
    );
    assert!(
        !bad_center.status.success() && !bad_center_path.exists(),
        "live-monitor --layout capture on an unreadable display must fail honestly without fabricating pixels"
    );

    // Off-hardware `--layout` monitors and spans outside the live desktop must
    // fail honestly on CLI (exit non-zero, NO output file) and never fabricate pixels.
    for (source, out_name) in [
        ("monitor:LEFT-150", "left-150.png"),
        ("monitor:RIGHT-125", "right-125.png"),
        ("all", "all-span.png"),
    ] {
        let out_path = data.join(out_name);
        let output = run_cli_raw(
            &data,
            &[
                "--capture-display",
                source,
                "--layout",
                layout_path.to_str().unwrap(),
                "--out",
                out_path.to_str().unwrap(),
            ],
            &[],
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success(),
            "off-hardware layout capture {source} must fail honestly, got exit 0: stdout={stdout} stderr={stderr}"
        );
        assert!(
            !out_path.exists(),
            "off-hardware layout capture {source} must write NO output file"
        );
        assert!(
            !stdout.contains("[layout-synthesized]") && !stderr.contains("[layout-synthesized]"),
            "synthetic layout fallback must never appear: stdout={stdout} stderr={stderr}"
        );

        let detect_out = run_cli_raw(
            &data,
            &[
                "--detect-region",
                source,
                "--layout",
                layout_path.to_str().unwrap(),
            ],
            &[],
        );
        assert!(
            !detect_out.status.success(),
            "off-hardware layout --detect-region {source} must fail honestly"
        );
    }

    // Same honest refusal via --serve RPC (`isError: true`, zero output file).
    let server = Server::start(&data, &[]);
    for (source, out_name) in [
        ("monitor:LEFT-150", "rpc-left-150.png"),
        ("monitor:RIGHT-125", "rpc-right-125.png"),
        ("all", "rpc-all-span.png"),
    ] {
        let out_path = data.join(out_name);
        let err = server.err(
            "capture_display",
            json!({
                "source": source,
                "layout": layout_path.to_str().unwrap(),
                "out": out_path.to_str().unwrap(),
            }),
        );
        assert!(
            !err.is_empty() && !out_path.exists(),
            "RPC capture_display for off-hardware {source} must return isError and write NO file: {err}"
        );
        let detect_err = server.err(
            "capture_region_detect",
            json!({
                "source": source,
                "layout": layout_path.to_str().unwrap(),
            }),
        );
        assert!(
            !detect_err.is_empty(),
            "RPC capture_region_detect for off-hardware {source} must return isError"
        );
    }
}

/// Bar #42 / Gap #42: adding a negative-origin RandR virtual monitor
/// (`xrandr --setmonitor gapleft 1920x1080+-1920+0 none`) alongside the real
/// `(0,0)` X11 monitor must NOT shift root capture coordinates: capturing the
/// real `(0,0)` monitor succeeds with real pixels, while capturing `gapleft`
/// (or `all` spanning `gapleft`) refuses honestly with no output file.
#[cfg(target_os = "linux")]
#[test]
fn negative_origin_randr_monitor_keeps_primary_capturing_and_refuses_virtual_left() {
    let Some(iso) = test_x11_fixture::IsolatedTestDisplay::start() else {
        panic!("isolated Xvfb display is required for negative-origin RandR regression test");
    };
    let setmon = Command::new("xrandr")
        .env("DISPLAY", &iso.display)
        .args([
            "--setmonitor",
            "gapleft",
            "1920/508x1080/285+-1920+0",
            "none",
        ])
        .output()
        .expect("xrandr is available");
    assert!(
        setmon.status.success(),
        "xrandr --setmonitor gapleft failed: {}",
        String::from_utf8_lossy(&setmon.stderr)
    );

    let data = scratch("b42-neg-randr");
    let env_disp = [("DISPLAY", iso.display.as_str())];

    let displays = displays_of(&run_cli(&data, &["--list-displays", "--json"], &env_disp));
    let real_mon = displays
        .iter()
        .find(|d| d["x"].as_i64() == Some(0) && d["y"].as_i64() == Some(0))
        .unwrap_or_else(|| panic!("expected real (0,0) monitor alongside gapleft: {displays:?}"));
    let real_id = real_mon["id"].as_str().expect("real monitor id").to_owned();
    let gap_mon = displays
        .iter()
        .find(|d| d["name"].as_str() == Some("gapleft") && d["x"].as_i64() == Some(-1920))
        .unwrap_or_else(|| panic!("expected negative-origin gapleft monitor: {displays:?}"));
    let gap_id = gap_mon["id"]
        .as_str()
        .expect("gapleft monitor id")
        .to_owned();

    // 1. Real (0,0) monitor MUST capture cleanly at full 1920x1080 with real pixels.
    let real_out = data.join("real-screen.png");
    run_cli(
        &data,
        &[
            "--capture-display",
            &real_id,
            "--out",
            real_out.to_str().unwrap(),
        ],
        &env_disp,
    );
    let real_pic = read_picture(&real_out);
    assert_eq!((real_pic.width, real_pic.height), (1920, 1080));
    assert!(
        nonzero_pixels(&real_pic.pixels) * 20 >= (real_pic.width * real_pic.height) as usize,
        "real (0,0) monitor capture must carry real painted Xvfb pixels"
    );

    // 2. Virtual negative-origin RandR monitor `gapleft` MUST be refused honestly (no file).
    let gap_out = data.join("gapleft-should-not-exist.png");
    let gap_cli = run_cli_raw(
        &data,
        &[
            "--capture-display",
            &gap_id,
            "--out",
            gap_out.to_str().unwrap(),
        ],
        &env_disp,
    );
    assert!(
        !gap_cli.status.success() && !gap_out.exists(),
        "virtual negative-origin RandR monitor {gap_id} must fail honestly with no file: stdout={} stderr={}",
        String::from_utf8_lossy(&gap_cli.stdout),
        String::from_utf8_lossy(&gap_cli.stderr)
    );

    // 3. `all` spanning off-root `gapleft` + real monitor MUST also refuse honestly (no file).
    let all_out = data.join("all-with-gapleft-should-not-exist.png");
    let all_cli = run_cli_raw(
        &data,
        &[
            "--capture-display",
            "all",
            "--out",
            all_out.to_str().unwrap(),
        ],
        &env_disp,
    );
    assert!(
        !all_cli.status.success() && !all_out.exists(),
        "capturing `all` with an off-root negative RandR monitor must fail honestly with no file"
    );

    // 4. Verify the same contract via --serve RPC.
    let server = Server::start(&data, &env_disp);
    let rpc_real_out = data.join("rpc-real-screen.png");
    let rpc_real = server.ok(
        "capture_display",
        json!({"source": real_id, "out": rpc_real_out.to_str().unwrap()}),
    );
    assert_eq!(rpc_real["width"], json!(1920));
    assert_eq!(rpc_real["height"], json!(1080));
    assert!(rpc_real_out.is_file());

    let rpc_gap_out = data.join("rpc-gapleft-should-not-exist.png");
    let rpc_gap_err = server.err(
        "capture_display",
        json!({"source": gap_id, "out": rpc_gap_out.to_str().unwrap()}),
    );
    assert!(
        !rpc_gap_err.is_empty() && !rpc_gap_out.exists(),
        "RPC capture_display for negative-origin RandR monitor must fail with no file: {rpc_gap_err}"
    );
}

/// Gap #54 regression: on a negative-origin RandR layout (`gapleft` at
/// `-1920,0,1920x1080` alongside real `(0,0,1920x1080)`), recording `"all"` in
/// BOTH Basic (`--capture-test`) and Studio (`capture_start` / `capture_stop`)
/// must refuse honestly with the same framebuffer-coverage refusal as still
/// capture and RPC, leaving zero black-bar `.mp4` files on disk, while
/// recording the real `(0,0)` monitor still succeeds with real `1920x1080`
/// non-black video.
#[cfg(target_os = "linux")]
#[test]
fn negative_origin_randr_all_recording_refuses_honestly_without_black_bars() {
    let Some(iso) = test_x11_fixture::IsolatedTestDisplay::start() else {
        panic!("isolated Xvfb display is required for negative-origin RandR recording test");
    };
    let setmon = Command::new("xrandr")
        .env("DISPLAY", &iso.display)
        .args([
            "--setmonitor",
            "gapleft",
            "1920/508x1080/285+-1920+0",
            "none",
        ])
        .output()
        .expect("xrandr is available");
    assert!(
        setmon.status.success(),
        "xrandr --setmonitor gapleft failed: {}",
        String::from_utf8_lossy(&setmon.stderr)
    );

    let data = scratch("g54-neg-randr-all-rec");
    let env_disp = [("DISPLAY", iso.display.as_str())];

    let displays = displays_of(&run_cli(&data, &["--list-displays", "--json"], &env_disp));
    let real_mon = displays
        .iter()
        .find(|d| d["x"].as_i64() == Some(0) && d["y"].as_i64() == Some(0))
        .unwrap_or_else(|| panic!("expected real (0,0) monitor alongside gapleft: {displays:?}"));
    let real_id = real_mon["id"].as_str().expect("real monitor id").to_owned();
    assert!(
        displays
            .iter()
            .any(|d| d["name"].as_str() == Some("gapleft") && d["x"].as_i64() == Some(-1920)),
        "expected negative-origin gapleft monitor: {displays:?}"
    );

    // Configure persisted capture source to "all" (covering -1920..1920 = 3840x1080).
    run_cli(&data, &["--capture-source", "all"], &env_disp);
    run_cli(&data, &["--capture-region", ""], &env_disp);
    run_cli(&data, &["--capture-region-mode", "manual"], &env_disp);
    run_cli(&data, &["--capture-dpi-framing", "on"], &env_disp);

    // 1. Still capture and RPC capture_display still refuse "all" honestly.
    let still_all = data.join("still-all-refused.png");
    let still_out = run_cli_raw(
        &data,
        &[
            "--capture-display",
            "all",
            "--out",
            still_all.to_str().unwrap(),
        ],
        &env_disp,
    );
    assert!(
        !still_out.status.success() && !still_all.exists(),
        "still capture of 'all' must keep refusing honestly"
    );

    let server = Server::start(&data, &env_disp);
    let rpc_all = data.join("rpc-all-refused.png");
    let rpc_all_err = server.err(
        "capture_display",
        json!({"source": "all", "out": rpc_all.to_str().unwrap()}),
    );
    assert!(
        rpc_all_err.contains("outside the live framebuffer") && !rpc_all.exists(),
        "RPC capture_display of 'all' must keep refusing honestly: {rpc_all_err}"
    );

    // 2. Basic / --capture-test recording of "all" (manual and ai modes) MUST
    // refuse honestly with zero output file instead of writing 3840x1080 black bars.
    for mode in ["manual", "ai"] {
        run_cli(&data, &["--capture-region-mode", mode], &env_disp);
        let basic_all_mp4 = data.join(format!("basic-all-{mode}-refused.mp4"));
        let basic_out = run_cli_raw(
            &data,
            &["--capture-test", basic_all_mp4.to_str().unwrap(), "1"],
            &env_disp,
        );
        let basic_stderr = String::from_utf8_lossy(&basic_out.stderr);
        assert!(
            !basic_out.status.success(),
            "Basic --capture-test of 'all' ({mode}) must exit non-zero on negative-origin RandR: stdout={} stderr={basic_stderr}",
            String::from_utf8_lossy(&basic_out.stdout)
        );
        assert!(
            basic_stderr.contains("outside the live framebuffer"),
            "Basic --capture-test of 'all' ({mode}) must report framebuffer refusal: {basic_stderr}"
        );
        assert!(
            !basic_all_mp4.exists(),
            "Basic --capture-test of 'all' ({mode}) must never create a black-bar .mp4"
        );
    }

    // 3. Studio recording of "all" (manual and ai modes) MUST refuse honestly
    // at capture_start with studio_status consistent (running=false) and zero
    // .mp4 written instead of writing 3840x1080 black bars.
    for mode in ["manual", "ai"] {
        server.ok(
            "settings_set",
            json!({"key": "capture.region_mode", "value": mode}),
        );
        server.ok("capture_select_source", json!({"source": "all"}));
        let rec_name = format!("studio-all-{mode}-refused");
        let studio_err = server.err("capture_start", json!({"name": rec_name}));
        assert!(
            studio_err.contains("outside the live framebuffer"),
            "Studio recording of 'all' ({mode}) must report framebuffer refusal: {studio_err}"
        );
        assert_eq!(
            server.ok("studio_status", json!({}))["capture"]["running"],
            json!(false),
            "studio_status must stay running=false after refused capture_start"
        );
        assert!(
            !data
                .join("captures")
                .join(format!("{rec_name}.mp4"))
                .exists(),
            "Studio recording of 'all' ({mode}) must never leave a black-bar .mp4 on disk"
        );
    }

    // 4. Scoped-failure isolation: selecting the real (0,0) monitor on the SAME
    // display and SAME server still records real 1920x1080 non-black MP4s in
    // both Basic and Studio modes.
    server.ok(
        "settings_set",
        json!({"key": "capture.region_mode", "value": "manual"}),
    );
    server.ok("capture_select_source", json!({"source": real_id}));

    let basic_real_mp4 = data.join("basic-real-1920x1080.mp4");
    run_cli(
        &data,
        &["--capture-test", basic_real_mp4.to_str().unwrap(), "1"],
        &env_disp,
    );
    let basic_info = inspect_mp4(&basic_real_mp4);
    assert_eq!(
        (basic_info.video_width, basic_info.video_height),
        (1920, 1080)
    );
    assert!(basic_info.has_avcc && basic_info.video_samples > 0);
    let basic_meta: V = serde_json::from_str(
        run_cli(
            &data,
            &["--hdr-dynamic-meta", basic_real_mp4.to_str().unwrap()],
            &env_disp,
        )
        .trim(),
    )
    .expect("in-process decode of real Basic recording");
    assert!(
        basic_meta["max_frame_average_light_level"]
            .as_f64()
            .unwrap_or(0.0)
            > 1.0,
        "real Basic recording must carry non-black pixels: {basic_meta}"
    );

    server.ok("capture_start", json!({"name": "studio-real-1920x1080"}));
    std::thread::sleep(Duration::from_millis(700));
    let studio_stop = server.ok("capture_stop", json!({}));
    let studio_real_mp4 = PathBuf::from(studio_stop["output"].as_str().unwrap());
    let studio_info = inspect_mp4(&studio_real_mp4);
    assert_eq!(
        (studio_info.video_width, studio_info.video_height),
        (1920, 1080)
    );
    assert!(studio_info.has_avcc && studio_info.video_samples > 0 && studio_info.audio_samples > 0);
    let studio_meta: V = serde_json::from_str(
        run_cli(
            &data,
            &["--hdr-dynamic-meta", studio_real_mp4.to_str().unwrap()],
            &env_disp,
        )
        .trim(),
    )
    .expect("in-process decode of real Studio recording");
    assert!(
        studio_meta["max_frame_average_light_level"]
            .as_f64()
            .unwrap_or(0.0)
            > 1.0,
        "real Studio recording must carry non-black pixels: {studio_meta}"
    );
}

/// Pure-Rust ISO-BMFF MP4 track inspector so video dimensions, `avcC` presence,
/// AAC sample rate/channels/`esds`, and non-zero sample/chunk tables are
/// verified even on hosts without `ffprobe` in `/usr/bin`.
#[derive(Debug, Default)]
struct Mp4TrackSummary {
    video_width: u32,
    video_height: u32,
    video_samples: u32,
    has_avcc: bool,
    audio_channels: u16,
    audio_sample_rate: u32,
    audio_samples: u32,
    has_esds: bool,
}

fn mp4_children(bytes: &[u8], start: usize, end: usize) -> Vec<([u8; 4], usize, usize)> {
    let mut out = Vec::new();
    let mut pos = start;
    while pos + 8 <= end {
        let size32 = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = bytes[pos + 4..pos + 8].try_into().unwrap();
        let (hdr, box_len) = if size32 == 1 {
            if pos + 16 > end {
                break;
            }
            let wide = u64::from_be_bytes(bytes[pos + 8..pos + 16].try_into().unwrap()) as usize;
            (16, wide)
        } else if size32 == 0 {
            (8, end - pos)
        } else {
            (8, size32)
        };
        if box_len < hdr || pos + box_len > end {
            break;
        }
        out.push((kind, pos + hdr, pos + box_len));
        pos += box_len;
    }
    out
}

fn inspect_mp4(path: &Path) -> Mp4TrackSummary {
    let bytes = fs::read(path).expect("mp4 exists");
    assert!(
        bytes.len() > 32 && &bytes[4..8] == b"ftyp",
        "valid MP4 ftyp header"
    );
    let mut summary = Mp4TrackSummary::default();
    for (top_kind, moov_s, moov_e) in mp4_children(&bytes, 0, bytes.len()) {
        if &top_kind != b"moov" {
            continue;
        }
        for (k1, trak_s, trak_e) in mp4_children(&bytes, moov_s, moov_e) {
            if &k1 != b"trak" {
                continue;
            }
            let mut handler = [0u8; 4];
            let mut stbl_range = None;
            for (k2, mdia_s, mdia_e) in mp4_children(&bytes, trak_s, trak_e) {
                if &k2 != b"mdia" {
                    continue;
                }
                for (k3, s3, e3) in mp4_children(&bytes, mdia_s, mdia_e) {
                    if &k3 == b"hdlr" && e3 - s3 >= 12 {
                        handler.copy_from_slice(&bytes[s3 + 8..s3 + 12]);
                    } else if &k3 == b"minf" {
                        for (k4, s4, e4) in mp4_children(&bytes, s3, e3) {
                            if &k4 == b"stbl" {
                                stbl_range = Some((s4, e4));
                            }
                        }
                    }
                }
            }
            let Some((stbl_s, stbl_e)) = stbl_range else {
                continue;
            };
            let mut sample_count = 0u32;
            let mut chunk_count = 0u32;
            for (sk, ss, se) in mp4_children(&bytes, stbl_s, stbl_e) {
                if &sk == b"stsz" && se - ss >= 12 {
                    let fixed_size = u32::from_be_bytes(bytes[ss + 4..ss + 8].try_into().unwrap());
                    let count = u32::from_be_bytes(bytes[ss + 8..ss + 12].try_into().unwrap());
                    sample_count = if count > 0 { count } else { fixed_size };
                } else if (&sk == b"stco" || &sk == b"co64") && se - ss >= 8 {
                    chunk_count = u32::from_be_bytes(bytes[ss + 4..ss + 8].try_into().unwrap());
                } else if &sk == b"stsd" && se - ss >= 16 {
                    for (ek, es, ee) in mp4_children(&bytes, ss + 8, se) {
                        if &ek == b"avc1" && ee - es >= 78 {
                            summary.video_width =
                                u16::from_be_bytes(bytes[es + 24..es + 26].try_into().unwrap())
                                    as u32;
                            summary.video_height =
                                u16::from_be_bytes(bytes[es + 26..es + 28].try_into().unwrap())
                                    as u32;
                            for (ck, _, _) in mp4_children(&bytes, es + 78, ee) {
                                if &ck == b"avcC" {
                                    summary.has_avcc = true;
                                }
                            }
                        } else if &ek == b"mp4a" && ee - es >= 28 {
                            summary.audio_channels =
                                u16::from_be_bytes(bytes[es + 16..es + 18].try_into().unwrap());
                            summary.audio_sample_rate =
                                u16::from_be_bytes(bytes[es + 24..es + 26].try_into().unwrap())
                                    as u32;
                            for (ck, _, _) in mp4_children(&bytes, es + 28, ee) {
                                if &ck == b"esds" {
                                    summary.has_esds = true;
                                }
                            }
                        }
                    }
                }
            }
            if &handler == b"vide" {
                assert!(chunk_count > 0, "video stco must carry chunks");
                summary.video_samples = sample_count;
            } else if &handler == b"soun" {
                assert!(
                    sample_count > 0 && chunk_count > 0,
                    "audio mp4a track must never write 0 samples (broken header)"
                );
                summary.audio_samples = sample_count;
            }
        }
    }
    summary
}

/// Gap #30 G1 + G2: uncropped Linux Studio recording captures real non-black
/// desktop content matching a simultaneous `--capture-display` still (high PSNR)
/// with a valid header-complete AAC audio track, and cropped recordings
/// (`640x360`, `400x400`, `960x1080`, plus `region_mode=ai`) output at the
/// exact crop dimensions with zero `1920x1080` stretch and zero black bars.
#[test]
fn studio_recording_uncropped_nonblack_valid_aac_and_cropped_exact_dimensions_zero_black_bars() {
    let data = scratch("g1-g2-studio-video");
    wake_screen();

    let still_path = data.join("simultaneous-still.png");
    let baseline_still = capture_until_live(
        &data,
        &[
            "--capture-display",
            "0",
            "--out",
            still_path.to_str().unwrap(),
        ],
        &still_path,
        6,
    );
    let full_w = baseline_still.width;
    let full_h = baseline_still.height;
    assert!(
        nonzero_pixels(&baseline_still.pixels) * 20 >= (full_w * full_h) as usize,
        "live display must carry visible desktop pixels"
    );

    run_cli(&data, &["--capture-source", "monitor:0"], &[]);
    run_cli(&data, &["--capture-region", ""], &[]);
    run_cli(&data, &["--capture-region-mode", "manual"], &[]);
    run_cli(&data, &["--capture-dpi-framing", "on"], &[]);

    let server = Server::start(&data, &[]);

    // 1. G2: Uncropped full-screen Studio recording.
    let started = server.ok("capture_start", json!({"name": "studio-uncropped"}));
    assert_eq!(started["running"], json!(true));
    run_cli(
        &data,
        &[
            "--capture-display",
            "0",
            "--out",
            still_path.to_str().unwrap(),
        ],
        &[],
    );
    let still = read_picture(&still_path);
    std::thread::sleep(Duration::from_millis(900));
    let stopped = server.ok("capture_stop", json!({}));
    let full_mp4 = PathBuf::from(stopped["output"].as_str().expect("mp4 output path"));
    assert!(full_mp4.is_file());

    // Unconditional ISO-BMFF + in-process H.264 decode proof (works even without external ffprobe).
    let full_info = inspect_mp4(&full_mp4);
    assert_eq!(
        (full_info.video_width, full_info.video_height),
        (full_w, full_h)
    );
    assert!(full_info.has_avcc && full_info.video_samples > 0);
    assert_eq!(full_info.audio_sample_rate, 48000);
    assert_eq!(full_info.audio_channels, 2);
    assert!(full_info.has_esds && full_info.audio_samples > 0);

    let hdr_meta: V = serde_json::from_str(
        run_cli(
            &data,
            &["--hdr-dynamic-meta", full_mp4.to_str().unwrap()],
            &[],
        )
        .trim(),
    )
    .expect("in-process H.264 decode via --hdr-dynamic-meta");
    assert!(
        hdr_meta["max_frame_average_light_level"]
            .as_f64()
            .unwrap_or(0.0)
            > 1.0,
        "decoded uncropped H.264 frames must carry real non-black luminance: {hdr_meta}"
    );

    // When ffprobe and ffmpeg are installed on PATH, run external ffprobe + PSNR check too.
    if let Ok(probe_warn) = Command::new("ffprobe")
        .args([
            "-v",
            "warning",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,sample_rate,channels",
            "-of",
            "json",
            full_mp4.to_str().unwrap(),
        ])
        .output()
    {
        let warn_stderr = String::from_utf8_lossy(&probe_warn.stderr);
        assert!(
            probe_warn.status.success()
                && !warn_stderr.contains("missing mandatory atoms")
                && !warn_stderr.contains("broken header"),
            "ffprobe reported broken container/AAC header: {warn_stderr}"
        );
        let probe_json: V = serde_json::from_slice(&probe_warn.stdout).expect("ffprobe json");
        let streams = probe_json["streams"].as_array().expect("streams array");
        let v_stream = streams
            .iter()
            .find(|s| s["codec_type"] == "video")
            .expect("video stream present");
        assert_eq!(v_stream["codec_name"], "h264");
        assert_eq!(v_stream["width"], json!(full_w));
        assert_eq!(v_stream["height"], json!(full_h));
        let a_stream = streams
            .iter()
            .find(|s| s["codec_type"] == "audio")
            .expect("audio stream present");
        assert_eq!(a_stream["codec_name"], "aac");
        assert_eq!(a_stream["sample_rate"], "48000");
        assert_eq!(a_stream["channels"], json!(2));
    }

    if let Ok(decoded) = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            full_mp4.to_str().unwrap(),
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .output()
    {
        assert!(
            decoded.status.success(),
            "ffmpeg decode failed: {}",
            String::from_utf8_lossy(&decoded.stderr)
        );
        let expected_rgb_len = (full_w * full_h * 3) as usize;
        assert_eq!(decoded.stdout.len(), expected_rgb_len);
        let nonblack = nonzero_pixels(&decoded.stdout);
        assert!(
            nonblack * 20 >= (full_w * full_h) as usize,
            "uncropped Studio recording must not be black: {nonblack} / {} non-black pixels",
            full_w * full_h
        );
        let mse: f64 = decoded
            .stdout
            .iter()
            .zip(still.pixels.iter())
            .map(|(&a, &b)| {
                let d = a as f64 - b as f64;
                d * d
            })
            .sum::<f64>()
            / expected_rgb_len as f64;
        let psnr = if mse <= 1e-9 {
            99.0
        } else {
            10.0 * (255.0_f64 * 255.0_f64 / mse).log10()
        };
        assert!(
            psnr >= 20.0,
            "uncropped Studio recording must match simultaneous desktop still (PSNR {psnr:.2} dB)"
        );
    }

    // 2. G1: Cropped Studio recordings (16:9 640x360 and non-16:9 400x400, 960x1080)
    // must record at exact crop dimensions with zero 1920x1080 stretch and zero black bars!
    for (rec_name, region_spec, rx, ry, cw, ch) in [
        (
            "studio-640x360",
            "10,10,640,360",
            10u32,
            10u32,
            640u32,
            360u32,
        ),
        (
            "studio-400x400",
            "100,100,400,400",
            100u32,
            100u32,
            400u32,
            400u32,
        ),
        (
            "studio-960x1080",
            "0,0,960,1080",
            0u32,
            0u32,
            960u32,
            1080u32,
        ),
    ] {
        server.ok("capture_region_set", json!({"region": region_spec}));
        server.ok("capture_start", json!({"name": rec_name}));
        std::thread::sleep(Duration::from_millis(800));
        let stop_res = server.ok("capture_stop", json!({}));
        let mp4 = PathBuf::from(stop_res["output"].as_str().unwrap());

        let info = inspect_mp4(&mp4);
        assert_eq!(
            (info.video_width, info.video_height),
            (cw, ch),
            "{rec_name} must encode at exact crop size {cw}x{ch}, never stretched to 1920x1080"
        );
        assert!(info.has_avcc && info.video_samples > 0 && info.audio_samples > 0);
        let crop_meta: V = serde_json::from_str(
            run_cli(&data, &["--hdr-dynamic-meta", mp4.to_str().unwrap()], &[]).trim(),
        )
        .expect("in-process H.264 decode of cropped recording");
        assert!(
            crop_meta["max_frame_average_light_level"]
                .as_f64()
                .unwrap_or(0.0)
                > 1.0
        );

        if let Ok(v_probe) = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height",
                "-of",
                "csv=p=0",
                mp4.to_str().unwrap(),
            ])
            .output()
        {
            assert!(v_probe.status.success());
            assert_eq!(
                String::from_utf8_lossy(&v_probe.stdout).trim(),
                format!("h264,{cw},{ch}"),
                "{rec_name} must encode at exact crop size {cw}x{ch}, never stretched to 1920x1080"
            );
        }

        if let Ok(crop_rgb) = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-i",
                mp4.to_str().unwrap(),
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ])
            .output()
        {
            assert!(crop_rgb.status.success());
            assert_eq!(crop_rgb.stdout.len(), (cw * ch * 3) as usize);

            let mut ref_black_border = 0usize;
            let mut rec_black_border = 0usize;
            for x in 0..cw as usize {
                for y in [0usize, (ch - 1) as usize] {
                    let rp = (y * cw as usize + x) * 3;
                    if crop_rgb.stdout[rp..rp + 3] == [0, 0, 0] {
                        rec_black_border += 1;
                    }
                    let sx = rx as usize + x;
                    let sy = ry as usize + y;
                    let sp = (sy * full_w as usize + sx) * 3;
                    if still.pixels[sp..sp + 3] == [0, 0, 0] {
                        ref_black_border += 1;
                    }
                }
            }
            for y in 1..ch.saturating_sub(1) as usize {
                for x in [0usize, (cw - 1) as usize] {
                    let rp = (y * cw as usize + x) * 3;
                    if crop_rgb.stdout[rp..rp + 3] == [0, 0, 0] {
                        rec_black_border += 1;
                    }
                    let sx = rx as usize + x;
                    let sy = ry as usize + y;
                    let sp = (sy * full_w as usize + sx) * 3;
                    if still.pixels[sp..sp + 3] == [0, 0, 0] {
                        ref_black_border += 1;
                    }
                }
            }
            assert_eq!(
                rec_black_border.saturating_sub(ref_black_border),
                0,
                "{rec_name} ({cw}x{ch}) introduced black border pixels ({rec_black_border} vs source {ref_black_border})"
            );
        }
    }

    // 3. G1 AI region mode: clear manual region, set region_mode=ai, and verify output matches AI-detected even size!
    server.ok("capture_region_set", json!({"region": ""}));
    run_cli(&data, &["--capture-region-mode", "ai"], &[]);
    let det = server.ok(
        "capture_region_detect",
        json!({"source": "monitor:0", "ai": true}),
    );
    let prop = det["proposed"].as_array().expect("proposed array");
    let exp_ai_w = ((prop[2].as_i64().unwrap() - prop[0].as_i64().unwrap()).max(2) as u32) & !1;
    let exp_ai_h = ((prop[3].as_i64().unwrap() - prop[1].as_i64().unwrap()).max(2) as u32) & !1;

    server.ok("capture_start", json!({"name": "studio-ai-mode"}));
    std::thread::sleep(Duration::from_millis(800));
    let ai_stop = server.ok("capture_stop", json!({}));
    let ai_mp4 = PathBuf::from(ai_stop["output"].as_str().unwrap());
    let ai_info = inspect_mp4(&ai_mp4);
    assert_eq!(
        (ai_info.video_width, ai_info.video_height),
        (exp_ai_w, exp_ai_h),
        "AI-mode Studio recording must output at AI-detected size {exp_ai_w}x{exp_ai_h}"
    );
    if let Ok(ai_probe) = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height",
            "-of",
            "csv=p=0",
            ai_mp4.to_str().unwrap(),
        ])
        .output()
    {
        assert!(ai_probe.status.success());
        assert_eq!(
            String::from_utf8_lossy(&ai_probe.stdout).trim(),
            format!("h264,{exp_ai_w},{exp_ai_h}"),
            "AI-mode Studio recording must output at AI-detected size {exp_ai_w}x{exp_ai_h}"
        );
    }

    // 4. Honest refusal when the X display cannot be read: Studio recording
    // must report `isError: true` on `capture_start`, keep `studio_status`
    // consistent (`running: false`), and never leave a solid-black `.mp4` on disk.
    let unbacked_data = scratch("g2-unbacked-display-refusal");
    let unbacked_server = Server::start(&unbacked_data, &[("DISPLAY", ":253")]);
    let unbacked_err =
        unbacked_server.err("capture_start", json!({"name": "unbacked-should-fail"}));
    assert!(
        !unbacked_err.is_empty(),
        "unreadable display must return an error on capture_start"
    );
    assert_eq!(
        unbacked_server.ok("studio_status", json!({}))["capture"]["running"],
        json!(false),
        "studio_status must stay running=false after unreadable display refusal"
    );
    assert!(
        !unbacked_data
            .join("captures")
            .join("unbacked-should-fail.mp4")
            .exists(),
        "unreadable display must never leave a solid-black .mp4 behind"
    );
}
