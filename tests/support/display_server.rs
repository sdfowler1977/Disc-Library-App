//! A local X11 framebuffer for protocol-level integration tests. Every
//! connection has its own resource range. Windows, properties and pixels
//! are shared between the application, the painter and the inspector.
#![allow(dead_code)]
use std::{
    collections::BTreeMap,
    io::{self, Read, Write},
    os::unix::{
        io::AsRawFd,
        net::{UnixListener, UnixStream},
    },
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        Arc, Mutex,
    },
    thread,
    time::Duration,
};

fn short(a: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(a[i..i + 2].try_into().unwrap())
}
fn word(a: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(a[i..i + 4].try_into().unwrap())
}
fn put(a: &mut [u8], i: usize, v: u32) {
    a[i..i + 4].copy_from_slice(&v.to_le_bytes());
}
fn pair(x: u16, y: u16) -> u32 {
    x as u32 | (y as u32) << 16
}
fn pad(n: usize) -> usize {
    (n + 3) & !3
}
#[derive(Default)]
struct Window {
    owner: u32,
    x: i16,
    y: i16,
    w: u16,
    h: u16,
    mapped: bool,
    override_redirect: bool,
    properties: BTreeMap<u32, (u32, u8, Vec<u8>)>,
    pixels: Vec<u32>,
}
impl Window {
    fn new(owner: u32, x: i16, y: i16, w: u16, h: u16) -> Self {
        assert!(w <= 8192 && h <= 8192);
        Self {
            owner,
            x,
            y,
            w,
            h,
            pixels: vec![0; usize::from(w) * usize::from(h)],
            ..Self::default()
        }
    }
    fn rect(&mut self, x: i16, y: i16, w: u16, h: u16, mut pixel: impl FnMut(usize) -> u32) {
        for dy in 0..h as usize {
            let row = (dy as i32 + y as i32) as usize;
            if row >= self.h as usize {
                continue;
            }
            for dx in 0..w as usize {
                let col = (dx as i32 + x as i32) as usize;
                if col < self.w as usize {
                    self.pixels[row * self.w as usize + col] = pixel(dy * w as usize + dx);
                }
            }
        }
    }
}
#[derive(Default)]
struct Desktop {
    windows: BTreeMap<u32, Window>,
    atoms: BTreeMap<String, u32>,
    colors: BTreeMap<u32, u32>,
    writers: BTreeMap<u32, UnixStream>,
    gap: bool,
    managed: bool,
}
impl Desktop {
    fn atom(&mut self, name: &str) -> u32 {
        let id = self.atoms.len() as u32 + 100;
        *self.atoms.entry(name.to_owned()).or_insert(id)
    }
    fn setup(&self, owner: u32) -> Vec<u8> {
        let root = &self.windows[&1];
        let mut r = vec![0; 8 + 32 + 8 + 40 + 8 + 24];
        r[0] = 1;
        r[2] = 11;
        r[6] = 28;
        put(&mut r, 12, owner);
        put(&mut r, 16, 0xfffff);
        r[26] = 255;
        r[27] = 255;
        r[28] = 1;
        r[29] = 1;
        r[32..36].copy_from_slice(&[32, 32, 8, 255]);
        r[40..43].copy_from_slice(&[24, 32, 32]);
        let screen = &mut r[48..];
        put(screen, 0, 1);
        put(screen, 4, 2);
        put(screen, 8, 0xffffff);
        put(screen, 20, pair(root.w, root.h));
        put(
            screen,
            24,
            pair(
                (root.w as f32 * 0.26458) as u16,
                (root.h as f32 * 0.26458) as u16,
            ),
        );
        put(screen, 28, pair(1, 1));
        put(screen, 32, 3);
        screen[38] = 24;
        screen[39] = 1;
        screen[40] = 24;
        screen[42] = 1;
        put(screen, 48, 3);
        screen[52] = 4;
        screen[53] = 8;
        screen[55] = 1;
        put(screen, 56, 0xff0000);
        put(screen, 60, 0xff00);
        put(screen, 64, 255);
        r
    }
    fn request(&mut self, owner: u32, q: &[u8], seq: u16) -> Option<Vec<u8>> {
        let id = if q.len() >= 8 { word(q, 4) } else { 0 };
        let mut r = vec![0; 32];
        r[0] = 1;
        r[2..4].copy_from_slice(&seq.to_le_bytes());
        let mut data = vec![];
        match q[0] {
            1 | 53 => {
                let mut win = if q[0] == 1 {
                    Window::new(
                        owner,
                        short(q, 12) as i16,
                        short(q, 14) as i16,
                        short(q, 16),
                        short(q, 18),
                    )
                } else {
                    Window::new(owner, 0, 0, short(q, 12), short(q, 14))
                };
                if q[0] == 1 {
                    let mask = word(q, 28);
                    if mask & 512 != 0 {
                        win.override_redirect =
                            word(q, 32 + 4 * (mask & 511).count_ones() as usize) != 0;
                    }
                    if mask & 2 != 0 {
                        win.pixels.fill(word(q, 32 + 4 * (mask & 1) as usize));
                    }
                }
                self.windows.insert(id, win);
                return None;
            }
            2 => {
                let mask = word(q, 8);
                if mask & 512 != 0 {
                    self.windows.get_mut(&id)?.override_redirect =
                        word(q, 12 + 4 * (mask & 511).count_ones() as usize) != 0;
                }
                return None;
            }
            3 => {
                let win = self.windows.get(&id)?;
                put(&mut r, 8, 3);
                r[12] = 1;
                r[26] = u8::from(win.mapped) * 2;
                r[27] = win.override_redirect as u8;
                r.resize(44, 0);
            }
            4 | 54 => {
                self.windows.remove(&id);
                return None;
            }
            8 | 10 => {
                let w = self.windows.get_mut(&id)?;
                w.mapped = q[0] == 8;
                if w.mapped && self.managed && !w.override_redirect {
                    if let Some(atom) = self.atoms.get("WM_NORMAL_HINTS") {
                        if let Some((_, _, h)) = w.properties.get(atom) {
                            if h.len() >= 36 && word(h, 0) & 32 != 0 {
                                w.w = w.w.min(word(h, 28) as u16);
                                w.h = w.h.min(word(h, 32) as u16);
                            }
                        }
                    }
                }
                return None;
            }
            12 => {
                let w = self.windows.get_mut(&id)?;
                let mask = short(q, 8);
                let mut off = 12;
                for i in 0..4 {
                    if mask & (1 << i) != 0 {
                        let n = short(q, off);
                        off += 4;
                        match i {
                            0 => w.x = n as i16,
                            1 => w.y = n as i16,
                            2 => w.w = n,
                            _ => w.h = n,
                        }
                    }
                }
                w.pixels.resize(w.w as usize * w.h as usize, 0);
                return None;
            }
            14 => {
                if let Some(w) = self.windows.get(&id) {
                    r[1] = 24;
                    put(&mut r, 8, 1);
                    put(&mut r, 12, pair(w.x as u16, w.y as u16));
                    put(&mut r, 16, pair(w.w, w.h));
                } else {
                    r[0] = 0;
                    r[1] = 9;
                }
            }
            15 => {
                put(&mut r, 8, 1);
                if id == 1 {
                    for &key in self.windows.keys().filter(|&&k| k != 1) {
                        data.extend(key.to_le_bytes());
                    }
                    put(&mut r, 16, (data.len() / 4) as u32);
                } else {
                    put(&mut r, 12, 1);
                }
            }
            16 => {
                let name = std::str::from_utf8(&q[8..8 + short(q, 4) as usize]).unwrap();
                put(&mut r, 8, self.atom(name));
            }
            17 => {
                if let Some((name, _)) = self.atoms.iter().find(|(_, a)| **a == id) {
                    data.extend(name.as_bytes());
                    put(&mut r, 8, data.len() as u32);
                }
            }
            18 => {
                let n = word(q, 20) as usize * q[16] as usize / 8;
                let w = self.windows.get_mut(&id)?;
                w.properties
                    .insert(word(q, 8), (word(q, 12), q[16], q[24..24 + n].to_vec()));
                return None;
            }
            19 => {
                self.windows.get_mut(&id)?.properties.remove(&word(q, 8));
                return None;
            }
            20 => {
                if let Some((ty, bits, bytes)) = self
                    .windows
                    .get(&id)
                    .and_then(|w| w.properties.get(&word(q, 8)))
                {
                    r[1] = *bits;
                    put(&mut r, 8, *ty);
                    let from = (word(q, 16) as usize * 4).min(bytes.len());
                    let end = (from + word(q, 20) as usize * 4).min(bytes.len());
                    data.extend(&bytes[from..end]);
                    put(&mut r, 12, (bytes.len() - end) as u32);
                    put(&mut r, 16, (data.len() * 8 / *bits as usize) as u32);
                }
            }
            38 => {
                r[1] = 1;
                put(&mut r, 8, 1);
            }
            40 => {
                r[1] = 1;
                if let Some(w) = self.windows.get(&id) {
                    put(&mut r, 12, pair(w.x as u16, w.y as u16));
                }
            }
            43 => {
                put(&mut r, 8, 1);
            }
            55 | 56 => {
                let offset = if q[0] == 55 { 12 } else { 8 };
                let mask = word(q, offset);
                if mask & 4 != 0 {
                    self.colors.insert(
                        id,
                        word(q, offset + 4 + 4 * (mask & 3).count_ones() as usize),
                    );
                }
                return None;
            }
            70 => {
                let color = *self.colors.get(&word(q, 8))?;
                let w = self.windows.get_mut(&id)?;
                for a in q[12..].chunks_exact(8) {
                    w.rect(
                        short(a, 0) as i16,
                        short(a, 2) as i16,
                        short(a, 4),
                        short(a, 6),
                        |_| color,
                    );
                }
                return None;
            }
            72 => {
                if q[21] == 24 || q[21] == 32 {
                    let w = self.windows.get_mut(&id)?;
                    w.rect(
                        short(q, 16) as i16,
                        short(q, 18) as i16,
                        short(q, 12),
                        short(q, 14),
                        |p| word(q, 24 + p * 4),
                    );
                }
                return None;
            }
            73 => {
                r[1] = 24;
                put(&mut r, 8, 3);
                let x = short(q, 8) as i16 as i32;
                let y = short(q, 10) as i16 as i32;
                let (width, height) = (short(q, 12) as usize, short(q, 14) as usize);
                let src = self.windows.get(&id)?;
                if x < 0
                    || y < 0
                    || x as usize + width > src.w as usize
                    || y as usize + height > src.h as usize
                {
                    r[0] = 0;
                    r[1] = 8;
                } else {
                    data.resize(width * height * 4, 0);
                    for (&key, w) in &self.windows {
                        if key != id && !(id == 1 && w.mapped) {
                            continue;
                        }
                        let (ox, oy) = if key == id {
                            (-x, -y)
                        } else {
                            (w.x as i32 - x, w.y as i32 - y)
                        };
                        for row in 0..w.h as i32 {
                            let dy = (row + oy) as usize;
                            if dy >= height {
                                continue;
                            }
                            for col in (-ox).max(0)..(width as i32 - ox).min(w.w as i32) {
                                put(
                                    &mut data,
                                    (dy * width + (col + ox) as usize) * 4,
                                    w.pixels[row as usize * w.w as usize + col as usize],
                                );
                            }
                        }
                    }
                }
            }
            98 => {
                if q[8..].starts_with(b"RANDR") {
                    r[8] = 1;
                    r[9] = 140;
                }
            }
            101 => {
                r[1] = 1;
                for key in 0..q[5] {
                    data.extend((if q[4] + key == 9 { 0xff1bu32 } else { 0 }).to_le_bytes());
                }
            }
            140 if q[1] == 0 => {
                put(&mut r, 8, 1);
                put(&mut r, 12, 5);
            }
            140 if q[1] == 42 => {
                let root = &self.windows[&1];
                let (w, h) = (root.w, root.h);
                put(&mut r, 12, 1 + u32::from(self.gap));
                for i in 0..=usize::from(self.gap) {
                    let mut m = [0; 24];
                    put(
                        &mut m,
                        0,
                        self.atom(if i == 0 { "screen" } else { "gapleft" }),
                    );
                    m[4] = u8::from(i == 0);
                    put(&mut m, 8, if i == 0 { 0 } else { (-1920i16) as u16 as u32 });
                    put(&mut m, 12, pair(w, h));
                    put(&mut m, 16, 508);
                    put(&mut m, 20, 285);
                    data.extend(m);
                }
            }
            _ => return None,
        }
        r.extend(data);
        r.resize(pad(r.len()), 0);
        let n = (r.len() - 32) / 4;
        put(&mut r, 4, n as u32);
        Some(r)
    }
}

fn client(mut sock: UnixStream, owner: u32, state: &Mutex<Desktop>) -> io::Result<()> {
    let mut header = [0; 12];
    sock.read_exact(&mut header)?;
    assert_eq!(header[0], b'l');
    let n = pad(short(&header, 6) as usize) + pad(short(&header, 8) as usize);
    sock.read_exact(&mut vec![0; n])?;
    let setup = {
        let mut s = state.lock().unwrap();
        s.writers.insert(owner, sock.try_clone()?);
        s.setup(owner)
    };
    sock.write_all(&setup)?;
    let mut seq = 0u16;
    loop {
        let mut h = [0; 4];
        sock.read_exact(&mut h)?;
        seq = seq.wrapping_add(1);
        let n = short(&h, 2) as usize * 4;
        if n < 4 {
            break;
        }
        let mut q = vec![0; n];
        q[..4].copy_from_slice(&h);
        sock.read_exact(&mut q[4..])?;
        let response = state.lock().unwrap().request(owner, &q, seq);
        if let Some(reply) = response {
            sock.write_all(&reply)?;
        }
    }
    Ok(())
}

pub struct Display {
    pub display: String,
    pub lock_path: PathBuf,
    pub number: u32,
    state: Arc<Mutex<Desktop>>,
    stop: Arc<AtomicBool>,
    worker: Option<thread::JoinHandle<()>>,
}
fn socket_address(dir: &std::fs::File, num: u32) -> String {
    format!("/proc/self/fd/{}/X{num}", dir.as_raw_fd())
}
impl Display {
    pub fn new(width: u16, height: u16, managed: bool) -> Self {
        let root = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::current_dir().unwrap().join("bloat/tmp"));
        let sockets = root.join(".X11-unix");
        std::fs::create_dir_all(&sockets).unwrap();
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let dir = std::fs::File::open(&sockets).unwrap();
        let (number, listener) = loop {
            let n = 10000 + (std::process::id() % 40000) + NEXT.fetch_add(1, Ordering::Relaxed);
            match UnixListener::bind(socket_address(&dir, n)) {
                Ok(l) => break (n, l),
                Err(e) if e.kind() == io::ErrorKind::AddrInUse => continue,
                Err(e) => panic!("display socket: {e}"),
            }
        };
        let display = sockets
            .join(format!("X{number}"))
            .to_str()
            .unwrap()
            .to_owned();
        let lock_path = root.join(format!(".X{number}-lock"));
        std::fs::write(&lock_path, std::process::id().to_string()).unwrap();
        listener.set_nonblocking(true).unwrap();
        let mut s = Desktop {
            managed,
            ..Default::default()
        };
        s.windows.insert(1, Window::new(0, 0, 0, width, height));
        for (name, id) in [
            ("ATOM", 4),
            ("CARDINAL", 6),
            ("STRING", 31),
            ("WINDOW", 33),
            ("WM_NAME", 39),
            ("WM_NORMAL_HINTS", 40),
            ("RESOURCE_MANAGER", 23),
        ] {
            s.atoms.insert(name.into(), id);
        }
        let state = Arc::new(Mutex::new(s));
        let stop = Arc::new(AtomicBool::new(false));
        let shared = state.clone();
        let done = stop.clone();
        let worker = thread::spawn(move || {
            let mut id = 0;
            while !done.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((socket, _)) => {
                        id += 1 << 20;
                        let state = shared.clone();
                        thread::spawn(move || {
                            let _ = client(socket, id, &state);
                            let mut s = state.lock().unwrap();
                            s.windows.retain(|_, w| w.owner != id);
                            s.writers.remove(&id);
                        });
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2))
                    }
                    Err(e) => panic!("{e}"),
                }
            }
        });
        Self {
            display,
            lock_path,
            number,
            state,
            stop,
            worker: Some(worker),
        }
    }
    pub fn gap_left(&self) {
        self.state.lock().unwrap().gap = true;
    }
    pub fn dpi(&self, dpi: u32) {
        let mut s = self.state.lock().unwrap();
        s.windows
            .get_mut(&1)
            .unwrap()
            .properties
            .insert(23, (31, 8, format!("Xft.dpi: {dpi}\n").into_bytes()));
    }
    pub fn contains(&self, id: u64) -> bool {
        self.state
            .lock()
            .unwrap()
            .windows
            .contains_key(&(id as u32))
    }
    pub fn geometry(&self, id: u64) -> (u16, u16, bool) {
        let s = self.state.lock().unwrap();
        let w = &s.windows[&(id as u32)];
        (w.w, w.h, w.override_redirect)
    }
    pub fn property(&self, id: u64, name: &str) -> (String, u8, Vec<u8>) {
        let s = self.state.lock().unwrap();
        let (ty, bits, data) = &s.windows[&(id as u32)].properties[&s.atoms[name]];
        (
            s.atoms.iter().find(|(_, v)| *v == ty).unwrap().0.clone(),
            *bits,
            data.clone(),
        )
    }
    pub fn atom(&self, name: &str) -> u32 {
        self.state.lock().unwrap().atom(name)
    }
    pub fn escape(&self, id: u64) {
        let s = self.state.lock().unwrap();
        let w = &s.windows[&(id as u32)];
        let mut event = [0; 32];
        event[0] = 2;
        event[1] = 9;
        put(&mut event, 8, 1);
        put(&mut event, 12, id as u32);
        event[30] = 1;
        (&s.writers[&w.owner]).write_all(&event).unwrap();
    }
}
impl Drop for Display {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.worker.take().unwrap().join().unwrap();
        for s in self.state.lock().unwrap().writers.values() {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
        let _ = std::fs::remove_file(&self.display);
        let _ = std::fs::remove_file(&self.lock_path);
    }
}
pub fn connect(socket: &Path) -> io::Result<UnixStream> {
    let dir = std::fs::File::open(socket.parent().unwrap())?;
    UnixStream::connect(format!(
        "/proc/self/fd/{}/{}",
        dir.as_raw_fd(),
        socket.file_name().unwrap().to_str().unwrap()
    ))
}
