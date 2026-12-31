use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::Instant,
};
pub type R<T> = Result<T, String>;
pub trait Io<T> {
    fn msg(self) -> R<T>;
}
impl<T> Io<T> for std::io::Result<T> {
    fn msg(self) -> R<T> {
        self.map_err(|e| e.to_string())
    }
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Drive {
    pub root: PathBuf,
    pub label: String,
    pub key: String,
    pub kind: String,
}
pub fn kind(root: &Path) -> String {
    if root.join("VIDEO_TS/VIDEO_TS.IFO").is_file() {
        "DVD"
    } else if root.join("BDMV/index.bdmv").is_file() {
        "Blu-ray"
    } else {
        ""
    }
    .into()
}

/// Return the enumerated mounted optical drive that contains `path`, if any.
///
/// Matches both the mount root itself and nested paths inside the disc tree
/// (such as `.../VIDEO_TS` or `.../BDMV`, including trailing slashes and
/// symlinks), preferring the deepest matching mount root.
pub fn drive_for_path(path: &Path) -> Option<Drive> {
    if !path.is_absolute() || !path.exists() {
        return None;
    }
    let target = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut best: Option<(usize, Drive)> = None;
    for drive in drives() {
        if !drive.root.is_dir() {
            continue;
        }
        let root = fs::canonicalize(&drive.root).unwrap_or_else(|_| drive.root.clone());
        if target == root || target.starts_with(&root) {
            let depth = root.components().count();
            if best.as_ref().is_none_or(|(best_depth, _)| depth > *best_depth) {
                best = Some((depth, drive));
            }
        }
    }
    best.map(|(_, drive)| drive)
}
#[cfg(windows)]
fn mounted_volume(root: &Path) -> Drive {
    use std::hash::{Hash, Hasher};
    let k = kind(root);
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let label = root
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    label.hash(&mut hasher);
    for index in ["VIDEO_TS/VIDEO_TS.IFO", "BDMV/index.bdmv"] {
        if let Ok(file) = File::open(root.join(index)) {
            // Read at most 65,536 bytes (32 × 2,048-byte DVD-Video Part 3 /
            // ISO 9660 / UDF logical sectors) to match `linux_volume` in
            // `src/linux_drives.rs` for identical cross-platform drive keys.
            const VOLUME_INDEX_HASH_BYTES: u64 = 32 * 2048;
            let mut data = Vec::new();
            let _ = file.take(VOLUME_INDEX_HASH_BYTES).read_to_end(&mut data);
            data.hash(&mut hasher);
        }
    }
    let key = if k.is_empty() {
        String::new()
    } else {
        format!("{:016x}-{label}", hasher.finish())
    };
    Drive {
        root: root.into(),
        label,
        key,
        kind: if k.is_empty() {
            "Unrecognized".into()
        } else {
            k
        },
    }
}
#[cfg(windows)]
pub fn drives() -> Vec<Drive> {
    let mut out = vec![];
    for info in disc_os_ffi::drives::enumerate_optical_drives() {
        let k = if info.mounted { kind(&info.root) } else { String::new() };
        let label = if k.is_empty() { String::new() } else { info.label };
        let n = info.serial;
        out.push(Drive {
            key: if k.is_empty() {
                String::new()
            } else {
                format!("{n:08x}-{label}")
            },
            root: info.root,
            kind: if info.mounted && k.is_empty() { "Unrecognized".into() } else { k },
            label,
        });
    }
    // Explicit mounts also support mounted disc folders or VM/container optical
    // drives enumerated by drive_id across platforms.
    let roots_str =
        crate::overrides::resolve_mount_roots(&crate::overrides::load_extra_settings()).value;
    if !roots_str.is_empty() {
        let roots = std::ffi::OsString::from(roots_str);
        for root in std::env::split_paths(&roots).filter(|p| p.is_absolute() && p.is_dir()) {
            if !out.iter().any(|d| d.root == root) {
                out.push(mounted_volume(&root));
            }
        }
    }
    out
}
#[cfg(windows)]
pub fn eject(d: &Drive) -> R<()> {
    if d.key.is_empty() || !drives().contains(d) {
        return Err("Disc changed before eject".into());
    }
    let cmd = |s: String| disc_os_ffi::drives::mci_send_string(&s);
    let alias = format!(
        "disc{}",
        d.root.display().to_string().chars().next().unwrap()
    );
    let mut err = cmd(format!(
        "open {} type cdaudio alias {alias}",
        d.root.display().to_string().trim_end_matches('\\')
    ));
    if err == 0 {
        err = cmd(format!("set {alias} door open"));
        cmd(format!("close {alias}"));
    }
    if err != 0 {
        Err("Please eject manually".into())
    } else {
        Ok(())
    }
}
pub fn clean(label: &str) -> String {
    let s: String = label
        .chars()
        .map(|c| {
            if c.is_control() || "_<>:\"/\\|?*".contains(c) {
                ' '
            } else {
                c
            }
        })
        .collect();
    let s = s
        .trim_matches([' ', '.'])
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if s.len() > 160 || s.is_empty() {
        return String::new();
    }
    let base = s.split('.').next().unwrap_or("").to_ascii_uppercase();
    if ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"].contains(&base.as_str())
        || ((base.starts_with("COM") || base.starts_with("LPT")) && base.len() == 4)
    {
        return String::new();
    }
    s
}
pub fn guess(label: &str) -> String {
    let s = clean(&label.replace('.', " "));
    let mut v: Vec<&str> = s.split_whitespace().collect();
    while let Some(x) = v.last() {
        if [
            "DVD",
            "DVD9",
            "DVD5",
            "BD",
            "US",
            "PAL",
            "NTSC",
            "WS",
            "FS",
            "BLURAY",
            "BLU-RAY",
            "WIDESCREEN",
            "480P",
            "1080P",
            "2160P",
            "DISC1",
            "D1",
            "16X9",
            "R1",
        ]
        .contains(&x.to_ascii_uppercase().as_str())
        {
            v.pop();
        } else {
            break;
        }
    }
    let mut year = String::new();
    if v.len() > 1 {
        let y = v.last().unwrap().trim_matches(['(', ')', '[', ']']);
        if (1888..=2099).contains(&y.parse::<u16>().unwrap_or(0)) {
            year = format!(" ({y})");
            v.pop();
        }
    }
    let mut t = v.join(" ");
    let u = t.to_uppercase();
    let key = u.trim_end_matches(|c: char| c.is_numeric() || c == ' ' || c == '-');
    if key.is_empty()
        || [
            "VIDEO TS",
            "VIDEO",
            "NEW VOLUME",
            "DVD VIDEO",
            "DVDROM",
            "DVD ROM",
            "BDMV",
            "BD ROM",
            "BD VIDEO",
            "DISC",
            "UNTITLED",
            "MOVIE",
            "TITLE",
            "NO NAME",
            "MY DISC",
            "DVD",
            "BLU RAY",
        ]
        .contains(&key)
        || u.starts_with("VTS ")
    {
        return String::new();
    }
    if u == t && t.len() > 4 {
        t = v
            .iter()
            .map(|word| {
                let mut cs = word.chars();
                let f = cs.next().unwrap();
                format!("{}{}", f, cs.as_str().to_lowercase())
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
    t + &year
}
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub path: PathBuf,
    pub start: u64,
    pub bytes: u64,
}
#[derive(Debug, Clone, PartialEq)]
pub struct Title {
    pub label: String,
    pub secs: u64,
    pub parts: Vec<Span>,
    pub ext: String,
    pub manual: bool,
    pub edition: Option<Edition>,
}
#[derive(Debug, Clone, PartialEq)]
pub struct Edition {
    pub wide: bool,
    pub duration_ms: u64,
    pub chapters: Vec<u64>,
}
impl Edition {
    pub fn aspect(&self) -> &'static str {
        if self.wide {
            "16:9"
        } else {
            "4:3"
        }
    }
    // Size is a poor guide to which cut a title contains. Require matching
    // chapter positions, allowing a small offset for the opening logo.
    pub fn counterpart(&self, other: &Self) -> bool {
        if self.wide == other.wide
            || self.duration_ms.min(other.duration_ms) < 1_200_000
            || self.duration_ms.abs_diff(other.duration_ms) > 15_000
            || self.chapters.len() < 3
            || self.chapters.len() != other.chapters.len()
        {
            return false;
        }
        self.chapters
            .iter()
            .zip(&other.chapters)
            .all(|(a, b)| a.abs_diff(*b) <= 15_000)
    }
}

fn program_edition(b: &[u8], p: usize, row: usize, cells: usize) -> Option<Edition> {
    let wide = match b.get(512)? & 12 {
        0 => false,
        12 => true,
        _ => return None,
    };
    let programs = *b.get(p + 2)? as usize;
    let map = p + take(b, p + 230, 2)?;
    let pal = b.get(p + 7)? >> 6 == 1;
    let mut chapters = Vec::new();
    let mut ticks = 0;
    let ms = |n: u64| if pal { n * 40 } else { (n * 1001 + 15) / 30 };
    for i in 0..cells {
        if chapters.len() < programs && *b.get(map + chapters.len())? as usize == i + 1 {
            chapters.push(ms(ticks));
        }
        let pos = row + i * 24 + 4;
        let secs = bcd(*b.get(pos)?) * 3600 + bcd(*b.get(pos + 1)?) * 60 + bcd(*b.get(pos + 2)?);
        ticks += secs * if pal { 25 } else { 30 } + bcd(b.get(pos + 3)? & 63);
    }
    if chapters.len() != programs || chapters.first() != Some(&0) {
        return None;
    }
    let duration_ms = ms(ticks);
    chapters.retain(|t| t + 1000 < duration_ms);
    Some(Edition {
        wide,
        duration_ms,
        chapters,
    })
}
impl Title {
    pub fn len(&self) -> u64 {
        self.parts.iter().map(|x| x.bytes).sum()
    }
    pub fn summary(&self) -> String {
        format!(
            "{}   ·   {}   ·   {:.2} GB",
            self.label,
            if self.secs > 0 {
                format!("{}h {:02}m", self.secs / 3600, (self.secs / 60) % 60)
            } else {
                "Check length".into()
            },
            self.len() as f64 / 1e9
        )
    }
}
fn take(b: &[u8], o: usize, n: usize) -> Option<usize> {
    Some(
        b.get(o..o + n)?
            .iter()
            .fold(0, |a, &x| (a << 8) + x as usize),
    )
}
fn bcd(b: u8) -> u64 {
    (b / 16 * 10 + b % 16) as u64
}
/// Map the actual selected program chain, never the longest VOB or a menu.
pub fn recovery_title(root:&Path,set:usize,chain:usize,ifo:&[u8])->Option<Title>{
    if !(1..=99).contains(&set) || chain==0 {return None}
    let pgc_count = crate::disc_optical::ifo::vts_pgc_count(ifo).ok()?;
    let table=take(ifo,204,4)?*2048;
    if table==0 || chain>pgc_count{return None}
    let p=table+take(ifo,table+12+8*(chain-1),4)?;
    let cells=*ifo.get(p+3)? as usize;
    let row=p+take(ifo,p+232,2)?;
    // Never flatten interleaved angles or jump over an authored cell command.
    for i in 0..cells{
        let r=row+i*24;
        if *ifo.get(r)?&0xf4!=0 || *ifo.get(r+3)?!=0 {return None}
    }
    let mut files=Vec::new();
    for i in 1..=9 {
        let path=root.join("VIDEO_TS").join(format!("VTS_{set:02}_{i}.VOB"));
        let Some(file)=whole(path) else {break};
        if file.bytes%2048!=0{return None}
        files.push(file);
    }
    dvd_pgc(ifo,table,chain-1,&files,set as u8)
}
fn dvd_pgc(b: &[u8], table: usize, i: usize, files: &[Span], set: u8) -> Option<Title> {
    let p = table + take(b, table + 12 + 8 * i, 4)?;
    let cells = *b.get(p + 3)? as usize;
    let secs = bcd(*b.get(p + 4)?) * 3600 + bcd(*b.get(p + 5)?) * 60 + bcd(*b.get(p + 6)?);
    if secs == 0 || secs > 86400 {
        return None;
    }
    let row = p + take(b, p + 232, 2)?;
    let mut parts: Vec<Span> = vec![];
    for j in 0..cells {
        let r = row + j * 24;
        if b.get(r)? & 0xf4 != 0 {
            return None;
        }
        let first = take(b, r + 8, 4)? as u64 * 2048;
        let end = (take(b, r + 20, 4)? as u64 + 1) * 2048;
        let mut pos = 0;
        for f in files {
            let lo = first.max(pos);
            let hi = end.min(pos + f.bytes);
            if lo < hi {
                if let Some(last) = parts
                    .last_mut()
                    .filter(|last| last.path == f.path && last.start + last.bytes == lo - pos)
                {
                    last.bytes += hi - lo
                } else {
                    parts.push(Span {
                        path: f.path.clone(),
                        start: lo - pos,
                        bytes: hi - lo,
                    })
                }
            }
            pos += f.bytes;
        }
        if end > pos || end <= first {
            return None;
        }
    }
    if parts.is_empty() {
        return None;
    }
    let edition = program_edition(b, p, row, cells);
    let aspect = edition
        .as_ref()
        .map(|e| format!("  /  {}", e.aspect()))
        .unwrap_or_default();
    Some(Title {
        label: format!("DVD {set:02}  /  Title {}{aspect}", i + 1),
        edition,
        secs,
        parts,
        ext: "vob".into(),
        manual: false,
    })
}
fn whole(p: PathBuf) -> Option<Span> {
    let m = p.symlink_metadata().ok()?;
    if !m.is_file() || m.len() == 0 {
        return None;
    }
    Some(Span {
        bytes: m.len(),
        path: p,
        start: 0,
    })
}
fn small(path: &Path) -> Option<Vec<u8>> {
    let f = File::open(path).ok()?;
    if f.metadata().ok()?.len() > 16_777_216 {
        return None;
    }
    let mut b = vec![];
    f.take(16_777_216).read_to_end(&mut b).ok()?;
    Some(b)
}
/// The Blu-ray title of one playlist of a disc.
fn blu_ray_title(path: &Path, bdmv: &crate::bdmv_reader::BdmvRoot) -> Option<Title> {
    let bytes = small(path)?;
    let movie = crate::bdmv_reader::parse_playlist(&bytes).ok()?;
    if movie.play_items.is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    for clip in movie.clip_ids() {
        let stream = bdmv.stream_dir().join(format!("{clip}.m2ts"));
        let span = whole(stream.clone()).or_else(|| whole(stream.with_extension("M2TS")))?;
        parts.push(span);
    }
    let chapters = movie.chapter_positions_ms();
    let edition = if chapters.is_empty() {
        None
    } else {
        Some(Edition {
            wide: movie.is_widescreen(),
            duration_ms: movie.duration_ms(),
            chapters,
        })
    };
    Some(Title {
        label: format!("Playlist {}", path.file_stem()?.to_str()?),
        edition,
        secs: movie.duration_seconds(),
        manual: parts.len() != 1,
        parts,
        ext: "m2ts".into(),
    })
}

/// The playlists a disc names as its titles, in the order of the disc.
fn named_playlists(bdmv: &crate::bdmv_reader::BdmvRoot) -> Vec<PathBuf> {
    let Ok(Some(index)) = bdmv.index() else {
        return Vec::new();
    };
    let mut numbers = Vec::new();
    if let Some(first) = index.first_play.as_ref() {
        numbers.push(first.playlist_ref);
    }
    numbers.extend(index.titles.iter().map(|title| title.playlist_ref));
    let mut out = Vec::new();
    for number in numbers {
        let path = bdmv.playlist_dir().join(format!("{number:05}.mpls"));
        if !out.contains(&path) {
            out.push(path);
        }
    }
    out
}

/// The length of a clip of a disc, as the clip information file names it.
fn clip_seconds(bdmv: &crate::bdmv_reader::BdmvRoot, clip: &Path) -> u64 {
    let Some(id) = clip.file_stem().and_then(|name| name.to_str()) else {
        return 0;
    };
    let path = bdmv.clip_info_dir().join(format!("{id}.clpi"));
    let Some(bytes) = small(&path) else {
        return 0;
    };
    crate::bdmv_reader::parse_clip_info(&bytes)
        .map(|info| info.duration_seconds())
        .unwrap_or(0)
}
fn load_disc_registry() -> Option<disc_library::settings_registry::SettingsRegistry> {
    let path = crate::overrides::default_data_dir().join("studio.json");
    let raw = fs::read_to_string(path).ok()?;
    disc_library::settings_registry::SettingsRegistry::from_json(&raw).ok()
}

pub fn scan(root: &Path) -> R<Vec<Title>> {
    if root.is_file() {
        let part = whole(root.into()).ok_or("No readable video")?;
        return Ok(vec![Title {
            edition: None,
            parts: vec![part],
            label: "Video file".into(),
            secs: 0,
            ext: root
                .extension()
                .unwrap_or_default()
                .to_string_lossy()
                .into(),
            manual: false,
        }]);
    }
    let reg = load_disc_registry();
    let prefer_wide = reg
        .as_ref()
        .and_then(|r| r.get_bool("disc.prefer_widescreen").ok())
        .unwrap_or(true);
    let dvd_nav_policy = reg
        .as_ref()
        .and_then(|r| r.get_text("disc.dvd_menu_navigation").ok())
        .unwrap_or_else(|| "auto_play".into());
    let bdmv_strategy = reg
        .as_ref()
        .and_then(|r| r.get_text("disc.bdmv_playlist_strategy").ok())
        .unwrap_or_else(|| "longest_feature".into());

    let is_bdmv = root.join("BDMV").is_dir();
    let mut list = Vec::<Title>::new();
    let dvd = root.join("VIDEO_TS");
    if dvd.is_dir() {
        let names = fs::read_dir(&dvd)
            .msg()?
            .flatten()
            .map(|e| (e.file_name().to_string_lossy().to_uppercase(), e.path()))
            .collect::<std::collections::BTreeMap<_, _>>();
        for n in 1..100 {
            let base = format!("VTS_{n:02}");
            let files: Vec<_> = (1..=9)
                .filter_map(|i| whole(names.get(&format!("{base}_{i}.VOB"))?.clone()))
                .collect();
            if files.is_empty() {
                continue;
            }
            let mut found = false;
            if let Some(b) = names.get(&format!("{base}_0.IFO")).and_then(|p| small(p)) {
                let table = take(&b, 204, 4).unwrap_or(0) * 2048;
                if table != 0 && crate::disc_optical::ifo::vts_pgc_count(&b).is_ok() {
                    let pgc_count = crate::disc_optical::ifo::vts_pgc_count(&b).unwrap_or(0);
                    for i in 0..pgc_count.min(512) {
                        if let Some(mut t) = dvd_pgc(&b, table, i, &files, n) {
                            if dvd_nav_policy == "manual_menu" {
                                t.manual = true;
                            }
                            found = true;
                            if !list.iter().any(|x| x.parts == t.parts) {
                                list.push(t)
                            }
                        }
                    }
                }
            }
            if !found {
                list.push(Title {
                    edition: None,
                    label: format!("DVD set {n:02} • full stream"),
                    secs: 0,
                    parts: files,
                    ext: "vob".into(),
                    manual: true,
                })
            }
        }
    } else if is_bdmv {
        if let Ok(bdmv) = crate::bdmv_reader::BdmvRoot::discover(root) {
            if bdmv_strategy == "all_episodes" {
                for p in bdmv.playlists().unwrap_or_default() {
                    if let Some(t) = blu_ray_title(&p, &bdmv) {
                        if !list.iter().any(|x| x.parts == t.parts && x.secs == t.secs) {
                            list.push(t)
                        }
                    }
                }
            } else {
                for p in named_playlists(&bdmv) {
                    if let Some(mut t) = blu_ray_title(&p, &bdmv) {
                        if bdmv_strategy == "manual" {
                            t.manual = true;
                        }
                        if !list.iter().any(|x| x.parts == t.parts && x.secs == t.secs) {
                            list.push(t)
                        }
                    }
                }
                if list.is_empty() {
                    for p in bdmv.playlists().unwrap_or_default() {
                        if let Some(mut t) = blu_ray_title(&p, &bdmv) {
                            if bdmv_strategy == "manual" {
                                t.manual = true;
                            }
                            if !list.iter().any(|x| x.parts == t.parts && x.secs == t.secs) {
                                list.push(t)
                            }
                        }
                    }
                }
            }
        }
        if list.is_empty() {
            if let Ok(bdmv) = crate::bdmv_reader::BdmvRoot::discover(root) {
                for p in bdmv.streams().unwrap_or_default() {
                    if p.extension()
                        .is_some_and(|x| x.eq_ignore_ascii_case("m2ts"))
                    {
                        if let Some(s) = whole(p.clone()) {
                            list.push(Title {
                                edition: None,
                                label: format!(
                                    "Clip {}",
                                    p.file_name()
                                        .map(|name| name.to_string_lossy())
                                        .unwrap_or_default()
                                ),
                                secs: clip_seconds(&bdmv, &p),
                                parts: vec![s],
                                ext: "m2ts".into(),
                                manual: true,
                            })
                        }
                    }
                }
            }
        }
    }
    let keep_natural_order = (is_bdmv && bdmv_strategy == "all_episodes")
        || (!is_bdmv && dvd_nav_policy == "extract_all_titles");
    if !keep_natural_order {
        list.sort_by_key(|t| std::cmp::Reverse((t.secs, t.len())));
    }
    if let Some(mate) = edition_pair(&list) {
        list.swap(1, mate);
        if list[1].edition.as_ref().is_some_and(|e| e.wide == prefer_wide) {
            list.swap(0, 1);
        }
    }
    if list.is_empty() {
        return Err("No readable DVD or Blu-ray feature found. Choose the folder containing VIDEO_TS or BDMV.".into());
    }
    Ok(list)
}
fn edition_pair(t: &[Title]) -> Option<usize> {
    let first = t.first()?.edition.as_ref()?;
    let mut matches = t
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, x)| x.edition.as_ref().is_some_and(|e| first.counterpart(e)));
    let (i, _) = matches.next()?;
    matches.next().is_none().then_some(i)
}
pub fn review(t: &[Title]) -> bool {
    if load_disc_registry()
        .and_then(|r| r.get_text("disc.dvd_menu_navigation").ok())
        .is_some_and(|p| p == "manual_menu")
    {
        return true;
    }
    let f = &t[0];
    let mate = edition_pair(t);
    f.manual
        || f.secs < 2400
        || t.iter()
            .enumerate()
            .skip(1)
            .any(|(i, v)| Some(i) != mate && (v.secs * 5 >= f.secs * 4 || v.len() > f.len()))
}
pub fn scrambled(data:&[u8])->bool {
    data.chunks_exact(2048).any(|s|s.starts_with(&[0,0,1,186]) && s[20]&0x30!=0
        && s[14..17]==[0,0,1] && (s[17]==0xbd || s[17]&0xf0==0xe0))
}
pub fn stage(t: &Title, dst: &Path, tick: impl FnMut(f32, String) -> R<()>) -> R<()> {
    let report = stage_checked(t, dst, tick)?;
    if report.repaired > 0 || !report.damaged.is_empty() {
        eprintln!(
            "DVD sector check: {} damaged sector(s) re-read cleanly, {} unreadable",
            report.repaired,
            report.damaged.len()
        );
    }
    Ok(())
}

/// What the sector check repaired while staging a DVD title.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SectorRepair {
    /// Sectors that came back invalid and re-read cleanly.
    pub repaired: u64,
    /// Sector indexes (within the staged copy) that stayed unreadable after
    /// every retry. They are replaced by an MPEG-2 padding pack so the program
    /// stream stays structurally valid; decoding conceals the lost picture data.
    pub damaged: Vec<u64>,
}

const DVD_SECTOR: usize = 2048;

/// Every DVD-Video VOB sector is exactly one MPEG-2 program stream pack
/// (ISO/IEC 13818-1 pack header, DVD-Video 2,048-byte logical block). A sector
/// without a pack header was never authored that way: it is a bad read
/// (drives can return zero-filled or garbage blocks without an error).
pub(crate) fn dvd_pack_valid(sector: &[u8]) -> bool {
    sector.len() == DVD_SECTOR && sector[..4] == [0, 0, 1, 0xba] && sector[4] >> 6 == 1
}

/// Read sectors straight from the drive, bypassing the operating system file
/// cache, so a block that came back damaged once is genuinely read again
/// instead of being served from the cached bad copy.
pub(crate) fn reread_uncached(path: &Path, offset: u64, out: &mut [u8]) -> std::io::Result<()> {
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(0x2000_0000); // FILE_FLAG_NO_BUFFERING
    }
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(0o40000); // O_DIRECT
    }
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(0o200000); // O_DIRECT
    }
    // Uncached transfers need a sector-aligned buffer, offset and length.
    let mut aligned = vec![0u8; out.len() + 4096];
    let shift = aligned.as_ptr().align_offset(4096).min(4096);
    let buffer = &mut aligned[shift..shift + out.len()];
    let direct = options.open(path).and_then(|mut f| {
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(buffer)
    });
    match direct {
        Ok(()) => {
            out.copy_from_slice(buffer);
            Ok(())
        }
        Err(_) => {
            let mut f = File::open(path)?;
            f.seek(SeekFrom::Start(offset))?;
            f.read_exact(out)
        }
    }
}

/// Re-read one invalid DVD sector until it comes back as a valid pack.
/// Attempts back off so a drive recovering from a marginal area can settle.
pub(crate) fn reread_dvd_sector(path: &Path, offset: u64, out: &mut [u8], attempts: u32) -> bool {
    const BACKOFF_MS: [u64; 8] = [0, 40, 120, 250, 500, 800, 1200, 1600];
    let mut scratch = [0u8; DVD_SECTOR];
    for attempt in 0..attempts.max(1) as usize {
        let wait = BACKOFF_MS[attempt.min(BACKOFF_MS.len() - 1)];
        if wait > 0 {
            std::thread::sleep(std::time::Duration::from_millis(wait));
        }
        if reread_uncached(path, offset, &mut scratch).is_ok() && dvd_pack_valid(&scratch) {
            out.copy_from_slice(&scratch);
            return true;
        }
    }
    false
}

/// An MPEG-2 padding pack standing in for a sector that stayed unreadable.
/// The pack header copies the clock of the last valid pack so the program
/// stream stays monotonic; the payload is a single padding packet.
pub(crate) fn padding_pack(previous: Option<&[u8]>) -> [u8; DVD_SECTOR] {
    let mut pack = [0xffu8; DVD_SECTOR];
    pack[..4].copy_from_slice(&[0, 0, 1, 0xba]);
    match previous.filter(|p| dvd_pack_valid(p)) {
        Some(p) => pack[4..14].copy_from_slice(&p[4..14]),
        None => pack[4..14].copy_from_slice(&[0x44, 0, 4, 0, 4, 1, 0x01, 0x89, 0xc3, 0xf8]),
    }
    pack[13] = 0xf8; // reserved bits, zero stuffing bytes
    let body = (DVD_SECTOR - 14 - 6) as u16;
    pack[14..18].copy_from_slice(&[0, 0, 1, 0xbe]);
    pack[18..20].copy_from_slice(&body.to_be_bytes());
    pack
}

/// Check every staged DVD sector and repair the invalid ones from the disc.
/// `locate` maps a sector of `buf` to the file and byte offset it came from.
fn repair_dvd_buffer(
    buf: &mut [u8],
    first_index: u64,
    previous: &mut Option<[u8; DVD_SECTOR]>,
    report: &mut SectorRepair,
    deadline: Instant,
    mut locate: impl FnMut(usize) -> Option<(PathBuf, u64)>,
) {
    for (i, sector) in buf.chunks_exact_mut(DVD_SECTOR).enumerate() {
        if !dvd_pack_valid(sector) {
            // A badly damaged disc must not stall for hours: after the time
            // budget each sector gets a single uncached retry.
            let attempts = if Instant::now() < deadline { 8 } else { 1 };
            let fixed = locate(i).is_some_and(|(path, offset)| reread_dvd_sector(&path, offset, sector, attempts));
            if fixed {
                report.repaired += 1;
            } else {
                report.damaged.push(first_index + i as u64);
                sector.copy_from_slice(&padding_pack(previous.as_ref().map(|p| &p[..])));
                continue;
            }
        }
        let mut copy = [0u8; DVD_SECTOR];
        copy.copy_from_slice(sector);
        *previous = Some(copy);
    }
}

/// Stage a title and, for DVD-Video, verify every sector is an MPEG-2 pack.
/// Invalid sectors are re-read uncached from the disc; any that stay
/// unreadable are reported and replaced by padding packs.
pub fn stage_checked(t: &Title, dst: &Path, mut tick: impl FnMut(f32, String) -> R<()>) -> R<SectorRepair> {
    let reg = load_disc_registry();
    let max_retries = reg
        .as_ref()
        .and_then(|r| r.get_int("disc.optical_read_retries").ok())
        .unwrap_or(4)
        .max(0) as u32;
    let speed_limit = reg
        .as_ref()
        .and_then(|r| r.get_int("disc.drive_speed_limit").ok())
        .unwrap_or(0)
        .max(0) as u64;
    let dvd = t.ext.eq_ignore_ascii_case("vob");
    let mut report = SectorRepair::default();
    let mut previous_pack: Option<[u8; DVD_SECTOR]> = None;
    let repair_deadline = Instant::now() + std::time::Duration::from_secs(600);

    let mut aacs_decrypter = if t.ext.eq_ignore_ascii_case("m2ts") {
        t.parts
            .first()
            .and_then(|p| crate::aacs::AacsDecrypter::find_bluray_root(&p.path))
            .map(|bd_root| crate::aacs::AacsDecrypter::open(&bd_root))
            .transpose()?
    } else {
        None
    };

    let mut file = File::create_new(dst).msg()?;
    let start = Instant::now();
    // Exact multiple of 6,144-byte Blu-ray BDAV aligned units (336 × 6,144 = 2,064,384 B)
    // and 2,048-byte DVD sectors (1,008 × 2,048 = 2,064,384 B).
    let mut b = vec![0; 336 * crate::aacs::ALIGNED_UNIT_SIZE];
    let mut done = 0u64;
    let total = t.len();
    for part in &t.parts {
        let mut f = File::open(&part.path).msg()?;
        let mut cursor = part.start;
        f.seek(SeekFrom::Start(cursor)).msg()?;
        let mut left = part.bytes;
        let mut unit_index = part.start / crate::aacs::ALIGNED_UNIT_SIZE as u64;
        while left > 0 {
            let n = left.min(b.len() as u64) as usize;
            let mut attempt = 0u32;
            loop {
                match f.read_exact(&mut b[..n]) {
                    Ok(()) => break,
                    Err(_e) if attempt < max_retries => {
                        attempt += 1;
                        let _ = f.seek(SeekFrom::Start(cursor));
                    }
                    Err(e) if dvd && n % DVD_SECTOR == 0 && cursor % DVD_SECTOR as u64 == 0 => {
                        // Rescue the block sector by sector rather than failing
                        // the whole title for a few unreadable sectors.
                        let mut unreadable = 0usize;
                        for (i, sector) in b[..n].chunks_exact_mut(DVD_SECTOR).enumerate() {
                            let offset = cursor + (i * DVD_SECTOR) as u64;
                            let attempts = if Instant::now() < repair_deadline { 8 } else { 1 };
                            if reread_dvd_sector(&part.path, offset, sector, attempts) {
                                unreadable = 0;
                            } else {
                                unreadable += 1;
                                // A long unreadable run means the drive or disc is
                                // gone, not a scratch: stop and report the error.
                                if unreadable >= 2048 {
                                    return Err(format!(
                                        "Read failed after {} attempt(s). The disc may be damaged or protected. {e}",
                                        attempt + 1
                                    ));
                                }
                                sector.fill(0);
                            }
                        }
                        let _ = f.seek(SeekFrom::Start(cursor + n as u64));
                        break;
                    }
                    Err(e) => {
                        return Err(format!(
                            "Read failed after {} attempt(s). The disc may be damaged or protected. {e}",
                            attempt + 1
                        ))
                    }
                }
            }
            if dvd && n % DVD_SECTOR == 0 && cursor % DVD_SECTOR as u64 == 0 {
                let first_index = done / DVD_SECTOR as u64;
                let path = part.path.clone();
                let base = cursor;
                repair_dvd_buffer(&mut b[..n], first_index, &mut previous_pack, &mut report, repair_deadline, |i| {
                    Some((path.clone(), base + (i * DVD_SECTOR) as u64))
                });
            }
            if t.ext == "vob" && scrambled(&b[..n]) {
                return Err("Protected DVD. Add a playable video file instead.".into());
            }
            if let Some(dec) = aacs_decrypter.as_mut() {
                for unit_slice in b[..n].chunks_exact_mut(crate::aacs::ALIGNED_UNIT_SIZE) {
                    let unit_arr: &mut [u8; crate::aacs::ALIGNED_UNIT_SIZE] =
                        unit_slice.try_into().unwrap();
                    dec.decrypt_aligned_unit(unit_index, unit_arr)?;
                    unit_index += 1;
                }
            }
            file.write_all(&b[..n]).msg()?;
            cursor += n as u64;
            left -= n as u64;
            done += n as u64;
            if speed_limit > 0 {
                let max_bps = speed_limit.saturating_mul(1_385_000).max(1);
                let min_elapsed = done as f64 / max_bps as f64;
                let actual = start.elapsed().as_secs_f64();
                if min_elapsed > actual {
                    std::thread::sleep(std::time::Duration::from_secs_f64(
                        (min_elapsed - actual).min(0.25),
                    ));
                }
            }
            tick(
                done as f32 / total as f32,
                format!(
                    "{:.1} MB/s   ·   {:.2} / {:.2} GB",
                    done as f64 / 1e6 / start.elapsed().as_secs_f64().max(0.01),
                    done as f64 / 1e9,
                    total as f64 / 1e9
                ),
            )?;
        }
    }
    file.sync_all().msg()?;
    if file.metadata().msg()?.len() != total {
        return Err("Staged file incomplete".into());
    }
    Ok(report)
}

#[cfg(target_os="linux")]
include!("linux_drives.rs");

#[cfg(test)]
mod sector_check_tests {
    use super::*;

    fn pack(seed: u8) -> Vec<u8> {
        let mut p = padding_pack(None).to_vec();
        p[30] = seed;
        p
    }

    #[test]
    fn dvd_pack_check_rejects_zero_filled_and_garbage_sectors() {
        assert!(dvd_pack_valid(&pack(1)));
        assert!(!dvd_pack_valid(&[0u8; 2048]));
        let mut garbage = pack(1);
        garbage[..4].copy_from_slice(&[0xfa, 0xff, 0x92, 0xb0]);
        assert!(!dvd_pack_valid(&garbage));
        let mut mpeg1 = pack(1);
        mpeg1[4] = 0x21;
        assert!(!dvd_pack_valid(&mpeg1));
        assert!(!dvd_pack_valid(&pack(1)[..2047]));
        // A padding pack keeps the last valid clock and stays a valid pack.
        let mut clocked = pack(1);
        clocked[4..14].copy_from_slice(&[0x45, 0x19, 0xd5, 0xef, 0x14, 0x75, 0x01, 0x89, 0xc3, 0xfa]);
        let padding = padding_pack(Some(&clocked));
        assert!(dvd_pack_valid(&padding));
        assert_eq!(padding[4..13], clocked[4..13]);
        assert_eq!(padding[13] & 7, 0);
        assert_eq!(padding[14..18], [0, 0, 1, 0xbe]);
        assert_eq!(u16::from_be_bytes([padding[18], padding[19]]) as usize, 2048 - 20);
    }

    #[test]
    fn staging_repairs_or_reports_every_invalid_dvd_sector() {
        let dir = std::env::temp_dir().join(format!("disc-sector-check-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let vob = dir.join("VTS_01_1.VOB");
        let mut data = Vec::new();
        for i in 0..8u8 {
            data.extend_from_slice(&pack(i));
        }
        data[3 * 2048..4 * 2048].fill(0); // zero-filled bad read
        data[5 * 2048..5 * 2048 + 4].copy_from_slice(&[5, 0xff, 0xdd, 0xfb]); // garbage
        fs::write(&vob, &data).unwrap();
        let title = Title {
            label: "TEST".into(),
            secs: 1,
            parts: vec![Span { path: vob.clone(), start: 0, bytes: data.len() as u64 }],
            ext: "vob".into(),
            manual: false,
            edition: None,
        };
        let staged = dir.join("feature.mpg");
        let report = stage_checked(&title, &staged, |_, _| Ok(())).unwrap();
        // The source file itself is damaged, so a re-read cannot fix it: both
        // sectors are reported and replaced with valid padding packs.
        assert_eq!(report.repaired, 0);
        assert_eq!(report.damaged, vec![3, 5]);
        let out = fs::read(&staged).unwrap();
        assert_eq!(out.len(), data.len());
        assert!(out.chunks_exact(2048).all(dvd_pack_valid));
        assert_eq!(out[..3 * 2048], data[..3 * 2048]);
        // A sector that reads back clean on the uncached re-read is repaired.
        let mut sector = [0u8; 2048];
        assert!(reread_dvd_sector(&vob, 2 * 2048, &mut sector, 1));
        assert_eq!(sector[..], data[2 * 2048..3 * 2048]);
        assert!(!reread_dvd_sector(&vob, 3 * 2048, &mut sector, 1));
        let _ = fs::remove_dir_all(&dir);
    }
}