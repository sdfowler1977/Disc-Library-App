use std::thread::sleep;
use crate::disc::{drives, Drive, Edition, Io, R};
use serde_json::json;
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::{
    ffi::{c_void, CString},
    fs,
    path::Path,
    process::{Command, Stdio},
    time::{Duration, Instant},
};
type P = *mut c_void;
#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    #[allow(dead_code)] fn LoadLibraryExW(path: *const u16, file: P, flags: u32) -> P;
    #[allow(dead_code)] fn GetProcAddress(lib: P, name: *const u8) -> P;
}
fn disc_url(root:&Path)->String{
    let name = root.to_string_lossy().replace('\\', "/");
    name.trim_start_matches('/').replace('%',"%25").replace('#',"%23").replace('?',"%3F").replace(' ',"%20")
}
#[allow(dead_code)] fn cs(s: &str) -> R<CString> {
    CString::new(s).map_err(|e| e.to_string())
}
pub fn word(v: &[u8], p: usize, n: usize) -> R<usize> {
    v.get(p..p + n)
        .map(|s| s.iter().fold(0, |a, b| a * 256 + *b as usize))
        .ok_or("Incomplete DVD index".into())
}
fn bcd(n: usize) -> usize {
    (n >> 4) * 10 + (n & 15)
}
// DVD cells are physical, but alternate angles occupy the same slot in
// the movie clock. Follow angle one and verify that path in the reader log.
fn feature_cells(a:&[u8], table:usize, count:usize, angles:usize)->R<Vec<usize>> {
    if !(1..=9).contains(&angles) { return Err("Invalid DVD angle count".into()); }
    let mut path=Vec::new();
    let mut i=0;
    while i<count {
        let pos=table+24*i;
        path.push(i+1);
        match word(a,pos,1)? & 0xf0 {
            0 => i+=1,
            0x50 if angles>1 && i+angles<=count => {
                for offset in 0..angles {
                    let cell=pos+24*offset;
                    let flag=if offset==0 {0x50} else if offset+1==angles {0xd0} else {0x90};
                    if word(a,cell,1)? & 0xf0 != flag || word(a,cell+4,4)?!=word(a,pos+4,4)?
                        || word(a,cell+3,1)?!=0 {
                        return Err("Inconsistent DVD angle block".into());
                    }
                }
                i+=angles;
            }
            _ => return Err("Unsupported DVD branch".into()),
        }
    }
    if angles>1 && path.len()==count { return Err("Missing DVD angle block".into()); }
    Ok(path)
}
fn index(vm: &[u8], a: &[u8], title: usize) -> R<serde_json::Value> {
    let t = word(&vm, 196, 4)? * 2048;
    if title == 0 || title > word(&vm, t, 2)? {
        return Err("Not a DVD title".into());
    }
    let r = t + 8 + 12 * (title - 1);
    let set = word(&vm, r + 6, 1)?;
    let tt = word(&vm, r + 7, 1)?;
    let chapters = word(&vm, r + 2, 2)?;
    let angles = word(vm,r+1,1)?;
    if tt == 0 || chapters == 0 {
        return Err("Invalid DVD feature".into());
    }
    let ptt = word(&a, 200, 4)? * 2048;
    let link = ptt + word(&a, ptt + 8 + (tt - 1) * 4, 4)?;
    let chain = word(&a, link, 2)?;
    if chain == 0 {
        return Err("No title program".into());
    }
    let pg = word(&a, 204, 4)? * 2048;
    let c = pg + word(&a, pg + 12 + (chain - 1) * 8, 4)?;
    let count = word(&a, c + 3, 1)?;
    let map = c + word(&a, c + 230, 2)?;
    let table = c + word(&a, c + 232, 2)?;
    let mut starts = Vec::new();
    let mut cells = Vec::new();
    let mut program_cells = Vec::new();
    let mut chapter_sectors=Vec::new();
    let mut ticks = 0usize;
    let mut sectors = 0usize;
    let pal = word(&a, c + 7, 1)? >> 6 == 1;
    let rate = if pal { 25 } else { 30 };
    let mut first = 0;
    let path=feature_cells(a,table,count,angles)?;
    for &number in &path {
        let i=number-1;
        let pos = table + 24 * i;
        if i == 0 {
            first = word(&a, pos + 8, 4)?
        }
        let cell_start=sectors;
        sectors += 1 + word(&a, pos + 20, 4)?
            .checked_sub(word(&a, pos + 8, 4)?)
            .ok_or("Invalid DVD cell")?;
        if starts.len() < chapters {
            let o = link + 4 * starts.len();
            if word(&a, o, 2)? != chain {
                return Err("Multiple DVD program chains".into());
            }
            let pn = word(&a, o + 2, 2)?;
            if pn == 0 {
                return Err("Bad program map".into());
            }
            if word(&a, map + pn - 1, 1)? == i + 1 {
                starts.push(ticks);
                program_cells.push(i+1);
                chapter_sectors.push(cell_start);
            }
        }
        ticks += rate
            * (bcd(word(&a, pos + 4, 1)?) * 3600
                + bcd(word(&a, pos + 5, 1)?) * 60
                + bcd(word(&a, pos + 6, 1)?))
            + bcd(word(&a, pos + 7, 1)? & 63);
        cells.push((ticks,word(a,pos+3,1)?));
    }
    if starts.len() != chapters || starts.first() != Some(&0) {
        return Err("Incomplete DVD chapter map".into());
    }
    let ms = |n: usize| if pal { n * 40 } else { (n * 1001 + 15) / 30 };
    let duration = ms(ticks);
    let last_start=starts.last().copied().map(ms);
    let marks: Vec<_> = starts
        .into_iter()
        .map(ms)
        .filter(|&x| x + 1000 < duration)
        .collect();
    let mut tracks = vec![];
    let mut channels = json!({});
    let mut ordinal = 0usize;
    for resolved in crate::disc_optical::ifo::parse_vts_audio_map_for_pgc(a, chain)? {
        if !resolved.available {
            continue;
        }
        let supported = matches!(
            resolved.track.coding,
            crate::disc_optical::ifo::AudioCoding::Ac3
                | crate::disc_optical::ifo::AudioCoding::Mpeg1
                | crate::disc_optical::ifo::AudioCoding::Mpeg2Ext
                | crate::disc_optical::ifo::AudioCoding::Lpcm
                | crate::disc_optical::ifo::AudioCoding::Dts
        );
        if !supported {
            continue;
        }
        let stream = (resolved.substream_id & 7) as usize;
        if resolved.track.coding == crate::disc_optical::ifo::AudioCoding::Ac3 {
            channels[stream.to_string()] = json!(ordinal);
            let lb = resolved.track.language.as_bytes();
            let lang_code = if lb.len() >= 2 && resolved.track.language != "und" {
                ((lb[0] as usize) << 8) | (lb[1] as usize)
            } else {
                0usize
            };
            tracks.push(json!({
                "stream": stream,
                "lang": lang_code,
                "role": resolved.track.role.code(),
                "channels": resolved.track.channels
            }));
        }
        ordinal += 1;
    }
    let mut result=json!({"title":title,"set":set,"chapter_count":chapters,"start_ms":marks,"expected_ms":duration,"sectors":sectors,"first_sector":first,"pal":pal,"wide":word(a,512,1)?&12==12,"tracks":tracks});
    result["chapter_sectors"]=json!(chapter_sectors);
    result["audio_channels"]=channels;
    if marks.len()+1==chapters {
        result["exit_ms"]=json!(last_start);
    }
    if duration>=900_000 && angles==1 {
        if let Some(layout)=cell_layout(a,c,table,count){
            result["cell_layout"]=json!(layout);
            let mut spans=Vec::new();
            for i in 0..count{
                let off=table+i*24;
                spans.push([word(a,off+8,4)?,word(a,off+20,4)?,word(a,off+4,4)?]);
            }
            result["ordered_cells"]=json!(spans);
            if layout=="branched"{
                let mut seen=std::collections::BTreeSet::new();
                let mut duplicate=false;
                for i in 0..count{
                    if !seen.insert((word(a,table+i*24+8,4)?,word(a,table+i*24+20,4)?)){duplicate=true;}
                }
                result["duplicate_cells"]=json!(duplicate);
                // Only the very last program may jump to a tiny shared exit.
                if !duplicate && count>=4 && chapters>=4 && program_cells.last()==Some(&count)
                    && marks.len()==chapters && duration-marks[chapters-1]<=2000
                    && sectors-chapter_sectors[chapters-1]<=256 && cells.iter().all(|x|x.1==0) {
                    let last=word(a,table+(count-1)*24+8,4)?;
                    let body=chapter_sectors[chapters-1];
                    if (last>first+body || last+sectors-body<=first) && (1..count-1).all(|i|
                        word(a,table+i*24+8,4).ok()==word(a,table+(i-1)*24+20,4).ok().map(|n|n+1)){
                        result["exit_sector"]=json!(last);
                        result["episode_sectors"]=json!(body);
                    }
                }
            }
        }
    }
    if angles>1 {
        result["angle_count"]=json!(angles);
        result["angle_path"]=json!(path);
    } else if cells.iter().any(|v|v.1!=0) {
        result["program_cells"]=json!(program_cells);
        result["cell_ends"]=json!(cells.iter().map(|v|ms(v.0)).collect::<Vec<_>>());
        result["commands"]=json!(cells.iter().map(|v|v.1).collect::<Vec<_>>());
    }
    Ok(result)
}

fn edition(idx: &serde_json::Value) -> Option<Edition> {
    Some(Edition {
        wide: idx["wide"].as_bool()?,
        duration_ms: idx["expected_ms"].as_u64()?,
        chapters: idx["start_ms"]
            .as_array()?
            .iter()
            .map(|v| v.as_u64())
            .collect::<Option<_>>()?,
    })
}

// Read each title set at most once, even on DVDs with many menu aliases.
fn titles(root: &Path) -> R<Vec<serde_json::Value>> {
    Ok(title_inventory(root)?.0)
}
pub(crate) fn title_inventory(root:&Path)->R<(Vec<serde_json::Value>,Option<u64>)>{
    let d = root.join("VIDEO_TS");
    let vm = fs::read(d.join("VIDEO_TS.IFO")).msg()?;
    let t = word(&vm, 196, 4)? * 2048;
    let mut unindexed=Some(0);
    let mut sets = std::collections::BTreeMap::new();
    let mut out = Vec::new();
    for title in 1..=word(&vm, t, 2)?.min(99) {
        let set = word(&vm, t + 8 + 12 * (title - 1) + 6, 1)?;
        if !(1..=99).contains(&set) {
            unindexed=None;
            continue;
        }
        let a = sets
            .entry(set)
            .or_insert_with(|| fs::read(d.join(format!("VTS_{set:02}_0.IFO"))).ok());
        if let Some(a) = a {
            if let Ok(idx) = index(&vm, a, title) {
                out.push(idx);
            } else {
                unindexed=unindexed.zip(title_runtime(&vm,a,t+8+12*(title-1))).map(|(x,y)|x.max(y));
            }
        } else {unindexed=None;}
    }
    Ok((out,unindexed))
}
include!("../../../src/auto_feature.rs");
include!("../../../src/cell_map.rs");
include!("../../../src/supplement.rs");
pub(crate) fn single_feature(all:&[serde_json::Value],unknown:Option<u64>)->bool{
    auto_feature(all,unknown).is_some()||mapped_feature(all,unknown).is_some()||menu_pair(all).is_some()
}
pub(crate) fn paired_editions(all:&[serde_json::Value],unknown:Option<u64>)->bool{menu_pair(all).is_some()||mapped_feature(all,unknown).is_some()}
include!("../../../src/batch_reader.rs");
fn counterpart<'a>(
    all: &'a [serde_json::Value],
    base: &serde_json::Value,
) -> Option<&'a serde_json::Value> {
    let src = edition(base)?;
    if src.wide {
        return None;
    }
    let mut matches = all
        .iter()
        .filter(|v| v["pal"] == base["pal"] && edition(v).is_some_and(|e| src.counterpart(&e)));
    let wide = matches.next()?;
    matches.next().is_none().then_some(wide)
}
fn menu_pair(all: &[serde_json::Value]) -> Option<i32> {
    let features: Vec<_> = all
        .iter()
        .filter(|x| x["expected_ms"].as_u64().unwrap_or(0) >= 1_200_000)
        .collect();
    if features.len() != 2 {
        return None;
    }
    let base = features.iter().find(|x| x["wide"] == false)?;
    let wide = counterpart(all, base)?;
    Some(wide["title"].as_i64()? as i32)
}
pub fn preferred(root: &Path, title: usize, audio: i32) -> R<serde_json::Value> {
    let all = titles(root)?;
    select(&all, title, audio)
}
fn select(all: &[serde_json::Value], title: usize, audio: i32) -> R<serde_json::Value> {
    if audio < 0 || !(128..=135).contains(&(audio & 255)) {
        return Err("A Dolby Digital DVD track must be selected".into());
    }
    let base = all
        .iter()
        .find(|x| x["title"] == title)
        .ok_or("Unsupported DVD feature")?;
    let mut selected = base.clone();
    let mut stream = audio & 7;
    let track = base["tracks"]
        .as_array()
        .and_then(|a| a.iter().find(|v| v["stream"] == stream));
    if track.is_none() {
        return Err("A Dolby Digital DVD track must be selected.".into());
    }
    if let (Some(wide), Some(original)) = (counterpart(all, base), track) {
        let mut candidates = wide["tracks"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|a| a["lang"] == original["lang"] && a["role"] == original["role"]);
        if let Some(candidate) = candidates
            .clone()
            .find(|a| a["stream"] == stream)
            .or_else(|| candidates.next())
        {
            selected = wide.clone();
            stream = candidate["stream"].as_i64().unwrap() as i32;
        }
    }
    selected["play_title"] = json!(title);
    selected["audio_id"] = json!((audio & !7) | stream);
    let code = track.and_then(|a| a["lang"].as_u64()).unwrap_or(0);
    selected["language"] = json!(match &(code as u16).to_be_bytes() {
        b"en" => "eng",
        b"es" => "spa",
        b"fr" => "fra",
        b"de" => "deu",
        b"it" => "ita",
        b"ja" => "jpn",
        _ => "und",
    });
    Ok(selected)
}
fn plausible_feature(all:&[serde_json::Value],base:&serde_json::Value,now:i64,chapter:i32)->bool{
    let ms=base["expected_ms"].as_u64().unwrap_or(0);
    let longest=all.iter().filter_map(|v|v["expected_ms"].as_u64()).max().unwrap_or(0);
    (0..=15000).contains(&now) && (0..=1).contains(&chapter) && ms>=2_400_000
        && ms>=longest.saturating_sub(longest/10)
        && base["chapter_count"].as_u64().unwrap_or(0)>=3
}
fn menu_features(all:&[serde_json::Value])->Vec<i32>{
    let mut options:Vec<_>=all.iter().filter_map(|v|{
        let ms=v["expected_ms"].as_u64()?;
        let title=v["title"].as_i64()?;
        if !(1..=99).contains(&title) || ms<60_000 || v["tracks"].as_array()?.is_empty() {return None;}
        Some((ms,v["wide"]==true,title as i32))
    }).collect();
    let long=options.iter().any(|v|v.0>=1_200_000);
    options.retain(|v|!long || v.0>=1_200_000);
    options.sort_by_key(|v|(std::cmp::Reverse(v.0/60000),!v.1,std::cmp::Reverse(v.0),v.2));
    options.into_iter().map(|v|v.2).collect()
}
#[allow(dead_code)] fn manual_title(all:&[serde_json::Value], t:i32, len:i64, audio:i32) -> R<serde_json::Value>{
    if t<=0 || len<=0 { return Err("Choose Play on the disc menu.".into()); }
    let base=all.iter().find(|v|v["title"]==t).ok_or("This title has an unsupported DVD layout.")?;
    let duration=base["expected_ms"].as_i64().ok_or("Missing title duration.")?;
    if duration<60_000 || (len-duration).abs()>duration/350+2000 {
        return Err("Wait for the selected title to begin playing.".into());
    }
    if audio<0 || !(128..=135).contains(&(audio&255)) ||
      !base["tracks"].as_array().is_some_and(|tracks| tracks.iter().any(|a| a["stream"]==(audio&7))){
        return Err("Choose a Dolby Digital track on the DVD menu.".into());
    }
    // An explicit user selection wins over automatic widescreen preference.
    let mut value=select(std::slice::from_ref(base), t as usize,audio)?;
    value["manual_menu"]=json!(true);
    value["menu_length_ms"]=json!(len);
    Ok(value)
}
// A mounted volume can report title zero for minutes while the player
// enumerates the disc. Do not spend the menu or Play timeout in that state.
#[allow(dead_code)] fn player_ready(titles:i32,length:i64,elapsed:u64)->R<bool>{
    if titles>0 || length>0 { return Ok(true); }
    if elapsed>=360 { return Err("DVD player could not finish opening the disc".into()); }
    Ok(false)
}
// A cold optical drive can take longer than the menu animation itself.
// A still DVD menu can have a zero clock forever, so wait for picture
// evidence instead of requiring a nonzero playback time.
#[derive(Default)]
#[allow(dead_code)] struct MenuPicture {
    next_probe: u64,
    seen: Option<u64>,
}
#[allow(dead_code)] impl MenuPicture {
    fn ready(&mut self, elapsed: u64, mut picture: impl FnMut() -> bool) -> bool {
        if let Some(first) = self.seen {
            return elapsed >= 14 && elapsed.saturating_sub(first) >= 3;
        }
        if elapsed >= self.next_probe {
            self.next_probe = elapsed + 3;
            if picture() { self.seen = Some(elapsed); }
        }
        false
    }
}

// A long animated lead-in can ignore Enter until its buttons go live.
// Permit one more activation only on a continuously advancing menu.
#[allow(dead_code)] struct MenuAttempt {
    length: i64,
    first: i64,
    last: i64,
}
#[allow(dead_code)] impl MenuAttempt {
    fn observe(&mut self, title: i32, length: i64, now: i64) -> bool {
        if title != 0 || length != self.length || now < 0 || now + 500 < self.last {
            self.length = 0;
        }
        self.last = self.last.max(now);
        self.first >= 0 && self.length > now + 1000 && now - self.first >= 20_000
    }
}

#[derive(Default)]
#[allow(dead_code)] struct Preview {
    since: Option<Instant>,
    stopped: bool,
}
#[allow(dead_code)] impl Preview {
    fn update(&mut self, ready:bool, stop:bool, now:Instant) -> Option<bool> {
        let pause = if ready {
            let start = *self.since.get_or_insert(now);
            self.stopped || stop || now.duration_since(start) >= Duration::from_secs(10)
        } else {
            self.since = None;
            false
        };
        if self.stopped == pause {return None}
        self.stopped=pause;
        Some(pause)
    }
}
unsafe fn menu(dir: &Path, root: &Path, job: &Path, interactive:bool, label:&str) -> R<serde_json::Value> {
    #[cfg(windows)]
    let lib={
    let path = dir.join("libvlc.dll");
    let utf: Vec<_> = path
        .to_string_lossy()
        .encode_utf16()
        .chain(Some(0))
        .collect();
    let lib = LoadLibraryExW(utf.as_ptr(), std::ptr::null_mut(), 0x1100);
    lib};
    #[cfg(target_os="linux")]
    let lib={
        let _=dir;
        crate::native::init_threads();
        let h=crate::native::library("libvlc.so.5");
        if h.is_null(){return Err("Install the system VLC 3 runtime with DVD playback support.".into());}
        h
    };
    #[cfg(target_os="linux")]
    use crate::native::symbol as GetProcAddress;
    if lib.is_null() {
        let err = std::io::Error::last_os_error();
        #[cfg(windows)]
        if !interactive && err.raw_os_error() == Some(193) {
            let all = titles(root)?;
            let features = menu_features(&all);
            let title = *features.first().ok_or("No supported DVD title with audio was found.")?;
            let base = all.iter().find(|v| v["title"] == title).ok_or("Unsupported DVD feature")?;
            let stream = base["tracks"]
                .as_array()
                .and_then(|tracks| {
                    tracks.iter().find(|t| t["lang"].as_u64() == Some(u16::from_be_bytes(*b"en") as u64) && t["role"] == 1)
                        .or_else(|| tracks.iter().find(|t| t["lang"].as_u64() == Some(u16::from_be_bytes(*b"en") as u64)))
                        .or_else(|| tracks.first())
                })
                .and_then(|t| t["stream"].as_i64())
                .unwrap_or(0) as i32;
            let mut chosen = select(&all, title as usize, 48512 | (stream & 7))?;
            prefer_english(&mut chosen);
            return Ok(chosen);
        }
        return Err(format!("Matching VLC runtime required: {err}"));
    }
    macro_rules! api {
        ($n:ident,$t:ty) => {{
            let p = GetProcAddress(lib, concat!("libvlc_", stringify!($n), "\0").as_ptr());
            if p.is_null() {
                return Err(stringify!($n).to_string());
            }
            std::mem::transmute::<P, $t>(p)
        }};
    }
    let init = api!(new, unsafe extern "C" fn(i32, *const *const i8) -> P);
    let open = api!(media_new_location, unsafe extern "C" fn(P, *const i8) -> P);
    let create = api!(media_player_new_from_media, unsafe extern "C" fn(P) -> P);
    let play = api!(media_player_play, unsafe extern "C" fn(P) -> i32);
    let pause = api!(media_player_set_pause, unsafe extern "C" fn(P,i32));
    let stop = api!(media_player_stop, unsafe extern "C" fn(P));
    let release = api!(media_player_release, unsafe extern "C" fn(P));
    let md_free = api!(media_release, unsafe extern "C" fn(P));
    let close = api!(release, unsafe extern "C" fn(P));
    let title = api!(media_player_get_title, unsafe extern "C" fn(P) -> i32);
    let title_count = api!(media_player_get_title_count, unsafe extern "C" fn(P) -> i32);
    let chapter = api!(media_player_get_chapter, unsafe extern "C" fn(P) -> i32);
    let length = api!(media_player_get_length, unsafe extern "C" fn(P) -> i64);
    let time = api!(media_player_get_time, unsafe extern "C" fn(P) -> i64);
    let jump = api!(media_player_set_title, unsafe extern "C" fn(P, i32));
    let nav = api!(media_player_navigate, unsafe extern "C" fn(P, i32));
    let snap = api!(
        video_take_snapshot,
        unsafe extern "C" fn(P, u32, *const i8, u32, u32) -> i32
    );
    let audio = api!(audio_get_track, unsafe extern "C" fn(P) -> i32);
    #[cfg(target_os="linux")]
    let attach=api!(media_player_set_xwindow,unsafe extern "C" fn(P,u32));
    #[cfg(windows)]
    let attach=api!(media_player_set_hwnd, unsafe extern "C" fn(P,isize));
    let keys=api!(video_set_key_input, unsafe extern "C" fn(P,u32));
    let mouse=api!(video_set_mouse_input, unsafe extern "C" fn(P,u32));
    let mut remote=if interactive {Some(crate::dvd_remote::Remote::open(label,cfg!(test))?)}else{None};
    let args = [
        "--ignore-config",
        "--aout=dummy",
        if interactive {"--no-video-deco"}else{"--vout=dummy"},
        "--no-video-title-show",
        "--no-metadata-network-access",
        "--no-repeat",
        "--no-loop",
        "--quiet",
    ]
    .map(|s| CString::new(s).unwrap());
    let ptrs = args.each_ref().map(|v| v.as_ptr());
    let vlc = init(ptrs.len() as i32, ptrs.as_ptr());
    if vlc.is_null() {
        return Err("Unable to initialize playback".into());
    }
    let m = open(
        vlc,
        cs(&format!(
            "dvd:///{}",
            disc_url(root)
        ))?
        .as_ptr(),
    );
    if m.is_null() {
        close(vlc);
        return Err("Unable to open DVD".into());
    }
    let p = create(m);
    md_free(m);
    if p.is_null() {
        close(vlc);
        return Err("No player".into());
    }
    let res = (|| -> R<serde_json::Value> {
        if let Some(r)=remote.as_ref(){
            attach(p,r.window.screen as _);
            keys(p,0);
            mouse(p,1);
        }
        if play(p) != 0 {
            return Err("Unable to start menu".into());
        }
        if let Some(remote)=remote.as_mut(){
            use crate::dvd_remote::Action;
            let all=titles(root)?;
            let features=menu_features(&all);
            if features.is_empty(){return Err("No supported DVD title with Dolby audio was found.".into());}
            let mut next=0;
            let mut target=None;
            let start=Instant::now();
            let mut requested=false;
            let mut last=-1;
            let mut changed=Instant::now();
            let mut last_action=Instant::now();
            let mut last_checked=Instant::now();
            let mut announced=None;
            let mut preview=Preview::default();
            loop {
                let t=title(p);
                let len=length(p);
                if t!=last {
                    eprintln!("DVD menu at {}s title={t} length={len}",start.elapsed().as_secs());
                    last=t;changed=Instant::now();
                }
                if last_checked.elapsed().as_secs()>=4 {
                    if !root.join("VIDEO_TS/VIDEO_TS.IFO").is_file(){return Err("Reinsert the original DVD".into())}
                    last_checked=Instant::now();
                }
                if last_action.elapsed().as_secs()>1800 {return Err("DVD menu timed out. Open DVD menu again.".into());}
                if !requested && start.elapsed().as_secs()>=5 && t>=0 {
                    jump(p,0);requested=true;changed=Instant::now();
                }
                let track=audio(p);
                let candidate=manual_title(&all,t,len,track);
                let stable=changed.elapsed().as_millis()>=1200 && time(p)>=0 && requested;
                if target==Some(t) {target=None;}
                let ready=stable && candidate.is_ok() && target.is_none() && features.contains(&t);
                if let Some(paused)=preview.update(ready,false,Instant::now()) {pause(p,paused as i32);}
                let (status,hint)=match candidate.as_ref() {
                    Ok(v) if ready => {
                        let aspect=if v["wide"]==true {"16:9"}else{"4:3"};
                        let lang=v["language"].as_str().unwrap_or("und").to_uppercase();
                        let seconds=v["expected_ms"].as_u64().unwrap_or_default()/1000;
                        (format!("Title {t}    /    {}:{:02}:{:02}    /    {aspect}    /    {lang}",seconds/3600,seconds/60%60,seconds%60),
                         if preview.stopped {"Preview stopped. Start copy saves the movie from chapter one."}
                         else {"Preview only. Start copy saves from chapter one. Pauses after 10s."})
                    }
                    _ if target.is_some() => (format!("Opening title {}â€¦",target.unwrap()),"Try Next title again or press M for the DVD menu."),
                    _ if !requested => ("Opening DVDâ€¦".into(),"Click a menu item or use the arrows and Enter."),
                    _ if t<=0 => ("Choose Play on the DVD menu".into(),"Click a menu item or use the arrows and Enter."),
                    _ if !stable || len<60000 || !features.contains(&t) => ("Waiting for the movieâ€¦".into(),"Short clips are skipped. Try Next title if the menu stalls."),
                    Err(e) => (e.clone(),"Press M to return to the DVD menu."),
                    _ => ("Reading titleâ€¦".into(),"Wait for the picture and audio track.")
                };
                remote.render(&status,hint,ready);
                let selection=ready.then_some((t,preview.stopped));
                if selection!=announced {
                    let note=if ready {format!("{} Â· Title {t} Â· Click Start copy in the DVD window",if preview.stopped {"Preview stopped"} else {"Preview only"})} else {String::new()};
                    if let Err(e)=crate::queue::save(&job.join("preview.txt"),&note){eprintln!("Preview status unavailable: {e}");}
                    announced=selection;
                }
                #[cfg(test)]
                if let Ok(mode)=std::env::var("DISC_TEST_MENU") {
                    if start.elapsed().as_secs()>105{return Err("Test timeout".into());}
                    if requested && t==0 && start.elapsed().as_secs()>=20 && !job.join("test.btn").exists(){
                        let path=cs(&job.join("test-menu.png").display().to_string())?;
                        if snap(p,0,path.as_ptr(),0,0)==0 {
                            fs::write(job.join("test.btn"),b"enter").msg()?;
                            remote.test_key(match mode.as_str() {"cancel"=>27,"next"=>78,_=>13});
                        }
                    }
                    if ready && job.join("test.btn").is_file() && len>1200000 {
                        let path=cs(&job.join("test-opening.png").display().to_string())?;
                        snap(p,0,path.as_ptr(),0,0);
                        remote.test_key(85);
                    }
                }
                if let Some(action)=remote.poll(){
                    eprintln!("DVD control {action:?} at title={t}");
                    last_action=Instant::now();
                    if matches!(action,Action::Menu|Action::Next|Action::Navigate(_)) &&
                        preview.update(false,false,Instant::now())==Some(false) { pause(p,0); }
                    match action {
                        Action::StopPreview=>{
                            if preview.update(ready,true,Instant::now())==Some(true){pause(p,1);}
                        }
                        Action::Cancel=>return Err("DVD menu cancelled".into()),
                        Action::Menu=>{target=None;next=0;requested=true;jump(p,0);changed=Instant::now();}
                        Action::Next=>{
                            if features.len()>1 && features[next]==t {next=(next+1)%features.len();}
                            requested=true;target=Some(features[next]);jump(p,features[next]);
                            next=(next+1)%features.len();
                            changed=Instant::now();
                        }
                        Action::Navigate(n)=>{target=None;requested=true;nav(p,n);changed=Instant::now();}
                        Action::Use if ready && title(p)==t && audio(p)==track && length(p)==len=>{
                            let mut idx=candidate?;
                            idx["play_ms"]=json!(time(p));
                            idx["play_chapter"]=json!(chapter(p));
                            return Ok(idx);
                        }
                        Action::Use=>{}
                    }
                }
                sleep(Duration::from_millis(20));
            }
        }
        let mut last = -100;
        let mut pressed = false;
        let mut attempt: Option<MenuAttempt> = None;
        let mut since = Instant::now();
        let start = Instant::now();
        let mut requested = false;
        let mut requested_wide = None;
        let mut picture = MenuPicture::default();
        let menu_path = cs(&job.join("menu-0.png").display().to_string())?;
        let mut opened=None;
        let mut adjacent=None;
        let mut main_length=0;
        let retry_menu=job.join("retry-menu").is_file();
        let mut zero_since=None;
        let mut last_clock=-1;
        let mut mapped_title=None;
        let mut inventory=None;
        while opened.is_none_or(|at:Instant|at.elapsed().as_secs()<150) {
            sleep(Duration::from_millis(250));
            if job.join("manual.request").exists(){return Err("Open interactive menu".into());}
            let t = title(p);
            let len = length(p);
            if opened.is_none() {
                let elapsed=start.elapsed().as_secs();
                let count=title_count(p);
                if !player_ready(count,len,elapsed)? {
                    if elapsed%15==0 && start.elapsed().subsec_millis()<250 {
                        eprintln!("Opening DVD at {elapsed}s, waiting for the title list");
                    }
                    continue;
                }
                eprintln!("DVD player ready at {elapsed}s with {count} titles");
                opened=Some(Instant::now());
                if std::env::var_os("DISC_PLAY_UP").is_none() {
                    if let Ok((all,unindexed))=title_inventory(root){
                        let prior=drives().into_iter().find(|d|d.root==root && d.kind=="DVD")
                            .and_then(|d|prior_choice(&all,&d.key));
                        let mapped=mapped_feature(&all,unindexed);
                        mapped_title=mapped;
                        inventory=Some(all.clone());
                        let candidate=prior.map(|pair|pair.0).or(mapped).or_else(||auto_feature(&all,unindexed));
                        if let Some(n)=mapped {eprintln!("One full chapter route matches the cell address table: {n}");}
                        eprintln!("DVD index: {} titles mapped, longest unmapped {:?} ms, automatic candidate {:?}",all.len(),unindexed,candidate);
                        if let Some(target)=candidate {
                            eprintln!("Testing title {target} against the chapter map before recording");
                            jump(p,target);
                            let began=Instant::now();
                            let mut prev=None;
                            let candidates=if mapped==Some(target) {
                                std::slice::from_ref(all.iter().find(|v|v["title"]==target).ok_or("Missing selected title")?)
                            }else{all.as_slice()};
                            while began.elapsed()<Duration::from_secs(if retry_menu{32}else{16}){
                                sleep(Duration::from_millis(300));
                                if job.join("manual.request").exists(){return Err("Open interactive menu".into());}
                                let (cur,runtime,now,ch,stream)=(title(p),length(p),time(p),chapter(p),audio(p));
                                if let Some(mut idx)=opening(candidates,target,cur,runtime,now,ch,stream)
                                    .filter(|_|prior.is_none_or(|(_,track)|track==stream)){
                                    if prior.is_some(){idx["prior_feature"]=json!(true);}
                                    if mapped==Some(target){idx["mapped_feature"]=json!(true);}
                                    if prev.is_some_and(|(clock,s)|now>clock && s==stream) && began.elapsed().as_millis()>=1200 {
                                        if snap(p,0,cs(&job.join("opening.png").display().to_string())?.as_ptr(),0,0)==0
                                            && title(p)==target && audio(p)==stream && length(p)==runtime {
                                            idx["player_ready_s"]=json!(elapsed);
                                            eprintln!("Confirmed main feature {target} at {now} ms, chapter {ch}, audio {stream}");
                                            return Ok(idx);
                                        }
                                    }
                                    prev=Some((now,stream));
                                } else {prev=None;}
                                if began.elapsed().as_secs()%3==0 && began.elapsed().subsec_millis()<300 {
                                    eprintln!("Opening probe title={cur} length={runtime} time={now} chapter={ch} audio={stream}");
                                }
                            }
                            eprintln!("Title probe inconclusive. Trying the DVD menu.");
                            jump(p,0);
                            requested=true;
                            since=Instant::now();
                            continue;
                        }
                    }
                }
            }
            let retry_ready = attempt.as_mut().is_some_and(|a| a.observe(t, len, time(p)));
            if t != last {
                eprintln!(
                    "Navigation at {}s title={t} chapter={} length={len} ms",
                    start.elapsed().as_secs(),
                    chapter(p)
                );
                last = t;
                last_clock=-1;
                zero_since=None;
                picture = MenuPicture::default();
                since = Instant::now()
            }
            // Let the DVD's first-play commands advance on a fresh player.
            if retry_menu && !requested && !pressed && opened.unwrap().elapsed().as_secs()<22 {
                if t>0 && len>=1_200_000 && time(p)>0 {
                    if let Some(all)=inventory.as_ref() {
                        let track=audio(p);
                        let now=time(p);
                        if let Some(mut idx)=opening(all,t,t,len,now,chapter(p),track)
                            .filter(|idx|idx["cell_layout"]!="mismatch" && idx["duplicate_cells"]!=true
                                && mapped_title.is_none_or(|n|n==t)){
                            if last_clock>0 && now>last_clock
                                && snap(p,0,cs(&job.join("opening.png").display().to_string())?.as_ptr(),0,0)==0
                                && title(p)==t && length(p)==len && audio(p)==track {
                                idx["first_play"]=json!(true);
                                return Ok(idx)
                            }
                            last_clock=now;
                        }else{last_clock=-1;}
                    }
                }
                continue;
            }
            if pressed && t>0 && len==0 {
                let now=time(p);
                if now!=last_clock {zero_since=None;last_clock=now;}
                if zero_since.get_or_insert_with(Instant::now).elapsed().as_secs()>=25 {
                    eprintln!("DVD transition stalled on title {t} at {now} ms");
                    return Err("Menu action did not open a feature".into())
                }
            }else{zero_since=None;}
            if !requested && start.elapsed().as_secs() >= 5 && t >= 0 {
                jump(p, 0);
                requested = true;
                since = Instant::now();
                eprintln!("Requested DVD menu");
                continue;
            }
            if requested && !pressed && t == 0 {
                let elapsed = since.elapsed().as_secs();
                if !picture.ready(elapsed, || {
                    let ok = snap(p, 0, menu_path.as_ptr(), 0, 0) == 0;
                    eprintln!("DVD menu picture at {elapsed}s available={ok}");
                    ok
                }) {
                    if elapsed >= 90 && picture.seen.is_none() {
                        eprintln!("No DVD menu picture after 90s. No button pressed.");
                        return Err("Menu action did not open a feature".into());
                    }
                    continue;
                }
                if title(p)!=0 || job.join("manual.request").exists() { continue; }
                if let Some(original)=adjacent {
                    // Enter reached a different menu. Never press a button
                    // there. Confirm the root menu has returned first.
                    if len!=original {return Err("Menu action did not open a feature".into())}
                    nav(p,3);
                    sleep(Duration::from_millis(500));
                } else {
                    main_length=len;
                }
                for _ in 0..std::env::var("DISC_PLAY_UP")
                    .ok()
                    .and_then(|x| x.parse::<u8>().ok())
                    .unwrap_or(0)
                    .min(10)
                {
                    nav(p, 1);
                    sleep(Duration::from_millis(400))
                }
                if title(p)!=0 || job.join("manual.request").exists() { continue; }
                eprintln!("Menu picture confirmed. Activating highlighted DVD button.");
                let first = time(p);
                attempt = Some(MenuAttempt { length: len, first, last: first });
                nav(p, 0);
                pressed = true;
                since = Instant::now();
            }
            // Keep short transitions (studio logos etc.) eligible to lead
            // into Play. Reject sustained playback of a short extra.
            if pressed && t>0 && len>0 && len<1_200_000 && since.elapsed().as_secs()>=if len<=30_000 {35}else{6} {
                eprintln!("Rejecting short menu selection {t} ({len} ms)");
                if adjacent.is_some() || requested_wide.is_some() || main_length<=0 { return Err("Menu action did not open a feature".into()) }
                adjacent=Some(main_length);
                attempt=None;
                picture=MenuPicture::default();
                pressed=false;
                jump(p,0);
                since=Instant::now();
                continue;
            }
            if pressed && t > 0 && len >= 1200000 && since.elapsed().as_millis() >= 1200 {
                if requested_wide.is_some_and(|target| target != t) {
                    continue;
                }
                let now = time(p);
                let current_chapter = chapter(p);
                let track = audio(p);
                if track < 0 && since.elapsed().as_secs() < 5 {
                    continue;
                }
                let all = match inventory.as_ref(){Some(v)=>v.clone(),None=>titles(root)?};
                let base = all
                    .iter()
                    .find(|x| x["title"] == t)
                    .ok_or("Unsupported DVD feature")?;
                if mapped_title.is_some_and(|n|n!=t) || base["cell_layout"]=="mismatch" {
                    return Err("Menu action did not open a feature".into());
                }
                let expect = base["expected_ms"].as_i64().unwrap();
                if (adjacent.is_some() || all.iter().any(|v|v["expected_ms"].as_u64().unwrap_or(0)>=2_400_000))
                    && !plausible_feature(if mapped_title==Some(t){std::slice::from_ref(base)}else{&all},base,now,current_chapter) {
                    return Err("Menu action did not open a feature".into());
                }
                if (expect - len).abs() > expect / 350 + 2000 || current_chapter > 1 || now > 15000
                {
                    return Err(format!(
                        "Play boundary mismatch {len} vs {expect} at {}",
                        now
                    ));
                }
                let _ = snap(
                    p,
                    0,
                    cs(&job.join("opening.png").display().to_string())?.as_ptr(),
                    0,
                    0,
                );
                let mut idx = select(&all, t as usize, track)?;
                idx["menu_length_ms"] = json!(len);
                idx["play_ms"] = json!(now);
                idx["play_chapter"] = json!(current_chapter);
                if adjacent.is_some(){idx["menu_adjacent"]=json!(true);}
                idx["player_ready_s"]=json!(opened.unwrap().duration_since(start).as_secs());
                return Ok(idx);
            }
            if pressed && t == 0 && since.elapsed().as_secs() > 22 {
                // An edition chooser may remain open after Play.
                if requested_wide.is_none() {
                    if let Some(target) = menu_pair(&titles(root)?) {
                        attempt = None;
                        requested_wide = Some(target);
                        jump(p, target);
                        since = Instant::now();
                        continue;
                    }
                }
                let _ = snap(
                    p,
                    0,
                    cs(&job.join("destination.png").display().to_string())?.as_ptr(),
                    0,
                    0,
                );
                if adjacent.is_none() && requested_wide.is_none() && main_length>0 && len>0 && len!=main_length
                    && std::env::var_os("DISC_PLAY_UP").is_none() && title(p)==0 {
                    eprintln!("Different submenu opened. Returning to the main menu to try the adjacent button.");
                    adjacent=Some(main_length);
                    attempt=None;
                    picture=MenuPicture::default();
                    pressed=false;
                    jump(p,0);
                    since=Instant::now();
                    continue;
                }
                if retry_ready {
                    attempt = None;
                    eprintln!("Animated menu still advancing at {} ms. Retrying highlighted button once.", time(p));
                    nav(p, 0);
                    since = Instant::now();
                    continue;
                }
                return Err("Menu action did not open a feature".into());
            }
            if start.elapsed().as_secs() % 10 == 0 && start.elapsed().subsec_millis() < 250 {
                eprintln!(
                    "Elapsed {}s title={t} time={} length={len}",
                    start.elapsed().as_secs(),
                    time(p)
                );
            }
        }
        Err("Play did not select a feature. No output published.".into())
    })();
    stop(p);
    release(p);
    close(vlc);
    res
}
// VLC can exit successfully at a read failure, sometimes even logging EOF.
// An incomplete title must never be released to the encoder as complete.
fn reader_status(text: &str) -> R<()> { reader_end(text,false) }
fn reader_end(text: &str, menu_return:bool) -> R<()> {
    let mut skipped = false;
    let mut eof = false;
    let mut title_count=None;
    let mut last_title=None;
    let mut next_missing=None;
    let mut no_device=false;
    let mut opened=false;
    for line in text.lines() {
        let line = line.to_ascii_lowercase();
        if line.contains("dvdread error: read failed") || line.contains("dvdread could not read") {
            let block = line
                .split_whitespace()
                .find(|s| s.starts_with("0x"))
                .map(|s| format!(" at {}", s.trim_end_matches('.')))
                .unwrap_or_default();
            return Err(format!("DVD read failed{block}. Clean the disc and retry."));
        }
        // Some readers probe title N+1 after extracting the last title on both OSes.
        // A folder source also has no underlying device name. Accept these
        // messages only with a successful open, last title and confirmed EOF.
        if let Some(n)=line.split_once("dvdread debug: number of titles: "){
            title_count=n.1.trim().parse::<u32>().ok();
        }
        if line.contains("dvdread debug: open vts "){
            last_title=line.split_once("for title ").and_then(|(_,n)|n.trim().parse::<u32>().ok());
            opened=true;
        }
        if cfg!(any(target_os="linux",test)) && line.trim().ends_with("dvdread error: couldn't find device name.") && !opened{
            no_device=true;
            continue;
        }
        if let Some((_,v))=line.split_once("dvdread error: failed next title, trying another: "){
            if opened && next_missing.is_none() {
                next_missing=Some(v.trim().parse::<u32>().map_err(|_|"Invalid DVD title boundary")?);
                continue;
            }
        }
        if line.contains("playback failure") || line.contains("dvdread error:") {
            return Err("DVD read failed. Check the disc and retry.".into());
        }
        skipped |= line.contains("dvdread") && line.contains("skipping cell");
        eof |= line.contains("eof reached");
    }
    if no_device && !opened || next_missing.is_some_and(|n| !eof || n==0 || Some(n)!=title_count || Some(n)!=last_title) {
        return Err("DVD reader could not open the complete title".into())
    }
    if skipped {
        return Err("DVD reader skipped part of the movie. Clean the disc and retry.".into());
    }
    if !eof && !menu_return {
        return Err("DVD reader did not confirm the end of the movie. Retry the disc.".into());
    }
    Ok(())
}
// A cell command may replace the sub-second end marker with its own
// one-cell program chain. Require the entire feature in order, right
// through its last sector, before treating that reset as an ending.
fn terminal_program(idx:&serde_json::Value, log:&str, cells:&[u64], programs:&[u64])->Option<u64>{
    let map=idx["program_cells"].as_array()?;
    let ends=idx["cell_ends"].as_array()?;
    let commands=idx["commands"].as_array()?;
    let n=ends.len();
    if n<3 || cells.len()!=n || programs.len()!=n || commands.len()!=n
        || map.len()<3 || map.len() as u64!=idx["chapter_count"].as_u64()?
        || idx["start_ms"].as_array()?.len()+1!=map.len() || idx["angle_path"].is_array()
        || map.first()?!=1 || map.last()?.as_u64()?!=n as u64 || commands[n-2].as_u64()?==0
        || cells[n-1]!=1 || programs[n-1]!=1 || idx["navigation"]!=true {return None}
    let starts:Vec<_>=map.iter().map(|v|v.as_u64()).collect::<Option<_>>()?;
    if starts.windows(2).any(|p|p[0]>=p[1]) {return None}
    for i in 0..n-1 {
        if cells[i]!=i as u64+1 || programs[i]!=starts.partition_point(|&c| c<=cells[i]) as u64 {return None}
    }
    let end=ends[n-2].as_u64()?;
    let ms=ends[n-1].as_u64()?.checked_sub(end)?;
    let (before,tail)=log.rsplit_once("DVDNAV_CELL_CHANGE")?;
    let (_,last)=before.rsplit_once("DVDNAV_CELL_CHANGE")?;
    let field=|part:&str,key:&str|->Option<u64>{
        let mut values=part.lines().filter(|l|l.starts_with("dvdnav debug:"))
            .filter_map(|l|l.split_once(key).map(|v|v.1));
        let value=values.next()?.trim().parse().ok()?;
        values.next().is_none().then_some(value)
    };
    let len=field(tail,"- cell_length=")?;
    let ticks=field(tail,"- pgc_length=")?;
    if !(1..=1000).contains(&ms) || idx["expected_ms"]!=ends[n-1]
        || ticks==0 || ticks>90000 || ticks.abs_diff(ms*90)>180
        || field(last,"- cell_length=")?!=idx["sectors"].as_u64()?
        || len==0 || idx["first_sector"]!=len || field(tail,"- pg_length=")?!=len
        || field(tail,"- cell_start=")?!=0 || field(tail,"- pg_start=")?!=0
        || !tail.contains("main debug: EOF reached") || reader_status(log).is_err(){return None}
    Some(end)
}

// A DVD can direct the player across alternative cells inside a chapter.
// Only a logged jump from a cell with an authored command can change timing.
fn navigation_timeline(idx:&serde_json::Value, log:&str)->R<serde_json::Value>{
    let mut result=idx.clone();
    let log=if let Some((main,end))=terminal_exit(idx,log){
        result["terminal_program"]=json!(true);
        result["terminal_exit"]=json!(true);
        result["expected_ms"]=json!(end);
        main
    }else if let Some((main,end))=trailing_vts_exit(idx,log){
        result["terminal_exit"]=json!(true);
        if let Some(end_ms)=end {
            result["terminal_program"]=json!(true);
            result["expected_ms"]=json!(end_ms);
        }
        main
    }else{log};
    let mut cells=Vec::new();
    let mut programs=Vec::new();
    let mut matched=false;
    let mut domain=false;
    let mut opened=false;
    let title=idx["title"].as_u64().ok_or("Missing navigation title")?;
    let chapters=idx["chapter_count"].as_u64().ok_or("Missing navigation chapters")?;
    for line in log.lines() {
        if line.contains("successfully opened") && line.contains(&format!("#{title}:1-{title}:{chapters}'")) {opened=true;}
        if !line.starts_with("dvdnav "){continue;}
        if line.starts_with("dvdnav error:") && (opened || !(line.contains("Unable to open device file") || line.contains("This is probably an Arccos Protected DVD"))) {
            return Err("DVD playback reported a navigation error".into());
        }
        let number=|tag:&str|line.split_once(tag).and_then(|(_,s)|s.trim().parse::<u64>().ok());
        if let Some(v)=number("- vtsN=") {
            if idx["set"]!=v {return Err("DVD playback changed title set".into())}
            matched=true;
        }
        if let Some(v)=number("- domain=") {
            if v!=2{return Err("DVD playback returned to the menu".into())}
            domain=true;
        }
        if let Some(v)=number("- cellN="){cells.push(v);}
        if let Some(v)=number("- pgN="){programs.push(v);}
    }
    if let Some(end)=terminal_program(idx,log,&cells,&programs) {
        cells.pop();
        programs.pop();
        result["terminal_program"]=json!(true);
        result["expected_ms"]=json!(end);
    }
    if !opened || !matched || !domain || cells.first()!=Some(&1) || cells.len()!=programs.len()
        || programs.first()!=Some(&1) || programs.windows(2).any(|p|p[1]<p[0] || p[1]>p[0]+1)
        || programs.last().copied().unwrap_or(0) < idx["start_ms"].as_array().ok_or("Missing DVD chapters")?.len() as u64 {
        return Err("DVD playback did not reach every chapter".into())
    }
    if idx["angle_path"].is_array() {
        if idx["angle_path"]!=json!(cells) {
            return Err("DVD playback did not follow the selected angle".into());
        }
        return Ok(result);
    }
    let mut jumps=Vec::new();
    for pair in cells.windows(2) {
        if pair[1]==pair[0]+1 {continue}
        let from=pair[0] as usize;
        let to=pair[1] as usize;
        let end=|n:usize|idx["cell_ends"][n-1].as_u64().ok_or("Invalid navigation cell");
        if to<=from || idx["commands"][from-1].as_u64().unwrap_or(0)==0
            || idx["program_cells"].as_array().is_none_or(|p|p.iter().any(|v|v.as_u64().is_some_and(|n|n>from as u64 && n<to as u64))) {
            return Err("DVD playback missed a required cell".into())
        }
        let start=end(from)?;
        let next=end(to-1)?;
        end(to)?;
        if next<=start || next-start>15000 {return Err("Unsupported DVD navigation jump".into())}
        jumps.push((start,next));
    }
    let offset=|t:u64|jumps.iter().filter(|v|v.1<=t).map(|v|v.1-v.0).sum::<u64>();
    for mark in result["start_ms"].as_array_mut().ok_or("Invalid chapters")? {
        let ms=mark.as_u64().ok_or("Invalid chapter time")?;
        *mark=json!(ms.checked_sub(offset(ms)).ok_or("Invalid chapter offset")?);
    }
    let duration=result["expected_ms"].as_u64().ok_or("Missing duration")?;
    result["expected_ms"]=json!(duration.checked_sub(offset(duration)).ok_or("Invalid DVD clock")?);
    if let Some(&(start,_))=jumps.first().filter(|j|j.0<=2000) {
        result["opening_ms"]=json!(start);
        // Count the cells actually played before audio appeared. Several
        // black leader cells may follow a menu-controlled jump. A skipped
        // branch contributes no picture time, even if it has its own clock.
        if let Some((before,_))=log.split_once("adding a new sout input for `a52") {
            let count=before.lines().filter(|l|l.starts_with("dvdnav ") && l.contains(" - cellN=")).count();
            if count>=2 && count<=cells.len() && programs[count-1]==1 {
                let end=cells[count-2] as usize;
                if let Some(clock)=end.checked_sub(1).and_then(|i|idx["cell_ends"][i].as_u64()){
                    let played=clock.saturating_sub(offset(clock));
                    if (start..=2000).contains(&played) {result["opening_ms"]=json!(played);}
                }
            }
        }
    }
    Ok(result)
}
pub fn played_index(job:&Path,idx:&serde_json::Value)->R<serde_json::Value>{
    if idx["navigation"]!=true {return Ok(idx.clone());}
    let log=fs::read(job.join("reader.log")).msg()?;
    let raw=String::from_utf8_lossy(&log);
    navigation_timeline(idx,feature_log(&raw).unwrap_or(&raw))
}
// Menus can loop forever after the last chapter. Keep the entire reader
// transcript. Only the transition from title playback to a menu may end it.
pub(crate) fn feature_log(log:&str)->Option<&str>{
    let at=log.find(" - domain=2")?;
    let after=at+log[at..].find("dvdnav debug: DVDNAV_VTS_CHANGE")?;
    let boundary=log[after..].lines().take(5).find_map(|s|s.split_once(" - domain=").map(|x|x.1.trim()))?;
    matches!(boundary,"4"|"8").then_some(&log[..after])
}
fn menu_complete(idx:&serde_json::Value,log:&str)->R<serde_json::Value>{
    if idx["navigation"]!=true{return Err("Missing playback selection".into())}
    let feature=feature_log(log).ok_or("No menu return")?;
    reader_end(feature,true)?;
    let played=navigation_timeline(idx,feature)?;
    let last=feature.lines().rev().find_map(|line|line.split_once("- pgN=").and_then(|v|v.1.trim().parse::<u64>().ok()));
    if last!=idx["chapter_count"].as_u64(){return Err("DVD returned to its menu before the last chapter".into())}
    Ok(played)
}
// Locate a new MPEG sequence at the end of the selected feature. Require a
// clock discontinuity and a stream change together, then check frame and audio counts
// against the authored timeline again in the verifier.
pub(crate) fn menu_cut(path:&Path,idx:&serde_json::Value)->R<u64>{
    use std::io::{BufReader,Read};
    let mut f=BufReader::with_capacity(2*1024*1024,fs::File::open(path).msg()?);
    let mut packet=[0u8;65536];
    let mut at=0u64;
    let mut fields=0u64;
    let mut audio_pts=None;
    let mut audio_rate=None;
    let mut video_aspect=None;
    let mut video_rate=None;
    // Some menus run on a later clock with the same aspect ratio. Hold
    // the first sequence until a matching audio discontinuity confirms it.
    let mut forward:Option<(u64,u64)>=None;
    let mut video_pts=None;
    let mut candidate=None;
    let expected=idx["expected_ms"].as_u64().ok_or("Missing DVD duration")?;
    let mut tail=Vec::with_capacity(65550);
    let audio=reader_audio(idx).ok_or("Missing audio selection")? as u8;
    while f.read_exact(&mut packet[..6]).is_ok(){
        if packet[..3]!=[0,0,1]{break}
        let kind=packet[3];
        if kind==0xba{
            f.read_exact(&mut packet[..8]).msg()?;
            let extra=(packet[7]&7) as usize;
            f.read_exact(&mut packet[..extra]).msg()?;
            at+=14+extra as u64;continue
        }
        let size=u16::from_be_bytes([packet[4],packet[5]]) as usize;
        f.read_exact(&mut packet[..size]).msg()?;
        let position=at;
        at+=6+size as u64;
        if !matches!(kind,0xe0|0xbd) || size<8 {continue}
        let Some(data)=packet[..size].get(3+packet[2] as usize..) else {break};
        let ts=(packet[1]&128!=0).then(||{
            let a=&packet[3..8];
            (((a[0] as u64>>1)&7)<<30)|((a[1] as u64)<<22)|((a[2] as u64>>1)<<15)|((a[3] as u64)<<7)|(a[4] as u64>>1)
        });
        let ms=(fields*1001+30)/60;
        let near=if idx["pal"]==true{(fields*20).abs_diff(expected)<=1200}else{ms.abs_diff(expected)<=1200};
        if kind==0xbd && data.len()>=9 && data[0]==audio && data[4..6]==[11,119]{
            let rate=data[8]>>1;
            if let Some((cut,clock))=forward {
                if near && position-cut<524288 && audio_rate.is_some_and(|v|v!=rate)
                    && ts.zip(audio_pts).is_some_and(|(a,b)|a>b+90000 && a.abs_diff(clock)<22500) {
                    return Ok(cut);
                }
            }
            if near && ts.zip(audio_pts).is_some_and(|(a,b)|a+22500<b) && audio_rate!=Some(rate){
                candidate=Some(position);
            }
            audio_rate=Some(rate);
            if ts.is_some(){audio_pts=ts}
        }
        if kind!=0xe0 {continue}
        if data.starts_with(&[0,0,1,179]) && data.len()>=8{
            let aspect=data[7]>>4;
            let rate=data.get(8..11).map(|x|u32::from_be_bytes([0,x[0],x[1],x[2]])>>6);
            forward=match (ts,video_pts,video_rate,rate) {
                (Some(a),Some(b),Some(old),Some(new)) if near && a>b+90000 && old!=new => Some((position,a)),
                _=>None
            };
            video_rate=rate;
            if near && ts.zip(video_pts).is_some_and(|(a,b)|a+22500<b)
                && (video_aspect!=Some(aspect)||candidate.is_some_and(|n|position-n<65536)) {
                return Ok(candidate.filter(|&n|position-n<65536).unwrap_or(position));
            }
            video_aspect=Some(aspect);
        }
        if ts.is_some(){video_pts=ts;}
        tail.extend_from_slice(data);
        for s in tail.windows(8){
            if s[..4]==[0,0,1,181] && s[4]>>4==8 {fields+=2+((s[7]>>1)&1) as u64;}
        }
        let keep=tail.len().min(7);
        let n=tail.len();tail.copy_within(n-keep..,0);tail.truncate(keep);
    }
    Err("DVD menu boundary could not be verified".into())
}
pub fn close_menu_read(job:&Path)->R<u64>{
    use std::io::{Read,Seek,SeekFrom};
    let idx:serde_json::Value=serde_json::from_slice(&fs::read(job.join("selection.json")).msg()?).map_err(|e|e.to_string())?;
    let raw=fs::read(job.join("reader.log")).msg()?;
    let played=menu_complete(&idx,&String::from_utf8_lossy(&raw))?;
    let path=job.join("feature.mpg");
    let mut f=fs::OpenOptions::new().read(true).write(true).open(&path).msg()?;
    let original=f.metadata().msg()?.len();
    let cut=menu_cut(&path,&played)?;
    if cut<idx["sectors"].as_u64().ok_or("Missing size")?*1024 || cut>=original{return Err("Invalid menu boundary".into())}
    f.seek(SeekFrom::Start(cut)).msg()?;
    let mut suffix=fs::File::create_new(job.join("menu-tail.bin")).msg()?;
    if std::io::copy(&mut (&mut f).take(original-cut),&mut suffix).msg()?!=original-cut{return Err("Menu boundary changed".into())}
    suffix.sync_all().msg()?;
    crate::queue::save(&job.join("menu-end.json"),&json!({"cut":cut,"original":original,"title":idx["title"],"identity":idx["identity"]}).to_string())?;
    f.set_len(cut).msg()?;
    f.sync_all().msg()?;
    check_reader(job)?;
    crate::queue::save(&job.join("complete"),&cut.to_string())?;
    Ok(cut)
}
pub fn recover_terminal(job:&Path,idx:&serde_json::Value)->R<()> {
    let size=||job.join("feature.mpg").metadata().msg().map(|m|m.len());
    let bytes=size()?;
    if bytes==0 || bytes/1024<idx["sectors"].as_u64().ok_or("Missing sectors")?
        || !matches!(fs::read_to_string(job.join("navigation.log")).msg()?.lines().last(),
            Some("DVD playback did not reach every chapter"|"DVD playback changed title set"))
        || played_index(job,idx)?["terminal_program"]!=true {
        return Err("Unconfirmed DVD end program".into())
    }
    check_reader(job)?;
    if size()?!=bytes || job.join("complete").exists(){return Err("Recording changed".into())}
    crate::queue::save(&job.join("complete"),&bytes.to_string())
}
pub fn check_reader(job: &Path) -> R<()> {
    if job.join("sectors.json").exists(){
        return crate::queue::check_sector_receipt(job);
    }
    let log = fs::read(job.join("reader.log")).map_err(|_| "Missing DVD read log")?;
    let text=String::from_utf8_lossy(&log);
    if let Ok(bytes)=fs::read(job.join("selection.json")){
        if let Ok(idx)=serde_json::from_slice::<serde_json::Value>(&bytes){
            if idx["multi_audio"]==true {
                let inputs=text.matches("ps debug: adding input codec=a52").count();
                if inputs==0 {return Err("Expected at least one Dolby track in multi-track capture. Check the DVD soundtrack.".into())}
            } else if idx["reader_audio"]==128 {
                let inputs=text.matches("ps debug: adding input codec=a52").count();
                if inputs!=1 {return Err(format!("Expected one selected Dolby track, found {inputs}. Check the DVD soundtrack."))}
            }
        }
    }
    if job.join("menu-end.json").is_file(){
        let value=|name:&str|->R<serde_json::Value>{serde_json::from_slice(&fs::read(job.join(name)).msg()?).map_err(|e|e.to_string())};
        let idx=value("selection.json")?;
        let end=value("menu-end.json")?;
        menu_complete(&idx,&text)?;
        let size=job.join("feature.mpg").metadata().msg()?.len();
        if end["identity"]!=idx["identity"] || end["title"]!=idx["title"] || end["cut"]!=size || end["original"].as_u64().is_none_or(|x|x<=size){return Err("DVD menu receipt mismatch".into())}
        return Ok(())
    }
    reader_status(&text)?;
    if text.contains("DVDNAV_CELL_CHANGE") || job.join("navigation.read").exists() {
        let idx:serde_json::Value=serde_json::from_slice(&fs::read(job.join("selection.json")).msg()?).map_err(|e|e.to_string())?;
        navigation_timeline(&idx,&text)?;
    }
    #[cfg(target_os="linux")]
    if text.to_ascii_lowercase().contains("dvdread error:") {
        let idx:serde_json::Value=serde_json::from_slice(&fs::read(job.join("selection.json")).msg()?).map_err(|e|e.to_string())?;
        let ms=idx["expected_ms"].as_u64().ok_or("Missing title duration")?;
        let info=crate::media::probe(&job.join("feature.mpg"))?;
        if (info.ticks/10000).abs_diff(ms)>1200{return Err("DVD title ended before all frames were read".into())}
    }
    Ok(())
}
// A process exit code alone cannot prove that a reader finished a title.
// Check the reader log and committed byte count for both fresh and resumed jobs.
pub fn complete_read(job: &Path) -> R<u64> {
    check_reader(job)?;
    let bytes = job.join("feature.mpg").metadata().msg()?.len();
    if bytes == 0 || fs::read_to_string(job.join("complete")).ok()
        .and_then(|s| s.trim().parse::<u64>().ok()) != Some(bytes)
    {
        return Err("Incomplete DVD read. Insert the original disc and retry.".into());
    }
    Ok(bytes)
}

pub(crate) fn menu_needs_help(error: &str) -> bool {
    matches!(error, "Menu action did not open a feature" |
        "Play did not select a feature. No output published." | "Unsupported DVD feature" |
        "A Dolby Digital DVD track must be selected.") || error.starts_with("Play boundary mismatch")
}

pub(crate) fn sector_title(root:&Path,idx:&serde_json::Value,key:&str)->R<crate::disc::Title>{
    let d=root.join("VIDEO_TS");
    let vm=fs::read(d.join("VIDEO_TS.IFO")).msg()?;
    let title=idx["title"].as_u64().filter(|n|(1..=99).contains(n)).ok_or("Invalid title")? as usize;
    let r=word(&vm,196,4)?*2048+8+12*(title-1);
    let set=word(&vm,r+6,1)?;
    let tt=word(&vm,r+7,1)?;
    if tt==0 || !(1..=99).contains(&set){return Err("Invalid DVD set".into())}
    let a=fs::read(d.join(format!("VTS_{set:02}_0.IFO"))).msg()?;
    let checked=index(&vm,&a,title)?;
    if !confirmed_title(&[checked],idx,key){return Err("Disc changed before recovery".into())}
    let ptt=word(&a,200,4)?*2048;
    let chain=word(&a,ptt+word(&a,ptt+8+(tt-1)*4,4)?,2)?;
    let t=crate::disc::recovery_title(root,set,chain,&a).ok_or("DVD requires navigation")?;
    if idx["sectors"]!=t.len()/2048 || t.edition.as_ref().is_none_or(|e|idx["expected_ms"]!=e.duration_ms){
        return Err("DVD recovery layout mismatch".into())
    }
    Ok(t)
}
fn confirmed_title(all: &[serde_json::Value], saved: &serde_json::Value, key: &str) -> bool {
    saved["identity"] == key && !key.is_empty() && saved["title"].as_u64().is_some_and(|v| (1..=99).contains(&v))
        && all.iter().any(|v| ["title","set","chapter_count","expected_ms","start_ms",
            "first_sector","sectors","wide","pal","tracks"].iter().all(|&field|
                !v[field].is_null() && v[field] == saved[field]))
}

include!("../../../src/audio_route.rs");
pub(crate) fn reader_command(exe:&Path,job:&Path,root:&Path,protocol:&str,title:u64,chapter:u64,end:u64,seek_ms:Option<u64>,idx:&serde_json::Value)->R<Command> {
    let source = format!(
        "{protocol}:///{}#{title}:{chapter}-{title}:{end}",
        disc_url(root)
    );
    let mut command=Command::new(exe);
    #[cfg(windows)] command.creation_flags(0x08000000);
    if let Some(ms)=seek_ms{
        command.arg(format!("--start-time={:.3}",ms as f64/1000.));
    }
    let multi_track = idx["multi_audio"]==true && idx["tracks"].as_array().is_some_and(|t| t.len()>1);
    let output=if multi_track {
        "--sout=#std{access=file,mux=ps,dst=feature.mpg}".to_owned()
    }else if protocol=="dvd"{
        let source_id=48512+(idx["audio_id"].as_u64().ok_or("No DVD audio")?&7);
        format!("--sout=#duplicate{{dst=std{{access=file,mux=ps,dst=feature.mpg}},select='video,es={source_id}'}}")
    }else{"--sout=#std{access=file,mux=ps,dst=feature.mpg}".to_owned()};
    command.current_dir(job)
        .args([
            "-I",
            "dummy",
            "--ignore-config",
            "--no-one-instance",
            #[cfg(windows)]
            "--no-qt-privacy-ask",
            "--no-media-library",
            "--no-metadata-network-access",
            "--no-video-title-show",
            "--no-repeat",
            "--no-loop",
            "--file-logging",
            "--logfile=reader.log",
            "--log-verbose=2",
            "-vvv",
            "--play-and-exit",
            &source,
            &output,
            if protocol=="dvd" || multi_track {":sout-all"}else{":no-sout-all"},
            ":no-spu",
        ])
        .stdin(Stdio::null())
        ;
    command.arg(reader_audio_option(protocol,idx)?);
    Ok(command)
}

pub(crate) fn same_feature(root:&Path,idx:&serde_json::Value,key:&str)->R<()>{
    if !confirmed_title(&titles(root)?,idx,key){return Err("DVD or selected title changed".into())}
    Ok(())
}

pub fn capture(root: &Path, job: &Path, exe: &Path) -> R<String> {
    let job = std::path::absolute(job).msg()?;
    fs::create_dir_all(&job).msg()?;
    let exe = std::path::absolute(exe).msg()?;
    let drive = drives()
        .into_iter()
        .find(|d| d.root == root && d.kind == "DVD")
        .ok_or("No DVD mounted")?;
    if job.join("feature.mpg").exists() {
        return Err("Use a fresh project folder".into());
    }
    let dir = exe.parent().unwrap_or_else(|| Path::new("."));
    let label=crate::queue::lookup(&drive.label);
    let label=if label.is_empty(){"DVD menu"}else{&label};
    let request=job.join("manual.request");
    let repeat = job.join("repeat.json");
    let automatic=if !repeat.is_file() && !request.exists() && !job.join("retry-menu").exists()
        && std::env::var_os("DISC_PLAY_UP").is_none(){
        title_inventory(root).ok().and_then(|(all,unknown)|indexed_movie(&all,unknown,&drive.key))
    }else{None};
    let mut idx = if let Some(choice)=automatic.filter(|_|!request.exists()) {
        eprintln!("DVD map selected title {} with matching cells and main audio",choice["title"]);
        choice
    } else if repeat.is_file() && !request.exists() {
        let saved: serde_json::Value = serde_json::from_slice(&fs::read(&repeat).msg()?)
            .map_err(|e| e.to_string())?;
        let all=titles(root)?;
        if saved["batch"]==true{
            let mut checked=recheck_batch(&all,&saved,&drive.key)?;
            if saved["auto_feature"]==true {checked["auto_feature"]=json!(true);}
            checked
        }else{
        if !confirmed_title(&all, &saved, &drive.key) {
            return Err("DVD or title changed. Select Play again.".into());
        }
        let mut fresh=saved;
        let base=all.iter().find(|v|v["title"]==fresh["title"]).ok_or("DVD title unavailable")?;
        for k in ["audio_channels","program_cells","cell_ends","commands","angle_count","angle_path","chapter_sectors"] {
            if !base[k].is_null(){fresh[k]=base[k].clone();}
        }
        fresh
        }
    } else {
        let automatic = if request.exists() { None } else { Some(unsafe { menu(dir,root,&job,false,label) }) };
        // Only the user's DVD menu action can start an interactive player.
        match automatic {
            Some(value) if !request.exists() => value?,
            other => {
                if let Some(Err(error)) = other { eprintln!("Automatic selection stopped. {error}"); }
                if !drives().contains(&drive) { return Err("Disc changed before menu".into()); }
                fs::write(job.join("manual.open"), "1").msg()?;
                unsafe { menu(dir,root,&job,true,label)? }
            }
        }
    };
    idx.as_object_mut().ok_or("Invalid selection")?.remove("reader_audio");
    if !request.exists() && !job.join("manual.open").exists(){prefer_english(&mut idx);}
    idx["disc"] = json!(drive.label);
    idx["identity"] = json!(drive.key);
    let navigate=(repeat.is_file() && !job.join("sound-only").exists() && (idx["batch"]!=true || idx["retry_navigation"]==true)) || idx["commands"].is_array() || idx["angle_path"].is_array();
    if navigate {
        idx["navigation"]=json!(true);
        crate::queue::save(&job.join("navigation.read"),"1")?;
    }
    eprintln!("Play confirmed {idx}");
    crate::queue::save(&job.join("selection.json"), &idx.to_string())?;
    if !drives().contains(&drive) {
        return Err("Disc changed".into());
    }
    if idx["batch"]==true && !navigate && !job.join("sound-only").exists() {
        match direct_program(root,&job,&idx,&drive.key){
            Ok(bytes)=>{
                if !drives().contains(&drive){return Err("Disc changed during program read".into())}
                crate::queue::save(&job.join("complete"),&bytes.to_string())?;
                return Ok(format!("Read {bytes} program bytes from the DVD map"))
            }
            Err(e)=>{
                eprintln!("Direct program read unavailable: {e}");
                for name in ["program.tmp","program-prefix.mpg","program-suffix.mpg"] {
                    if job.join(name).is_file(){fs::remove_file(job.join(name)).msg()?;}
                }
                if job.join("feature.mpg").exists()||!drives().contains(&drive){return Err(e)}
            }
        }
    }
    let title = idx["title"].as_u64().unwrap();
    let start=idx["range_start"].as_u64().unwrap_or(1);
    let end=idx["range_end"].as_u64().unwrap_or(idx["chapter_count"].as_u64().unwrap());
    let protocol=if navigate {"dvd"} else {"dvdsimple"};
    let keep_all_audio = !job.join("sound-only").exists() && idx["tracks"].as_array().is_some_and(|t| t.len()>1);
    if keep_all_audio {
        idx["multi_audio"]=json!(true);
    }
    let set = idx["set"].as_u64().unwrap_or(1) as u8;
    let pgc_num = idx["pgc"].as_u64().unwrap_or(1) as usize;
    let chap_total = idx["chapter_count"].as_u64().unwrap_or(0);
    // Pure-Rust fast path for unencrypted DVDs / ISOs / VIDEO_TS folders (full single-PGC range).
    // CSS-encrypted retail DVDs (e.g. BOOK_OF_LIFE) immediately report CSS and fall through cleanly to reader_command.
    if !navigate && start == 1 && end == chap_total {
        let ifo_path = root.join(format!("VIDEO_TS/VTS_{set:02}_0.IFO"));
        if let Ok(ifo_bytes) = fs::read(&ifo_path) {
            if let Ok(pgc) = crate::dvd_reader::parse_vts_pgc(&ifo_bytes, set, pgc_num) {
                let target = job.join("feature.mpg");
                match crate::dvd_reader::extract_unencrypted_vts_title(root, set, &pgc, &target, |_done, _total| Ok(())) {
                    Ok(bytes) if bytes >= idx["sectors"].as_u64().unwrap_or(0) * 1024 => {
                        if !keep_all_audio {
                            idx["reader_audio"] = json!(128);
                        }
                        crate::queue::save(&job.join("selection.json"), &idx.to_string())?;
                        crate::queue::save(&job.join("complete"), &bytes.to_string())?;
                        return Ok(format!("DVD title {title} staged directly: {bytes} bytes"));
                    }
                    _ => {
                        let _ = fs::remove_file(&target);
                    }
                }
            }
        }
    }
    let mut cmd=reader_command(&exe,&job,root,protocol,title,start,end,None,&idx)?;
    if !keep_all_audio {
        idx["reader_audio"]=json!(128);
    }
    crate::queue::save(&job.join("selection.json"), &idx.to_string())?;
    let mut child=cmd.spawn().msg()?;
    let mut last = Instant::now();
    let mut prev = 0;
    let mut returned = None;
    loop {
        sleep(Duration::from_millis(if navigate {500} else {2000}));
        let bytes = job
            .join("feature.mpg")
            .metadata()
            .map(|x| x.len())
            .unwrap_or(0);
        if bytes != prev {
            last = Instant::now();
            prev = bytes
        }
        if navigate && bytes>0 {
            let log=fs::read(job.join("reader.log")).unwrap_or_default();
            let text=String::from_utf8_lossy(&log);
            if feature_log(&text).is_some(){
                let (since, at)=*returned.get_or_insert((Instant::now(),bytes));
                if bytes.saturating_sub(at)<2*1024*1024 && since.elapsed()<Duration::from_secs(6)
                    && child.try_wait().msg()?.is_none() { continue; }
                let _=child.kill();
                let _=child.wait();
                let size=close_menu_read(&job)?;
                return Ok(format!("DVD returned to menu after chapter {end}. {size} bytes"));
            }
        }
        if let Some(status) = child.try_wait().msg()? {
            check_reader(&job)?;
            if !status.success() || bytes < idx["sectors"].as_u64().unwrap() * 1024 {
                return Err(format!("Incomplete feature {bytes} bytes"));
            }
            crate::queue::save(&job.join("complete"), &bytes.to_string())?;
            return Ok(format!("DVD title {title} staged: {bytes} bytes"));
        }
        if last.elapsed().as_secs() > if navigate && prev==0 {300} else {120} {
            let _ = child.kill();
            let _ = child.wait();
            return Err("DVD stopped reading".into());
        }
    }
}

#[cfg(test)]
mod read_tests {
    use super::*;
    // Anonymized playback events only. No movie data, file locations or drive IDs.
    #[test]
    fn recorded_dvd_boundaries_and_read_failures() {
        let mut totals=[0;3];
        for (n,line) in include_str!("../../../src/reader_cases.jsonl").lines().enumerate() {
            let x:serde_json::Value=serde_json::from_str(line).unwrap();
            let idx=&x["idx"];
            let log=x["log"].as_str().unwrap();
            let validate=|s:&str| -> R<()> {
                if x["menu"]==true {menu_complete(idx,s)?;}
                else {
                    reader_status(s)?;
                    if idx["navigation"]==true {navigation_timeline(idx,s)?;}
                }
                Ok(())
            };
            let result=validate(log);
            assert_eq!(result.is_ok(),x["ok"]==true,"reader case {}: {result:?}",n+1);
            if result.is_err(){totals[0]+=1;continue;}
            totals[1]+=1;
            let fault=format!("dvdread error: read failed\n{log}");
            assert!(validate(&fault).is_err());
            if idx["navigation"]==true {
                totals[2]+=1;
                let cut=feature_log(log).unwrap_or(log).rfind("dvdnav debug: DVDNAV_CELL_CHANGE").unwrap();
                assert!(validate(&log[..cut]).is_err());
            }
        }
        assert_eq!(totals,[7,15,5]);
    }
    #[test]
    fn end_program_requires_every_cell_and_confirmed_end() {
        let mut idx=json!({"navigation":true,"title":2,"set":1,"chapter_count":3,
            "start_ms":[0,20000],"expected_ms":40500,"first_sector":100,"sectors":20400,
            "program_cells":[1,3,4],"cell_ends":[10000,20000,40000,40500],"commands":[0,0,1,0]});
        let mut log="main debug: dvd:///D:/#2:1-2:3' successfully opened\ndvdnav debug: - vtsN=1\ndvdnav debug: - domain=2\n".to_string();
        for (cell,pg,len) in [(1,1,1000),(2,1,11000),(3,2,20400),(1,1,100)]{
            log+=&format!("dvdnav debug: DVDNAV_CELL_CHANGE\ndvdnav debug: - cellN={cell}\ndvdnav debug: - pgN={pg}\ndvdnav debug: - cell_length={len}\n");
        }
        log+="dvdnav debug: - pg_length=100\ndvdnav debug: - pgc_length=45000\ndvdnav debug: - cell_start=0\ndvdnav debug: - pg_start=0\nmain debug: EOF reached\n";
        let played=navigation_timeline(&idx,&log).unwrap();
        assert_eq!(played["expected_ms"],40000);
        assert_eq!(played["start_ms"],idx["start_ms"]);
        for (from,to) in [("EOF reached","stopped"),("cellN=2","cellN=3"),("20400","20399"),
            ("45000","450000"),("pgN=2","pgN=1"),("pg_start=0","pg_start=1"),
            ("domain=2","domain=8"),("pg_length=100","pg_length=101")]{
            assert!(navigation_timeline(&idx,&log.replace(from,to)).is_err(),"{from}");
        }
        assert!(navigation_timeline(&idx,&format!("{log}dvdread error: read failed")).is_err());
        idx["commands"][2]=json!(0);
        assert!(navigation_timeline(&idx,&log).is_err());
    }

    #[test]
    fn reread_requires_same_disc_and_title_layout() {
        let title = json!({"identity":"A","title":2,"chapter_count":2,"set":1,"expected_ms":2000,
            "start_ms":[0,1000],"first_sector":0,"sectors":100,"pal":true,"wide":false,"tracks":[{"stream":0}]});
        let all = [title.clone()];
        assert!(confirmed_title(&all, &title, "A"));
        assert!(!confirmed_title(&all, &title, "B"));
        for field in ["title", "set", "chapter_count", "wide", "start_ms", "sectors", "tracks"] {
            let mut changed = title.clone();
            changed[field] = json!(99);
            assert!(!confirmed_title(&all, &changed, "A"));
        }
    }
    #[test]
    fn forward_menu_requires_matching_changed_audio_and_video(){
        fn pes(kind:u8,t:u64,data:&[u8])->Vec<u8>{
            let mut packet=vec![0,0,1,kind,0,(data.len()+8) as u8,128,128,5,
                33|((t>>29) as u8&14),(t>>22) as u8,1|(t>>14) as u8,
                (t>>7) as u8,1|(t<<1) as u8];
            packet.extend_from_slice(data);
            packet
        }
        // Unique per call: PID plus a timestamp and a process-wide counter, so
        // two calls in one process or concurrent processes never share a file.
        static DISC_MENU_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "disc-menu-{}-{}-{}.mpg",
            std::process::id(),
            nonce,
            DISC_MENU_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let video=|t,rate|pes(224,t,&[0,0,1,179,45,1,224,36,rate,1,0]);
        let audio=|t,rate|pes(189,t,&[128,0,0,0,11,119,0,0,rate]);
        let opening=[video(90000,17),audio(90000,30)].concat();
        let idx=json!({"expected_ms":0,"audio_id":128,"pal":false});
        for (v,a,ts,accept) in [(19,20,999999,true),(17,20,999999,false),(19,30,999999,false),
            (19,20,92000,false),(19,20,500000,false)] {
            fs::write(&path,[opening.clone(),video(1000000,v),audio(ts,a)].concat()).unwrap();
            assert_eq!(menu_cut(&path,&idx).ok(),accept.then_some(opening.len() as u64));
            assert!(menu_cut(&path,&json!({"expected_ms":60000,"audio_id":128})).is_err());
        }
        fs::remove_file(path).unwrap();
    }
    #[test]
    fn return_to_menu_requires_the_last_chapter_and_correct_domain() {
        let idx=json!({"navigation":true,"title":2,"set":1,"chapter_count":2,"expected_ms":40000,"start_ms":[0,20000]});
        let log="main debug: `dvd:///D:/#2:1-2:2' successfully opened\ndvdnav debug: - vtsN=1\ndvdnav debug: - domain=2\ndvdnav debug: - cellN=1\ndvdnav debug: - pgN=1\ndvdnav debug: - cellN=2\ndvdnav debug: - pgN=2\ndvdnav debug: DVDNAV_VTS_CHANGE\ndvdnav debug: - vtsN=4\ndvdnav debug: - domain=8\n";
        assert!(menu_complete(&idx,log).is_ok());
        for bad in [log.replace("pgN=2","pgN=1"),log.replace("domain=8","domain=2"),log.replace("- cellN=2","- cellN=3"),log.replace(" - pgN=2"," - pgN=2\ndvdnav error: read failed")]{assert!(menu_complete(&idx,&bad).is_err());}
    }
    #[test]
    #[ignore="Read-only boundary check against a captured menu return"]
    fn inspect_menu_return(){
        let job=std::path::PathBuf::from(std::env::var_os("DISC_MENU_PROOF").unwrap());
        let idx=serde_json::from_slice(&fs::read(job.join("selection.json")).unwrap()).unwrap();
        let log=fs::read_to_string(job.join("reader.log")).unwrap();
        let played=menu_complete(&idx,&log).unwrap();
        let pos=menu_cut(&job.join("feature.mpg"),&played).unwrap();
        eprintln!("End position {pos}, duration {}",played["expected_ms"]);
        assert_eq!(pos,std::env::var("DISC_MENU_EXPECTED").unwrap().parse::<u64>().unwrap());
    }
    #[test]
    fn angles_share_one_time_slot_and_only_the_selected_path_is_accepted(){
        let mut table=[0u8;24*5];
        for (i,flag) in [0x57,0x97,0xd7,0x08,0x0a].into_iter().enumerate(){
            table[i*24]=flag;
            table[i*24+6]=10;
        }
        let path=feature_cells(&table,0,5,3).unwrap();
        assert_eq!(path,vec![1,4,5]);
        for (count,angles) in [(5,1),(5,2),(2,3),(5,4)]{
            assert!(feature_cells(&table,0,count,angles).is_err());
        }
        table[24+6]=9;
        assert!(feature_cells(&table,0,5,3).is_err());
        let idx=json!({"title":1,"set":1,"chapter_count":2,"start_ms":[0,10000],"expected_ms":30000,"angle_path":path});
        let mut log="main debug: `dvd:///D:/#1:1-1:2' successfully opened\ndvdnav debug: - vtsN=1\ndvdnav debug: - domain=2\n".to_string();
        for (cell,pg) in [(1,1),(4,2),(5,2)] {
            assert!(navigation_timeline(&idx,&log).is_err());
            log+=&format!("dvdnav debug: - cellN={cell}\ndvdnav debug: - pgN={pg}\n");
        }
        assert_eq!(navigation_timeline(&idx,&log).unwrap(),idx);
        assert!(navigation_timeline(&idx,&log.replace("cellN=4","cellN=2")).is_err());
    }
    #[test]
    fn opening_counts_only_played_cells_before_first_audio() {
        let idx=json!({"title":1,"set":1,"chapter_count":2,"start_ms":[0,248248],"expected_ms":410110,
            "commands":[1,0,2,0,0,0],"cell_ends":[567,1068,1635,2202,248248,410110],"program_cells":[1,6]});
        let mut log="main debug: `dvd:///D:/#1:1-1:2' successfully opened\ndvdnav debug: - vtsN=1\ndvdnav debug: - domain=2\n".to_string();
        for cell in [1,3,4,5,6] {
            let pg=if cell==6 {2}else{1};
            log+=&format!("dvdnav debug: - cellN={cell}\ndvdnav debug: - pgN={pg}\n");
            if cell==5{log+="main debug: adding a new sout input for `a52 \n";}
        }
        let played=navigation_timeline(&idx,&log).unwrap();
        assert_eq!(played["opening_ms"],1701);
        assert_eq!(played["start_ms"],json!([0,247747]));
        assert_eq!(navigation_timeline(&idx,&log.replace("a52","spu")).unwrap()["opening_ms"],567);
        assert!(navigation_timeline(&idx,&log.replace("cellN=4","cellN=2")).is_err());
    }
    #[test]
    fn authored_jump_keeps_chapters_and_rejects_incomplete_playback() {
        let idx=json!({"title":49,"set":16,"chapter_count":2,"start_ms":[0,12400],"expected_ms":21000,
            "commands":[1,2,0,0,0],"cell_ends":[400,800,3200,12400,21000],"program_cells":[1,5]});
        let mut log="main debug: `dvd:///D:/#49:1-49:2' successfully opened\ndvdnav debug: - vtsN=16\ndvdnav debug: - domain=2\n".to_string();
        for (cell,pg) in [(1,1),(2,1),(4,1),(5,2)] {
            assert!(navigation_timeline(&idx,&log).is_err());
            log+=&format!("dvdnav debug: - cellN={cell}\ndvdnav debug: - pgN={pg}\n");
        }
        let played=navigation_timeline(&idx,&log).unwrap();
        assert_eq!(played["start_ms"],json!([0,10000]));
        assert_eq!(played["expected_ms"],18600);
        assert_eq!(played["opening_ms"],800);
        for bad in [log.replace("vtsN=16","vtsN=17"),log.replace("pgN=2","pgN=3"),log.replace("49:1","49:2"),
            format!("{log}dvdnav error: read failed")] {assert!(navigation_timeline(&idx,&bad).is_err());}
        let mut plain=idx.clone();
        plain["commands"]=json!([0,0,0,0,0]);
        assert!(navigation_timeline(&plain,&log).is_err());
    }
    #[test]
    fn preview_stops_once_and_releases_for_navigation() {
        let mut preview=Preview::default();
        let now=Instant::now();
        assert_eq!(preview.update(false,true,now),None);
        assert_eq!(preview.update(true,false,now),None);
        assert_eq!(preview.update(true,false,now+Duration::from_secs(9)),None);
        assert_eq!(preview.update(true,false,now+Duration::from_secs(10)),Some(true));
        assert_eq!(preview.update(true,true,now+Duration::from_secs(11)),None);
        assert_eq!(preview.update(false,false,now+Duration::from_secs(12)),Some(false));
        assert_eq!(preview.update(true,true,now+Duration::from_secs(13)),Some(true));
        assert_eq!(preview.update(true,false,now+Duration::from_secs(14)),None);
    }
    #[test]
    fn menu_waits_for_picture_even_on_slow_drives() {
        let mut state=MenuPicture::default();
        let mut probes=0;
        for second in 0..=75 {
            assert_eq!(state.ready(second, || { probes+=1; second>=72 }),second==75);
        }
        assert_eq!(probes,25);
        let mut blank=MenuPicture::default();
        assert!(!(0..=90).any(|second| blank.ready(second, || false)));
    }
    #[test]
    fn alternate_menu_choice_cannot_select_an_extra_or_later_chapter(){
        let film=json!({"expected_ms":7800000,"chapter_count":26});
        let extra=json!({"expected_ms":2900000,"chapter_count":9});
        let all=[film.clone(),extra.clone()];
        assert!(plausible_feature(&all,&film,1200,0));
        assert!(!plausible_feature(&all,&extra,1200,0));
        assert!(!plausible_feature(&all,&film,34000,0));
        assert!(!plausible_feature(&all,&film,200,2));
    }
    #[test]
    fn slow_disc_open_does_not_spend_the_play_timeout() {
        for sec in [0,90,150,280,359] {assert_eq!(player_ready(0,0,sec),Ok(false));}
        assert_eq!(player_ready(100,0,281),Ok(true));
        assert_eq!(player_ready(-1,400,281),Ok(true));
        assert!(player_ready(-1,0,360).is_err());
    }
    #[test]
    fn still_menu_with_zero_clock_uses_picture_and_settle_time() {
        let mut state=MenuPicture::default();
        assert!(!state.ready(0, || true));
        assert!(!state.ready(13, || false));
        assert!(state.ready(14, || false));
    }
    #[test]
    fn automatic_menu_help_only_for_navigation() {
        assert!(menu_needs_help("Menu action did not open a feature"));
        assert!(menu_needs_help("Play boundary mismatch 1 vs 2 at 3000"));
        assert!(!menu_needs_help("DVD read failed"));
        assert!(!menu_needs_help("DVD menu cancelled"));
    }
    #[test]
    fn animated_menu_requires_continuous_playback() {
        let intro = || MenuAttempt { length: 58066, first: 14000, last: 14000 };
        let mut menu = intro();
        assert!(!menu.observe(0, 58066, 14000));
        assert!(!menu.observe(0, 58066, 31000));
        assert!(menu.observe(0, 58066, 36900));
        assert!(!menu.observe(0, 58066, 57900));
        for (title, len, ms) in [(1, 58066, 20000), (0, 40000, 20000), (0, 58066, 0), (0, 58066, -1)] {
            let mut menu = intro();
            assert!(!menu.observe(title, len, ms));
            assert!(!menu.observe(0, 58066, 36900));
        }
    }
    #[test]
    #[ignore="Opt-in physical disc test. Automatic navigation only, without copying or ejecting"]
    fn physical_menu_auto() {
        let dir = std::path::PathBuf::from(std::env::var_os("DISC_TEST_DRIVE").unwrap());
        let root = std::path::PathBuf::from(std::env::var_os("DISC_TEST_DRIVE").unwrap());
        let job = std::path::PathBuf::from(std::env::var_os("DISC_TEST_MENU_PATH").unwrap());
        fs::create_dir_all(&job).unwrap();
        let idx = unsafe { menu(&dir, &root, &job, false, "DVD control test") }.unwrap();
        assert!(idx["expected_ms"].as_u64().unwrap() >= 1200000);
        fs::write(job.join("auto-selection.json"), idx.to_string()).unwrap();
    }
    #[test]
    fn matching_widescreen_keeps_language_and_uses_its_own_chapters() {
        let full = json!({"title":1,"set":1,"wide":false,"expected_ms":7200000,"start_ms":[0,2300000,4450000],
              "pal":false,"tracks":[{"stream":0,"lang":25966,"role":1}]});
        let wide = json!({"title":2,"set":2,"wide":true,"expected_ms":7198000,"start_ms":[0,2298000,4448000],
              "pal":false,"tracks":[{"stream":0,"lang":26226,"role":1},{"stream":1,"lang":25966,"role":1}]});
        let pair = [full.clone(), wide.clone()];
        let pick = select(&pair, 1, 48512).unwrap();
        assert_eq!(pick["title"], 2);
        assert_eq!(pick["start_ms"], wide["start_ms"]);
        assert_eq!(pick["expected_ms"], wide["expected_ms"]);
        assert_eq!(pick["audio_id"], 48513);
        assert_eq!(pick["language"], "eng");
        assert_eq!(menu_pair(&pair), Some(2));
        assert_eq!(select(&pair, 2, 48513).unwrap()["title"], 2);
        assert_eq!(select(&pair[..1], 1, 48512).unwrap()["title"], 1);
        let mut wrong = wide.clone();
        wrong["tracks"][1]["role"] = json!(3);
        assert_eq!(
            select(&[full.clone(), wrong], 1, 48512).unwrap()["title"],
            1
        );
        let mut extra = wide.clone();
        extra["start_ms"][1] = json!(2000000);
        assert_eq!(
            select(&[full.clone(), extra], 1, 48512).unwrap()["title"],
            1
        );
        let mut trailer = wide.clone();
        trailer["expected_ms"] = json!(125000);
        assert_eq!(
            select(&[full.clone(), trailer], 1, 48512).unwrap()["title"],
            1
        );
        let mut ambiguous = wide.clone();
        ambiguous["title"] = json!(3);
        assert_eq!(
            select(&[full, wide, ambiguous], 1, 48512).unwrap()["title"],
            1
        );
    }
    #[test]
    #[ignore="Opt-in physical disc test. Navigate only, without copying or ejecting"]
    fn physical_menu() {
        let dir=std::path::PathBuf::from(std::env::var_os("DISC_TEST_DRIVE").unwrap());
        let root=std::path::PathBuf::from(std::env::var_os("DISC_TEST_DRIVE").unwrap());
        let job=std::path::PathBuf::from(std::env::var_os("DISC_TEST_MENU_PATH").unwrap());
        fs::create_dir_all(&job).unwrap();
        let result=unsafe{menu(&dir,&root,&job,true,"DVD control test")};
        if std::env::var("DISC_TEST_MENU").unwrap()=="cancel" {
            assert_eq!(result.unwrap_err(),"DVD menu cancelled");
        }else{
            let idx=result.unwrap();
            assert_eq!(idx["manual_menu"],true);
            assert!(idx["expected_ms"].as_u64().unwrap()>1200000);
            fs::write(job.join("manual-selection.json"),idx.to_string()).unwrap();
        }
    }
    #[test]
    fn manual_choice_keeps_selected_edition_and_checks_track() {
        let full=json!({"title":1,"wide":false,"expected_ms":7000000,"start_ms":[0,1000000,2000000],
            "pal":false,"tracks":[{"stream":0,"lang":25966,"role":1}]});
        let mut wide=full.clone();wide["wide"]=json!(true);wide["title"]=json!(2);
        let all=[full,wide];
        assert_eq!(menu_features(&all),vec![2,1]);
        let mut trailer=all[0].clone();trailer["expected_ms"]=json!(71000);trailer["title"]=json!(3);
        assert_eq!(menu_features(&[all[0].clone(),trailer]),vec![1]);
        let selected=manual_title(&all,1,6993000,48512).unwrap();
        assert_eq!(selected["title"],1);
        assert_eq!(selected["wide"],false);
        assert_eq!(selected["manual_menu"],true);
        assert!(manual_title(&all,0,0,-1).is_err());
        assert!(manual_title(&all,1,10000,48512).is_err());
        assert!(manual_title(&all,1,6993000,48513).is_err());
        assert!(manual_title(&all,3,6993000,48512).is_err());
    }
    #[test]
    fn last_title_probe_requires_complete_navigation(){
        let log="dvdread error: Couldn't find device name.\ndvdread debug: number of titles: 1\ndvdread debug: open VTS 1, for title 1\ndvdread error: Failed next title, trying another: 1\nmain debug: EOF reached";
        assert!(reader_status(log).is_ok());
        for changed in [log.replace("number of titles: 1","number of titles: 2"),log.replace("EOF reached","paused"),log.replace("for title 1","for title 2"),format!("{log}\ndvdread error: read failed")]{assert!(reader_status(&changed).is_err())}
    }
    #[test]
    fn read_error_overrides_eof() {
        let bad = "dvdread warning: Invalid DSI packet in VOBU 999904 found, skipping Cell 8 / 33\ndvdread error: read failed for -1/4 blocks at 0x26d8d4\nmain debug: EOF reached";
        assert!(reader_status(bad).unwrap_err().contains("0x26d8d4"));
        assert!(
            reader_status("dvdread warning: skipping Cell 8 / 33\nmain debug: EOF reached")
                .is_err()
        );
        assert!(reader_status("main error: Playback failure\nmain debug: EOF reached").is_err());
        assert!(reader_status("main debug: Buffering").is_err());
        assert!(reader_status("main warning: clock gap\nmain debug: EOF reached").is_ok());
    }
}
