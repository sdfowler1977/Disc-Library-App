//! One atomically replaced snapshot. All input and query validation precedes publication.
use super::{check, speech, vision, Document, Event, R};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

const MAGIC: &[u8] = b"Disc Library moment index\0";
const FORMAT_LEGACY: u64 = 1;
const FORMAT: u64 = 2;
pub(super) type Library = BTreeMap<String, Document>;
pub(super) const FILE: &str = "moments.index";

struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn num(&mut self) -> R<u64> {
        let (word, rest) = self.0.split_at_checked(8).ok_or("Truncated moment index")?;
        self.0 = rest;
        Ok(u64::from_le_bytes(word.try_into().unwrap()))
    }
    fn bytes(&mut self, len: usize) -> R<&[u8]> {
        let (slice, rest) = self
            .0
            .split_at_checked(len)
            .ok_or("Truncated moment index")?;
        self.0 = rest;
        Ok(slice)
    }
    fn string(&mut self) -> R<String> {
        let len = usize::try_from(self.num()?).map_err(|e| e.to_string())?;
        let bytes = self.bytes(len)?;
        Ok(std::str::from_utf8(bytes)
            .map_err(|e| e.to_string())?
            .to_owned())
    }
}

pub(super) fn load(path: &Path, rebuild: bool, cancel: &AtomicBool) -> R<Library> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Library::new()),
        Err(e) => return Err(e.to_string()),
        Ok(meta) if !meta.is_file() => return Err("The moment index must be a regular file".into()),
        _ => {}
    }
    // A rebuild can recover a truncated record without ever replacing
    // someone else's file or an index from an incompatible format.
    if rebuild {
        let mut header = [0u8; MAGIC.len()];
        let mut format = [0u8; 8];
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        file.read_exact(&mut header)
            .and_then(|_| file.read_exact(&mut format))
            .map_err(|e| format!("Unreadable moment index header: {e}"))?;
        let tag = u64::from_le_bytes(format);
        if header != MAGIC || !matches!(tag, FORMAT_LEGACY | FORMAT) {
            return Err("The destination is not a compatible moment index".into());
        }
        return Ok(Library::new());
    }
    let bytes = disc_library::preview_media_io::reserve_file_within_budget(path, 0)?;
    let mut r = Reader(
        bytes
            .data
            .strip_prefix(MAGIC)
            .ok_or("The destination is not a moment index")?,
    );
    let format = r.num()?;
    if !matches!(format, FORMAT_LEGACY | FORMAT) {
        return Err("Unsupported moment index format".into());
    }
    let mut library = Library::new();
    for _ in 0..r.num()? {
        check(cancel)?;
        let source = r.string()?;
        let stamp = r.string()?;
        let analysis = r.string()?;
        let captions = match r.num()? {
            0 => false,
            1 => true,
            _ => return Err("Invalid transcript flag".into()),
        };
        let duration = r.num()?;
        let mut events = Vec::new();
        for _ in 0..r.num()? {
            check(cancel)?;
            let event = Event::new(
                r.num()?,
                r.num()?,
                &r.string()?,
                &r.string()?,
                r.string()?,
                f64::from_bits(r.num()?),
            );
            if event.start >= event.end
                || event.end > duration
                || !(0.0..=1.0).contains(&event.confidence)
                || !matches!(event.channel.as_str(), "visual" | "speech" | "ocr")
                || events.last().is_some_and(|e: &Event| e.start > event.start)
            {
                return Err("Invalid moment interval in index".into());
            }
            events.push(event);
        }
        let mut visual_frames = Vec::new();
        let mut acoustic_frames = Vec::new();
        if format == FORMAT {
            let vcount = usize::try_from(r.num()?).map_err(|e| e.to_string())?;
            visual_frames.reserve(vcount.min(4096));
            for _ in 0..vcount {
                check(cancel)?;
                let at = r.num()?;
                let raw_grid = r.bytes(vision::GRID * vision::GRID * 3)?;
                let mut grid = [[0u8; 3]; vision::GRID * vision::GRID];
                for (dst, src) in grid.iter_mut().zip(raw_grid.chunks_exact(3)) {
                    *dst = [src[0], src[1], src[2]];
                }
                let raw_hog = r.bytes(vision::HOG_LEN)?;
                let mut hog = [0u8; vision::HOG_LEN];
                hog.copy_from_slice(raw_hog);
                let raw_m = r.bytes(2)?;
                let motion = [raw_m[0] as i8, raw_m[1] as i8];
                visual_frames.push(vision::VisualFrame {
                    at,
                    grid,
                    hog,
                    motion,
                });
            }
            let acount = usize::try_from(r.num()?).map_err(|e| e.to_string())?;
            acoustic_frames.reserve(acount.min(4096));
            for _ in 0..acount {
                check(cancel)?;
                let start_ms = r.num()?;
                let speech_flag = r.bytes(1)?[0] != 0;
                let raw_mel = r.bytes(speech::ACOUSTIC_MEL_LEN)?;
                let mut mel = [0i8; speech::ACOUSTIC_MEL_LEN];
                for (dst, &src) in mel.iter_mut().zip(raw_mel) {
                    *dst = src as i8;
                }
                let raw_phone = r.bytes(speech::PHONETIC_CLASSES)?;
                let mut phone = [0u8; speech::PHONETIC_CLASSES];
                phone.copy_from_slice(raw_phone);
                acoustic_frames.push(speech::AcousticFrame {
                    start_ms,
                    speech: speech_flag,
                    mel,
                    phone,
                });
            }
        }
        if duration == 0
            || library
                .insert(
                    source,
                    Document {
                        stamp,
                        analysis,
                        captions,
                        duration,
                        events,
                        visual_frames,
                        acoustic_frames,
                    },
                )
                .is_some()
        {
            return Err("Invalid moment index entry".into());
        }
    }
    if !r.0.is_empty() || library.is_empty() {
        return Err("Empty index or trailing moment data".into());
    }
    Ok(library)
}

fn string(w: &mut impl Write, value: &str) -> io::Result<()> {
    w.write_all(&(value.len() as u64).to_le_bytes())?;
    w.write_all(value.as_bytes())
}

fn encode(library: &Library, out: &mut impl Write, cancel: &AtomicBool) -> io::Result<()> {
    out.write_all(MAGIC)?;
    out.write_all(&FORMAT.to_le_bytes())?;
    out.write_all(&(library.len() as u64).to_le_bytes())?;
    for (path, doc) in library {
        string(out, path)?;
        string(out, &doc.stamp)?;
        string(out, &doc.analysis)?;
        out.write_all(&u64::from(doc.captions).to_le_bytes())?;
        out.write_all(&doc.duration.to_le_bytes())?;
        out.write_all(&(doc.events.len() as u64).to_le_bytes())?;
        for e in &doc.events {
            check(cancel).map_err(io::Error::other)?;
            out.write_all(&e.start.to_le_bytes())?;
            out.write_all(&e.end.to_le_bytes())?;
            string(out, &e.channel)?;
            string(out, &e.origin)?;
            string(out, &e.text)?;
            out.write_all(&e.confidence.to_bits().to_le_bytes())?;
        }
        out.write_all(&(doc.visual_frames.len() as u64).to_le_bytes())?;
        for vf in &doc.visual_frames {
            check(cancel).map_err(io::Error::other)?;
            out.write_all(&vf.at.to_le_bytes())?;
            for cell in &vf.grid {
                out.write_all(cell)?;
            }
            out.write_all(&vf.hog)?;
            out.write_all(&[vf.motion[0] as u8, vf.motion[1] as u8])?;
        }
        out.write_all(&(doc.acoustic_frames.len() as u64).to_le_bytes())?;
        for af in &doc.acoustic_frames {
            check(cancel).map_err(io::Error::other)?;
            out.write_all(&af.start_ms.to_le_bytes())?;
            out.write_all(&[u8::from(af.speech)])?;
            for &m in &af.mel {
                out.write_all(&[m as u8])?;
            }
            out.write_all(&af.phone)?;
        }
    }
    out.flush()
}

// An OS lock is released on process exit. No lock-file contents confer ownership.
pub(super) fn writer(directory: &Path) -> R<File> {
    fs::create_dir_all(directory).map_err(|e| e.to_string())?;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(directory.join("moments.lock"))
        .map_err(|e| e.to_string())?;
    file.try_lock()
        .map_err(|e| format!("Cannot update this moment index: {e}"))?;
    Ok(file)
}

struct Staged(PathBuf);
impl Drop for Staged {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
pub(super) fn publish(path: &Path, library: &Library, cancel: &AtomicBool) -> R<()> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let (stage, file) = loop {
        check(cancel)?;
        let sibling = path.with_file_name(format!(
            ".moments-{}-{}.part",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let mut options = OpenOptions::new();
        options.create_new(true).write(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        match options.open(&sibling) {
            Ok(f) => break (Staged(sibling), f),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.to_string()),
        }
    };
    encode(library, &mut BufWriter::new(&file), cancel).map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    check(cancel)?;
    fs::rename(&stage.0, path).map_err(|e| e.to_string())
}
