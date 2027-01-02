//! Fixed-width PCM can be edited in its original packet spans. All unrelated
//! bytes, including edit lists, indexes, speaker masks and cues, stay in place.

use super::*;
use std::collections::{BTreeMap, VecDeque};

pub(super) struct Track {
    pub rate: u32,
    pub channels: usize,
    pub bits: u16,
    pub valid: u16,
    pub float: bool,
    pub big: bool,
    pub spans: Vec<(u64, u64)>,
}

impl Track {
    fn wave(body: &[u8]) -> R<Self> {
        if body.len() < 16 {
            return Err("Truncated PCM format".into());
        }
        let word = |n| u16::from_le_bytes([body[n], body[n + 1]]);
        let channels = word(2) as usize;
        let rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
        let bits = word(14);
        let (tag, valid) = if word(0) == 0xfffe {
            if body.len() < 40 || word(16) < 22 {
                return Err("Truncated extended wave format".into());
            }
            if body[26..40] != [0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113] {
                return Err("Unrecognized extended wave subformat".into());
            }
            (word(24), if word(18) == 0 { bits } else { word(18) })
        } else {
            (word(0), bits)
        };
        if !matches!(tag, 1 | 3) || usize::from(word(12)) != channels * usize::from(bits / 8) {
            return Err("Expected uncompressed PCM or IEEE float audio".into());
        }
        Ok(Self {
            rate,
            channels,
            bits,
            valid,
            float: tag == 3,
            big: false,
            spans: vec![],
        })
    }

    fn decode(&self, bytes: &[u8]) -> f64 {
        let mut le = [0; 8];
        le[..bytes.len()].copy_from_slice(bytes);
        if self.big {
            le[..bytes.len()].reverse();
        }
        if self.float {
            if self.bits == 64 {
                f64::from_le_bytes(le)
            } else {
                f64::from(f32::from_le_bytes(le[..4].try_into().unwrap()))
            }
        } else if self.bits == 8 {
            (f64::from(le[0]) - 128.0) / 128.0
        } else {
            let raw = i32::from_le_bytes(le[..4].try_into().unwrap()) << (32 - self.bits);
            f64::from(raw) / 2147483648.0
        }
    }

    fn encode(&self, sample: f64, bytes: &mut [u8]) {
        if self.float {
            if self.bits == 64 {
                bytes.copy_from_slice(&sample.to_le_bytes());
            } else {
                bytes.copy_from_slice(&(sample as f32).to_le_bytes());
            }
        } else {
            // Two's-complement signed integer PCM range [-2^(valid-1), 2^(valid-1)-1].
            let scale = 1i64 << (self.valid - 1);
            let code = ((sample * scale as f64).round() as i64).clamp(-scale, scale - 1)
                << (self.bits - self.valid);
            if self.bits == 8 {
                bytes[0] = (code + 128) as u8;
            } else {
                bytes.copy_from_slice(&code.to_le_bytes()[..bytes.len()]);
            }
        }
        if self.big {
            bytes.reverse();
        }
    }

    fn blocks(
        &self,
        file: &mut File,
        stop: &AtomicBool,
        mut work: impl FnMut(&mut File, &mut [u8]) -> R<()>,
    ) -> R<()> {
        let mut buf = [0; 64 * 1024];
        let width = usize::from(self.bits / 8);
        let block = buf.len() / width * width;
        for &(pos, len) in &self.spans {
            file.seek(SeekFrom::Start(pos)).msg()?;
            let mut left = len;
            while left > 0 {
                check(stop)?;
                let n = left.min(block as u64) as usize;
                work(file, &mut buf[..n])?;
                left -= n as u64;
            }
        }
        Ok(())
    }

    pub(super) fn process(
        &self,
        job: &mut Job<'_>,
        index: usize,
        src: &mut File,
        out: Option<&mut File>,
    ) -> R<()> {
        if !matches!(
            (self.float, self.bits),
            (true, 32 | 64) | (false, 8 | 16 | 24 | 32)
        ) || self.channels == 0
            || self.valid == 0
            || self.valid > self.bits
            || (self.float && self.valid != self.bits)
        {
            return Err("Invalid audio depth or channel count".into());
        }
        let width = usize::from(self.bits / 8);
        let size = src.metadata().msg()?.len();
        let mut count = 0usize;
        for &(offset, len) in &self.spans {
            if offset > size || len > size - offset || len % (width * self.channels) as u64 != 0 {
                return Err("Truncated or partial PCM frame".into());
            }
            count = count
                .checked_add(
                    usize::try_from(len / width as u64)
                        .map_err(|_| "PCM data exceeds address space")?,
                )
                .ok_or("PCM sample count overflow")?;
        }
        let _lease = BudgetLease::reserve(
            "PCM samples",
            (count as u64).saturating_mul(std::mem::size_of::<f64>() as u64),
            false,
        )?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|e| e.to_string())?;
        self.blocks(src, job.stop, |file, bytes| {
            file.read_exact(bytes).msg()?;
            samples.extend(bytes.chunks_exact(width).map(|s| self.decode(s)));
            Ok(())
        })?;
        let changed = job.repair(
            index,
            &mut samples,
            self.channels,
            self.rate,
            (!self.float).then_some(self.valid),
        )?;
        if let Some(out) = out.filter(|_| changed) {
            let mut values = samples.into_iter();
            self.blocks(out, job.stop, |file, bytes| {
                for s in bytes.chunks_exact_mut(width) {
                    self.encode(values.next().ok_or("Incomplete PCM delivery")?, s);
                }
                file.write_all(bytes).msg()
            })?;
        }
        Ok(())
    }
}

pub(super) fn process(job: &mut Job<'_>, tracks: &[Track], video: bool) -> R<()> {
    job.select(tracks.len(), video)?;
    let mut src = File::open(job.source).msg()?;
    let mut out = job.stage.map(|path| job.copy_source(path)).transpose()?;
    for (index, track) in tracks.iter().enumerate() {
        if job.selected(index) {
            track.process(job, index, &mut src, out.as_mut())?;
        }
    }
    if let Some(out) = out {
        if out.metadata().msg()?.len() != src.metadata().msg()?.len() {
            return Err("Unexpected PCM delivery size".into());
        }
    }
    Ok(())
}

fn chunk(file: &mut File, pos: u64) -> R<([u8; 4], u64)> {
    let mut header = [0; 8];
    file.seek(SeekFrom::Start(pos)).msg()?;
    file.read_exact(&mut header).msg()?;
    Ok((
        header[..4].try_into().unwrap(),
        u64::from(u32::from_le_bytes(header[4..].try_into().unwrap())),
    ))
}

fn format(file: &mut File, len: u64) -> R<Track> {
    // WAVEFORMATEXTENSIBLE is 40 bytes (16-byte WAVEFORMATEX + 2-byte cbSize
    // + 22-byte extension per RFC 2361 / Microsoft Multimedia specification).
    let mut bytes = [0; 40];
    let n = len.min(40) as usize;
    file.read_exact(&mut bytes[..n]).msg()?;
    Track::wave(&bytes[..n])
}

pub(super) fn riff(job: &mut Job<'_>, file: &mut File, header: &[u8; 12]) -> R<()> {
    let size = file.metadata().msg()?.len();
    let declared = u64::from(u32::from_le_bytes(header[4..8].try_into().unwrap()));
    let rf64 = &header[..4] == b"RF64";
    let mut end = if rf64 { size } else { declared + 8 };
    if end > size || end < 12 {
        return Err("Invalid RIFF length".into());
    }
    if &header[8..] == b"AVI " {
        return avi(job, file, end);
    }
    let mut pos = 12;
    let mut track = None;
    let mut spans = Vec::new();
    let mut ds64_seen = false;
    let mut large: BTreeMap<[u8; 4], VecDeque<u64>> = BTreeMap::new();
    let mut _table_lease = None;
    while pos + 8 <= end {
        check(job.stop)?;
        let (tag, mut len) = chunk(file, pos)?;
        pos += 8;
        if rf64 && len == u32::MAX as u64 {
            if &tag == b"ds64" {
                return Err("Invalid RF64 size chunk".into());
            }
            len = large
                .get_mut(&tag)
                .and_then(VecDeque::pop_front)
                .ok_or_else(|| {
                    if &tag == b"data" {
                        "Missing RF64 data size".to_owned()
                    } else {
                        "Missing RF64 chunk size".to_owned()
                    }
                })?;
        }
        if len > end - pos {
            return Err("Truncated wave chunk".into());
        }
        match &tag {
            b"ds64" if rf64 => {
                if ds64_seen {
                    return Err("Multiple RF64 size chunks".into());
                }
                if len < 28 {
                    return Err("Truncated RF64 size chunk".into());
                }
                let mut values = [0; 28];
                file.read_exact(&mut values).msg()?;
                let riff_size = u64::from_le_bytes(values[..8].try_into().unwrap());
                if riff_size > size - 8 || riff_size + 8 < pos + len {
                    return Err("Invalid RF64 length".into());
                }
                end = riff_size + 8;
                let data_size = u64::from_le_bytes(values[8..16].try_into().unwrap());
                let table_len = u32::from_le_bytes(values[24..28].try_into().unwrap());
                let table_bytes = u64::from(table_len)
                    .checked_mul(12)
                    .ok_or("Invalid RF64 size table")?;
                if len - 28 < table_bytes {
                    return Err("Truncated RF64 size table".into());
                }
                _table_lease = Some(BudgetLease::reserve(
                    "RF64 chunk size table",
                    u64::from(table_len).saturating_mul(24),
                    false,
                )?);
                large.entry(*b"data").or_default().push_back(data_size);
                let mut entry = [0; 12];
                for i in 0..table_len {
                    if i % 4096 == 0 {
                        check(job.stop)?;
                    }
                    file.read_exact(&mut entry).msg()?;
                    let id: [u8; 4] = entry[..4].try_into().unwrap();
                    let chunk_size = u64::from_le_bytes(entry[4..12].try_into().unwrap());
                    large.entry(id).or_default().push_back(chunk_size);
                }
                ds64_seen = true;
            }
            b"fmt " if track.is_none() => track = Some(format(file, len)?),
            b"fmt " => return Err("Multiple wave formats".into()),
            b"data" => spans.push((pos, len)),
            _ => {}
        }
        pos = pos
            .checked_add(len)
            .and_then(|next| next.checked_add(len & 1))
            .ok_or("Invalid wave chunk size")?;
    }
    if !(pos == end || pos == end + 1) {
        return Err("Truncated wave chunk header".into());
    }
    if rf64 && !ds64_seen {
        return Err("Missing RF64 size chunk".into());
    }
    let mut track = track.ok_or("Missing wave format")?;
    track.spans = spans;
    process(job, &[track], false)
}

// A stack keeps nested record lists in physical order. Stream numbers count
// every stream list, including picture and text streams.
fn avi(job: &mut Job<'_>, file: &mut File, end: u64) -> R<()> {
    let mut stack = vec![(12, end, *b"AVI ")];
    let mut streams = Vec::new();
    let mut tracks = Vec::new();
    let mut audio = false;
    let mut video = false;
    while let Some((pos, limit, parent)) = stack.pop() {
        if pos + 8 > limit {
            continue;
        }
        check(job.stop)?;
        let (tag, len) = chunk(file, pos)?;
        let data = pos + 8;
        if len > limit - data {
            return Err("Invalid AVI chunk size".into());
        }
        stack.push((data + len + (len & 1), limit, parent));
        match &tag {
            b"LIST" if len >= 4 => {
                let mut kind = [0; 4];
                file.read_exact(&mut kind).msg()?;
                if &kind == b"strl" {
                    streams.push(None);
                    audio = false;
                }
                if matches!(&kind, b"hdrl" | b"strl" | b"movi" | b"rec ") {
                    stack.push((data + 4, data + len, kind));
                }
            }
            b"strh" if &parent == b"strl" && len >= 4 => {
                let mut kind = [0; 4];
                file.read_exact(&mut kind).msg()?;
                audio = &kind == b"auds";
                video |= &kind == b"vids";
            }
            b"strf" if &parent == b"strl" && audio => {
                *streams.last_mut().ok_or("Missing AVI stream header")? = Some(tracks.len());
                tracks.push(format(file, len)?);
            }
            _ if matches!(&parent, b"movi" | b"rec ") && &tag[2..] == b"wb" => {
                let stream = std::str::from_utf8(&tag[..2])
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .and_then(|i| streams.get(i).copied().flatten())
                    .ok_or("Missing AVI audio format")?;
                tracks[stream].spans.push((data, len));
            }
            _ => {}
        }
    }
    if file.metadata().msg()?.len() > end + 1 {
        return Err("AVI contains additional segments beyond the declared timeline".into());
    }
    process(job, &tracks, video)
}
