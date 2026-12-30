//! Lossless QuickTime picture export with source presentation cadence and audio.
use crate::color_scopes::{reserve_budget, Frame};
use crate::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer, PcmDepth};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

type R<T> = Result<T, String>;
fn u32be(b: &[u8], p: usize) -> R<u32> {
    Ok(u32::from_be_bytes(
        b.get(p..p + 4)
            .ok_or("truncated movie atom")?
            .try_into()
            .unwrap(),
    ))
}
fn u64be(b: &[u8], p: usize) -> R<u64> {
    Ok(u64::from_be_bytes(
        b.get(p..p + 8)
            .ok_or("truncated movie atom")?
            .try_into()
            .unwrap(),
    ))
}
fn atom(tag: &[u8; 4], data: &[u8]) -> R<Vec<u8>> {
    let size = u32::try_from(data.len() + 8).map_err(|_| "movie atom exceeds 4 GiB")?;
    let mut v = Vec::with_capacity(data.len() + 8);
    v.extend_from_slice(&size.to_be_bytes());
    v.extend_from_slice(tag);
    v.extend_from_slice(data);
    Ok(v)
}
fn children(b: &[u8]) -> R<Vec<([u8; 4], usize, usize)>> {
    let mut v = Vec::new();
    let mut p = 0;
    while p < b.len() {
        if p + 8 > b.len() {
            return Err("truncated movie atom".into());
        }
        let n = u32be(b, p)? as usize;
        let (size, h) = if n == 1 {
            (
                usize::try_from(u64be(b, p + 8)?).map_err(|_| "atom size overflow")?,
                16,
            )
        } else if n == 0 {
            (b.len() - p, 8)
        } else {
            (n, 8)
        };
        if size < h || p.checked_add(size).filter(|e| *e <= b.len()).is_none() {
            return Err("invalid movie atom size".into());
        }
        v.push((b[p + 4..p + 8].try_into().unwrap(), p + h, p + size));
        p += size;
    }
    Ok(v)
}
fn find<'a>(b: &'a [u8], tag: &[u8; 4]) -> R<&'a [u8]> {
    for (t, s, e) in children(b)? {
        if &t == tag {
            return Ok(&b[s..e]);
        }
    }
    Err(format!("missing {} atom", String::from_utf8_lossy(tag)))
}
/// Retain playback state without carrying creator metadata, free-form
/// annotations, encoder labels or source file timestamps into the export.
fn playback_atom(tag: &[u8; 4], body: &[u8]) -> R<Vec<u8>> {
    match tag {
        b"meta" | b"uuid" | b"c2pa" | b"free" | b"skip" | b"loci" | b"gps " => Ok(Vec::new()),
        b"udta" => match find(body, b"chpl") {
            Ok(chapters) => atom(tag, &atom(b"chpl", chapters)?),
            Err(_) => Ok(Vec::new()),
        },
        b"mvhd" | b"tkhd" | b"mdhd" => {
            let mut header = body.to_vec();
            let end = if header.first() == Some(&1) { 20 } else { 12 };
            header
                .get_mut(4..end)
                .ok_or("truncated movie time fields")?
                .fill(0);
            atom(tag, &header)
        }
        b"hdlr" => {
            let mut handler = body.get(..24).ok_or("truncated handler")?.to_vec();
            handler.push(0);
            atom(tag, &handler)
        }
        _ => atom(tag, body),
    }
}

fn replace(b: &[u8], tag: &[u8; 4], change: &mut dyn FnMut(&[u8]) -> R<Vec<u8>>) -> R<Vec<u8>> {
    let mut o = Vec::new();
    let mut hit = false;
    for (t, s, e) in children(b)? {
        if &t == tag {
            o.extend(atom(&t, &change(&b[s..e])?)?);
            hit = true
        } else {
            o.extend(playback_atom(&t, &b[s..e])?)
        }
    }
    if !hit {
        return Err(format!("missing {} atom", String::from_utf8_lossy(tag)));
    }
    Ok(o)
}
fn full(data: &[u8]) -> R<&[u8]> {
    data.get(4..).ok_or_else(|| "truncated full atom".into())
}
fn table<'a>(b: &'a [u8], tag: &[u8; 4], width: usize) -> R<std::slice::ChunksExact<'a, u8>> {
    let d = full(find(b, tag)?)?;
    let count = u32be(d, 0)? as usize;
    let bytes = count
        .checked_mul(width)
        .and_then(|n| n.checked_add(4))
        .ok_or("sample table size overflow")?;
    Ok(d.get(4..bytes)
        .ok_or("invalid sample table")?
        .chunks_exact(width))
}
fn sample_count(stbl: &[u8]) -> R<usize> {
    let d = full(find(stbl, b"stsz")?)?;
    Ok(u32be(d, 4)? as usize)
}
fn presentation_durations(stbl: &[u8]) -> R<(Vec<u32>, i32)> {
    let count = sample_count(stbl)?;
    if count == 0 {
        return Err("empty video".into());
    }
    let mut durations = Vec::with_capacity(count);
    for row in table(stbl, b"stts", 8)? {
        let n = u32be(&row, 0)? as usize;
        let delta = u32be(&row, 4)?;
        if delta == 0 || durations.len() + n > count {
            return Err("invalid video timing".into());
        }
        durations.extend(std::iter::repeat(delta).take(n));
    }
    if durations.len() != count {
        return Err("video timing count mismatch".into());
    }
    let mut offsets = vec![0i64; count];
    if let Ok(ctts) = find(stbl, b"ctts") {
        let version = *ctts.first().ok_or("truncated composition timing")?;
        if version > 1 {
            return Err("unsupported composition timing version".into());
        }
        let mut i = 0;
        for row in table(stbl, b"ctts", 8)? {
            let n = u32be(&row, 0)? as usize;
            let raw = u32be(&row, 4)?;
            let off = if version == 1 {
                (raw as i32) as i64
            } else {
                raw as i64
            };
            if i + n > count {
                return Err("invalid composition timing".into());
            }
            for x in &mut offsets[i..i + n] {
                *x = off
            }
            i += n;
        }
        if i != count {
            return Err("composition count mismatch".into());
        }
    }
    let mut pts = Vec::with_capacity(count);
    let mut dts = 0i64;
    for (d, o) in durations.iter().zip(offsets) {
        pts.push(dts.checked_add(o).ok_or("presentation time overflow")?);
        dts = dts.checked_add(*d as i64).ok_or("decode time overflow")?;
    }
    pts.sort_unstable();
    let first = i32::try_from(pts[0]).map_err(|_| "presentation offset overflow")?;
    let mut result = Vec::with_capacity(count);
    for pair in pts.windows(2) {
        let delta = pair[1] - pair[0];
        result.push(
            u32::try_from(delta)
                .ok()
                .filter(|d| *d > 0)
                .ok_or("nonpositive picture interval")?,
        )
    }
    let last = u32::try_from(dts - (pts[count - 1] - pts[0]))
        .ok()
        .filter(|d| *d > 0)
        .ok_or("invalid final picture interval")?;
    result.push(last);
    Ok((result, first))
}
fn png_size(p: &[u8]) -> R<(u32, u32, u16)> {
    if p.len() < 33 || &p[..8] != b"\x89PNG\r\n\x1a\n" || &p[12..16] != b"IHDR" {
        return Err("grade callback returned invalid PNG".into());
    }
    let w = u32be(p, 16)?;
    let h = u32be(p, 20)?;
    if w == 0 || h == 0 {
        return Err("invalid PNG dimensions".into());
    }
    let channels = match p[25] {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err("unsupported PNG color type".into()),
    };
    let depth = p[24] as u16;
    if !matches!(depth, 8 | 16) {
        return Err("movie PNG requires 8 or 16 bit channels".into());
    }
    Ok((w, h, depth * channels))
}
/// All samples delivered by this writer are independently decodable.
pub(crate) struct IntraFormat {
    pub dimensions: (u32, u32, u16),
    pub codec: [u8; 4],
    pub config: Option<([u8; 4], Vec<u8>)>,
}

fn video_stbl(
    old: &[u8],
    sizes: &[u32],
    durations: &[u32],
    first_pts: i32,
    offset: u64,
    format: &IntraFormat,
) -> R<Vec<u8>> {
    let (w, h, depth) = format.dimensions;
    if w > 65535 || h > 65535 {
        return Err("Picture dimensions exceed movie sample entry".into());
    }
    let mut entry = vec![0u8; 78];
    entry[6..8].copy_from_slice(&1u16.to_be_bytes());
    entry[24..26].copy_from_slice(&(w as u16).to_be_bytes());
    entry[26..28].copy_from_slice(&(h as u16).to_be_bytes());
    entry[28..32].copy_from_slice(&0x00480000u32.to_be_bytes());
    entry[32..36].copy_from_slice(&0x00480000u32.to_be_bytes());
    entry[40..42].copy_from_slice(&1u16.to_be_bytes());
    entry[74..76].copy_from_slice(&depth.to_be_bytes());
    entry[76..78].copy_from_slice(&0xffffu16.to_be_bytes());
    if let Some((tag, body)) = &format.config {
        entry.extend(atom(tag, body)?);
    }
    // An ungraded review movie keeps the source display and colour
    // metadata. A grade supplies its own PNG colour information.
    if format.codec != *b"png " {
        let descriptions = find(old, b"stsd")?
            .get(8..)
            .ok_or("Truncated sample table")?;
        let (_, start, end) = children(descriptions)?.first().copied()
            .ok_or("Missing visual sample entry")?;
        let extra = descriptions
            .get(start + 78..end)
            .ok_or("Truncated visual sample")?;
        for (tag, s, e) in children(extra)? {
            if matches!(&tag, b"pasp" | b"clap" | b"fiel" | b"colr" | b"mdcv" | b"clli" | b"gama")
            {
                entry.extend(atom(&tag, &extra[s..e])?);
            }
        }
    }
    let sample = atom(&format.codec, &entry)?;
    let mut sd = vec![0; 8];
    sd[4..8].copy_from_slice(&1u32.to_be_bytes());
    sd.extend(sample);
    let stsd = atom(b"stsd", &sd)?;
    let mut ts = vec![0; 8];
    let mut runs = Vec::<(u32, u32)>::new();
    for &d in durations {
        if let Some((n, prev)) = runs.last_mut() {
            if *prev == d {
                *n += 1;
                continue;
            }
        }
        runs.push((1, d))
    }
    ts[4..8].copy_from_slice(&(runs.len() as u32).to_be_bytes());
    for (n, d) in runs {
        ts.extend(n.to_be_bytes());
        ts.extend(d.to_be_bytes())
    }
    let stts = atom(b"stts", &ts)?;
    let mut sc = vec![0; 8];
    sc[4..8].copy_from_slice(&1u32.to_be_bytes());
    sc.extend(1u32.to_be_bytes());
    sc.extend((sizes.len() as u32).to_be_bytes());
    sc.extend(1u32.to_be_bytes());
    let stsc = atom(b"stsc", &sc)?;
    let mut sz = vec![0; 12];
    sz[8..12].copy_from_slice(&(sizes.len() as u32).to_be_bytes());
    for &n in sizes {
        sz.extend(n.to_be_bytes())
    }
    let stsz = atom(b"stsz", &sz)?;
    let mut co = vec![0; 8];
    co[4..8].copy_from_slice(&1u32.to_be_bytes());
    co.extend(offset.to_be_bytes());
    let co64 = atom(b"co64", &co)?;
    let mut result = Vec::new();
    for (tag, s, e) in children(old)? {
        if !matches!(
            &tag,
            b"stsd"
                | b"stts"
                | b"ctts"
                | b"stsc"
                | b"stsz"
                | b"stco"
                | b"co64"
                | b"stss"
                | b"sdtp"
                | b"stps"
        ) {
            result.extend(playback_atom(&tag, &old[s..e])?)
        }
    }
    result.extend(stsd);
    result.extend(stts);
    if first_pts != 0 {
        let mut ct = vec![1, 0, 0, 0];
        ct.extend(1u32.to_be_bytes());
        ct.extend((sizes.len() as u32).to_be_bytes());
        ct.extend(first_pts.to_be_bytes());
        result.extend(atom(b"ctts", &ct)?)
    }
    result.extend(stsc);
    result.extend(stsz);
    result.extend(co64);
    Ok(result)
}
fn chunk_offsets(stbl: &[u8]) -> R<Vec<u64>> {
    let tag = if find(stbl, b"co64").is_ok() {
        b"co64"
    } else {
        b"stco"
    };
    table(stbl, tag, if tag == b"co64" { 8 } else { 4 })?
        .map(|row| {
            if row.len() == 8 {
                u64be(row, 0)
            } else {
                Ok(u32be(row, 0)? as u64)
            }
        })
        .collect()
}
fn audio_chunks(stbl: &[u8], media: &[(u64, u64)]) -> R<Vec<(u64, u64)>> {
    let offsets = chunk_offsets(stbl)?;
    let mapping = table(stbl, b"stsc", 12)?;
    let sizes = full(find(stbl, b"stsz")?)?;
    let fixed = u32be(sizes, 0)?;
    let count = u32be(sizes, 4)? as usize;
    if fixed == 0 && sizes.len() < 8 + count.saturating_mul(4) {
        return Err("truncated audio sample sizes".into());
    }
    let mut sample = 0usize;
    let mut result = Vec::new();
    for (i, &off) in offsets.iter().enumerate() {
        let chunk = i + 1;
        let row = mapping
            .clone()
            .rev()
            .find(|row| u32be(row, 0).unwrap_or(u32::MAX) as usize <= chunk)
            .ok_or("invalid audio chunk map")?;
        let n = u32be(row, 4)? as usize;
        if n == 0 || sample + n > count {
            return Err("invalid audio chunk sample count".into());
        }
        let mut bytes = 0u64;
        for j in sample..sample + n {
            bytes += if fixed > 0 {
                fixed as u64
            } else {
                u32be(sizes, 8 + j * 4)? as u64
            }
        }
        sample += n;
        if !media
            .iter()
            .any(|&(start, end)| off >= start && off.checked_add(bytes).is_some_and(|n| n <= end))
        {
            return Err("audio chunk outside source media".into());
        }
        result.push((off, bytes))
    }
    if sample != count {
        return Err("audio samples not mapped to chunks".into());
    }
    Ok(result)
}
fn audio_stbl(old: &[u8], mapping: &HashMap<u64, u64>) -> R<Vec<u8>> {
    let mut result = Vec::new();
    let mut found = false;
    for (tag, s, e) in children(old)? {
        if &tag == b"stco" || &tag == b"co64" {
            found = true;
            let offsets = chunk_offsets(old)?;
            let mut data = vec![0; 8];
            data[4..8].copy_from_slice(&(offsets.len() as u32).to_be_bytes());
            for pos in offsets {
                data.extend(
                    mapping
                        .get(&pos)
                        .ok_or("missing copied audio chunk")?
                        .to_be_bytes(),
                )
            }
            result.extend(atom(b"co64", &data)?)
        } else {
            result.extend(playback_atom(&tag, &old[s..e])?)
        }
    }
    if !found {
        return Err("missing audio chunk offsets".into());
    }
    Ok(result)
}
fn transform_trak(
    trak: &[u8],
    video: bool,
    sizes: &[u32],
    durations: &[u32],
    first_pts: i32,
    video_offset: u64,
    mapping: &HashMap<u64, u64>,
    format: &IntraFormat,
) -> R<Vec<u8>> {
    replace(trak, b"mdia", &mut |mdia| {
        replace(mdia, b"minf", &mut |minf| {
            replace(minf, b"stbl", &mut |stbl| {
                if video {
                    video_stbl(stbl, sizes, durations, first_pts, video_offset, format)
                } else {
                    audio_stbl(stbl, mapping)
                }
            })
        })
    })
}
/// Inspect atom boundaries without reading compressed payloads.
fn top_level(input: &mut File, mut visit: impl FnMut(&[u8], u64, u64) -> R<()>) -> R<()> {
    let len = input.metadata().map_err(|e| e.to_string())?.len();
    let mut pos = 0u64;
    while len.saturating_sub(pos) >= 8 {
        input
            .seek(SeekFrom::Start(pos))
            .map_err(|e| e.to_string())?;
        let mut hdr = [0; 16];
        input.read_exact(&mut hdr[..8]).map_err(|e| e.to_string())?;
        let n = u32be(&hdr, 0)? as u64;
        let (size, h) = if n == 1 {
            input.read_exact(&mut hdr[8..]).map_err(|e| e.to_string())?;
            (u64be(&hdr, 8)?, 16)
        } else if n == 0 {
            (len - pos, 8)
        } else {
            (n, 8)
        };
        if size < h || pos.checked_add(size).filter(|&v| v <= len).is_none() {
            return Err("invalid source movie atom".into());
        }
        visit(&hdr[4..8], pos + h, pos + size)?;
        pos += size;
    }
    Ok(())
}

/// Reserve the real header and its parsed sample tables before demuxing.
pub(super) fn index_budget(source: &Path) -> R<crate::color_scopes::BudgetLease> {
    let mut input = File::open(source).map_err(|e| e.to_string())?;
    let mut bytes = 0u64;
    top_level(&mut input, |tag, start, end| {
        if tag == b"moov" {
            bytes = bytes.saturating_add(end - start);
        }
        Ok(())
    })?;
    reserve_budget(bytes.saturating_mul(12))
}

/// Render display-order PNG frames into a QuickTime movie while passing through
/// every compressed audio track and retaining its edit and sample timing tables.
pub(super) fn render(
    source: &Path,
    output: &Path,
    out: &mut File,
    preserve: bool,
    cancelled: &dyn Fn() -> bool,
    grade: &mut dyn FnMut(Frame) -> R<Vec<u8>>,
) -> R<usize> {
    let format = super::scope_container(source)?;
    if !matches!(format, "mp4" | "mov") {
        return render_timeline(source, output, out, format, cancelled, grade);
    }
    rewrite_iso(source, out, true, cancelled, |input, out, count| {
        let mut sizes = Vec::with_capacity(count);
        let mut dimensions = None;
        visit_iso(source, input, preserve, count, cancelled, &mut |picture| {
            let p = grade(picture)?;
            let dim = png_size(&p)?;
            if dimensions.is_some_and(|old| old != dim) {
                return Err("Movie frame dimensions changed".into());
            }
            dimensions = Some(dim);
            sizes.push(u32::try_from(p.len()).map_err(|_| "PNG sample exceeds 4 GiB")?);
            out.write_all(&p).map_err(|e| e.to_string())
        })?;
        Ok((
            IntraFormat {
                dimensions: dimensions.ok_or("Movie has no display pictures")?,
                codec: *b"png ",
                config: None,
            },
            sizes,
        ))
    })
}

/// Feed newly encoded pictures in display order. Keep edit lists, track
/// clocks, chapters and the original audio samples, even with VFR or B frames.
pub(crate) fn rewrite_iso(
    source: &Path,
    out: &mut File,
    quicktime: bool,
    cancelled: &dyn Fn() -> bool,
    encode: impl FnOnce(&mut File, &mut File, usize) -> R<(IntraFormat, Vec<u32>)>,
) -> R<usize> {
    let mut input = File::open(source).map_err(|e| e.to_string())?;
    let len = input.metadata().map_err(|e| e.to_string())?.len();
    let mut media = Vec::new();
    let mut moov = None;
    top_level(&mut input, |tag, start, end| {
        if tag == b"moov" {
            if moov.replace((start, end)).is_some() {
                return Err("multiple movie headers".into());
            }
        } else if tag == b"mdat" {
            media.push((start, end));
        }
        Ok(())
    })?;
    let (start, end) = moov.ok_or("source movie metadata missing")?;
    if media.is_empty() {
        return Err("source movie media missing".into());
    }
    let _metadata = reserve_budget((end - start).saturating_mul(16))?;
    let mut moov = Vec::new();
    let size = usize::try_from(end - start).map_err(|_| "movie header size overflow")?;
    moov.try_reserve_exact(size).map_err(|e| e.to_string())?;
    moov.resize(size, 0);
    input
        .seek(SeekFrom::Start(start))
        .map_err(|e| e.to_string())?;
    input.read_exact(&mut moov).map_err(|e| e.to_string())?;
    let mut sample_leases = Vec::new();
    let mut video_count = 0;
    let mut durations = Vec::new();
    let mut first_pts = 0;
    let mut chunks = Vec::new();
    for (tag, s, e) in children(&moov)? {
        if &tag != b"trak" {
            continue;
        }
        let trak = &moov[s..e];
        let handler = find(find(trak, b"mdia")?, b"hdlr")?;
        if handler.len() < 12 {
            return Err("truncated track handler".into());
        }
        let stbl = find(find(find(trak, b"mdia")?, b"minf")?, b"stbl")?;
        let count = sample_count(stbl)? as u64;
        if count > len {
            return Err("sample count exceeds source size".into());
        }
        sample_leases.push(reserve_budget(count.saturating_mul(96))?);
        if &handler[8..12] == b"vide" {
            video_count += 1;
            (durations, first_pts) = presentation_durations(stbl)?
        } else if matches!(
            &handler[8..12],
            b"soun" | b"subp" | b"subt" | b"sbtl" | b"text" | b"clcp" | b"tmcd"
        ) {
            chunks.extend(audio_chunks(stbl, &media)?);
        } else {
            return Err("movie contains an unsupported non-audio track".into());
        }
    }
    if video_count != 1 {
        return Err("Movie export requires exactly one video track".into());
    }
    let ftyp_box = atom(
        b"ftyp",
        if quicktime {
            b"qt  \0\0\0\0qt  "
        } else {
            b"isom\0\0\x02\0isomiso2mp41"
        },
    )?;
    out.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    out.set_len(0).map_err(|e| e.to_string())?;
    out.write_all(&ftyp_box).map_err(|e| e.to_string())?;
    let video_header = out.stream_position().map_err(|e| e.to_string())?;
    out.write_all(&[0; 16]).map_err(|e| e.to_string())?;
    let video_offset = video_header + 16;
    let (format, sizes) = encode(&mut input, out, durations.len())?;
    if sizes.len() != durations.len() || sizes.contains(&0) {
        return Err("Encoded samples do not match the video timeline".into());
    }
    chunks.sort_unstable_by_key(|c| c.0);
    let mut mapping = HashMap::new();
    for (old, bytes) in chunks {
        if cancelled() {
            return Err("Movie export cancelled".into());
        }
        if mapping.contains_key(&old) {
            continue;
        }
        let new = out.stream_position().map_err(|e| e.to_string())?;
        mapping.insert(old, new);
        input
            .seek(SeekFrom::Start(old))
            .map_err(|e| e.to_string())?;
        let copied =
            std::io::copy(&mut (&mut input).take(bytes), out).map_err(|e| e.to_string())?;
        if copied != bytes {
            return Err("short source audio chunk".into());
        }
    }
    let audio_end = out.stream_position().map_err(|e| e.to_string())?;
    out.seek(SeekFrom::Start(video_header))
        .map_err(|e| e.to_string())?;
    out.write_all(&1u32.to_be_bytes())
        .map_err(|e| e.to_string())?;
    out.write_all(b"mdat").map_err(|e| e.to_string())?;
    out.write_all(&(audio_end - video_header).to_be_bytes())
        .map_err(|e| e.to_string())?;
    out.seek(SeekFrom::Start(audio_end))
        .map_err(|e| e.to_string())?;
    let mut body = Vec::new();
    for (tag, s, e) in children(&moov)? {
        if &tag == b"trak" {
            let tr = &moov[s..e];
            let handler = find(find(tr, b"mdia")?, b"hdlr")?;
            let is_video = &handler[8..12] == b"vide";
            body.extend(atom(
                b"trak",
                &transform_trak(
                    tr,
                    is_video,
                    &sizes,
                    &durations,
                    first_pts,
                    video_offset,
                    &mapping,
                    &format,
                )?,
            )?)
        } else {
            body.extend(playback_atom(&tag, &moov[s..e])?)
        }
    }
    out.write_all(&atom(b"moov", &body)?)
        .map_err(|e| e.to_string())?;
    Ok(sizes.len())
}

fn visit_iso(
    source: &Path,
    input: &mut File,
    preserve: bool,
    count: usize,
    cancelled: &dyn Fn() -> bool,
    visit: &mut dyn FnMut(Frame) -> R<()>,
) -> R<()> {
    use crate::media_pipeline::mp4;
    let tracks = mp4::read_tracks(source)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("Movie has no video track")?;
    if video.sizes.len() != count || video.sample_durations.len() != count {
        return Err("Movie sample tables disagree".into());
    }
    let _packet = reserve_budget(
        u64::from(video.sizes.iter().copied().max().unwrap_or_default()).saturating_mul(3),
    )?;
    let tags = video
        .color_description
        .map(|(p, t, m, f)| (Some(p), Some(t), Some(m), f))
        .unwrap_or_default();
    let mut tick = 0i128;
    let mut order: Vec<_> = video
        .sample_durations
        .iter()
        .enumerate()
        .map(|(i, &delta)| {
            let pts = tick
                + i128::from(
                    video
                        .composition_offsets
                        .get(i)
                        .copied()
                        .unwrap_or_default(),
                );
            tick += i128::from(delta);
            (pts, i)
        })
        .collect();
    order.sort_unstable();

    visit_ordered(
        source,
        preserve,
        &video.codec,
        &video.avcc_record,
        tags,
        (video.width.into(), video.height.into()),
        order.into_iter().map(|(_, i)| i),
        |i| mp4::read_sample(input, video, i),
        cancelled,
        visit,
    )
}

/// Decode once in packet order and deliver each picture in presentation
/// order. Only reordered pictures need to stay resident between callbacks.
fn visit_ordered(
    source: &Path,
    preserve: bool,
    codec: &str,
    config: &[u8],
    tags: super::SignalTags,
    dimensions: (u64, u64),
    order: impl ExactSizeIterator<Item = usize>,
    mut packet: impl FnMut(usize) -> R<Vec<u8>>,
    cancelled: &dyn Fn() -> bool,
    visit: &mut dyn FnMut(Frame) -> R<()>,
) -> R<()> {
    use crate::legacy_footage::hevc::dec::HvccStreamDecoder;
    use crate::media_pipeline::h264::BaselineH264Decoder;
    let count = order.len();
    let mut avc = None;
    let mut hevc = None;
    match codec {
        "avc1" | "avc3" => avc = Some(BaselineH264Decoder::from_avcc(config)?),
        "hvc1" | "hev1" => hevc = Some(HvccStreamDecoder::from_hvcc(config)?),
        "png " | "jpeg" | "mjpg" => (),
        _ => return Err(format!("Unsupported movie codec {}", codec)),
    }
    let _decode = super::scope_decode_budget(dimensions.0, dimensions.1, hevc.is_some())?;
    let mut next = 0;
    let mut pending = HashMap::new();
    let mut ready = VecDeque::new();
    for target in order {
        if cancelled() {
            return Err("Movie grade cancelled".into());
        }
        let picture = if let Some(decoder) = &mut avc {
            while next <= target {
                let sample = packet(next)?;
                let decoded = decoder.decode_avcc_sample(&sample)?;
                let lease = reserve_budget((decoded.y.len() as u64).saturating_mul(6))?;
                pending.insert(
                    next,
                    (super::scope_avc_picture(decoder, decoded, tags)?, lease),
                );
                next += 1;
            }
            pending
                .remove(&target)
                .ok_or("Missing AVC presentation picture")?
                .0
        } else if let Some(decoder) = &mut hevc {
            while ready.is_empty() && next < count {
                let sample = packet(next)?;
                ready.extend(decoder.push_signal(&sample)?);
                next += 1;
            }
            if ready.is_empty() {
                ready.extend(decoder.flush_signal());
            }
            let p = ready
                .pop_front()
                .ok_or("Missing HEVC presentation picture")?;
            super::scope_signal(p.width, p.height, &p.y, &p.u, &p.v, p.depth, p.color, tags)?
        } else {
            let sample = packet(target)?;
            crate::color_scopes::decode_still_picture(source, &sample, preserve)?.0
        };
        visit(picture)?;
    }
    Ok(())
}

fn visit_matroska(
    source: &Path,
    track: &crate::legacy_footage::MatroskaVideoPackets,
    cancelled: &dyn Fn() -> bool,
    visit: &mut dyn FnMut(Frame) -> R<()>,
) -> R<()> {
    let codec = match track.codec.as_str() {
        "V_MPEGH/ISO/HEVC" => "hvc1",
        "V_MPEG4/ISO/AVC" => "avc1",
        other => return Err(format!("Unsupported Matroska video codec {other}")),
    };
    visit_ordered(
        source,
        false,
        codec,
        &track.config,
        super::scope_matroska_tags(track)?,
        (track.width as u64, track.height as u64),
        track.display_to_decode.iter().copied(),
        |i| Ok(track.packets[i].clone()),
        cancelled,
        visit,
    )
}

/// Keep the original presentation timestamps, including the last picture's
/// duration. A common tick avoids overflowing a 32-bit sample delta for a
/// long hold while retaining nanosecond resolution when the clock needs it.
fn matroska_clock(track: &crate::legacy_footage::MatroskaVideoPackets) -> R<(u32, Vec<u32>)> {
    let end = track.duration_ns.ok_or("Matroska has no end timestamp")?;
    let mut tick_ns = 1_000_000u64; // also retain millisecond edit offsets
    let mut intervals = Vec::new();
    intervals
        .try_reserve_exact(track.packets.len())
        .map_err(|e| e.to_string())?;
    let mut next = end;
    for &i in track.display_to_decode.iter().rev() {
        let start = u64::try_from(track.pts_ns[i]).map_err(|_| "Negative Matroska timestamp")?;
        let duration = next
            .checked_sub(start)
            .filter(|&n| n > 0)
            .ok_or("Matroska presentation times must increase")?;
        intervals.push(duration);
        next = start;
        let mut b = duration;
        while b != 0 {
            (tick_ns, b) = (b, tick_ns % b);
        }
    }
    let durations = intervals
        .into_iter()
        .rev()
        .map(|v| {
            u32::try_from(v / tick_ns)
                .map_err(|_| "Matroska picture interval exceeds MOV precision")
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(((1_000_000_000 / tick_ns) as u32, durations))
}

pub(crate) fn write_sound(
    writer: &mut Mp4Writer,
    audio: &[crate::audio_mastering::Soundtrack],
    cancelled: &dyn Fn() -> bool,
) -> R<()> {
    for sound in audio {
        if sound.channels == 0
            || sound.sample_rate == 0
            || sound.samples.is_empty()
            || sound.samples.len() % sound.channels != 0
        {
            return Err("Invalid soundtrack geometry".into());
        }
        let id = writer.add_audio(AudioTrackSpec::pcm(
            "",
            sound.language,
            sound.sample_rate,
            u16::try_from(sound.channels).map_err(|_| "Too many audio channels for MOV")?,
            if sound.source_pcm_bits == Some(16) {
                PcmDepth::Bits16
            } else {
                PcmDepth::Bits24
            },
        ));
        for chunk in sound.samples.chunks(4096 * sound.channels) {
            if cancelled() {
                return Err("Movie grade cancelled".into());
            }
            writer.write_pcm_samples(id, chunk)?;
        }
    }
    Ok(())
}

/// Non-ISO containers have no source movie atoms to rewrite. Mux the same
/// graded lossless samples into a new MOV on the exclusive staging handle.
fn render_timeline(
    source: &Path,
    output: &Path,
    out: &File,
    format: &str,
    cancelled: &dyn Fn() -> bool,
    grade: &mut dyn FnMut(Frame) -> R<Vec<u8>>,
) -> R<usize> {
    let len = std::fs::metadata(source).map_err(|e| e.to_string())?.len();
    let _container = reserve_budget(len.saturating_mul(3))?;
    let mut writer = None;
    let mut dimensions = None;
    let mut count = 0;
    let mut emit = |picture: Frame| -> R<()> {
        if cancelled() {
            return Err("Movie grade cancelled".into());
        }
        let png = grade(picture)?;
        let dim = png_size(&png)?;
        if dimensions.is_some_and(|old| old != dim) {
            return Err("Movie frame dimensions changed".into());
        }
        if dim.0 > u16::MAX as u32 || dim.1 > u16::MAX as u32 {
            return Err("Picture dimensions exceed the MOV sample entry".into());
        }
        if writer.is_none() {
            let mut movie = Mp4Writer::create_with_file(
                output,
                out.try_clone().map_err(|e| e.to_string())?,
                dim.0,
                dim.1,
                1,
                &Default::default(),
                &[],
            )?;
            movie.set_yolo(crate::memory_budget::shared_config().mode.is_yolo())?;
            movie.set_video_codec(*b"png ", [0; 4], Vec::new());
            movie.set_video_sample_depth(dim.2);
            dimensions = Some(dim);
            writer = Some(movie);
        }
        writer
            .as_mut()
            .ok_or("Movie has no video track")?
            .write_video_sample(&png, true)?;
        count += 1;
        Ok(())
    };
    let movie = if format == "mkv" {
        let track = crate::legacy_footage::matroska_video_packets(source)?;
        let (scale, durations) = matroska_clock(&track)?;
        visit_matroska(source, &track, cancelled, &mut emit)?;
        drop(track);
        let mut movie = writer.ok_or("Matroska contains no pictures")?;
        movie.set_picture_rate(scale, durations[0])?;
        movie.set_video_durations(&durations)?;
        match crate::legacy_footage::matroska_compressed_audio(source)? {
            Some(tracks) => {
                let delay = tracks.iter().map(|t| t.video_delay_ms).max().unwrap_or(0);
                movie.set_video_delay_ms(delay)?;
                for track in tracks {
                    let id = movie.add_audio(track.spec);
                    movie.set_audio_lead_ms(id, delay - track.video_delay_ms);
                    movie.set_audio_media_start(id, track.media_start)?;
                    if track.samples.len() != track.durations.len() {
                        return Err("Audio timing count mismatch".into());
                    }
                    for (sample, duration) in track.samples.iter().zip(track.durations) {
                        if cancelled() {
                            return Err("Movie grade cancelled".into());
                        }
                        movie.write_audio_sample_with_duration(id, sample, duration)?;
                    }
                }
            }
            None => write_sound(
                &mut movie,
                &crate::legacy_footage::read_matroska_audio_only(source)?,
                cancelled,
            )?,
        }
        movie
    } else {
        let (clip, _leases) = super::scope_legacy_clip(source, format, len)?;
        for rgb in &clip.frames {
            emit(super::color_scopes_frame_from_rgb24(
                clip.width,
                clip.height,
                rgb,
            )?)?;
        }
        let mut movie = writer.ok_or("Movie contains no pictures")?;
        movie.set_picture_rate(clip.fps.0, clip.fps.1)?;
        write_sound(&mut movie, &clip.audio, cancelled)?;
        movie
    };
    if cancelled() {
        return Err("Movie grade cancelled".into());
    }
    movie.finish()?;
    Ok(count)
}

/// Sample distinct presentation frames without restarting a decoder for
/// each request. The first and last frame are included for any count >= 2.
pub(crate) fn samples(
    path: &Path,
    format: &str,
    total: usize,
    count: usize,
    preserve: bool,
) -> R<Vec<Frame>> {
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(count)
        .map_err(|e| e.to_string())?;
    let index = |n: usize| ((n as u128 * (total - 1) as u128) / (count - 1) as u128) as usize;
    let mut ordinal = 0;
    let mut collect = |frame: Frame| -> R<()> {
        if samples.len() < count && ordinal == index(samples.len()) {
            samples.push(frame);
        }
        ordinal += 1;
        Ok(())
    };
    if matches!(format, "mov" | "mp4") {
        let _index = index_budget(path)?;
        let _timeline = reserve_budget((total as u64).saturating_mul(96))?;
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        visit_iso(path, &mut file, preserve, total, &|| false, &mut collect)?;
    } else {
        let len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
        let _container = reserve_budget(len.saturating_mul(3))?;
        if format == "mkv" {
            let track = crate::legacy_footage::matroska_video_packets(path)?;
            visit_matroska(path, &track, &|| false, &mut collect)?;
        } else {
            let (clip, _leases) = super::scope_legacy_clip(path, format, len)?;
            if clip.frames.len() != total {
                return Err("Clip length changed during analysis".into());
            }
            for n in 0..count {
                samples.push(super::color_scopes_frame_from_rgb24(
                    clip.width,
                    clip.height,
                    &clip.frames[index(n)],
                )?);
            }
        }
    }
    if samples.len() != count {
        return Err("Clip length changed during analysis".into());
    }
    Ok(samples)
}

/// Keep the source movie clock, edits, track IDs, defaults, video sample
/// descriptions and subtitles. Only replace the sample tables and media
/// chunks belonging to edited audio. No obsolete audio payload remains.
pub(crate) fn movie_soundtracks(
    source: &Path,
    sound: &Path,
    output: &Path,
    format: disc_library::audio_codecs::AudioFormat,
    selected: Option<usize>,
    bypass: bool,
    check: &dyn Fn() -> R<()>,
) -> R<()> {
    use crate::media_pipeline::{metadata, mp4};
    use disc_library::audio_codecs::AudioFormat;
    fn media(file: &mut File) -> R<Vec<(u64, u64)>> {
        let mut ranges = Vec::new();
        top_level(file, |tag, start, end| {
            if tag == b"mdat" {
                ranges.push((start, end));
            } else if tag == b"moof" {
                return Err("Fragmented movie requires a continuous sample table".into());
            }
            Ok(())
        })?;
        Ok(ranges)
    }
    let mut original = File::open(source).map_err(|e| e.to_string())?;
    let mut encoded = File::open(sound).map_err(|e| e.to_string())?;
    let original_media = media(&mut original)?;
    let encoded_media = media(&mut encoded)?;
    let header = mp4::top_level_box(source, b"moov")?;
    let tracks = mp4::tracks_from_header(&header)?;
    let rendered = mp4::top_level_box(sound, b"moov")?;
    let mut replacements = Vec::new();
    for (tag, s, e) in children(&rendered)? {
        if &tag == b"trak" {
            let mdia = find(&rendered[s..e], b"mdia")?;
            if find(mdia, b"hdlr")?.get(8..12) == Some(b"soun") {
                let clock = find(mdia, b"mdhd")?;
                let scale = u32be(clock, if clock.first() == Some(&1) { 20 } else { 12 })?;
                replacements.push((find(find(mdia, b"minf")?, b"stbl")?, scale));
            }
        }
    }
    let ftyp: &[u8] = match format {
        AudioFormat::Mov => b"qt  \0\0\0\0qt  ",
        AudioFormat::Mp4 => b"isom\0\0\x02\0isomiso2mp41",
        _ => b"M4A \0\0\0\0M4A isommp42",
    };
    let mut out = File::create_new(output).map_err(|e| e.to_string())?;
    let write = |out: &mut File, buf: &[u8]| out.write_all(buf).map_err(|e| e.to_string());
    write(&mut out, &atom(b"ftyp", ftyp)?)?;
    let start = out.stream_position().map_err(|e| e.to_string())?;
    write(&mut out, b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0")?;
    let mut result = Vec::new();
    let mut audio = 0;
    let mut replaced = 0;
    let mut original_tracks = tracks.iter();
    for (tag, s, e) in children(&header)? {
        check()?;
        let body = &header[s..e];
        if &tag != b"trak" {
            result.extend(playback_atom(&tag, body)?);
            continue;
        }
        let track = original_tracks
            .next()
            .ok_or("Inconsistent movie track table")?;
        if track.is_video() && !format.supports_video() {
            return Err("The delivery container must retain the source video".into());
        }
        let mut table = find(find(find(body, b"mdia")?, b"minf")?, b"stbl")?;
        let edit = track.is_audio() && !bypass && selected.is_none_or(|n| n == audio);
        let mut rate = 0;
        let (input, ranges) = if edit {
            (table, rate) = *replacements
                .get(replaced)
                .ok_or("Missing rendered soundtrack")?;
            replaced += 1;
            (&mut encoded, &encoded_media)
        } else {
            (&mut original, &original_media)
        };
        if track.is_audio() {
            audio += 1;
        }
        let mut mapping = HashMap::new();
        for (offset, len) in audio_chunks(table, ranges)? {
            check()?;
            mapping.insert(offset, out.stream_position().map_err(|e| e.to_string())?);
            input
                .seek(SeekFrom::Start(offset))
                .map_err(|e| e.to_string())?;
            let mut remaining = len;
            while remaining != 0 {
                check()?;
                let size = remaining.min(1 << 20);
                let copied = std::io::copy(&mut (&mut *input).take(size), &mut out)
                    .map_err(|e| e.to_string())?;
                if copied != size {
                    return Err("Truncated movie media chunk".into());
                }
                remaining -= size;
            }
        }
        let mut new_table = audio_stbl(table, &mapping)?;
        let mut priming = 0;
        if edit {
            let (durations, delay) = soundtrack_timing(table, track, rate)?;
            priming = delay;
            new_table = replace(&new_table, b"stts", &mut |_| Ok(durations.clone()))?;
        }
        let mut new_track = replace(body, b"mdia", &mut |mdia| {
            replace(mdia, b"minf", &mut |minf| {
                replace(minf, b"stbl", &mut |_| Ok(new_table.clone()))
            })
        })?;
        if priming != 0 {
            new_track = audio_priming(&new_track, priming, track.duration_ticks)?;
        }
        if !track.name.is_empty()
            && !metadata::looks_like_provenance(&track.name)
            && !mp4::is_generic_mp4_handler_name(&track.name)
        {
            new_track.extend(atom(b"udta", &atom(b"name", track.name.as_bytes())?)?);
        }
        result.extend(atom(b"trak", &new_track)?);
    }
    if (!bypass && replaced != replacements.len()) || original_tracks.next().is_some() {
        return Err("Movie soundtrack count changed during rendering".into());
    }
    let end = out.stream_position().map_err(|e| e.to_string())?;
    write(&mut out, &atom(b"moov", &result)?)?;
    out.seek(SeekFrom::Start(start + 8))
        .map_err(|e| e.to_string())?;
    write(&mut out, &(end - start).to_be_bytes())
}

/// Map cumulative packet boundaries onto the original media clock. The last
/// packet can be partial or padded, so retain the exact original end tick.
fn soundtrack_timing(
    stbl: &[u8],
    track: &crate::media_pipeline::mp4::Mp4Track,
    rate: u32,
) -> R<(Vec<u8>, u64)> {
    let count = sample_count(stbl)?;
    let rate = u128::from(rate);
    if rate == 0 || count == 0 {
        return Err("Missing soundtrack sample clock".into());
    }
    let mut runs: Vec<(u32, u32)> = Vec::new();
    let mut samples = 0u128;
    let mut ticks = 0u128;
    let mut packet = 0;
    // The AAC encoder retains the first overlap packet for decoder warm-up
    // and flushes the final samples into an additional packet.
    let aac = find(stbl, b"stsd")?.get(12..16) == Some(b"mp4a");
    let mut priming = 0;
    for row in table(stbl, b"stts", 8)? {
        let duration = u128::from(u32be(row, 4)?);
        for _ in 0..u32be(row, 0)? {
            packet += 1;
            samples += duration;
            let mut end = (samples * u128::from(track.timescale) + rate / 2) / rate;
            if packet == 1 && aac {
                priming = u64::try_from(end).map_err(|_| "Audio delay overflow")?;
            }
            if packet == count {
                end = u128::from(track.duration_ticks) + u128::from(priming);
            }
            let delta = end
                .checked_sub(ticks)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|n| *n != 0)
                .ok_or("Soundtrack timing cannot fit the source clock")?;
            if let Some((n, _)) = runs.last_mut().filter(|(_, d)| *d == delta) {
                *n += 1;
            } else {
                runs.push((1, delta));
            }
            ticks = end;
        }
    }
    if packet != count {
        return Err("Rendered audio packet count mismatch".into());
    }
    let mut data = vec![0; 4];
    data.extend((runs.len() as u32).to_be_bytes());
    for (n, delta) in runs {
        data.extend(n.to_be_bytes());
        data.extend(delta.to_be_bytes());
    }
    Ok((data, priming))
}

/// Keep decoder warm-up in the media, outside the playback interval. Shift
/// every media edit equally, keeping empty edits and the movie clock intact.
fn audio_priming(track: &[u8], delay: u64, duration: u64) -> R<Vec<u8>> {
    let duration = duration
        .checked_add(delay)
        .ok_or("Audio duration overflow")?;
    let mut result = replace(track, b"mdia", &mut |media| {
        replace(media, b"mdhd", &mut |clock| {
            let scale = if clock.first() == Some(&1) { 20 } else { 12 };
            let suffix = if scale == 20 { 32 } else { 20 };
            let mut header = vec![0; 20];
            header[0] = 1;
            header.extend(u32be(clock, scale)?.to_be_bytes());
            header.extend(duration.to_be_bytes());
            header.extend(clock.get(suffix..).ok_or("Truncated audio clock")?);
            Ok(header)
        })
    })?;
    let delay = i64::try_from(delay).map_err(|_| "Audio edit offset overflow")?;
    let mut edits = vec![1, 0, 0, 0];
    if let Ok(existing) = find(track, b"edts") {
        let list = find(existing, b"elst")?;
        let count = u32be(list, 4)?;
        let width = match list[0] {
            0 => 12,
            1 => 20,
            _ => return Err("Unknown audio edit layout".into()),
        };
        let entries = list[8..].chunks_exact(width);
        if entries.len() != count as usize || !entries.remainder().is_empty() {
            return Err("Truncated audio edit list".into());
        }
        edits.extend(count.to_be_bytes());
        for entry in entries {
            let (length, time) = if width == 12 {
                (
                    u64::from(u32be(entry, 0)?),
                    i64::from(u32be(entry, 4)? as i32),
                )
            } else {
                (u64be(entry, 0)?, u64be(entry, 8)? as i64)
            };
            let start = if time < 0 {
                time
            } else {
                time.checked_add(delay)
                    .ok_or("Audio edit offset overflow")?
            };
            edits.extend(length.to_be_bytes());
            edits.extend(start.to_be_bytes());
            edits.extend(&entry[width - 4..]);
        }
        result = replace(&result, b"edts", &mut |old| {
            replace(old, b"elst", &mut |_| Ok(edits.clone()))
        })?;
    } else {
        let header = find(track, b"tkhd")?;
        let length = if header.first() == Some(&1) {
            u64be(header, 28)?
        } else {
            u64::from(u32be(header, 20)?)
        };
        edits.extend(1u32.to_be_bytes());
        edits.extend(length.to_be_bytes());
        edits.extend(delay.to_be_bytes());
        edits.extend(0x0001_0000u32.to_be_bytes());
        result.extend(atom(b"edts", &atom(b"elst", &edits)?)?);
    }
    Ok(result)
}
