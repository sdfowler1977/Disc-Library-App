//! Replace Matroska sound blocks without flattening the picture clock,
//! subtitle blocks, display metadata, language selections or chapters.

use super::mkv::{
    build_simple_block, elem_bytes as elem, elem_f64, elem_uint, read_be_uint, read_vint_raw,
    walk_ebml,
};
use disc_library::audio_codecs::{flac, PcmTrack};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

type R<T> = Result<T, String>;
const CLUSTER: u32 = 0x1f43_b675;
const TRACKS: u32 = 0x1654_ae6b;
const INFO: u32 = 0x1549_a966;

fn child(data: &[u8], wanted: u32) -> Option<&[u8]> {
    let mut result = None;
    walk_ebml(data, |id, value| {
        if id == wanted {
            result = Some(value)
        }
    });
    result
}

fn number(data: &[u8], wanted: u32) -> R<u64> {
    child(data, wanted)
        .map(read_be_uint)
        .ok_or_else(|| format!("Missing Matroska element {wanted:x}"))
}

fn children(data: &[u8]) -> Vec<(u32, &[u8])> {
    let mut parts = Vec::new();
    walk_ebml(data, |id, value| parts.push((id, value)));
    parts
}

fn block(id: u32, body: &[u8]) -> R<(u64, i16)> {
    let data = if id == 0xa0 {
        child(body, 0xa1).ok_or("Incomplete block group")?
    } else {
        body
    };
    let (track, at, _) = read_vint_raw(data, 0).ok_or("Missing block track")?;
    let time = data.get(at..at + 2).ok_or("Missing block timestamp")?;
    Ok((track, i16::from_be_bytes([time[0], time[1]])))
}

struct Audio {
    rate: u32,
    first: Option<u64>,
    frames: u64,
    packets: std::collections::VecDeque<(Vec<u8>, u32)>,
}

impl Audio {
    fn next(&self, scale: u64) -> Option<u64> {
        if self.packets.is_empty() {
            return None;
        }
        let denominator = u128::from(scale) * u128::from(self.rate);
        let ticks = (u128::from(self.frames) * 1_000_000_000 + denominator / 2) / denominator;
        self.first?.checked_add(u64::try_from(ticks).ok()?)
    }
}

fn tracks(body: &[u8], audio: &[PcmTrack]) -> R<(Vec<u8>, BTreeMap<u64, Audio>)> {
    let mut output = Vec::new();
    let mut streams = BTreeMap::new();
    let mut input = audio.iter();
    for (id, entry) in children(body) {
        if id != 0xae {
            continue;
        }
        if number(entry, 0x83)? != 2 {
            output.extend(elem(id, entry));
            continue;
        }
        let track = number(entry, 0xd7)?;
        let pcm = input.next().ok_or("Missing Matroska audio")?;
        let (private, packets) = flac::encode_flac_packets(pcm)?;
        let mut updated = Vec::new();
        for (key, value) in children(entry) {
            // Replace codec fields, lacing and cadence but keep selection,
            // track identity and timing offsets.
            if !matches!(
                key,
                0x86 | 0x63a2 | 0xe1 | 0x9c | 0x23e383 | 0x56bb | 0x6d80 | 0xbf | 0x258688
            ) {
                updated.extend(elem(key, value));
            }
        }
        updated.extend(elem_uint(0x9c, 0));
        updated.extend(elem(0x86, b"A_FLAC"));
        updated.extend(elem(0x63a2, &private));
        let mut format = elem_f64(0xb5, pcm.sample_rate as f64);
        format.extend(elem_uint(0x9f, pcm.channels as u64));
        format.extend(elem_uint(0x6264, 24));
        updated.extend(elem(0xe1, &format));
        output.extend(elem(id, &updated));
        streams.insert(
            track,
            Audio {
                rate: pcm.sample_rate,
                first: None,
                frames: 0,
                packets: packets.into(),
            },
        );
    }
    if streams.len() != audio.len() {
        return Err("Matroska track count changed".into());
    }
    Ok((output, streams))
}

pub fn write(source: &[u8], output: &Path, audio: &[PcmTrack], stop: &AtomicBool) -> R<()> {
    let header = child(source, 0x1a45_dfa3).ok_or("Missing EBML header")?;
    let segment = child(source, 0x1853_8067).ok_or("Missing Matroska segment")?;
    let info = child(segment, INFO).ok_or("Missing Matroska stream info")?;
    let scale = child(info, 0x2ad7b1).map_or(1_000_000, read_be_uint);
    if scale == 0 {
        return Err("Invalid Matroska timebase".into());
    }
    let (table, mut streams) = tracks(child(segment, TRACKS).ok_or("Missing track table")?, audio)?;
    let mut writer = BufWriter::new(File::create_new(output).map_err(|e| e.to_string())?);
    let mut write = |data: &[u8]| writer.write_all(data).map_err(|e| e.to_string());
    write(&elem(0x1a45_dfa3, header))?;
    // Streaming segment. All old seek positions are invalid after rate conversion.
    write(&[0x18, 0x53, 0x80, 0x67, 1, 255, 255, 255, 255, 255, 255, 255])?;
    let mut timing = elem_uint(0x2ad7b1, scale);
    if let Some(duration) = child(info, 0x4489) {
        timing.extend(elem(0x4489, duration));
    }
    write(&elem(INFO, &timing))?;
    write(&elem(TRACKS, &table))?;
    let mut clusters = Vec::new();
    for (id, body) in children(segment) {
        match id {
            CLUSTER => clusters.push((number(body, 0xe7)?, body)),
            0x1043_a770 | 0x1941_a469 => write(&elem(id, body))?,
            _ => (),
        }
    }
    for (i, &(base, body)) in clusters.iter().enumerate() {
        if stop.load(Ordering::Acquire) {
            return Err("Soundtrack export cancelled".into());
        }
        let mut cluster = elem_uint(0xe7, base);
        for (id, value) in children(body) {
            if !matches!(id, 0xa3 | 0xa0) {
                continue;
            }
            let (track, delta) = block(id, value)?;
            if let Some(audio) = streams.get_mut(&track) {
                let time = base
                    .checked_add_signed(delta as i64)
                    .ok_or("Invalid audio time")?;
                audio.first.get_or_insert(time);
            } else {
                cluster.extend(elem(id, value));
            }
        }
        let limit = clusters.get(i + 1).map_or(u64::MAX, |&(time, _)| time);
        let mut clock = base;
        while let Some((time, track)) = streams
            .iter()
            .filter_map(|(&k, s)| s.next(scale).map(|t| (t, k)))
            .min()
        {
            if time >= limit {
                break;
            }
            if stop.load(Ordering::Acquire) {
                return Err("Soundtrack export cancelled".into());
            }
            if time.saturating_sub(clock) > i16::MAX as u64 {
                write(&elem(CLUSTER, &cluster))?;
                clock = time;
                cluster = elem_uint(0xe7, clock);
            }
            let relative = i16::try_from(time as i128 - clock as i128)
                .map_err(|_| "Audio outside cluster timebase")?;
            let stream = streams.get_mut(&track).unwrap();
            let (packet, count) = stream.packets.pop_front().unwrap();
            stream.frames += u64::from(count);
            cluster.extend(build_simple_block(track, relative, true, &packet));
        }
        write(&elem(CLUSTER, &cluster))?;
    }
    if streams.values().any(|a| !a.packets.is_empty()) {
        return Err("Missing Matroska audio timestamps".into());
    }
    writer.flush().map_err(|e| e.to_string())
}
