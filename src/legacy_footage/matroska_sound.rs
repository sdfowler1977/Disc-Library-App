//! Preserve Matroska track identities and the exact block time grid while
//! replacing a compressed soundtrack. Keep packet lengths in samples so a
//! laced block and a short final frame survive the change to floating PCM.
use super::*;
use crate::media_pipeline::aac_lc::AacLcStreamDecoder;
use disc_library::audio_codecs::{alac::AlacStreamDecoder, flac};
use disc_library::audio_stereo_widening::checkpoint;
use disc_library::memory_budget::{self, AccountedVec};
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::atomic::AtomicBool;

type R<T> = Result<T, String>;
const SEGMENT: u64 = 0x1853_8067;
const CLUSTER: u64 = 0x1F43_B675;
const TRACKS: u64 = 0x1654_AE6B;
const SEEK: u64 = 0x114D_9B74;
const CUES: u64 = 0x1C53_BB6B;

pub(crate) struct Sound {
    pub samples: Soundtrack,
    number: u64,
    lengths: AccountedVec<usize>,
}

fn io(e: std::io::Error) -> String {
    e.to_string()
}

// The four-byte CRC precedes the data it covers. Process children before
// their parents so each enclosing checksum includes the updated inner one.
pub(crate) struct Checksum {
    at: u64,
    end: u64,
}

impl Checksum {
    fn value(&self, file: &mut File, cancel: &AtomicBool) -> R<[u8; 4]> {
        let mut crc = disc_library::iso_archive::crc::Crc32::new();
        file.seek(SeekFrom::Start(self.at + 4)).map_err(io)?;
        let mut remaining = self.end - self.at - 4;
        let mut buf = [0; 65536];
        while remaining > 0 {
            checkpoint(cancel)?;
            let n = remaining.min(buf.len() as u64) as usize;
            file.read_exact(&mut buf[..n]).map_err(io)?;
            crc.update(&buf[..n]);
            remaining -= n as u64;
        }
        Ok(crc.finish().to_le_bytes())
    }

    fn verify(file: &mut File, body: MediaSpan, end: u64, cancel: &AtomicBool) -> R<Self> {
        let check = Self {
            at: body.start,
            end,
        };
        if body.len()? != 4 || body.prefix::<4>(file)? != check.value(file, cancel)? {
            return Err("Invalid Matroska checksum".into());
        }
        Ok(check)
    }

    pub fn update(self, file: &mut File, cancel: &AtomicBool) -> R<()> {
        let value = self.value(file, cancel)?;
        file.seek(SeekFrom::Start(self.at)).map_err(io)?;
        file.write_all(&value).map_err(io)
    }
}

pub(crate) fn pcm_checksums(
    file: &mut File,
    packets: &[(u64, usize)],
    cancel: &AtomicBool,
) -> R<Vec<Checksum>> {
    fn visit(
        file: &mut File,
        packets: &[(u64, usize)],
        span: MediaSpan,
        parent: u64,
        cancel: &AtomicBool,
        out: &mut Vec<Checksum>,
    ) -> R<()> {
        let mut pos = span.start;
        let mut check = None;
        while pos < span.end {
            checkpoint(cancel)?;
            let (id, mut body, unknown) = ebml_field(file, pos, span.end)?;
            if unknown && id == CLUSTER {
                body = cluster_extent(file, body)?;
            }
            if id == 0xBF && pos == span.start {
                check = Some(Checksum::verify(file, body, span.end, cancel)?);
            } else if matches!(
                (parent, id),
                (0, SEGMENT) | (SEGMENT, CLUSTER) | (CLUSTER, 0xA0)
            ) {
                let first = packets.partition_point(|&(at, _)| at < body.start);
                if packets.get(first).is_some_and(|&(at, _)| at < body.end) {
                    visit(file, packets, body, id, cancel, out)?;
                }
            }
            pos = body.end;
        }
        out.extend(check);
        Ok(())
    }
    let mut checks = Vec::new();
    let end = file.metadata().map_err(io)?.len();
    visit(
        file,
        packets,
        MediaSpan { start: 0, end },
        0,
        cancel,
        &mut checks,
    )?;
    Ok(checks)
}

impl Sound {
    pub fn read(
        stream: &mut matroska_stream::Stream,
        index: usize,
        cancel: &AtomicBool,
    ) -> R<Option<Self>> {
        let t = stream.audio().nth(index).ok_or("Missing Matroska audio")?;
        validate_mkv_audio_track(t)?;
        let (number, channels, rate) = (t.number, t.channels, t.rate);
        if channels < 2 || rate == 0 {
            return Err("A stereo pair and a positive sample rate are required".into());
        }
        enum Decoder {
            Aac(AacLcStreamDecoder),
            Alac(AlacStreamDecoder),
            Flac(Vec<u8>),
            Ac3,
        }
        let mut decoder = match t.codec.as_str() {
            "A_FLAC" => Decoder::Flac(t.private.clone()),
            "A_ALAC" => {
                let dec = AlacStreamDecoder::new(&t.private)?;
                if dec.channels() != channels || dec.sample_rate() != rate {
                    return Err("Inconsistent Matroska lossless track format".into());
                }
                Decoder::Alac(dec)
            }
            "A_AC3" => Decoder::Ac3,
            id if id.starts_with("A_AAC") => Decoder::Aac(AacLcStreamDecoder::new(channels, rate)?),
            _ => return Ok(None),
        };
        let yolo = memory_budget::effective_config().mode.is_yolo();
        let mut lengths = AccountedVec::new("soundtrack packet lengths", yolo);
        let mut samples = Vec::new();
        let mut lease = memory_budget::BudgetLease::empty();
        let mut packet = Vec::new();
        while let Some(p) = stream.next_audio()? {
            checkpoint(cancel)?;
            if p.track != number {
                continue;
            }
            let raw = stream.read(p)?;
            packet.clear();
            match &mut decoder {
                Decoder::Aac(dec) => dec.decode_frame(raw, &mut packet)?,
                Decoder::Alac(dec) => dec.decode_packet(raw, &mut packet)?,
                Decoder::Flac(header) => {
                    let track = flac::decode_flac_packets(header, &[raw.to_vec()])?;
                    if track.channels != channels || track.sample_rate != rate {
                        return Err("Inconsistent Matroska FLAC format".into());
                    }
                    packet = track.samples;
                }
                Decoder::Ac3 => {
                    let track = crate::footage::pcm_from_ac3(raw)?;
                    if track.channels != channels || track.sample_rate != rate {
                        return Err("Inconsistent Matroska AC-3 format".into());
                    }
                    packet = track.samples;
                }
            }
            if packet.is_empty() || packet.len() % channels != 0 {
                return Err("Incomplete Matroska audio packet".into());
            }
            lengths.push(packet.len())?;
            let len = samples
                .len()
                .checked_add(packet.len())
                .ok_or("Soundtrack too long")?;
            if len > samples.capacity() {
                let capacity = len.checked_next_power_of_two().unwrap_or(len);
                lease.resize("Matroska audio", (capacity as u64).saturating_mul(4), yolo)?;
                samples
                    .try_reserve_exact(capacity - samples.len())
                    .map_err(|e| e.to_string())?;
            }
            samples.extend_from_slice(&packet);
        }
        Ok(Some(Self {
            samples: Soundtrack::new(rate, channels, samples),
            number,
            lengths,
        }))
    }

    pub fn write(&self, source: &Path, stage: &Path, cancel: &AtomicBool) -> R<()> {
        let mut input = File::open(source).map_err(io)?;
        let end = input.metadata().map_err(io)?.len();
        let mut edit = Editor {
            input: &mut input,
            output: File::create_new(stage).map_err(io)?,
            sound: self,
            packet: 0,
            sample: 0,
            cancel,
            offsets: BTreeMap::new(),
            references: Vec::new(),
            checksums: Vec::new(),
        };
        edit.children(0, MediaSpan { start: 0, end })?;
        if edit.packet != self.lengths.len() || edit.sample != self.samples.samples.len() {
            return Err("Matroska audio packet count changed".into());
        }
        for (position, old) in edit.references {
            checkpoint(cancel)?;
            let new = edit
                .offsets
                .get(&old)
                .ok_or("Invalid Matroska seek target")?;
            edit.output.seek(SeekFrom::Start(position)).map_err(io)?;
            edit.output.write_all(&new.to_be_bytes()).map_err(io)?;
        }
        for check in edit.checksums {
            check.update(&mut edit.output, cancel)?;
        }
        Ok(())
    }
}

struct Editor<'a> {
    input: &'a mut File,
    output: File,
    sound: &'a Sound,
    packet: usize,
    sample: usize,
    cancel: &'a AtomicBool,
    offsets: BTreeMap<u64, u64>,
    references: Vec<(u64, u64)>,
    checksums: Vec<Checksum>,
}

impl Editor<'_> {
    fn copy(&mut self, start: u64, end: u64) -> R<()> {
        self.input.seek(SeekFrom::Start(start)).map_err(io)?;
        let mut left = end - start;
        let mut buf = [0u8; 65536];
        while left != 0 {
            checkpoint(self.cancel)?;
            let n = left.min(buf.len() as u64) as usize;
            self.input.read_exact(&mut buf[..n]).map_err(io)?;
            self.output.write_all(&buf[..n]).map_err(io)?;
            left -= n as u64;
        }
        Ok(())
    }

    // Reserve a fixed-width size for each changed element. This keeps the
    // offsets of already-emitted elements stable during backpatching.
    fn element(&mut self, id: u64, body: impl FnOnce(&mut Self) -> R<()>) -> R<()> {
        self.output
            .write_all(&id.to_be_bytes()[(id.leading_zeros() / 8) as usize..])
            .map_err(io)?;
        let at = self.output.stream_position().map_err(io)?;
        self.output.write_all(&[0; 8]).map_err(io)?;
        body(self)?;
        let end = self.output.stream_position().map_err(io)?;
        let len = end - at - 8;
        if len >= (1u64 << 56) - 1 {
            return Err("Matroska element is too large".into());
        }
        self.output.seek(SeekFrom::Start(at)).map_err(io)?;
        self.output
            .write_all(&((1u64 << 56) | len).to_be_bytes())
            .map_err(io)?;
        self.output.seek(SeekFrom::Start(end)).map_err(io)?;
        Ok(())
    }

    fn children(&mut self, parent: u64, span: MediaSpan) -> R<()> {
        let mut pos = span.start;
        let base = self.output.stream_position().map_err(io)?;
        let mut checksum = None;
        while pos < span.end {
            checkpoint(self.cancel)?;
            let (id, mut body, unknown) = ebml_field(self.input, pos, span.end)?;
            if unknown && id == CLUSTER {
                body = cluster_extent(self.input, body)?;
            }
            if parent == SEGMENT {
                let offset = self.output.stream_position().map_err(io)? - base;
                self.offsets.insert(pos - span.start, offset);
            }
            match (parent, id) {
                (0, SEGMENT)
                | (SEGMENT, TRACKS | CLUSTER | CUES | SEEK)
                | (0xAE, 0xE1)
                | (CUES, 0xBB)
                | (0xBB, 0xB7)
                | (SEEK, 0x4DBB) => self.element(id, |s| s.children(id, body))?,
                (CLUSTER, 0xA0) => {
                    if matroska_block(self.input, id, body, 0, 1)?
                        .is_some_and(|b| b.layout.track == self.sound.number)
                    {
                        self.element(id, |s| s.children(id, body))?;
                    } else {
                        self.copy(pos, body.end)?;
                    }
                }
                (_, 0xBF) => {
                    if pos != span.start {
                        return Err("Misplaced Matroska checksum".into());
                    }
                    Checksum::verify(self.input, body, span.end, self.cancel)?;
                    self.output.write_all(b"\xbf\x84\0\0\0\0").map_err(io)?;
                    checksum = Some(base + 2);
                }
                (TRACKS, 0xAE) => {
                    let mut number = None;
                    ebml_fields(self.input, body, |file, id, span| {
                        if id == 0xD7 {
                            number = Some(ebml_integer(file, span)?);
                        }
                        Ok(())
                    })?;
                    if number == Some(self.sound.number) {
                        self.element(id, |s| s.children(id, body))?;
                    } else {
                        self.copy(pos, body.end)?;
                    }
                }
                (0xAE, 0x86) => self
                    .output
                    .write_all(b"\x86\x90A_PCM/FLOAT/IEEE")
                    .map_err(io)?,
                // Replace codec private data and bit depth. Keep the original
                // channel layout, sampling frequency, flags, UID and tags.
                (0xAE, 0x63A2 | 0x258688 | 0x56BB) | (0xE1, 0x6264) => (),
                (0xAE, 0x6D80) | (0xA0, 0xA4) => {
                    return Err("Cannot replace a changing or transformed Matroska codec".into())
                }
                (CLUSTER, 0xA3) | (0xA0, 0xA1) => self.block(id, pos, body)?,
                (0x4DBB, 0x53AC) | (0xB7, 0xF1) => {
                    let old = ebml_integer(self.input, body)?;
                    self.element(id, |s| {
                        s.references
                            .push((s.output.stream_position().map_err(io)?, old));
                        s.output.write_all(&[0; 8]).map_err(io)
                    })?;
                }
                // Optional byte hints into resized clusters are no longer
                // valid. Cues still point at the correct cluster and time.
                (CLUSTER, 0xA7 | 0xAB) | (0xB7, 0xF0) => (),
                _ => self.copy(pos, body.end)?,
            }
            pos = body.end;
        }
        if parent == 0xE1 {
            self.output.write_all(b"\x62\x64\x81\x20").map_err(io)?;
        }
        if let Some(at) = checksum {
            self.checksums.push(Checksum {
                at,
                end: self.output.stream_position().map_err(io)?,
            });
        }
        Ok(())
    }

    fn block(&mut self, id: u64, pos: u64, body: MediaSpan) -> R<()> {
        let mut reader = body.reader(self.input)?;
        let (number, width) = vint(&mut reader, false)?;
        if number != self.sound.number {
            return self.copy(pos, body.end);
        }
        let layout = block_layout(&mut body.reader(self.input)?)?;
        self.element(id, |s| {
            s.copy(body.start, body.start + width as u64 + 2)?;
            let laced = layout.count > 1;
            s.output
                .write_all(&[(layout.flags & !6) | if laced { 2 } else { 0 }])
                .map_err(io)?;
            let lengths = s
                .sound
                .lengths
                .get(s.packet..s.packet + layout.count)
                .ok_or("Missing packet length")?;
            if laced {
                s.output
                    .write_all(&[(layout.count - 1) as u8])
                    .map_err(io)?;
                for &n in &lengths[..layout.count - 1] {
                    let bytes = n.checked_mul(4).ok_or("Matroska lace too large")?;
                    s.output.write_all(&vec![255; bytes / 255]).map_err(io)?;
                    s.output.write_all(&[(bytes % 255) as u8]).map_err(io)?;
                }
            }
            for &n in lengths {
                let data = s
                    .sound
                    .samples
                    .samples
                    .get(s.sample..s.sample + n)
                    .ok_or("Missing decoded samples")?;
                for chunk in data.chunks(4096) {
                    checkpoint(s.cancel)?;
                    let mut buf = [0u8; 16384];
                    for (x, dst) in chunk.iter().zip(buf.chunks_exact_mut(4)) {
                        dst.copy_from_slice(&x.to_le_bytes());
                    }
                    s.output.write_all(&buf[..chunk.len() * 4]).map_err(io)?;
                }
                s.sample += n;
            }
            s.packet += lengths.len();
            Ok(())
        })
    }
}
