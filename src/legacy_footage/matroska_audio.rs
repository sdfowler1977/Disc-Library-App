//! Replace selected Matroska audio on its original block clock. The other
//! track entries, BlockGroups, chapters and attachments stay in source order.

use super::*;
use std::collections::BTreeMap;
use std::io::Write;

type R<T> = Result<T, String>;
type Check<'a> = &'a dyn Fn() -> R<()>;

pub(super) struct Timeline<'a> {
    check: Check<'a>,
    starts: Vec<usize>,
    origin: Option<i128>,
    precise: Option<Vec<f64>>,
}

impl Timeline<'_> {
    pub(super) fn packet(
        &mut self,
        file: &mut File,
        track: &MkvTrack,
        packet: MkvPacket,
        decoded: Option<usize>,
    ) -> R<()> {
        (self.check)()?;
        if packet.lace == 0 {
            let start = match decoded {
                Some(frame) => frame,
                None => {
                    // Packet-buffered codecs expose a single decoded stream.
                    // Round absolute block boundaries once, never durations.
                    let origin = *self.origin.get_or_insert(packet.block_start_ns);
                    let time = packet
                        .block_start_ns
                        .checked_sub(origin)
                        .and_then(|ns| ns.checked_mul(i128::from(track.rate)))
                        .and_then(|ns| ns.checked_add(500_000_000))
                        .ok_or("Matroska audio timestamp overflow")?;
                    usize::try_from(time / 1_000_000_000).map_err(|_| "Invalid audio block time")?
                }
            };
            self.starts.try_reserve(1).map_err(|e| e.to_string())?;
            self.starts.push(start);
        }
        // The shared decoder returns f32. Preserve all low bits when the
        // original PCM representation has a longer significand.
        let width = match (track.codec.as_str(), track.depth) {
            ("A_PCM/FLOAT/IEEE", 64) => 8,
            ("A_PCM/INT/LIT" | "A_PCM/INT/BIG", 32) => 4,
            _ => return Ok(()),
        };
        let len = packet.span.len()?;
        if len % (width * track.channels) != 0 {
            return Err("Partial Matroska PCM frame".into());
        }
        let samples = self.precise.get_or_insert_with(Vec::new);
        samples
            .try_reserve(len / width)
            .map_err(|e| e.to_string())?;
        let mut bytes = std::io::BufReader::new(packet.span.reader(file)?);
        for _ in 0..len / width {
            let mut data = [0; 8];
            bytes.read_exact(&mut data[..width]).map_err(io)?;
            samples.push(if width == 8 {
                f64::from_le_bytes(data)
            } else {
                let word = data[..4].try_into().unwrap();
                let n = if track.codec == "A_PCM/INT/BIG" {
                    i32::from_be_bytes(word)
                } else {
                    i32::from_le_bytes(word)
                };
                f64::from(n) / 2147483648.0
            });
        }
        Ok(())
    }
}

pub(crate) struct AudioBlocks {
    pub sound: Soundtrack,
    starts: Vec<usize>,
    next: usize,
}

pub(crate) fn decode(path: &Path, index: usize, check: Check<'_>) -> R<AudioBlocks> {
    let mut clock = Timeline {
        check,
        starts: Vec::new(),
        origin: None,
        precise: None,
    };
    let (mut sound, _, _, _) =
        read_matroska_audio_track_inner(path, index, None, false, Some(&mut clock), None)?;
    sound.source_f64_samples = clock.precise;
    clock.starts.push(sound.frames());
    if clock.starts.len() < 2 || clock.starts.windows(2).any(|w| w[1] <= w[0]) {
        return Err("Decoded Matroska audio does not match the block clock".into());
    }
    Ok(AudioBlocks {
        sound,
        starts: clock.starts,
        next: 0,
    })
}

fn io(err: std::io::Error) -> String {
    format!("Matroska audio: {err}")
}

// Fixed-width sizes allow a Cluster or Segment to be patched in place
// without holding its contents (potentially the whole movie) in memory.
fn group(out: &mut File, id: u64, write: impl FnOnce(&mut File) -> R<()>) -> R<()> {
    let id = id.to_be_bytes();
    out.write_all(&id[id.iter().position(|&b| b != 0).unwrap()..])
        .map_err(io)?;
    let at = out.stream_position().map_err(io)?;
    out.write_all(&[0; 8]).map_err(io)?;
    write(out)?;
    let end = out.stream_position().map_err(io)?;
    let n = end - at - 8;
    if n >= (1 << 56) - 1 {
        return Err("Matroska element too large".into());
    }
    out.seek(SeekFrom::Start(at)).map_err(io)?;
    out.write_all(&(n | 1 << 56).to_be_bytes()).map_err(io)?;
    out.seek(SeekFrom::Start(end)).map_err(io)?;
    Ok(())
}

impl AudioBlocks {
    fn entry(&self, src: &mut File, entry: MediaSpan, dst: &mut File, check: Check<'_>) -> R<()> {
        // Keep TrackUID, language, flags, name and the original timing fields.
        ebml_fields(src, entry, |src, key, item| match key {
            0x86 | 0x63A2 | 0xE1 | 0xBF | 0x56BB | 0x258688 => Ok(()),
            0x6D80 => Err("Encoded Matroska track headers cannot be remapped".into()),
            _ => copy(src, dst, key, item, check),
        })?;
        group(dst, 0x86, |out| {
            out.write_all(b"A_PCM/FLOAT/IEEE").map_err(io)
        })?;
        group(dst, 0xE1, |out| {
            group(out, 0xB5, |out| {
                out.write_all(&f64::from(self.sound.sample_rate).to_be_bytes())
                    .map_err(io)
            })?;
            group(out, 0x9F, |out| {
                out.write_all(&(self.sound.channels as u64).to_be_bytes())
                    .map_err(io)
            })?;
            group(out, 0x6264, |out| {
                out.write_all(&[if self.sound.source_f64_samples.is_some() {
                    64
                } else {
                    32
                }])
                .map_err(io)
            })
        })
    }

    fn block(&mut self, layout: BlockLayout, out: &mut File) -> R<()> {
        let n = layout.track;
        let shift = (1..=8)
            .find(|&w| n < (1u64 << (7 * w)) - 1)
            .ok_or("Invalid block track number")?;
        out.write_all(&(n | (1u64 << (7 * shift))).to_be_bytes()[8 - shift..])
            .map_err(io)?;
        out.write_all(&layout.relative.to_be_bytes()).map_err(io)?;
        // A laced group of packets becomes one contiguous PCM block.
        out.write_all(&[layout.flags & !6]).map_err(io)?;
        let frames = self
            .starts
            .get(self.next..self.next + 2)
            .ok_or("Unexpected Matroska audio block")?;
        let range = frames[0] * self.sound.channels..frames[1] * self.sound.channels;
        let mut writer = std::io::BufWriter::new(out);
        if let Some(samples) = &self.sound.source_f64_samples {
            for v in &samples[range] {
                writer.write_all(&v.to_le_bytes()).map_err(io)?;
            }
        } else {
            for v in &self.sound.samples[range] {
                writer.write_all(&v.to_le_bytes()).map_err(io)?;
            }
        }
        self.next += 1;
        writer.flush().map_err(io)
    }
}

fn copy(src: &mut File, dst: &mut File, key: u64, item: MediaSpan, check: Check<'_>) -> R<()> {
    group(dst, key, |out| {
        let mut reader = item.reader(src)?;
        let mut bytes = [0u8; 32768];
        while reader.remaining() > 0 {
            check()?;
            let n = reader.remaining().min(bytes.len());
            reader.read_exact(&mut bytes[..n]).map_err(io)?;
            out.write_all(&bytes[..n]).map_err(io)?;
        }
        Ok(())
    })
}

pub(crate) fn remux(
    path: &Path,
    stage: &Path,
    tracks: &mut BTreeMap<u64, AudioBlocks>,
    check: Check<'_>,
) -> R<()> {
    let mut src = File::open(path).map_err(io)?;
    let mut dst = File::create_new(stage).map_err(io)?;
    let len = src.metadata().map_err(io)?.len();
    let (id, header, _) = ebml_field(&mut src, 0, len)?;
    if id != 0x1A45_DFA3 {
        return Err("Invalid Matroska header".into());
    }
    copy(&mut src, &mut dst, id, header, check)?;
    let segment = scan_matroska_header_and_clusters(&mut src, &mut ParseBudget::system())?.segment;
    if segment.end != len {
        return Err("Expected one complete Matroska segment".into());
    }
    group(&mut dst, 0x1853_8067, |dst| {
        let mut pos = segment.start;
        while pos < segment.end {
            check()?;
            let (id, mut span, unknown) = ebml_field(&mut src, pos, segment.end)?;
            if unknown {
                span = cluster_extent(&mut src, span)?;
            }
            pos = span.end;
            match id {
                0x1549_A966 | 0x1654_AE6B | 0x1F43_B675 => group(dst, id, |dst| {
                    children(&mut src, dst, id, span, tracks, check)
                })?,
                // Preserve playback attachments and chapters. Source byte
                // offsets, CRCs, tags and segment identifiers are not portable.
                0x1941_A469 | 0x1043_A770 => copy(&mut src, dst, id, span, check)?,
                _ => {}
            }
        }
        Ok(())
    })?;
    if tracks.values().any(|t| t.next + 1 != t.starts.len()) {
        return Err("Incomplete Matroska soundtrack".into());
    }
    Ok(())
}

fn children(
    src: &mut File,
    dst: &mut File,
    parent: u64,
    body: MediaSpan,
    tracks: &mut BTreeMap<u64, AudioBlocks>,
    check: Check<'_>,
) -> R<()> {
    ebml_fields(src, body, |src, key, item| {
        check()?;
        match (parent, key) {
            (_, 0xBF | 0xEC) | (0x1F43_B675, 0xA7 | 0xAB) => return Ok(()),
            (0x1549_A966, 0x2AD7B1 | 0x4489 | 0x7BA9) => {}
            (0x1549_A966, _) => return Ok(()),
            (0x1654_AE6B, 0xAE) => {
                let mut number = 0;
                ebml_fields(src, item, |src, id, data| {
                    if id == 0xD7 {
                        number = ebml_integer(src, data)?;
                    }
                    Ok(())
                })?;
                if let Some(track) = tracks.get(&number) {
                    return group(dst, key, |dst| track.entry(src, item, dst, check));
                }
            }
            (0x1F43_B675, 0xA0) => {
                return group(dst, key, |dst| children(src, dst, key, item, tracks, check))
            }
            (0x1F43_B675, 0xA3) | (0xA0, 0xA1) => {
                let layout = block_layout(&mut item.reader(src)?)?;
                if let Some(track) = tracks.get_mut(&layout.track) {
                    return group(dst, key, |dst| track.block(layout, dst));
                }
            }
            _ => {}
        }
        copy(src, dst, key, item, check)
    })
}
