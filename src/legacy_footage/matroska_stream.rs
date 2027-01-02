//! Forward-only Matroska access. Keep track metadata, one block's lace
//! lengths and a single reusable packet, even when Tracks follows Clusters.

use super::{
    cluster_extent, ebml_field, ebml_integer, matroska_block, matroska_header, matroska_rate,
    BlockPackets, File, MatroskaHeader, MediaSpan, MkvPacket, MkvTrack, ParseBudget, Path, Read,
};
use disc_library::memory_budget::{AccountedVec, BudgetLease};

type R<T> = Result<T, String>;

pub(crate) struct Stream {
    file: File,
    header: MatroskaHeader,
    _tracks: BudgetLease,
    cursor: PacketCursor,
    data: AccountedVec<u8>,
}

#[derive(Default)]
pub(super) struct PacketCursor {
    pos: u64,
    cluster_end: u64,
    base: u64,
    block: Option<BlockPackets>,
}

#[derive(Clone, Copy)]
pub(crate) struct Packet {
    pub track: u64,
    pub pts_ns: i128,
    span: MediaSpan,
}

pub(crate) struct Timing {
    pub pictures: usize,
    pub fps: (u32, u32),
    pub reordered: bool,
    pub largest: usize,
}

impl Stream {
    /// Return only the selected stream's packet locations, including each
    /// individual lace. The video and other tracks need no payload reads.
    pub fn pcm_spans(&mut self, index: usize) -> R<Option<(u16, Vec<(u64, usize)>)>> {
        let track = self.audio().nth(index).ok_or("Missing Matroska audio track")?;
        if !matches!(track.codec.as_str(), "A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "A_PCM/FLOAT/IEEE") {
            return Ok(None);
        }
        let number = track.number;
        let bits = u16::try_from(track.depth).map_err(|_| "Invalid PCM depth")?;
        let mut spans = Vec::new();
        let mut budget = ParseBudget::system();
        while let Some(packet) = self.advance()? {
            if packet.track == number {
                budget.push(&mut spans, (packet.span.start, packet.span.len()?))?;
            }
        }
        Ok(Some((bits, spans)))
    }

    pub fn open(path: &Path, yolo: bool) -> R<Self> {
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        let mut lease = BudgetLease::empty();
        let header = matroska_header(
            &mut file,
            &mut ParseBudget::system(),
            Some((&mut lease, yolo)),
        )?;
        Ok(Self {
            cursor: PacketCursor::new(&header),
            file,
            header,
            _tracks: lease,
            data: AccountedVec::new("video_stabilizer:mkv_packet", yolo),
        })
    }

    pub fn video(&self) -> R<&MkvTrack> {
        self.header
            .tracks
            .iter()
            .find(|t| t.kind == 1)
            .ok_or_else(|| "Matroska has no video track".into())
    }

    pub fn audio(&self) -> impl Iterator<Item = &MkvTrack> {
        self.header.tracks.iter().filter(|t| t.kind == 2)
    }

    fn advance(&mut self) -> R<Option<MkvPacket>> {
        self.cursor.advance(&mut self.file, &self.header)
    }
}

impl PacketCursor {
    pub(super) fn new(header: &MatroskaHeader) -> Self {
        Self { pos: header.segment.start, ..Self::default() }
    }

    pub(super) fn advance(&mut self, file: &mut File, header: &MatroskaHeader) -> R<Option<MkvPacket>> {
        loop {
            if let Some(packet) = self.block.as_mut().and_then(Iterator::next) {
                return Ok(Some(packet));
            }
            if self.pos >= header.segment.end {
                return Ok(None);
            }
            if self.pos >= self.cluster_end {
                let (id, mut body, unknown) =
                    ebml_field(file, self.pos, header.segment.end)?;
                if id == 0x1A45_DFA3 {
                    return Ok(None);
                }
                if id != 0x1F43_B675 {
                    self.pos = body.end;
                    continue;
                }
                if unknown {
                    body = cluster_extent(file, body)?;
                }
                self.pos = body.start;
                self.cluster_end = body.end;
                self.base = 0;
                continue;
            }
            let (id, body, unknown) = ebml_field(file, self.pos, self.cluster_end)?;
            if unknown {
                return Err("Unexpected unknown-size Matroska child".into());
            }
            self.pos = body.end;
            if id == 0xE7 {
                self.base = ebml_integer(file, body)?;
            } else if matches!(id, 0xA3 | 0xA0) {
                self.block = matroska_block(file, id, body, self.base, header.scale)?;
            }
        }
    }

}

impl Stream {
    pub fn next_video(&mut self) -> R<Option<Packet>> {
        let video = self.video()?;
        let (number, duration) = (video.number, video.default_duration);
        while let Some(p) = self.advance()? {
            if p.track == number {
                let (pts_ns, _) = p.times(duration)?;
                return Ok(Some(Packet {
                    track: number,
                    pts_ns,
                    span: p.span,
                }));
            }
        }
        Ok(None)
    }

    pub fn next_audio(&mut self) -> R<Option<Packet>> {
        while let Some(p) = self.advance()? {
            if let Some(t) = self.audio().find(|t| t.number == p.track) {
                let duration = if t.default_duration == 0 && t.codec.starts_with("A_AAC") {
                    1_024_000_000_000 / u64::from(t.rate.max(1))
                } else {
                    t.default_duration
                };
                let pts_ns = if duration == 0 && p.block_duration_ns.is_none() {
                    p.block_start_ns
                } else {
                    p.times(duration)?.0
                };
                return Ok(Some(Packet {
                    track: p.track,
                    pts_ns,
                    span: p.span,
                }));
            }
        }
        Ok(None)
    }

    pub fn read(&mut self, packet: Packet) -> R<&[u8]> {
        self.data
            .resize_filled(packet.span.len()?, 0, "Matroska packet")?;
        packet
            .span
            .reader(&mut self.file)?
            .read_exact(&mut self.data)
            .map_err(|e| e.to_string())?;
        Ok(&self.data)
    }

    // Scan lengths and timestamps only. Rewind the cursor, never collect an
    // index. Reserve the largest packet before choosing a measurement batch.
    pub fn timing(&mut self, prepare: bool) -> R<Timing> {
        let default_ns = self.video()?.default_duration;
        let mut count = 0usize;
        let (mut min, mut max) = (i128::MAX, i128::MIN);
        let mut reordered = false;
        let mut largest = 0;
        while let Some(p) = self.next_video()? {
            min = min.min(p.pts_ns);
            reordered |= p.pts_ns < max;
            max = max.max(p.pts_ns);
            largest = largest.max(p.span.len()?);
            count += 1;
        }
        self.cursor = PacketCursor::new(&self.header);
        if count == 0 {
            return Err("Matroska video has no pictures".into());
        }
        let fps = if default_ns != 0 {
            matroska_rate(1, default_ns)?
        } else if count > 1 && max > min {
            let span = max
                .checked_sub(min)
                .and_then(|n| u64::try_from(n).ok())
                .ok_or("Matroska picture timeline overflow")?;
            matroska_rate(count - 1, span)?
        } else if let Some(ticks) = self.header.duration_ticks {
            matroska_rate(count, (ticks * self.header.scale as f64).round() as u64)?
        } else {
            return Err("Matroska video has no picture clock".into());
        };
        if prepare {
            self.data
                .try_reserve_exact(largest, "Matroska video packet")?;
        }
        Ok(Timing {
            pictures: count,
            fps,
            reordered,
            largest,
        })
    }
}
