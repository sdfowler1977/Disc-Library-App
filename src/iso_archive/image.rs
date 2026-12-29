//! Reading the blocks of a disc image.
//!
//! The image reader turns a sector address into the 2048-byte logical block
//! that a file system lives in, whichever framing the image was dumped with.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use super::layout::SectorLayout;

/// The number of bytes in a logical block.
pub const BLOCK: usize = 2048;

/// A disc image opened for reading.
pub struct ImageReader {
    file: File,
    layout: SectorLayout,
    sector_size: usize,
    sectors: u64,
}

impl ImageReader {
    /// Open an image file.
    pub fn open(path: &Path) -> Result<Self, String> {
        let metadata = std::fs::metadata(path)
            .map_err(|e| format!("Cannot read the image {}: {e}", path.display()))?;
        if !metadata.is_file() {
            return Err(format!(
                "The image is not a regular file: {}",
                path.display()
            ));
        }
        let len = metadata.len();
        let layout = SectorLayout::detect(len).ok_or_else(|| {
            format!(
                "The image length {len} does not fit a whole number of sectors; \
                 name the framing with \"layout\""
            )
        })?;
        let sector_size = layout.sector_size();
        let file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
        Ok(Self {
            file,
            layout,
            sector_size,
            sectors: len / sector_size as u64,
        })
    }

    /// Open an image file with a named framing.
    pub fn open_with_layout(path: &Path, layout: SectorLayout) -> Result<Self, String> {
        let metadata = std::fs::metadata(path)
            .map_err(|e| format!("Cannot read the image {}: {e}", path.display()))?;
        let len = metadata.len();
        let sector_size = layout.sector_size();
        if len % sector_size as u64 != 0 {
            return Err(format!(
                "The image length {len} is not a whole number of {sector_size}-byte sectors"
            ));
        }
        let file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
        Ok(Self {
            file,
            layout,
            sector_size,
            sectors: len / sector_size as u64,
        })
    }

    /// The framing of the image.
    pub fn layout(&self) -> SectorLayout {
        self.layout
    }

    /// The logical block a sector carries, in the framing of the image.
    pub fn logical_block_of<'a>(&self, sector: &'a [u8]) -> Option<&'a [u8]> {
        self.layout.logical_block(sector)
    }

    /// The number of physical sectors in the image.
    pub fn sector_count(&self) -> u64 {
        self.sectors
    }

    /// The number of bytes in one sector.
    pub fn sector_size(&self) -> usize {
        self.sector_size
    }

    /// Read one physical sector.
    pub fn read_sector(&mut self, lba: u64) -> Result<Vec<u8>, String> {
        let offset = lba * self.sector_size as u64;
        let mut buf = vec![0u8; self.sector_size];
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Cannot seek to sector {lba}: {e}"))?;
        let mut filled = 0usize;
        while filled < buf.len() {
            match self.file.read(&mut buf[filled..]) {
                Ok(0) => break,
                Ok(count) => filled += count,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(format!("Cannot read sector {lba}: {error}")),
            }
        }
        if filled < buf.len() {
            return Err(format!(
                "Sector {lba} holds {filled} bytes, not {}",
                buf.len()
            ));
        }
        Ok(buf)
    }

    /// Read the 2048-byte logical block at a logical block address.
    ///
    /// A CD-DA sector carries no logical block, so an audio sector yields
    /// `None` rather than a made-up block.
    pub fn read_block(&mut self, lba: u64) -> Result<Option<Vec<u8>>, String> {
        if lba >= self.sectors {
            return Err(format!(
                "The image holds {} sectors, so block {lba} is past its end",
                self.sectors
            ));
        }
        let sector = self.read_sector(lba)?;
        Ok(self.layout.logical_block(&sector).map(<[u8]>::to_vec))
    }

    /// Read `blocks` consecutive logical blocks starting at `lba`.
    pub fn read_blocks(&mut self, lba: u64, blocks: u64) -> Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(blocks as usize * BLOCK);
        for index in 0..blocks {
            let block = self
                .read_block(lba + index)?
                .ok_or_else(|| format!("Block {lba} carries no logical block"))?;
            out.extend_from_slice(&block);
        }
        Ok(out)
    }
}
