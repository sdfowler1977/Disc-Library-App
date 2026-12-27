//! How the bytes of an optical disc are framed into sectors.
//!
//! An optical archive is a stream of fixed-size sectors. Three framings are
//! common and the archive supports each of them:
//!
//! * `logical2048` - the 2048-byte logical block of a data track, which is
//!   what a mounted ISO 9660 or UDF volume shows.
//! * `raw2352` - the raw CD sector: a 12-byte sync pattern, a 4-byte header
//!   carrying the minute, second, frame and mode, the user area, and the
//!   error-correction fields.
//! * `mode2_2336` - the Mode 2 sector without its sync pattern: a 4-byte
//!   header, an 8-byte sub-header and the 2324-byte data area.
//!
//! The framing is a runtime setting, never a constant: the archive detects it
//! from the stream length when the caller does not name one, and the manifest
//! records the framing that was used so a later verification never has to
//! guess.

/// The framing of a disc stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectorLayout {
    /// 2048-byte logical blocks.
    Logical2048,
    /// Raw 2352-byte CD sectors.
    Raw2352,
    /// 2336-byte Mode 2 sectors without the sync pattern.
    Mode2_2336,
}

/// The 2048-byte logical block size of a data track.
pub const LOGICAL_BLOCK: usize = 2048;

/// The size of a raw CD sector.
pub const RAW_SECTOR: usize = 2352;

/// The size of a Mode 2 sector without its sync pattern.
pub const MODE2_SECTOR: usize = 2336;

/// The number of PCM audio bytes a CD-DA sector carries.
pub const AUDIO_PAYLOAD: usize = 2328;

impl SectorLayout {
    /// Every framing name the archive accepts, including the automatic
    /// detection name.
    pub const NAMES: &'static [&'static str] =
        &["auto", "logical2048", "raw2352", "mode2_2336"];

    /// The name of this framing.
    pub fn name(self) -> &'static str {
        match self {
            SectorLayout::Logical2048 => "logical2048",
            SectorLayout::Raw2352 => "raw2352",
            SectorLayout::Mode2_2336 => "mode2_2336",
        }
    }

    /// Parse a framing name. The automatic name is not a framing and yields
    /// `None` so the caller falls back to detection.
    pub fn parse(name: &str) -> Option<SectorLayout> {
        match name.trim().to_ascii_lowercase().as_str() {
            "logical2048" | "iso" | "2048" => Some(SectorLayout::Logical2048),
            "raw2352" | "raw" | "2352" => Some(SectorLayout::Raw2352),
            "mode2_2336" | "mode2" | "2336" => Some(SectorLayout::Mode2_2336),
            _ => None,
        }
    }

    /// The number of bytes in one sector of this framing.
    pub fn sector_size(self) -> usize {
        match self {
            SectorLayout::Logical2048 => LOGICAL_BLOCK,
            SectorLayout::Raw2352 => RAW_SECTOR,
            SectorLayout::Mode2_2336 => MODE2_SECTOR,
        }
    }

    /// Detect the framing of a stream of `len` bytes.
    ///
    /// The framings are not multiples of one another, so a length usually
    /// decides the framing on its own. A length that fits more than one
    /// framing is a multiple of their least common multiple and is resolved
    /// as a raw sector stream, which is the framing an optical dump produces.
    pub fn detect(len: u64) -> Option<SectorLayout> {
        if len == 0 {
            return None;
        }
        for layout in [
            SectorLayout::Raw2352,
            SectorLayout::Mode2_2336,
            SectorLayout::Logical2048,
        ] {
            let size = layout.sector_size() as u64;
            if len % size == 0 {
                return Some(layout);
            }
        }
        None
    }

    /// The user data carried by one sector of this framing.
    ///
    /// For a raw sector the mode in the header decides the shape: an audio
    /// sector carries 2328 bytes of PCM, a Mode 1 sector carries 2048 bytes of
    /// user data after the sync pattern, the header and the two-byte
    /// sub-header, and a Mode 2 sector carries 2048 bytes of user data after
    /// the eight-byte sub-header, which is where a video packet header sits.
    pub fn payload(self, sector: &[u8]) -> &[u8] {
        match self {
            SectorLayout::Logical2048 => sector,
            SectorLayout::Raw2352 => {
                let Some(&mode) = sector.get(12) else {
                    return &[];
                };
                match mode {
                    0x00 => sector.get(24..24 + AUDIO_PAYLOAD).unwrap_or(&[]),
                    0x01 => sector.get(18..18 + LOGICAL_BLOCK).unwrap_or(&[]),
                    _ => sector.get(24..24 + LOGICAL_BLOCK).unwrap_or(&[]),
                }
            }
            SectorLayout::Mode2_2336 => sector.get(12..12 + LOGICAL_BLOCK).unwrap_or(&[]),
        }
    }

    /// The 2048-byte logical block of one sector, when the sector has one.
    ///
    /// A CD-DA sector carries 2328 bytes of PCM and has no 2048-byte logical
    /// block, so it yields `None` and no mountable image is produced for it.
    pub fn logical_block(self, sector: &[u8]) -> Option<&[u8]> {
        match self {
            SectorLayout::Logical2048 => sector.get(..LOGICAL_BLOCK),
            SectorLayout::Raw2352 => match sector.get(12) {
                Some(0x00) => None,
                Some(0x01) => sector.get(18..18 + LOGICAL_BLOCK),
                Some(_) => sector.get(24..24 + LOGICAL_BLOCK),
                None => None,
            },
            SectorLayout::Mode2_2336 => sector.get(12..12 + LOGICAL_BLOCK),
        }
    }

    /// Whether a sector of this framing carries CD-DA audio.
    pub fn is_audio_sector(self, sector: &[u8]) -> bool {
        match self {
            SectorLayout::Raw2352 => sector.get(12) == Some(&0x00),
            _ => false,
        }
    }

    /// The absolute sector address recorded in a raw sector header.
    ///
    /// A CD-DA sector carries its minute, second and frame in the header in
    /// binary coded decimal, so the address of an audio sector is recovered
    /// from the sector itself. A data sector carries no address in its bytes,
    /// so it yields `None` rather than a made-up address.
    pub fn sector_address(self, sector: &[u8]) -> Option<u32> {
        match self {
            SectorLayout::Raw2352 => {
                if sector.get(12) != Some(&0x00) {
                    return None;
                }
                let minute = bcd(sector.get(13)?)?;
                let second = bcd(sector.get(14)?)?;
                let frame = bcd(sector.get(15)?)?;
                Some(((minute * 60) + second) * 75 + frame)
            }
            SectorLayout::Mode2_2336 | SectorLayout::Logical2048 => None,
        }
    }
}

/// Read a number that is written in binary coded decimal.
fn bcd(byte: &u8) -> Option<u32> {
    let high = u32::from(byte >> 4);
    let low = u32::from(byte & 0x0F);
    if high > 9 || low > 9 {
        return None;
    }
    Some(high * 10 + low)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_resolves_every_framing() {
        assert_eq!(SectorLayout::detect(2048), Some(SectorLayout::Logical2048));
        assert_eq!(SectorLayout::detect(2352), Some(SectorLayout::Raw2352));
        assert_eq!(SectorLayout::detect(2336), Some(SectorLayout::Mode2_2336));
        assert_eq!(SectorLayout::detect(0), None);
        assert_eq!(
            SectorLayout::detect(2048 * 2352),
            Some(SectorLayout::Raw2352),
            "a length that fits two framings resolves as a raw sector stream"
        );
    }

    #[test]
    fn a_raw_mode_one_sector_yields_its_user_data() {
        let mut sector = vec![0u8; RAW_SECTOR];
        sector[12] = 0x01;
        for (index, byte) in sector[18..18 + LOGICAL_BLOCK].iter_mut().enumerate() {
            *byte = index as u8;
        }
        let payload = SectorLayout::Raw2352.payload(&sector);
        assert_eq!(payload.len(), LOGICAL_BLOCK);
        assert_eq!(payload[0], 0);
        assert_eq!(payload[255], 255);
        assert_eq!(
            SectorLayout::Raw2352.logical_block(&sector).map(<[u8]>::len),
            Some(LOGICAL_BLOCK)
        );
    }

    #[test]
    fn a_raw_audio_sector_carries_pcm_and_no_logical_block() {
        let mut sector = vec![0u8; RAW_SECTOR];
        sector[12] = 0x00;
        assert_eq!(SectorLayout::Raw2352.payload(&sector).len(), AUDIO_PAYLOAD);
        assert!(SectorLayout::Raw2352.logical_block(&sector).is_none());
        assert!(SectorLayout::Raw2352.is_audio_sector(&sector));
    }

    #[test]
    fn the_header_address_decodes_the_minute_second_frame() {
        let mut sector = vec![0u8; RAW_SECTOR];
        sector[12] = 0x00;
        sector[13] = 0x02;
        sector[14] = 0x03;
        sector[15] = 0x04;
        assert_eq!(SectorLayout::Raw2352.sector_address(&sector), Some((2 * 60 + 3) * 75 + 4));
        sector[12] = 0x01;
        assert_eq!(
            SectorLayout::Raw2352.sector_address(&sector),
            None,
            "a data sector carries no address of its own"
        );
    }
}
