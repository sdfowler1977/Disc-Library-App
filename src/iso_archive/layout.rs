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

/// The number of PCM audio bytes a CD-DA sector carries (all 2352 bytes,
/// with no sync pattern or sector header).
pub const AUDIO_PAYLOAD: usize = RAW_SECTOR;

/// The 12-byte Yellow Book (ECMA-130) sync pattern at the start of every raw
/// 2352-byte data sector. Red Book CD-DA audio sectors do not carry this sync
/// pattern or a 4-byte sector header.
pub const RAW_SYNC: [u8; 12] = [
    0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00,
];

impl SectorLayout {
    /// Every framing name the archive accepts, including the automatic
    /// detection name.
    pub const NAMES: &'static [&'static str] = &["auto", "logical2048", "raw2352", "mode2_2336"];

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
    /// For a raw 2352-byte sector, a Yellow Book data sector begins with the
    /// 12-byte sync pattern and a 4-byte MSF+mode header (`sector[15]`): Mode 1
    /// carries 2048 bytes of user data at offset 16 and Mode 2 Form 1 carries
    /// 2048 bytes after the 8-byte sub-header at offset 24. A Red Book CD-DA
    /// audio sector carries no sync or header at all: all 2352 bytes are PCM.
    pub fn payload(self, sector: &[u8]) -> &[u8] {
        match self {
            SectorLayout::Logical2048 => sector,
            SectorLayout::Raw2352 => {
                if sector.len() < RAW_SECTOR {
                    return &[];
                }
                if has_data_header(sector) {
                    match sector[15] {
                        0x01 => &sector[16..16 + LOGICAL_BLOCK],
                        0x02 => &sector[24..24 + LOGICAL_BLOCK],
                        _ => &sector[16..16 + LOGICAL_BLOCK],
                    }
                } else {
                    &sector[..RAW_SECTOR]
                }
            }
            SectorLayout::Mode2_2336 => sector.get(8..8 + LOGICAL_BLOCK).unwrap_or(&[]),
        }
    }

    /// The 2048-byte logical block of one sector, when the sector has one.
    ///
    /// A Red Book CD-DA audio sector carries 2352 bytes of PCM and has no
    /// 2048-byte logical block, so it yields `None` and no mountable image is
    /// produced for it.
    pub fn logical_block(self, sector: &[u8]) -> Option<&[u8]> {
        match self {
            SectorLayout::Logical2048 => sector.get(..LOGICAL_BLOCK),
            SectorLayout::Raw2352 => {
                if !has_data_header(sector) {
                    return None;
                }
                match sector[15] {
                    0x01 => sector.get(16..16 + LOGICAL_BLOCK),
                    0x02 => sector.get(24..24 + LOGICAL_BLOCK),
                    _ => None,
                }
            }
            SectorLayout::Mode2_2336 => sector.get(8..8 + LOGICAL_BLOCK),
        }
    }

    /// Whether a sector of this framing carries CD-DA audio.
    ///
    /// A raw 2352-byte sector without a Yellow Book sync pattern and valid
    /// MSF+mode header is a Red Book CD-DA audio sector.
    pub fn is_audio_sector(self, sector: &[u8]) -> bool {
        match self {
            SectorLayout::Raw2352 => sector.len() == RAW_SECTOR && !has_data_header(sector),
            _ => false,
        }
    }

    /// The absolute sector address recorded in a raw data sector header.
    ///
    /// A Yellow Book raw data sector carries its minute, second and frame in
    /// bytes 12..15 in binary coded decimal (with the mode in byte 15). A
    /// Red Book CD-DA audio sector carries no inline header, so it yields
    /// `None` rather than a made-up address.
    pub fn sector_address(self, sector: &[u8]) -> Option<u32> {
        match self {
            SectorLayout::Raw2352 => {
                if !has_data_header(sector) {
                    return None;
                }
                let minute = bcd(sector.get(12)?)?;
                let second = bcd(sector.get(13)?)?;
                let frame = bcd(sector.get(14)?)?;
                Some(((minute * 60) + second) * 75 + frame)
            }
            SectorLayout::Mode2_2336 | SectorLayout::Logical2048 => None,
        }
    }
}

/// Whether `sector` begins with a valid Yellow Book 12-byte sync pattern and
/// 4-byte BCD MSF + mode header (bytes 0..16).
fn has_data_header(sector: &[u8]) -> bool {
    if sector.len() < RAW_SECTOR || sector[..12] != RAW_SYNC {
        return false;
    }
    let Some(_) = bcd(&sector[12]) else {
        return false;
    };
    let Some(second) = bcd(&sector[13]) else {
        return false;
    };
    let Some(frame) = bcd(&sector[14]) else {
        return false;
    };
    second < 60 && frame < 75 && matches!(sector[15], 0x00 | 0x01 | 0x02)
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
        sector[..12].copy_from_slice(&RAW_SYNC);
        sector[12] = 0x00;
        sector[13] = 0x02;
        sector[14] = 0x00;
        sector[15] = 0x01;
        for (index, byte) in sector[16..16 + LOGICAL_BLOCK].iter_mut().enumerate() {
            *byte = index as u8;
        }
        let payload = SectorLayout::Raw2352.payload(&sector);
        assert_eq!(payload.len(), LOGICAL_BLOCK);
        assert_eq!(payload[0], 0);
        assert_eq!(payload[255], 255);
        assert_eq!(
            SectorLayout::Raw2352
                .logical_block(&sector)
                .map(<[u8]>::len),
            Some(LOGICAL_BLOCK)
        );
        assert!(!SectorLayout::Raw2352.is_audio_sector(&sector));
    }

    #[test]
    fn a_raw_mode_two_sector_yields_its_user_data() {
        let mut sector = vec![0u8; RAW_SECTOR];
        sector[..12].copy_from_slice(&RAW_SYNC);
        sector[12] = 0x00;
        sector[13] = 0x02;
        sector[14] = 0x16;
        sector[15] = 0x02;
        for (index, byte) in sector[24..24 + LOGICAL_BLOCK].iter_mut().enumerate() {
            *byte = (index ^ 0x5A) as u8;
        }
        let payload = SectorLayout::Raw2352.payload(&sector);
        assert_eq!(payload.len(), LOGICAL_BLOCK);
        assert_eq!(payload[0], 0x5A);
        assert_eq!(
            SectorLayout::Raw2352.logical_block(&sector),
            Some(&sector[24..24 + LOGICAL_BLOCK])
        );
        assert!(!SectorLayout::Raw2352.is_audio_sector(&sector));
    }

    #[test]
    fn a_raw_audio_sector_carries_all_2352_pcm_bytes_and_no_logical_block() {
        let mut sector = vec![0u8; RAW_SECTOR];
        // Even when byte 12 or byte 15 is non-zero PCM audio data, the absence
        // of a Yellow Book sync+header classifies it as CD-DA and preserves
        // every byte from 0..2352.
        for (index, byte) in sector.iter_mut().enumerate() {
            *byte = ((index * 37) & 0xFF) as u8;
        }
        sector[12] = 0x01;
        sector[15] = 0x01;
        assert_eq!(SectorLayout::Raw2352.payload(&sector), sector.as_slice());
        assert_eq!(SectorLayout::Raw2352.payload(&sector).len(), AUDIO_PAYLOAD);
        assert_eq!(AUDIO_PAYLOAD, RAW_SECTOR);
        assert!(SectorLayout::Raw2352.logical_block(&sector).is_none());
        assert!(SectorLayout::Raw2352.is_audio_sector(&sector));
        assert_eq!(SectorLayout::Raw2352.sector_address(&sector), None);
    }

    #[test]
    fn the_header_address_decodes_the_minute_second_frame_for_data_sectors() {
        let mut sector = vec![0u8; RAW_SECTOR];
        sector[..12].copy_from_slice(&RAW_SYNC);
        sector[12] = 0x02;
        sector[13] = 0x03;
        sector[14] = 0x04;
        sector[15] = 0x01;
        assert_eq!(
            SectorLayout::Raw2352.sector_address(&sector),
            Some((2 * 60 + 3) * 75 + 4)
        );
        // Without the Yellow Book sync pattern it is CD-DA audio with no inline MSF header.
        sector[0] = 0x12;
        assert_eq!(SectorLayout::Raw2352.sector_address(&sector), None);
    }
}
