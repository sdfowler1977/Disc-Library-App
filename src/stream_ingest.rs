//! Pure-Rust Direct Stream Capture Engine (`HLS`, `MPEG-DASH`, `RTSP`, `MPEG-TS`).
//!
//! Zero external binaries, zero `unsafe` blocks, and zero third-party downloads:
//! - **HLS (RFC 8216)**: master playlist variant selection, media playlist live/VOD
//!   segment capture, `#EXT-X-MAP` fMP4 init segments, pure-Rust FIPS-197
//!   **AES-128-CBC** decryption (`METHOD=AES-128`), `#EXT-X-DISCONTINUITY` episode
//!   auto-splitting, and immediate DRM refusal (`SAMPLE-AES` / FairPlay / Widevine).
//! - **MPEG-DASH (ISO/IEC 23009-1)**: `<MPD>` parser supporting `<SegmentTemplate>`
//!   (`$Number$`, `$Number%0Nd$`, `$Time$`, `$RepresentationID$`), `<SegmentTimeline>`
//!   with `r` repeat counts, `<SegmentList>`, `<BaseURL>`, highest-bitrate variant
//!   selection, and `<ContentProtection>` DRM detection.
//! - **RTSP (RFC 2326 / RFC 7826)**: `OPTIONS` -> `DESCRIBE` (SDP + `sprop-parameter-sets`)
//!   -> `SETUP` (interleaved RTP-over-TCP) -> `PLAY` (RFC 6184 H.264 single-NAL,
//!   STAP-A, and FU-A reassembly to Annex-B, plus RFC 2250 MPEG-TS) -> `TEARDOWN`.
//! - **Direct MPEG-TS**: 188-byte sync alignment, PAT/PMT stream discovery, transport
//!   scrambling bit (`TSC != 0`) encrypted-stream detection, and HTTP/UDP ingest.
//! - **DRM Black-Frame Guard + Episode Auto-Splitter + Shared Movies/TV Organizer**:
//!   catches DRM blackouts immediately and files finished captures into canonical
//!   `Movies/` or `TV/<Show>/Season XX/` library folders via `media_organizer`.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::media_organizer::{self, MediaKind};

pub type R<T> = Result<T, String>;

/// Supported direct network stream ingest protocols.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamProtocol {
    Hls,
    Dash,
    Rtsp,
    MpegTsHttp,
    MpegTsUdp,
}

impl StreamProtocol {
    /// Detect the stream protocol from a URL's scheme and path.
    pub fn detect(url: &str) -> R<Self> {
        let trimmed = url.trim();
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("rtsp://") || lower.starts_with("rtsps://") {
            return Ok(Self::Rtsp);
        }
        if lower.starts_with("udp://") || lower.starts_with("rtp://") {
            return Ok(Self::MpegTsUdp);
        }
        if lower.starts_with("http://") || lower.starts_with("https://") {
            let path_no_q = lower.split('?').next().unwrap_or(&lower);
            if path_no_q.ends_with(".m3u8") || path_no_q.ends_with(".m3u") {
                return Ok(Self::Hls);
            }
            if path_no_q.ends_with(".mpd") {
                return Ok(Self::Dash);
            }
            return Ok(Self::MpegTsHttp);
        }
        Err(format!(
            "Unsupported stream ingest URL (expected http/https HLS/DASH/TS, rtsp, or udp): {url}"
        ))
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Hls => "HLS (RFC 8216)",
            Self::Dash => "MPEG-DASH (ISO 23009-1)",
            Self::Rtsp => "RTSP/RTP (RFC 2326)",
            Self::MpegTsHttp => "MPEG-TS over HTTP(S)",
            Self::MpegTsUdp => "MPEG-TS over UDP",
        }
    }
}

/// Configuration controlling a direct stream capture session.
#[derive(Clone, Debug)]
pub struct StreamIngestConfig {
    /// Destination library root (`Movies/` or `TV/` created underneath when organizing).
    pub library_root: PathBuf,
    /// User-supplied or parsed title (e.g. `"Planet Earth S01E01"` or `"Cosmos (2014)"`).
    pub title: String,
    /// Optional preferred maximum video height (`None` = pick highest available quality).
    pub max_height: Option<u32>,
    /// Auto-split multi-episode streams on HLS discontinuities or black-frame boundaries.
    pub episode_auto_split: bool,
    /// Minimum accumulated episode duration before a discontinuity opens a new episode file.
    pub min_episode_secs: f64,
    /// Stop after at most this many segments (`None` = until ENDLIST or stop signal).
    pub max_segments: Option<usize>,
    /// Stop after at most this many bytes on continuous TS/RTSP streams (`None` = unlimited).
    pub max_bytes: Option<usize>,
    /// Number of parallel segment download workers for HLS/DASH segmented capture.
    /// Defaults to `4` (4x parallel segmented capture); `0` auto-scales to host concurrency
    /// and YOLO resource mode lifts any artificial upper worker cap.
    pub parallel_segments: usize,
    /// Acquire companion subtitle renditions (`#EXT-X-MEDIA:TYPE=SUBTITLES`, DASH text/WebVTT) as `.srt`.
    pub capture_subtitles: bool,
    /// Acquire companion alternate audio tracks (`#EXT-X-MEDIA:TYPE=AUDIO`, DASH audio AdaptationSets).
    pub capture_extra_audio_tracks: bool,
    /// Optional scheduled start time as Unix epoch seconds (waits cooperatively before starting).
    pub schedule_start_unix_secs: Option<u64>,
    /// Optional scheduled capture duration in seconds (cleanly stops once elapsed).
    pub schedule_duration_secs: Option<u64>,
    /// Network read/connect timeout.
    pub timeout: Duration,
    /// Optional extra HTTP headers (e.g. `Authorization`, `Referer`, `User-Agent`).
    pub headers: Vec<(String, String)>,
}

impl StreamIngestConfig {
    pub fn new(library_root: PathBuf, title: impl Into<String>) -> Self {
        Self {
            library_root,
            title: title.into(),
            max_height: None,
            episode_auto_split: true,
            min_episode_secs: 0.0,
            max_segments: None,
            max_bytes: None,
            parallel_segments: 4,
            capture_subtitles: true,
            capture_extra_audio_tracks: true,
            schedule_start_unix_secs: None,
            schedule_duration_secs: None,
            timeout: Duration::from_secs(15),
            headers: Vec::new(),
        }
    }

    /// Resolve effective concurrent segment workers (`>= 1`).
    /// Defaults to 4x parallel capture; YOLO mode lifts any artificial ceiling so
    /// caller-requested worker counts run uncapped.
    pub fn effective_parallel_workers(&self, pending_count: usize) -> usize {
        if pending_count <= 1 {
            return 1;
        }
        let yolo = crate::memory_budget::shared_policy().mode == crate::memory_budget::ResourceMode::Yolo;
        let requested = if self.parallel_segments == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .max(4)
        } else {
            self.parallel_segments
        };
        let bounded = if yolo { requested } else { requested.min(32) };
        bounded.max(1).min(pending_count)
    }
}

/// Outcome of a completed direct stream capture session.
#[derive(Clone, Debug)]
pub struct StreamIngestSummary {
    pub protocol: StreamProtocol,
    pub selected_variant: Option<String>,
    pub output_files: Vec<PathBuf>,
    pub subtitle_files: Vec<PathBuf>,
    pub extra_audio_files: Vec<PathBuf>,
    pub segments_captured: usize,
    pub parallel_workers_used: usize,
    pub bytes_written: u64,
    pub aes128_decrypted_segments: usize,
    pub episodes_split: usize,
}

// ---------------------------------------------------------------------------
// DRM Black-Frame Guard & Shared Movies/TV Organizer Routing
// ---------------------------------------------------------------------------

/// Immediately detects DRM-protected black-frame output (pitch-black video while
/// audio or stream packets keep flowing) so capture never records hours of black screen.
#[derive(Clone, Debug)]
pub struct DrmBlackFrameGuard {
    black_luma_ceiling: u8,
    trigger_frames: u32,
    consecutive_black: u32,
    tripped: bool,
}

impl DrmBlackFrameGuard {
    pub fn new(black_luma_ceiling: u8, trigger_frames: u32) -> Self {
        Self {
            black_luma_ceiling,
            trigger_frames: trigger_frames.max(1),
            consecutive_black: 0,
            tripped: false,
        }
    }

    /// Observe one sampled frame's `(mean_luma, peak_luma, audio_active)`.
    /// Returns `Err(...)` the instant sustained DRM blackout is confirmed.
    pub fn observe(&mut self, mean_luma: u8, peak_luma: u8, audio_active: bool) -> R<()> {
        let is_drm_black =
            mean_luma <= self.black_luma_ceiling && peak_luma <= self.black_luma_ceiling.saturating_add(4);
        if is_drm_black && audio_active {
            self.consecutive_black = self.consecutive_black.saturating_add(1);
            if self.consecutive_black >= self.trigger_frames {
                self.tripped = true;
                return Err(format!(
                    "DRM black-frame guard tripped: {} consecutive black video frames (mean_luma={mean_luma}) with active audio",
                    self.consecutive_black
                ));
            }
        } else if !is_drm_black {
            self.consecutive_black = 0;
        }
        Ok(())
    }

    pub fn is_tripped(&self) -> bool {
        self.tripped
    }
}

/// Plan a canonical library output path via `media_organizer::auto_tag_stem`,
/// placing movies in `<root>/Movies/<Title>/` and TV episodes in
/// `<root>/TV/<Show>/Season <NN>/<Show> - S<NN>E<EE>.<ext>`.
pub fn plan_organized_output(
    library_root: &Path,
    title: &str,
    episode_offset: usize,
    extension: &str,
) -> PathBuf {
    let ext = extension.trim_start_matches('.');
    let tags = media_organizer::auto_tag_stem(title.trim());
    let sanitize = |s: &str| -> String {
        let clean: String = s
            .chars()
            .map(|c| match c {
                '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => ' ',
                _ => c,
            })
            .collect();
        clean.split_whitespace().collect::<Vec<_>>().join(" ")
    };

    let base_title = tags
        .title
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(title);
    if tags.kind == MediaKind::Series || episode_offset > 0 {
        let show = sanitize(base_title);
        let show = if show.is_empty() { "Stream Capture".to_owned() } else { show };
        let season = tags.season.unwrap_or(1);
        let ep = tags.episode.unwrap_or(1).saturating_add(episode_offset as u32);
        library_root
            .join("TV")
            .join(&show)
            .join(format!("Season {season:02}"))
            .join(format!("{show} - S{season:02}E{ep:02}.{ext}"))
    } else {
        let name = sanitize(base_title);
        let name = if name.is_empty() { "Stream Capture".to_owned() } else { name };
        let folder = match tags.year {
            Some(y) => format!("{name} ({y})"),
            None => name.clone(),
        };
        library_root
            .join("Movies")
            .join(&folder)
            .join(format!("{folder}.{ext}"))
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS-197 AES-128-CBC Decryptor (for HLS `METHOD=AES-128`)
// ---------------------------------------------------------------------------

const AES_SBOX: [u8; 256] = [
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16,
];

const AES_INV_SBOX: [u8; 256] = [
    0x52,0x09,0x6a,0xd5,0x30,0x36,0xa5,0x38,0xbf,0x40,0xa3,0x9e,0x81,0xf3,0xd7,0xfb,
    0x7c,0xe3,0x39,0x82,0x9b,0x2f,0xff,0x87,0x34,0x8e,0x43,0x44,0xc4,0xde,0xe9,0xcb,
    0x54,0x7b,0x94,0x32,0xa6,0xc2,0x23,0x3d,0xee,0x4c,0x95,0x0b,0x42,0xfa,0xc3,0x4e,
    0x08,0x2e,0xa1,0x66,0x28,0xd9,0x24,0xb2,0x76,0x5b,0xa2,0x49,0x6d,0x8b,0xd1,0x25,
    0x72,0xf8,0xf6,0x64,0x86,0x68,0x98,0x16,0xd4,0xa4,0x5c,0xcc,0x5d,0x65,0xb6,0x92,
    0x6c,0x70,0x48,0x50,0xfd,0xed,0xb9,0xda,0x5e,0x15,0x46,0x57,0xa7,0x8d,0x9d,0x84,
    0x90,0xd8,0xab,0x00,0x8c,0xbc,0xd3,0x0a,0xf7,0xe4,0x58,0x05,0xb8,0xb3,0x45,0x06,
    0xd0,0x2c,0x1e,0x8f,0xca,0x3f,0x0f,0x02,0xc1,0xaf,0xbd,0x03,0x01,0x13,0x8a,0x6b,
    0x3a,0x91,0x11,0x41,0x4f,0x67,0xdc,0xea,0x97,0xf2,0xcf,0xce,0xf0,0xb4,0xe6,0x73,
    0x96,0xac,0x74,0x22,0xe7,0xad,0x35,0x85,0xe2,0xf9,0x37,0xe8,0x1c,0x75,0xdf,0x6e,
    0x47,0xf1,0x1a,0x71,0x1d,0x29,0xc5,0x89,0x6f,0xb7,0x62,0x0e,0xaa,0x18,0xbe,0x1b,
    0xfc,0x56,0x3e,0x4b,0xc6,0xd2,0x79,0x20,0x9a,0xdb,0xc0,0xfe,0x78,0xcd,0x5a,0xf4,
    0x1f,0xdd,0xa8,0x33,0x88,0x07,0xc7,0x31,0xb1,0x12,0x10,0x59,0x27,0x80,0xec,0x5f,
    0x60,0x51,0x7f,0xa9,0x19,0xb5,0x4a,0x0d,0x2d,0xe5,0x7a,0x9f,0x93,0xc9,0x9c,0xef,
    0xa0,0xe0,0x3b,0x4d,0xae,0x2a,0xf5,0xb0,0xc8,0xeb,0xbb,0x3c,0x83,0x53,0x99,0x61,
    0x17,0x2b,0x04,0x7e,0xba,0x77,0xd6,0x26,0xe1,0x69,0x14,0x63,0x55,0x21,0x0c,0x7d,
];

fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        if (b & 1) != 0 {
            p ^= a;
        }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 {
            a ^= 0x1b;
        }
        b >>= 1;
    }
    p
}

fn aes128_expand_key(key: &[u8; 16]) -> [[u8; 16]; 11] {
    const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];
    let mut w = [[0u8; 4]; 44];
    for i in 0..4 {
        w[i].copy_from_slice(&key[i * 4..(i + 1) * 4]);
    }
    for i in 4..44 {
        let mut temp = w[i - 1];
        if i % 4 == 0 {
            temp = [
                AES_SBOX[temp[1] as usize] ^ RCON[i / 4 - 1],
                AES_SBOX[temp[2] as usize],
                AES_SBOX[temp[3] as usize],
                AES_SBOX[temp[0] as usize],
            ];
        }
        for b in 0..4 {
            w[i][b] = w[i - 4][b] ^ temp[b];
        }
    }
    let mut rk = [[0u8; 16]; 11];
    for r in 0..11 {
        for c in 0..4 {
            rk[r][c * 4..(c + 1) * 4].copy_from_slice(&w[r * 4 + c]);
        }
    }
    rk
}

fn aes128_decrypt_block(block: &[u8; 16], rk: &[[u8; 16]; 11]) -> [u8; 16] {
    let mut s = *block;
    for i in 0..16 {
        s[i] ^= rk[10][i];
    }
    for round in (1..10).rev() {
        // InvShiftRows
        let t1 = s[13]; s[13] = s[9]; s[9] = s[5]; s[5] = s[1]; s[1] = t1;
        s.swap(2, 10); s.swap(6, 14);
        let t3 = s[3]; s[3] = s[7]; s[7] = s[11]; s[11] = s[15]; s[15] = t3;
        // InvSubBytes + AddRoundKey
        for i in 0..16 {
            s[i] = AES_INV_SBOX[s[i] as usize] ^ rk[round][i];
        }
        // InvMixColumns
        for c in 0..4 {
            let idx = c * 4;
            let (a0, a1, a2, a3) = (s[idx], s[idx + 1], s[idx + 2], s[idx + 3]);
            s[idx] = gf_mul(a0, 0x0e) ^ gf_mul(a1, 0x0b) ^ gf_mul(a2, 0x0d) ^ gf_mul(a3, 0x09);
            s[idx + 1] = gf_mul(a0, 0x09) ^ gf_mul(a1, 0x0e) ^ gf_mul(a2, 0x0b) ^ gf_mul(a3, 0x0d);
            s[idx + 2] = gf_mul(a0, 0x0d) ^ gf_mul(a1, 0x09) ^ gf_mul(a2, 0x0e) ^ gf_mul(a3, 0x0b);
            s[idx + 3] = gf_mul(a0, 0x0b) ^ gf_mul(a1, 0x0d) ^ gf_mul(a2, 0x09) ^ gf_mul(a3, 0x0e);
        }
    }
    let t1 = s[13]; s[13] = s[9]; s[9] = s[5]; s[5] = s[1]; s[1] = t1;
    s.swap(2, 10); s.swap(6, 14);
    let t3 = s[3]; s[3] = s[7]; s[7] = s[11]; s[11] = s[15]; s[15] = t3;
    for i in 0..16 {
        s[i] = AES_INV_SBOX[s[i] as usize] ^ rk[0][i];
    }
    s
}

#[cfg(test)]
fn aes128_encrypt_block(block: &[u8; 16], rk: &[[u8; 16]; 11]) -> [u8; 16] {
    let mut s = *block;
    for i in 0..16 {
        s[i] ^= rk[0][i];
    }
    for round in 1..10 {
        for b in &mut s {
            *b = AES_SBOX[*b as usize];
        }
        let t1 = s[1]; s[1] = s[5]; s[5] = s[9]; s[9] = s[13]; s[13] = t1;
        s.swap(2, 10); s.swap(6, 14);
        let t3 = s[15]; s[15] = s[11]; s[11] = s[7]; s[7] = s[3]; s[3] = t3;
        for c in 0..4 {
            let idx = c * 4;
            let (a0, a1, a2, a3) = (s[idx], s[idx + 1], s[idx + 2], s[idx + 3]);
            s[idx] = gf_mul(a0, 2) ^ gf_mul(a1, 3) ^ a2 ^ a3;
            s[idx + 1] = a0 ^ gf_mul(a1, 2) ^ gf_mul(a2, 3) ^ a3;
            s[idx + 2] = a0 ^ a1 ^ gf_mul(a2, 2) ^ gf_mul(a3, 3);
            s[idx + 3] = gf_mul(a0, 3) ^ a1 ^ a2 ^ gf_mul(a3, 2);
        }
        for i in 0..16 {
            s[i] ^= rk[round][i];
        }
    }
    for b in &mut s {
        *b = AES_SBOX[*b as usize];
    }
    let t1 = s[1]; s[1] = s[5]; s[5] = s[9]; s[9] = s[13]; s[13] = t1;
    s.swap(2, 10); s.swap(6, 14);
    let t3 = s[15]; s[15] = s[11]; s[11] = s[7]; s[7] = s[3]; s[3] = t3;
    for i in 0..16 {
        s[i] ^= rk[10][i];
    }
    s
}

/// Decrypt an AES-128-CBC + PKCS#7 padded HLS media segment.
pub fn aes128_cbc_decrypt(ciphertext: &[u8], key: &[u8; 16], iv: &[u8; 16]) -> R<Vec<u8>> {
    if ciphertext.is_empty() || ciphertext.len() % 16 != 0 {
        return Err(format!(
            "AES-128-CBC ciphertext length {} is not a non-zero multiple of 16",
            ciphertext.len()
        ));
    }
    let rk = aes128_expand_key(key);
    let mut out = Vec::with_capacity(ciphertext.len());
    let mut prev = *iv;
    for chunk in ciphertext.chunks_exact(16) {
        let blk: [u8; 16] = chunk.try_into().unwrap();
        let dec = aes128_decrypt_block(&blk, &rk);
        for i in 0..16 {
            out.push(dec[i] ^ prev[i]);
        }
        prev = blk;
    }
    // Strip PKCS#7 padding if valid (1..=16 trailing identical pad bytes).
    if let Some(&pad) = out.last() {
        let pad_len = pad as usize;
        if (1..=16).contains(&pad_len)
            && out.len() >= pad_len
            && out[out.len() - pad_len..].iter().all(|&b| b == pad)
        {
            out.truncate(out.len() - pad_len);
        }
    }
    Ok(out)
}

#[cfg(test)]
pub fn aes128_cbc_encrypt(plaintext: &[u8], key: &[u8; 16], iv: &[u8; 16]) -> Vec<u8> {
    let rk = aes128_expand_key(key);
    let pad = 16 - (plaintext.len() % 16);
    let mut padded = Vec::with_capacity(plaintext.len() + pad);
    padded.extend_from_slice(plaintext);
    padded.resize(plaintext.len() + pad, pad as u8);
    let mut out = Vec::with_capacity(padded.len());
    let mut prev = *iv;
    for chunk in padded.chunks_exact(16) {
        let mut xored = [0u8; 16];
        for i in 0..16 {
            xored[i] = chunk[i] ^ prev[i];
        }
        let enc = aes128_encrypt_block(&xored, &rk);
        out.extend_from_slice(&enc);
        prev = enc;
    }
    out
}

// ---------------------------------------------------------------------------
// Pure-Rust HTTP/HTTPS Client & Relative URL Resolver
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedUrl {
    pub scheme: String,
    pub host: String,
    pub port: u16,
    pub path: String,
}

impl ParsedUrl {
    pub fn parse(url: &str) -> R<Self> {
        let trimmed = url.trim();
        let (scheme, rest) = trimmed
            .split_once("://")
            .ok_or_else(|| format!("URL missing scheme: {url}"))?;
        let scheme = scheme.to_ascii_lowercase();
        let default_port = match scheme.as_str() {
            "http" => 80,
            "https" => 443,
            "rtsp" => 554,
            "rtsps" => 322,
            "udp" | "rtp" => 1234,
            _ => return Err(format!("Unsupported URL scheme: {scheme}")),
        };
        let (authority, path) = match rest.find('/') {
            Some(i) => (&rest[..i], rest[i..].to_owned()),
            None => (rest, "/".to_owned()),
        };
        if authority.is_empty() {
            return Err(format!("URL missing host: {url}"));
        }
        let (host, port) = if let Some(inner) = authority.strip_prefix('[') {
            let end = inner.find(']').ok_or("Unterminated IPv6 literal in URL")?;
            let h = format!("[{}]", &inner[..end]);
            let p = match inner[end + 1..].strip_prefix(':') {
                Some(ps) => ps.parse::<u16>().map_err(|_| format!("Bad port: {ps}"))?,
                None => default_port,
            };
            (h, p)
        } else if let Some((h, ps)) = authority.rsplit_once(':') {
            let p = ps.parse::<u16>().map_err(|_| format!("Bad port: {ps}"))?;
            (h.to_owned(), p)
        } else {
            (authority.to_owned(), default_port)
        };
        Ok(Self {
            scheme,
            host,
            port,
            path,
        })
    }

    pub fn origin(&self) -> String {
        let is_default = (self.scheme == "http" && self.port == 80)
            || (self.scheme == "https" && self.port == 443)
            || (self.scheme == "rtsp" && self.port == 554);
        if is_default {
            format!("{}://{}", self.scheme, self.host)
        } else {
            format!("{}://{}:{}", self.scheme, self.host, self.port)
        }
    }
}

/// Resolve a relative playlist/manifest segment URI against `base_url`.
pub fn resolve_url(base_url: &str, relative: &str) -> R<String> {
    let rel = relative.trim();
    if rel.starts_with("http://") || rel.starts_with("https://") || rel.starts_with("rtsp://") {
        return Ok(rel.to_owned());
    }
    let base = ParsedUrl::parse(base_url)?;
    if rel.starts_with("//") {
        return Ok(format!("{}:{rel}", base.scheme));
    }
    if rel.starts_with('/') {
        return Ok(format!("{}{rel}", base.origin()));
    }
    let path_no_q = base.path.split('?').next().unwrap_or("/");
    let dir = match path_no_q.rfind('/') {
        Some(idx) => &path_no_q[..=idx],
        None => "/",
    };
    Ok(format!("{}{dir}{rel}", base.origin()))
}

fn fetch_http_plain(
    parsed: &ParsedUrl,
    headers: &[(String, String)],
    timeout: Duration,
    max_bytes: usize,
) -> R<(u16, Vec<(String, String)>, Vec<u8>)> {
    let clean_host = parsed.host.trim_start_matches('[').trim_end_matches(']');
    let addr = (clean_host, parsed.port)
        .to_socket_addrs()
        .map_err(|e| format!("Resolve {}:{}: {e}", parsed.host, parsed.port))?
        .next()
        .ok_or_else(|| format!("Host {} resolved to no addresses", parsed.host))?;
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| format!("Connect {}:{}: {e}", parsed.host, parsed.port))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let mut req = format!(
        "GET {} HTTP/1.1\r\nHost: {}:{}\r\nUser-Agent: DiscLibraryStreamIngest/1.0\r\nConnection: close\r\n",
        parsed.path, parsed.host, parsed.port
    );
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("HTTP write failed: {e}"))?;

    let mut raw = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if raw.len() + n > max_bytes.saturating_add(65_536) {
                    return Err("HTTP response exceeded size limit".into());
                }
                raw.extend_from_slice(&buf[..n]);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock || e.kind() == std::io::ErrorKind::TimedOut => {
                break;
            }
            Err(e) => return Err(format!("HTTP read failed: {e}")),
        }
    }
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or("Malformed HTTP response (missing header terminator)")?;
    let hdr_text = String::from_utf8_lossy(&raw[..sep]);
    let mut lines = hdr_text.lines();
    let status_line = lines.next().ok_or("Empty HTTP status line")?;
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("Invalid HTTP status line: {status_line}"))?;
    let mut resp_headers = Vec::new();
    let mut chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_owned();
            let val = v.trim().to_owned();
            if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
            resp_headers.push((key, val));
        }
    }
    let body_raw = &raw[sep + 4..];
    let body = if chunked {
        decode_http_chunked(body_raw)?
    } else {
        body_raw.to_vec()
    };
    Ok((code, resp_headers, body))
}

fn decode_http_chunked(raw: &[u8]) -> R<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < raw.len() {
        let Some(rel_end) = raw[i..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_line = std::str::from_utf8(&raw[i..i + rel_end])
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_line, 16)
            .map_err(|_| format!("Invalid HTTP chunk size: {size_line:?}"))?;
        i += rel_end + 2;
        if size == 0 {
            break;
        }
        let end = i.saturating_add(size).min(raw.len());
        out.extend_from_slice(&raw[i..end]);
        i = end;
        if raw.get(i..i + 2) == Some(b"\r\n") {
            i += 2;
        }
    }
    Ok(out)
}

/// Fetch `url` over HTTP or OS-native verified HTTPS (following up to 5 redirects).
pub fn fetch_url(url: &str, headers: &[(String, String)], timeout: Duration) -> R<Vec<u8>> {
    let mut current = url.to_owned();
    for _hop in 0..6 {
        let parsed = ParsedUrl::parse(&current)?;
        let (code, resp_headers, body) = if parsed.scheme == "https" {
            let hdr_refs: Vec<(&str, &str)> = headers
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .collect();
            let reply = disc_os_ffi::tls_http::send(&disc_os_ffi::tls_http::Request {
                verb: "GET",
                host: &parsed.host,
                port: parsed.port,
                path: &parsed.path,
                headers: &hdr_refs,
                body: &[],
                connect_timeout: timeout,
                timeout,
                max_reply: 64 * 1024 * 1024,
            })?;
            (reply.code, reply.headers, reply.body)
        } else {
            fetch_http_plain(&parsed, headers, timeout, 64 * 1024 * 1024)?
        };
        if matches!(code, 301 | 302 | 303 | 307 | 308) {
            if let Some((_, loc)) = resp_headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("location"))
            {
                current = resolve_url(&current, loc)?;
                continue;
            }
        }
        if !(200..300).contains(&code) {
            return Err(format!("HTTP {code} fetching {current}"));
        }
        return Ok(body);
    }
    Err(format!("Too many HTTP redirects for {url}"))
}

// ---------------------------------------------------------------------------
// HLS (RFC 8216) Parser & Ingest Engine
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HlsVariant {
    pub bandwidth: u64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub codecs: Option<String>,
    pub uri: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HlsKeyMethod {
    None,
    Aes128 { uri: String, iv: Option<[u8; 16]> },
    DrmUnsupported(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct HlsSegment {
    pub sequence: u64,
    pub duration_secs: f64,
    pub uri: String,
    pub map_uri: Option<String>,
    pub key: HlsKeyMethod,
    pub discontinuity_before: bool,
}

/// HLS `#EXT-X-MEDIA` rendition (alternate audio track or subtitle playlist).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HlsMediaRendition {
    pub media_type: String,
    pub group_id: String,
    pub name: String,
    pub language: Option<String>,
    pub uri: String,
}

#[derive(Clone, Debug)]
pub enum HlsPlaylist {
    Master {
        variants: Vec<HlsVariant>,
        renditions: Vec<HlsMediaRendition>,
    },
    Media {
        target_duration: f64,
        media_sequence: u64,
        endlist: bool,
        segments: Vec<HlsSegment>,
    },
}

/// Fetch a slice of segment URIs concurrently across `workers` threads while
/// returning results in exact original index order.
fn fetch_urls_parallel(
    uris: &[String],
    headers: &[(String, String)],
    timeout: Duration,
    workers: usize,
    stop: &AtomicBool,
    deadline: Option<Instant>,
) -> (Vec<Option<R<Vec<u8>>>>, usize) {
    let n = uris.len();
    if n == 0 {
        return (Vec::new(), 1);
    }
    let eff_workers = workers.max(1).min(n);
    if eff_workers == 1 {
        let mut out = Vec::with_capacity(n);
        for u in uris {
            if stop.load(Ordering::Relaxed)
                || deadline.is_some_and(|d| Instant::now() >= d)
            {
                out.push(None);
                continue;
            }
            out.push(Some(fetch_url(u, headers, timeout)));
        }
        return (out, 1);
    }
    let next = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<R<Vec<u8>>>>> = (0..n).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..eff_workers {
            let next_ref = &next;
            let res_ref = &results;
            scope.spawn(move || loop {
                if stop.load(Ordering::Relaxed)
                    || deadline.is_some_and(|d| Instant::now() >= d)
                {
                    break;
                }
                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= n {
                    break;
                }
                let fetched = fetch_url(&uris[idx], headers, timeout);
                if let Ok(mut slot) = res_ref[idx].lock() {
                    *slot = Some(fetched);
                }
            });
        }
    });
    let ordered = results
        .into_iter()
        .map(|m| m.into_inner().ok().flatten())
        .collect();
    (ordered, eff_workers)
}

/// Convert raw WebVTT (or plain SRT) text into normalized numbered SRT cues.
pub fn webvtt_to_srt(raw: &str) -> String {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let mut cues: Vec<(String, String)> = Vec::new();
    let lines: Vec<&str> = normalized.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i].trim();
        if line.contains("-->") {
            let timing = line.replace('.', ",");
            let timing_clean = timing
                .split_whitespace()
                .take(3)
                .collect::<Vec<_>>()
                .join(" ");
            i += 1;
            let mut body = Vec::new();
            while i < lines.len() && !lines[i].trim().is_empty() {
                body.push(lines[i].trim());
                i += 1;
            }
            if !body.is_empty() {
                cues.push((timing_clean, body.join("\n")));
            }
        } else {
            i += 1;
        }
    }
    let mut out = String::new();
    for (idx, (timing, text)) in cues.into_iter().enumerate() {
        out.push_str(&format!("{}\n{timing}\n{text}\n\n", idx + 1));
    }
    out
}

fn sanitize_lang_tag(lang: Option<&str>, fallback: &str) -> String {
    let raw = lang.unwrap_or(fallback).trim();
    let clean: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    if clean.is_empty() {
        fallback.to_owned()
    } else {
        clean.to_ascii_lowercase()
    }
}

fn companion_path(primary: &Path, lang: &str, ext: &str) -> PathBuf {
    let stem = primary
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("capture");
    let parent = primary.parent().unwrap_or_else(|| Path::new("."));
    parent.join(format!("{stem}.{lang}.{ext}"))
}

fn parse_attr_list(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i] == b',' || bytes[i].is_ascii_whitespace()) {
            i += 1;
        }
        let k_start = i;
        while i < bytes.len() && bytes[i] != b'=' {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let key = raw[k_start..i].trim().to_ascii_uppercase();
        i += 1; // skip '='
        let val = if i < bytes.len() && bytes[i] == b'"' {
            i += 1;
            let v_start = i;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            let s = raw[v_start..i].to_owned();
            if i < bytes.len() {
                i += 1;
            }
            s
        } else {
            let v_start = i;
            while i < bytes.len() && bytes[i] != b',' {
                i += 1;
            }
            raw[v_start..i].trim().to_owned()
        };
        out.push((key, val));
    }
    out
}

fn parse_hex_iv(raw: &str) -> Option<[u8; 16]> {
    let hex = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or(raw.trim());
    if hex.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

/// Parse an HLS `.m3u8` master or media playlist into structured variants or segments.
pub fn parse_hls_playlist(text: &str, base_url: &str) -> R<HlsPlaylist> {
    if text.contains("#EXT-X-STREAM-INF:") {
        let mut variants = Vec::new();
        let mut renditions = Vec::new();
        let mut pending: Option<(u64, Option<u32>, Option<u32>, Option<String>)> = None;
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            if let Some(rest) = line.strip_prefix("#EXT-X-MEDIA:") {
                let attrs = parse_attr_list(rest);
                let media_type = attrs
                    .iter()
                    .find(|(k, _)| k == "TYPE")
                    .map(|(_, v)| v.to_ascii_uppercase())
                    .unwrap_or_default();
                if let Some((_, raw_uri)) = attrs.iter().find(|(k, _)| k == "URI") {
                    if !raw_uri.trim().is_empty()
                        && matches!(media_type.as_str(), "AUDIO" | "SUBTITLES")
                    {
                        let group_id = attrs
                            .iter()
                            .find(|(k, _)| k == "GROUP-ID")
                            .map(|(_, v)| v.clone())
                            .unwrap_or_default();
                        let name = attrs
                            .iter()
                            .find(|(k, _)| k == "NAME")
                            .map(|(_, v)| v.clone())
                            .unwrap_or_else(|| media_type.to_ascii_lowercase());
                        let language = attrs
                            .iter()
                            .find(|(k, _)| k == "LANGUAGE")
                            .map(|(_, v)| v.clone());
                        renditions.push(HlsMediaRendition {
                            media_type,
                            group_id,
                            name,
                            language,
                            uri: resolve_url(base_url, raw_uri)?,
                        });
                    }
                }
            } else if let Some(rest) = line.strip_prefix("#EXT-X-STREAM-INF:") {
                let attrs = parse_attr_list(rest);
                let mut bw = 0u64;
                let mut w = None;
                let mut h = None;
                let mut codecs = None;
                for (k, v) in attrs {
                    match k.as_str() {
                        "BANDWIDTH" => bw = v.parse().unwrap_or(0),
                        "RESOLUTION" => {
                            if let Some((ws, hs)) = v.split_once('x').or_else(|| v.split_once('X')) {
                                w = ws.parse().ok();
                                h = hs.parse().ok();
                            }
                        }
                        "CODECS" => codecs = Some(v),
                        _ => {}
                    }
                }
                pending = Some((bw, w, h, codecs));
            } else if !line.starts_with('#') {
                if let Some((bandwidth, width, height, codecs)) = pending.take() {
                    variants.push(HlsVariant {
                        bandwidth,
                        width,
                        height,
                        codecs,
                        uri: resolve_url(base_url, line)?,
                    });
                }
            }
        }
        return Ok(HlsPlaylist::Master {
            variants,
            renditions,
        });
    }

    let mut target_duration = 6.0f64;
    let mut media_sequence = 0u64;
    let mut endlist = false;
    let mut segments = Vec::new();
    let mut current_key = HlsKeyMethod::None;
    let mut current_map: Option<String> = None;
    let mut pending_dur: Option<f64> = None;
    let mut pending_disc = false;
    let mut seq = 0u64;

    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if let Some(v) = line.strip_prefix("#EXT-X-TARGETDURATION:") {
            target_duration = v.parse().unwrap_or(6.0);
        } else if let Some(v) = line.strip_prefix("#EXT-X-MEDIA-SEQUENCE:") {
            media_sequence = v.parse().unwrap_or(0);
            seq = media_sequence;
        } else if line == "#EXT-X-ENDLIST" {
            endlist = true;
        } else if line == "#EXT-X-DISCONTINUITY" {
            pending_disc = true;
        } else if let Some(rest) = line.strip_prefix("#EXT-X-MAP:") {
            let attrs = parse_attr_list(rest);
            if let Some((_, u)) = attrs.iter().find(|(k, _)| k == "URI") {
                current_map = Some(resolve_url(base_url, u)?);
            }
        } else if let Some(rest) = line.strip_prefix("#EXT-X-KEY:") {
            let attrs = parse_attr_list(rest);
            let method = attrs
                .iter()
                .find(|(k, _)| k == "METHOD")
                .map(|(_, v)| v.to_ascii_uppercase())
                .unwrap_or_else(|| "NONE".into());
            let keyformat = attrs
                .iter()
                .find(|(k, _)| k == "KEYFORMAT")
                .map(|(_, v)| v.to_ascii_lowercase())
                .unwrap_or_default();
            if method == "NONE" {
                current_key = HlsKeyMethod::None;
            } else if method == "AES-128" && (keyformat.is_empty() || keyformat == "identity") {
                let uri = attrs
                    .iter()
                    .find(|(k, _)| k == "URI")
                    .ok_or("HLS AES-128 key missing URI")?
                    .1
                    .clone();
                let iv = attrs
                    .iter()
                    .find(|(k, _)| k == "IV")
                    .and_then(|(_, v)| parse_hex_iv(v));
                current_key = HlsKeyMethod::Aes128 {
                    uri: resolve_url(base_url, &uri)?,
                    iv,
                };
            } else {
                current_key = HlsKeyMethod::DrmUnsupported(format!(
                    "DRM-encrypted HLS stream (METHOD={method}, KEYFORMAT={keyformat})"
                ));
            }
        } else if let Some(rest) = line.strip_prefix("#EXTINF:") {
            let dur_str = rest.split(',').next().unwrap_or("0").trim();
            pending_dur = dur_str.parse::<f64>().ok();
        } else if !line.starts_with('#') {
            if let Some(duration_secs) = pending_dur.take() {
                segments.push(HlsSegment {
                    sequence: seq,
                    duration_secs,
                    uri: resolve_url(base_url, line)?,
                    map_uri: current_map.clone(),
                    key: current_key.clone(),
                    discontinuity_before: pending_disc,
                });
                pending_disc = false;
                seq = seq.saturating_add(1);
            }
        }
    }

    Ok(HlsPlaylist::Media {
        target_duration,
        media_sequence,
        endlist,
        segments,
    })
}

fn select_hls_variant(variants: &[HlsVariant], max_height: Option<u32>) -> Option<&HlsVariant> {
    let eligible: Vec<&HlsVariant> = variants
        .iter()
        .filter(|v| match (max_height, v.height) {
            (Some(cap), Some(h)) => h <= cap,
            _ => true,
        })
        .collect();
    let pool = if eligible.is_empty() {
        variants.iter().collect::<Vec<_>>()
    } else {
        eligible
    };
    pool.into_iter()
        .max_by_key(|v| (v.height.unwrap_or(0), v.bandwidth))
}

fn ingest_hls(
    url: &str,
    config: &StreamIngestConfig,
    stop: &AtomicBool,
    deadline: Option<Instant>,
) -> R<StreamIngestSummary> {
    let first_bytes = fetch_url(url, &config.headers, config.timeout)?;
    let first_text = String::from_utf8_lossy(&first_bytes).into_owned();
    let (media_url, selected_variant, renditions) = match parse_hls_playlist(&first_text, url)? {
        HlsPlaylist::Master {
            variants,
            renditions,
        } => {
            let chosen = select_hls_variant(&variants, config.max_height)
                .ok_or("HLS master playlist contains no playable variants")?;
            let label = match (chosen.width, chosen.height) {
                (Some(w), Some(h)) => format!("{w}x{h} @ {} kbps", chosen.bandwidth / 1000),
                _ => format!("{} kbps", chosen.bandwidth / 1000),
            };
            (chosen.uri.clone(), Some(label), renditions)
        }
        HlsPlaylist::Media { .. } => (url.to_owned(), None, Vec::new()),
    };

    let mut seen_seq = HashSet::<u64>::new();
    let mut cached_key: Option<(String, [u8; 16])> = None;
    let mut output_files: Vec<PathBuf> = Vec::new();
    let mut subtitle_files: Vec<PathBuf> = Vec::new();
    let mut extra_audio_files: Vec<PathBuf> = Vec::new();
    let mut current_file: Option<File> = None;
    let mut written_init_for_file: Option<String> = None;
    let mut episode_index = 0usize;
    let mut episode_secs = 0.0f64;
    let mut segments_captured = 0usize;
    let mut parallel_workers_used = 1usize;
    let mut bytes_written = 0u64;
    let mut aes128_decrypted_segments = 0usize;
    let mut is_fmp4 = false;

    loop {
        if stop.load(Ordering::Relaxed) || deadline.is_some_and(|d| Instant::now() >= d) {
            break;
        }
        let m_bytes = if media_url == url && segments_captured == 0 {
            first_bytes.clone()
        } else {
            fetch_url(&media_url, &config.headers, config.timeout)?
        };
        let m_text = String::from_utf8_lossy(&m_bytes);
        let HlsPlaylist::Media {
            target_duration,
            endlist,
            segments,
            ..
        } = parse_hls_playlist(&m_text, &media_url)?
        else {
            return Err("Expected HLS media playlist after resolving variant".into());
        };

        // Select unseen segments up to max_segments and validate DRM upfront before parallel fetch.
        let mut batch: Vec<HlsSegment> = Vec::new();
        for seg in segments {
            if config
                .max_segments
                .is_some_and(|m| segments_captured + batch.len() >= m)
            {
                break;
            }
            if !seen_seq.insert(seg.sequence) {
                continue;
            }
            if let HlsKeyMethod::DrmUnsupported(reason) = &seg.key {
                return Err(reason.clone());
            }
            batch.push(seg);
        }

        let batch_uris: Vec<String> = batch.iter().map(|s| s.uri.clone()).collect();
        let workers = config.effective_parallel_workers(batch_uris.len());
        let (fetched_batch, used_workers) = fetch_urls_parallel(
            &batch_uris,
            &config.headers,
            config.timeout,
            workers,
            stop,
            deadline,
        );
        parallel_workers_used = parallel_workers_used.max(used_workers);

        let mut added_this_poll = 0usize;
        for (seg, maybe_raw) in batch.into_iter().zip(fetched_batch.into_iter()) {
            let Some(raw_res) = maybe_raw else {
                break;
            };
            let raw_seg = raw_res?;
            if seg.map_uri.is_some() {
                is_fmp4 = true;
            }
            let ext = if is_fmp4 { "mp4" } else { "ts" };
            // Episode auto-split on `#EXT-X-DISCONTINUITY` once current episode meets minimum duration.
            if config.episode_auto_split
                && seg.discontinuity_before
                && current_file.is_some()
                && episode_secs >= config.min_episode_secs
            {
                current_file = None;
                written_init_for_file = None;
                episode_index += 1;
                episode_secs = 0.0;
            }
            if current_file.is_none() {
                let path = plan_organized_output(
                    &config.library_root,
                    &config.title,
                    episode_index,
                    ext,
                );
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("Create output folder {}: {e}", parent.display()))?;
                }
                let f = File::create(&path)
                    .map_err(|e| format!("Create {}: {e}", path.display()))?;
                output_files.push(path);
                current_file = Some(f);
            }
            let out_f = current_file.as_mut().unwrap();

            if let Some(ref map_u) = seg.map_uri {
                if written_init_for_file.as_deref() != Some(map_u.as_str()) {
                    let init_bytes = fetch_url(map_u, &config.headers, config.timeout)?;
                    out_f
                        .write_all(&init_bytes)
                        .map_err(|e| format!("Write HLS init segment: {e}"))?;
                    bytes_written += init_bytes.len() as u64;
                    written_init_for_file = Some(map_u.clone());
                }
            }

            let plain_seg = match &seg.key {
                HlsKeyMethod::None => raw_seg,
                HlsKeyMethod::Aes128 { uri, iv } => {
                    let key_bytes = match &cached_key {
                        Some((u, k)) if u == uri => *k,
                        _ => {
                            let fetched = fetch_url(uri, &config.headers, config.timeout)?;
                            if fetched.len() != 16 {
                                return Err(format!(
                                    "HLS AES-128 key must be 16 bytes, got {}",
                                    fetched.len()
                                ));
                            }
                            let k: [u8; 16] = fetched.try_into().unwrap();
                            cached_key = Some((uri.clone(), k));
                            k
                        }
                    };
                    let eff_iv = iv.unwrap_or_else(|| {
                        let mut b = [0u8; 16];
                        b[8..16].copy_from_slice(&seg.sequence.to_be_bytes());
                        b
                    });
                    aes128_decrypted_segments += 1;
                    aes128_cbc_decrypt(&raw_seg, &key_bytes, &eff_iv)?
                }
                HlsKeyMethod::DrmUnsupported(reason) => return Err(reason.clone()),
            };

            if !is_fmp4 {
                check_mpegts_scrambling(&plain_seg)?;
            }
            out_f
                .write_all(&plain_seg)
                .map_err(|e| format!("Write HLS segment: {e}"))?;
            bytes_written += plain_seg.len() as u64;
            segments_captured += 1;
            episode_secs += seg.duration_secs.max(0.0);
            added_this_poll += 1;
        }

        if endlist
            || config.max_segments.is_some_and(|m| segments_captured >= m)
            || deadline.is_some_and(|d| Instant::now() >= d)
        {
            break;
        }
        if added_this_poll == 0 {
            let sleep_ms = ((target_duration * 500.0) as u64).clamp(250, 3_000);
            std::thread::sleep(Duration::from_millis(sleep_ms));
        }
    }

    // Acquire companion HLS subtitle & alternate audio renditions when declared in master playlist.
    if let Some(primary) = output_files.first().cloned() {
        for (idx, rend) in renditions.iter().enumerate() {
            if stop.load(Ordering::Relaxed) || deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            if rend.media_type == "SUBTITLES" && config.capture_subtitles {
                if let Ok(sub_pl_bytes) = fetch_url(&rend.uri, &config.headers, config.timeout) {
                    let sub_pl_text = String::from_utf8_lossy(&sub_pl_bytes);
                    if let Ok(HlsPlaylist::Media { segments, .. }) =
                        parse_hls_playlist(&sub_pl_text, &rend.uri)
                    {
                        let uris: Vec<String> = segments.into_iter().map(|s| s.uri).collect();
                        let w = config.effective_parallel_workers(uris.len());
                        let (fetched, _) = fetch_urls_parallel(
                            &uris,
                            &config.headers,
                            config.timeout,
                            w,
                            stop,
                            deadline,
                        );
                        let mut combined_vtt = String::new();
                        for res in fetched.into_iter().flatten() {
                            if let Ok(seg_bytes) = res {
                                combined_vtt.push_str(&String::from_utf8_lossy(&seg_bytes));
                                combined_vtt.push('\n');
                            }
                        }
                        let srt = webvtt_to_srt(&combined_vtt);
                        if !srt.trim().is_empty() {
                            let tag = sanitize_lang_tag(
                                rend.language.as_deref(),
                                &format!("sub{}", idx + 1),
                            );
                            let sub_path = companion_path(&primary, &tag, "srt");
                            if fs::write(&sub_path, srt.as_bytes()).is_ok() {
                                bytes_written += srt.len() as u64;
                                subtitle_files.push(sub_path);
                            }
                        }
                    }
                }
            } else if rend.media_type == "AUDIO" && config.capture_extra_audio_tracks {
                if let Ok(aud_pl_bytes) = fetch_url(&rend.uri, &config.headers, config.timeout) {
                    let aud_pl_text = String::from_utf8_lossy(&aud_pl_bytes);
                    if let Ok(HlsPlaylist::Media { segments, .. }) =
                        parse_hls_playlist(&aud_pl_text, &rend.uri)
                    {
                        let has_map = segments.iter().any(|s| s.map_uri.is_some());
                        let map_uri = segments.first().and_then(|s| s.map_uri.clone());
                        let uris: Vec<String> = segments.into_iter().map(|s| s.uri).collect();
                        let w = config.effective_parallel_workers(uris.len());
                        let (fetched, _) = fetch_urls_parallel(
                            &uris,
                            &config.headers,
                            config.timeout,
                            w,
                            stop,
                            deadline,
                        );
                        let tag = sanitize_lang_tag(
                            rend.language.as_deref(),
                            &format!("audio{}", idx + 1),
                        );
                        let ext = if has_map { "m4a" } else { "ts" };
                        let aud_path = companion_path(&primary, &tag, ext);
                        if let Ok(mut f) = File::create(&aud_path) {
                            let mut wrote = 0u64;
                            if let Some(ref mu) = map_uri {
                                if let Ok(init) = fetch_url(mu, &config.headers, config.timeout) {
                                    if f.write_all(&init).is_ok() {
                                        wrote += init.len() as u64;
                                    }
                                }
                            }
                            for res in fetched.into_iter().flatten() {
                                if let Ok(seg_bytes) = res {
                                    if f.write_all(&seg_bytes).is_ok() {
                                        wrote += seg_bytes.len() as u64;
                                    }
                                }
                            }
                            if wrote > 0 {
                                bytes_written += wrote;
                                extra_audio_files.push(aud_path);
                            } else {
                                let _ = fs::remove_file(&aud_path);
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(StreamIngestSummary {
        protocol: StreamProtocol::Hls,
        selected_variant,
        episodes_split: output_files.len(),
        output_files,
        subtitle_files,
        extra_audio_files,
        segments_captured,
        parallel_workers_used,
        bytes_written,
        aes128_decrypted_segments,
    })
}

// ---------------------------------------------------------------------------
// MPEG-DASH (ISO/IEC 23009-1) MPD Parser & Ingest Engine
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DashRepresentation {
    pub id: String,
    pub mime_type: String,
    pub bandwidth: u64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub init_url: Option<String>,
    pub segment_urls: Vec<String>,
}

fn xml_attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    for quote in ['"', '\''] {
        let needle = format!("{name}={quote}");
        let mut off = 0usize;
        while let Some(rel) = tag[off..].find(&needle) {
            let pos = off + rel;
            let boundary_ok = pos == 0
                || tag.as_bytes()[pos - 1].is_ascii_whitespace()
                || tag.as_bytes()[pos - 1] == b'<';
            if boundary_ok {
                let rest = &tag[pos + needle.len()..];
                return rest.split(quote).next();
            }
            off = pos + 1;
        }
    }
    None
}

fn expand_dash_template(template: &str, rep_id: &str, number: u64, time: u64) -> String {
    let mut out = template.replace("$RepresentationID$", rep_id);
    out = out.replace("$Number$", &number.to_string());
    out = out.replace("$Time$", &time.to_string());
    // Support `$Number%0Nd$` printf-style zero-padding (RFC/ISO 23009-1 §5.3.9.4.4).
    while let Some(start) = out.find("$Number%0") {
        if let Some(end_rel) = out[start + 9..].find("d$") {
            let width_str = &out[start + 9..start + 9 + end_rel];
            if let Ok(w) = width_str.parse::<usize>() {
                let formatted = format!("{number:0w$}");
                out.replace_range(start..start + 9 + end_rel + 2, &formatted);
                continue;
            }
        }
        break;
    }
    out
}

/// Detect DRM schemes inside a DASH `<MPD>` manifest (`Widevine`, `PlayReady`, `FairPlay`, `cenc`).
pub fn check_dash_drm(mpd_xml: &str) -> R<()> {
    let lower = mpd_xml.to_ascii_lowercase();
    if lower.contains("edef8ba9-79d6-4ace-a3c8-27dcd51d21ed") {
        return Err("DRM-protected MPEG-DASH stream (Widevine ContentProtection)".into());
    }
    if lower.contains("9a04f079-9840-4286-ab92-e65be0885f95") {
        return Err("DRM-protected MPEG-DASH stream (PlayReady ContentProtection)".into());
    }
    if lower.contains("94ce86fb-07ff-4f43-adb8-93d2fa968ca2") {
        return Err("DRM-protected MPEG-DASH stream (FairPlay ContentProtection)".into());
    }
    if lower.contains("mp4protection") && lower.contains("cenc") {
        return Err("DRM-protected MPEG-DASH stream (CENC ContentProtection)".into());
    }
    Ok(())
}

/// Parse an MPEG-DASH `<MPD>` XML document into playable video representations.
pub fn parse_dash_mpd(mpd_xml: &str, base_url: &str) -> R<Vec<DashRepresentation>> {
    check_dash_drm(mpd_xml)?;
    let mut base = base_url.to_owned();
    if let Some(s) = mpd_xml.find("<BaseURL>") {
        if let Some(e) = mpd_xml[s + 9..].find("</BaseURL>") {
            let raw_b = mpd_xml[s + 9..s + 9 + e].trim();
            if !raw_b.is_empty() {
                base = resolve_url(base_url, raw_b)?;
            }
        }
    }

    let mut reps = Vec::new();
    let mut cursor = 0usize;
    while let Some(as_rel) = mpd_xml[cursor..].find("<AdaptationSet") {
        let as_start = cursor + as_rel;
        let as_end = mpd_xml[as_start..]
            .find("</AdaptationSet>")
            .map(|e| as_start + e + "</AdaptationSet>".len())
            .unwrap_or(mpd_xml.len());
        let as_block = &mpd_xml[as_start..as_end];
        cursor = as_end;

        let as_tag_end = as_block.find('>').unwrap_or(as_block.len());
        let as_tag = &as_block[..as_tag_end];
        let as_mime = xml_attr(as_tag, "mimeType").unwrap_or("").to_owned();
        let as_content = xml_attr(as_tag, "contentType").unwrap_or("");
        if !(as_mime.starts_with("video") || as_content == "video" || as_mime.is_empty()) {
            continue;
        }

        // Parse AdaptationSet-level `<SegmentTemplate>` if present.
        let as_tpl = parse_segment_template_block(as_block);

        let mut r_cur = 0usize;
        while let Some(r_rel) = as_block[r_cur..].find("<Representation") {
            let r_start = r_cur + r_rel;
            let r_tag_end = as_block[r_start..]
                .find('>')
                .map(|i| r_start + i)
                .unwrap_or(as_block.len());
            let self_closing = as_block[..=r_tag_end].ends_with("/>");
            let r_end = if self_closing {
                r_tag_end + 1
            } else {
                as_block[r_start..]
                    .find("</Representation>")
                    .map(|e| r_start + e + "</Representation>".len())
                    .unwrap_or(as_block.len())
            };
            let r_block = &as_block[r_start..r_end];
            r_cur = r_end;

            let r_tag = &as_block[r_start..=r_tag_end];
            let id = xml_attr(r_tag, "id").unwrap_or("0").to_owned();
            let mime = xml_attr(r_tag, "mimeType")
                .map(str::to_owned)
                .unwrap_or_else(|| as_mime.clone());
            let bandwidth = xml_attr(r_tag, "bandwidth")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let width = xml_attr(r_tag, "width").and_then(|s| s.parse().ok());
            let height = xml_attr(r_tag, "height").and_then(|s| s.parse().ok());

            let tpl = parse_segment_template_block(r_block).or_else(|| as_tpl.clone());
            let mut init_url = None;
            let mut seg_urls = Vec::new();

            if let Some(t) = tpl {
                if let Some(ref init_t) = t.initialization {
                    let expanded = expand_dash_template(init_t, &id, t.start_number, 0);
                    init_url = Some(resolve_url(&base, &expanded)?);
                }
                if let Some(ref media_t) = t.media {
                    if !t.timeline.is_empty() {
                        let mut num = t.start_number;
                        for &time in &t.timeline {
                            let expanded = expand_dash_template(media_t, &id, num, time);
                            seg_urls.push(resolve_url(&base, &expanded)?);
                            num += 1;
                        }
                    } else {
                        for k in 0..t.fallback_count {
                            let num = t.start_number + k;
                            let time = k * t.duration;
                            let expanded = expand_dash_template(media_t, &id, num, time);
                            seg_urls.push(resolve_url(&base, &expanded)?);
                        }
                    }
                }
            } else {
                // `<SegmentList>` fallback (`<Initialization sourceURL="..."/>` + `<SegmentURL media="..."/>`).
                if let Some(ip) = r_block.find("<Initialization") {
                    if let Some(ie) = r_block[ip..].find('>') {
                        if let Some(u) = xml_attr(&r_block[ip..ip + ie], "sourceURL") {
                            init_url = Some(resolve_url(&base, u)?);
                        }
                    }
                }
                let mut sc = 0usize;
                while let Some(sp) = r_block[sc..].find("<SegmentURL") {
                    let s_start = sc + sp;
                    let s_end = r_block[s_start..]
                        .find('>')
                        .map(|i| s_start + i + 1)
                        .unwrap_or(r_block.len());
                    if let Some(u) = xml_attr(&r_block[s_start..s_end], "media") {
                        seg_urls.push(resolve_url(&base, u)?);
                    }
                    sc = s_end;
                }
            }

            if !seg_urls.is_empty() {
                reps.push(DashRepresentation {
                    id,
                    mime_type: mime,
                    bandwidth,
                    width,
                    height,
                    init_url,
                    segment_urls: seg_urls,
                });
            }
        }
    }
    Ok(reps)
}

#[derive(Clone, Debug)]
struct SegmentTemplateSpec {
    initialization: Option<String>,
    media: Option<String>,
    start_number: u64,
    duration: u64,
    timeline: Vec<u64>,
    fallback_count: u64,
}

fn parse_segment_template_block(xml: &str) -> Option<SegmentTemplateSpec> {
    let start = xml.find("<SegmentTemplate")?;
    let tag_end = start + xml[start..].find('>')?;
    let tag = &xml[start..=tag_end];
    let initialization = xml_attr(tag, "initialization").map(str::to_owned);
    let media = xml_attr(tag, "media").map(str::to_owned);
    let start_number = xml_attr(tag, "startNumber")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let duration = xml_attr(tag, "duration")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);

    let mut timeline = Vec::new();
    if !tag.ends_with("/>") {
        let block_end = xml[start..]
            .find("</SegmentTemplate>")
            .map(|e| start + e)
            .unwrap_or(xml.len());
        let inner = &xml[tag_end + 1..block_end];
        let mut cur_t = 0u64;
        let mut sc = 0usize;
        while let Some(sp) = inner[sc..].find("<S ") {
            let s_start = sc + sp;
            let s_end = inner[s_start..]
                .find('>')
                .map(|i| s_start + i + 1)
                .unwrap_or(inner.len());
            let stag = &inner[s_start..s_end];
            if let Some(t) = xml_attr(stag, "t").and_then(|v| v.parse::<u64>().ok()) {
                cur_t = t;
            }
            let d = xml_attr(stag, "d")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(duration);
            let r = xml_attr(stag, "r")
                .and_then(|v| v.parse::<i64>().ok())
                .unwrap_or(0);
            let reps = if r < 0 { 1 } else { (r as usize).saturating_add(1).min(4096) };
            for _ in 0..reps {
                timeline.push(cur_t);
                cur_t = cur_t.saturating_add(d);
            }
            sc = s_end;
        }
    }
    Some(SegmentTemplateSpec {
        initialization,
        media,
        start_number,
        duration,
        timeline,
        fallback_count: 1,
    })
}

/// Parse companion audio and subtitle/text AdaptationSets from a DASH `<MPD>` manifest.
pub fn parse_dash_aux_tracks(
    mpd_xml: &str,
    base_url: &str,
) -> R<(Vec<(String, DashRepresentation)>, Vec<(String, DashRepresentation)>)> {
    check_dash_drm(mpd_xml)?;
    let mut base = base_url.to_owned();
    if let Some(s) = mpd_xml.find("<BaseURL>") {
        if let Some(e) = mpd_xml[s + 9..].find("</BaseURL>") {
            let raw_b = mpd_xml[s + 9..s + 9 + e].trim();
            if !raw_b.is_empty() {
                base = resolve_url(base_url, raw_b)?;
            }
        }
    }
    let mut audio_tracks = Vec::new();
    let mut sub_tracks = Vec::new();
    let mut cursor = 0usize;
    while let Some(as_rel) = mpd_xml[cursor..].find("<AdaptationSet") {
        let as_start = cursor + as_rel;
        let as_end = mpd_xml[as_start..]
            .find("</AdaptationSet>")
            .map(|e| as_start + e + "</AdaptationSet>".len())
            .unwrap_or(mpd_xml.len());
        let as_block = &mpd_xml[as_start..as_end];
        cursor = as_end;

        let as_tag_end = as_block.find('>').unwrap_or(as_block.len());
        let as_tag = &as_block[..as_tag_end];
        let as_mime = xml_attr(as_tag, "mimeType").unwrap_or("").to_owned();
        let as_content = xml_attr(as_tag, "contentType").unwrap_or("");
        let lang = xml_attr(as_tag, "lang").unwrap_or("und").to_owned();
        let is_audio = as_mime.starts_with("audio") || as_content == "audio";
        let is_sub = as_mime.starts_with("text")
            || as_mime.contains("vtt")
            || as_mime.contains("ttml")
            || as_content == "text";
        if !is_audio && !is_sub {
            continue;
        }
        let as_tpl = parse_segment_template_block(as_block);
        let mut r_cur = 0usize;
        while let Some(r_rel) = as_block[r_cur..].find("<Representation") {
            let r_start = r_cur + r_rel;
            let r_tag_end = as_block[r_start..]
                .find('>')
                .map(|i| r_start + i)
                .unwrap_or(as_block.len());
            let self_closing = as_block[..=r_tag_end].ends_with("/>");
            let r_end = if self_closing {
                r_tag_end + 1
            } else {
                as_block[r_start..]
                    .find("</Representation>")
                    .map(|e| r_start + e + "</Representation>".len())
                    .unwrap_or(as_block.len())
            };
            let r_block = &as_block[r_start..r_end];
            r_cur = r_end;

            let r_tag = &as_block[r_start..=r_tag_end];
            let id = xml_attr(r_tag, "id").unwrap_or("0").to_owned();
            let mime = xml_attr(r_tag, "mimeType")
                .map(str::to_owned)
                .unwrap_or_else(|| as_mime.clone());
            let bandwidth = xml_attr(r_tag, "bandwidth")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let tpl = parse_segment_template_block(r_block).or_else(|| as_tpl.clone());
            let mut init_url = None;
            let mut seg_urls = Vec::new();
            if let Some(t) = tpl {
                if let Some(ref init_t) = t.initialization {
                    let expanded = expand_dash_template(init_t, &id, t.start_number, 0);
                    init_url = Some(resolve_url(&base, &expanded)?);
                }
                if let Some(ref media_t) = t.media {
                    if !t.timeline.is_empty() {
                        let mut num = t.start_number;
                        for &time in &t.timeline {
                            let expanded = expand_dash_template(media_t, &id, num, time);
                            seg_urls.push(resolve_url(&base, &expanded)?);
                            num += 1;
                        }
                    } else {
                        for k in 0..t.fallback_count {
                            let num = t.start_number + k;
                            let time = k * t.duration;
                            let expanded = expand_dash_template(media_t, &id, num, time);
                            seg_urls.push(resolve_url(&base, &expanded)?);
                        }
                    }
                }
            } else if let Some(s) = r_block.find("<BaseURL>") {
                if let Some(e) = r_block[s + 9..].find("</BaseURL>") {
                    let u = r_block[s + 9..s + 9 + e].trim();
                    if !u.is_empty() {
                        seg_urls.push(resolve_url(&base, u)?);
                    }
                }
            }
            if !seg_urls.is_empty() {
                let rep = DashRepresentation {
                    id,
                    mime_type: mime,
                    bandwidth,
                    width: None,
                    height: None,
                    init_url,
                    segment_urls: seg_urls,
                };
                if is_audio {
                    audio_tracks.push((lang.clone(), rep));
                } else {
                    sub_tracks.push((lang.clone(), rep));
                }
            }
        }
    }
    Ok((audio_tracks, sub_tracks))
}

fn ingest_dash(
    url: &str,
    config: &StreamIngestConfig,
    stop: &AtomicBool,
    deadline: Option<Instant>,
) -> R<StreamIngestSummary> {
    let mpd_bytes = fetch_url(url, &config.headers, config.timeout)?;
    let mpd_xml = String::from_utf8_lossy(&mpd_bytes);
    let reps = parse_dash_mpd(&mpd_xml, url)?;
    let (dash_audio, dash_subs) = parse_dash_aux_tracks(&mpd_xml, url)?;
    let chosen = reps
        .iter()
        .filter(|r| match (config.max_height, r.height) {
            (Some(cap), Some(h)) => h <= cap,
            _ => true,
        })
        .max_by_key(|r| (r.height.unwrap_or(0), r.bandwidth))
        .or_else(|| reps.iter().max_by_key(|r| r.bandwidth))
        .ok_or("MPEG-DASH manifest contains no video representations")?;

    let path = plan_organized_output(&config.library_root, &config.title, 0, "mp4");
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Create output folder {}: {e}", parent.display()))?;
    }
    let mut out = File::create(&path).map_err(|e| format!("Create {}: {e}", path.display()))?;
    let mut bytes_written = 0u64;
    if let Some(ref init_u) = chosen.init_url {
        let init_bytes = fetch_url(init_u, &config.headers, config.timeout)?;
        out.write_all(&init_bytes)
            .map_err(|e| format!("Write DASH init segment: {e}"))?;
        bytes_written += init_bytes.len() as u64;
    }

    let limit = config
        .max_segments
        .map_or(chosen.segment_urls.len(), |m| m.min(chosen.segment_urls.len()));
    let seg_slice = &chosen.segment_urls[..limit];
    let workers = config.effective_parallel_workers(seg_slice.len());
    let (fetched, parallel_workers_used) = fetch_urls_parallel(
        seg_slice,
        &config.headers,
        config.timeout,
        workers,
        stop,
        deadline,
    );
    let mut segments_captured = 0usize;
    for res in fetched.into_iter().flatten() {
        let seg_bytes = res?;
        out.write_all(&seg_bytes)
            .map_err(|e| format!("Write DASH segment: {e}"))?;
        bytes_written += seg_bytes.len() as u64;
        segments_captured += 1;
    }

    let mut extra_audio_files = Vec::new();
    if config.capture_extra_audio_tracks {
        for (idx, (lang, arep)) in dash_audio.iter().enumerate() {
            if stop.load(Ordering::Relaxed) || deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            let tag = sanitize_lang_tag(Some(lang.as_str()), &format!("audio{}", idx + 1));
            let aud_path = companion_path(&path, &tag, "m4a");
            if let Ok(mut af) = File::create(&aud_path) {
                let mut wrote = 0u64;
                if let Some(ref init_u) = arep.init_url {
                    if let Ok(init) = fetch_url(init_u, &config.headers, config.timeout) {
                        if af.write_all(&init).is_ok() {
                            wrote += init.len() as u64;
                        }
                    }
                }
                let aw = config.effective_parallel_workers(arep.segment_urls.len());
                let (afetched, _) = fetch_urls_parallel(
                    &arep.segment_urls,
                    &config.headers,
                    config.timeout,
                    aw,
                    stop,
                    deadline,
                );
                for res in afetched.into_iter().flatten() {
                    if let Ok(seg_bytes) = res {
                        if af.write_all(&seg_bytes).is_ok() {
                            wrote += seg_bytes.len() as u64;
                        }
                    }
                }
                if wrote > 0 {
                    bytes_written += wrote;
                    extra_audio_files.push(aud_path);
                } else {
                    let _ = fs::remove_file(&aud_path);
                }
            }
        }
    }

    let mut subtitle_files = Vec::new();
    if config.capture_subtitles {
        for (idx, (lang, srep)) in dash_subs.iter().enumerate() {
            if stop.load(Ordering::Relaxed) || deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            let sw = config.effective_parallel_workers(srep.segment_urls.len());
            let (sfetched, _) = fetch_urls_parallel(
                &srep.segment_urls,
                &config.headers,
                config.timeout,
                sw,
                stop,
                deadline,
            );
            let mut combined = String::new();
            for res in sfetched.into_iter().flatten() {
                if let Ok(seg_bytes) = res {
                    combined.push_str(&String::from_utf8_lossy(&seg_bytes));
                    combined.push('\n');
                }
            }
            let srt = webvtt_to_srt(&combined);
            if !srt.trim().is_empty() {
                let tag = sanitize_lang_tag(Some(lang.as_str()), &format!("sub{}", idx + 1));
                let sub_path = companion_path(&path, &tag, "srt");
                if fs::write(&sub_path, srt.as_bytes()).is_ok() {
                    bytes_written += srt.len() as u64;
                    subtitle_files.push(sub_path);
                }
            }
        }
    }

    let selected_variant = Some(match (chosen.width, chosen.height) {
        (Some(w), Some(h)) => format!("{} ({w}x{h} @ {} kbps)", chosen.id, chosen.bandwidth / 1000),
        _ => format!("{} ({} kbps)", chosen.id, chosen.bandwidth / 1000),
    });
    Ok(StreamIngestSummary {
        protocol: StreamProtocol::Dash,
        selected_variant,
        output_files: vec![path],
        subtitle_files,
        extra_audio_files,
        segments_captured,
        parallel_workers_used,
        bytes_written,
        aes128_decrypted_segments: 0,
        episodes_split: 1,
    })
}

// ---------------------------------------------------------------------------
// Direct MPEG-TS Stream Inspection & Ingest (HTTP & UDP)
// ---------------------------------------------------------------------------

/// Inspect raw MPEG-TS packets (188-byte sync `0x47`) and reject scrambled
/// (encrypted) broadcast/cable streams immediately via the 2-bit Transport
/// Scrambling Control (`TSC`) field in byte 3 (`bits 7..6 != 0`).
pub fn check_mpegts_scrambling(bytes: &[u8]) -> R<()> {
    let Some(sync) = find_ts_sync(bytes) else {
        return Ok(());
    };
    let mut scrambled = 0usize;
    let mut total = 0usize;
    let mut off = sync;
    while off + 188 <= bytes.len() && total < 256 {
        if bytes[off] == 0x47 {
            let tsc = (bytes[off + 3] >> 6) & 0x03;
            if tsc != 0 {
                scrambled += 1;
            }
            total += 1;
        }
        off += 188;
    }
    if scrambled >= 3 && scrambled * 4 >= total.max(1) {
        return Err(format!(
            "Encrypted/scrambled MPEG-TS stream detected ({scrambled}/{total} packets carry non-zero TSC scrambling bits)"
        ));
    }
    Ok(())
}

fn find_ts_sync(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 188 {
        return None;
    }
    for i in 0..bytes.len().min(376) {
        if bytes[i] == 0x47 && (i + 188 >= bytes.len() || bytes[i + 188] == 0x47) {
            return Some(i);
        }
    }
    None
}

fn ingest_mpegts_http(
    url: &str,
    config: &StreamIngestConfig,
    stop: &AtomicBool,
) -> R<StreamIngestSummary> {
    let bytes = fetch_url(url, &config.headers, config.timeout)?;
    if stop.load(Ordering::Relaxed) {
        return Ok(StreamIngestSummary {
            protocol: StreamProtocol::MpegTsHttp,
            selected_variant: None,
            output_files: Vec::new(),
            subtitle_files: Vec::new(),
            extra_audio_files: Vec::new(),
            segments_captured: 0,
            parallel_workers_used: 1,
            bytes_written: 0,
            aes128_decrypted_segments: 0,
            episodes_split: 0,
        });
    }
    check_mpegts_scrambling(&bytes)?;
    let sync = find_ts_sync(&bytes).unwrap_or(0);
    let aligned_end = sync + ((bytes.len() - sync) / 188) * 188;
    let payload = if aligned_end > sync {
        &bytes[sync..aligned_end]
    } else {
        &bytes[..]
    };
    let path = plan_organized_output(&config.library_root, &config.title, 0, "ts");
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Create {}: {e}", parent.display()))?;
    }
    fs::write(&path, payload).map_err(|e| format!("Write {}: {e}", path.display()))?;
    Ok(StreamIngestSummary {
        protocol: StreamProtocol::MpegTsHttp,
        selected_variant: Some("MPEG-TS".into()),
        output_files: vec![path],
        subtitle_files: Vec::new(),
        extra_audio_files: Vec::new(),
        segments_captured: 1,
        parallel_workers_used: 1,
        bytes_written: payload.len() as u64,
        aes128_decrypted_segments: 0,
        episodes_split: 1,
    })
}

fn ingest_mpegts_udp(
    url: &str,
    config: &StreamIngestConfig,
    stop: &AtomicBool,
) -> R<StreamIngestSummary> {
    let parsed = ParsedUrl::parse(url)?;
    let bind_addr = format!("{}:{}", parsed.host, parsed.port);
    let sock = UdpSocket::bind(&bind_addr)
        .map_err(|e| format!("Bind UDP MPEG-TS receiver {bind_addr}: {e}"))?;
    let _ = sock.set_read_timeout(Some(Duration::from_millis(250)));

    let path = plan_organized_output(&config.library_root, &config.title, 0, "ts");
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Create {}: {e}", parent.display()))?;
    }
    let mut file = File::create(&path).map_err(|e| format!("Create {}: {e}", path.display()))?;
    let mut buf = [0u8; 2048];
    let mut bytes_written = 0u64;
    let mut packets = 0usize;
    let deadline = Instant::now() + config.timeout;

    while !stop.load(Ordering::Relaxed) {
        if config.max_bytes.is_some_and(|m| bytes_written as usize >= m) {
            break;
        }
        match sock.recv(&mut buf) {
            Ok(n) if n > 0 => {
                check_mpegts_scrambling(&buf[..n])?;
                file.write_all(&buf[..n])
                    .map_err(|e| format!("Write UDP TS: {e}"))?;
                bytes_written += n as u64;
                packets += 1;
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock || e.kind() == std::io::ErrorKind::TimedOut => {
                if bytes_written > 0 || Instant::now() >= deadline {
                    break;
                }
            }
            Err(e) => return Err(format!("UDP TS read error: {e}")),
        }
    }
    Ok(StreamIngestSummary {
        protocol: StreamProtocol::MpegTsUdp,
        selected_variant: Some("UDP MPEG-TS".into()),
        output_files: vec![path],
        subtitle_files: Vec::new(),
        extra_audio_files: Vec::new(),
        segments_captured: packets,
        parallel_workers_used: 1,
        bytes_written,
        aes128_decrypted_segments: 0,
        episodes_split: 1,
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust RTSP (RFC 2326) + Interleaved RTP (RFC 6184 H.264 / RFC 2250 TS)
// ---------------------------------------------------------------------------

fn b64_decode(input: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let mut val = 0u32;
    let mut bits = 0u8;
    for b in input.bytes() {
        let digit = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => continue,
        };
        val = (val << 6) | u32::from(digit);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((val >> bits) & 0xFF) as u8);
        }
    }
    out
}

/// Reassemble RFC 6184 H.264 RTP payloads (Single NAL, STAP-A type 24, and FU-A type 28)
/// into standard Annex-B `00 00 00 01` NAL units.
#[derive(Default)]
pub struct RtpH264Depacketizer {
    fu_buf: Vec<u8>,
    in_fu: bool,
}

impl RtpH264Depacketizer {
    pub fn push_rtp_payload(&mut self, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        if payload.is_empty() {
            return out;
        }
        let nalu_type = payload[0] & 0x1F;
        match nalu_type {
            1..=23 => {
                self.in_fu = false;
                self.fu_buf.clear();
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(payload);
            }
            24 => {
                // STAP-A: 1-byte header + repeated (2-byte BE length + NAL unit)
                let mut i = 1usize;
                while i + 2 <= payload.len() {
                    let len = u16::from_be_bytes([payload[i], payload[i + 1]]) as usize;
                    i += 2;
                    if i + len > payload.len() {
                        break;
                    }
                    out.extend_from_slice(&[0, 0, 0, 1]);
                    out.extend_from_slice(&payload[i..i + len]);
                    i += len;
                }
            }
            28 if payload.len() >= 2 => {
                // FU-A fragmentation unit
                let fu_ind = payload[0];
                let fu_hdr = payload[1];
                let start = (fu_hdr & 0x80) != 0;
                let end = (fu_hdr & 0x40) != 0;
                let orig_nal_hdr = (fu_ind & 0xE0) | (fu_hdr & 0x1F);
                if start {
                    self.fu_buf.clear();
                    self.fu_buf.extend_from_slice(&[0, 0, 0, 1, orig_nal_hdr]);
                    self.fu_buf.extend_from_slice(&payload[2..]);
                    self.in_fu = true;
                } else if self.in_fu {
                    self.fu_buf.extend_from_slice(&payload[2..]);
                }
                if end && self.in_fu {
                    out.extend_from_slice(&self.fu_buf);
                    self.fu_buf.clear();
                    self.in_fu = false;
                }
            }
            _ => {}
        }
        out
    }
}

fn read_rtsp_response(stream: &mut TcpStream) -> R<(u16, Vec<(String, String)>, Vec<u8>)> {
    let mut raw = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        let n = stream
            .read(&mut byte)
            .map_err(|e| format!("RTSP header read failed: {e}"))?;
        if n == 0 {
            return Err("RTSP server closed connection".into());
        }
        raw.push(byte[0]);
        if raw.len() >= 4 && &raw[raw.len() - 4..] == b"\r\n\r\n" {
            break;
        }
        if raw.len() > 65_536 {
            return Err("RTSP response header too large".into());
        }
    }
    let text = String::from_utf8_lossy(&raw[..raw.len() - 4]);
    let mut lines = text.lines();
    let status = lines.next().ok_or("Empty RTSP response")?;
    let code = status
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("Invalid RTSP status line: {status}"))?;
    let mut headers = Vec::new();
    let mut content_len = 0usize;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            let key = k.trim().to_owned();
            let val = v.trim().to_owned();
            if key.eq_ignore_ascii_case("content-length") {
                content_len = val.parse().unwrap_or(0);
            }
            headers.push((key, val));
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        stream
            .read_exact(&mut body)
            .map_err(|e| format!("RTSP body read failed: {e}"))?;
    }
    Ok((code, headers, body))
}

fn ingest_rtsp(
    url: &str,
    config: &StreamIngestConfig,
    stop: &AtomicBool,
) -> R<StreamIngestSummary> {
    let parsed = ParsedUrl::parse(url)?;
    let clean_host = parsed.host.trim_start_matches('[').trim_end_matches(']');
    let addr = (clean_host, parsed.port)
        .to_socket_addrs()
        .map_err(|e| format!("Resolve RTSP {}:{}: {e}", parsed.host, parsed.port))?
        .next()
        .ok_or("RTSP host resolved to no addresses")?;
    let mut stream = TcpStream::connect_timeout(&addr, config.timeout)
        .map_err(|e| format!("Connect RTSP {}:{}: {e}", parsed.host, parsed.port))?;
    let _ = stream.set_read_timeout(Some(config.timeout));
    let _ = stream.set_write_timeout(Some(config.timeout));

    let mut cseq = 1u32;
    let send_req = |s: &mut TcpStream, method: &str, target: &str, extra: &str, seq: &mut u32| -> R<(u16, Vec<(String, String)>, Vec<u8>)> {
        let req = format!("{method} {target} RTSP/1.0\r\nCSeq: {seq}\r\nUser-Agent: DiscLibraryRTSP/1.0\r\n{extra}\r\n");
        *seq += 1;
        s.write_all(req.as_bytes())
            .map_err(|e| format!("RTSP {method} write failed: {e}"))?;
        let resp = read_rtsp_response(s)?;
        if !(200..300).contains(&resp.0) {
            return Err(format!("RTSP {method} rejected with status {}", resp.0));
        }
        Ok(resp)
    };

    let _ = send_req(&mut stream, "OPTIONS", url, "", &mut cseq)?;
    let (_, _, sdp_bytes) =
        send_req(&mut stream, "DESCRIBE", url, "Accept: application/sdp\r\n", &mut cseq)?;
    let sdp = String::from_utf8_lossy(&sdp_bytes);

    let mut video_control = url.to_owned();
    let mut is_mp2t = false;
    let mut in_video = false;
    let mut sprop_nalus: Vec<Vec<u8>> = Vec::new();
    for line in sdp.lines().map(str::trim) {
        if line.starts_with("m=video") {
            in_video = true;
            if line.contains(" 33") {
                is_mp2t = true;
            }
        } else if line.starts_with("m=") {
            in_video = false;
        } else if in_video {
            if let Some(ctrl) = line.strip_prefix("a=control:") {
                video_control = if ctrl.starts_with("rtsp://") {
                    ctrl.to_owned()
                } else {
                    format!("{}/{}", url.trim_end_matches('/'), ctrl.trim_start_matches('/'))
                };
            } else if line.to_ascii_lowercase().contains("mp2t") {
                is_mp2t = true;
            } else if let Some(idx) = line.find("sprop-parameter-sets=") {
                let rest = &line[idx + "sprop-parameter-sets=".len()..];
                let list = rest.split(';').next().unwrap_or("");
                for b64 in list.split(',') {
                    let dec = b64_decode(b64.trim());
                    if !dec.is_empty() {
                        sprop_nalus.push(dec);
                    }
                }
            }
        }
    }

    let (_, setup_hdrs, _) = send_req(
        &mut stream,
        "SETUP",
        &video_control,
        "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n",
        &mut cseq,
    )?;
    let session_id = setup_hdrs
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("session"))
        .map(|(_, v)| v.split(';').next().unwrap_or("").trim().to_owned())
        .unwrap_or_default();
    let sess_hdr = if session_id.is_empty() {
        String::new()
    } else {
        format!("Session: {session_id}\r\n")
    };
    let _ = send_req(
        &mut stream,
        "PLAY",
        url,
        &format!("{sess_hdr}Range: npt=0.000-\r\n"),
        &mut cseq,
    )?;

    let ext = if is_mp2t { "ts" } else { "h264" };
    let path = plan_organized_output(&config.library_root, &config.title, 0, ext);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Create {}: {e}", parent.display()))?;
    }
    let mut file = File::create(&path).map_err(|e| format!("Create {}: {e}", path.display()))?;
    let mut bytes_written = 0u64;
    for nalu in &sprop_nalus {
        file.write_all(&[0, 0, 0, 1])
            .and_then(|_| file.write_all(nalu))
            .map_err(|e| format!("Write SDP parameter set: {e}"))?;
        bytes_written += (4 + nalu.len()) as u64;
    }

    let mut depkt = RtpH264Depacketizer::default();
    let mut packets = 0usize;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));

    while !stop.load(Ordering::Relaxed) {
        if config.max_segments.is_some_and(|m| packets >= m)
            || config.max_bytes.is_some_and(|m| bytes_written as usize >= m)
        {
            break;
        }
        let mut marker = [0u8; 1];
        match stream.read_exact(&mut marker) {
            Ok(()) => {}
            Err(_) => break,
        }
        if marker[0] != b'$' {
            continue;
        }
        let mut frame_hdr = [0u8; 3];
        if stream.read_exact(&mut frame_hdr).is_err() {
            break;
        }
        let channel = frame_hdr[0];
        let pkt_len = u16::from_be_bytes([frame_hdr[1], frame_hdr[2]]) as usize;
        let mut rtp = vec![0u8; pkt_len];
        if stream.read_exact(&mut rtp).is_err() {
            break;
        }
        if channel != 0 || rtp.len() < 12 {
            continue;
        }
        let csrc_count = (rtp[0] & 0x0F) as usize;
        let has_ext = (rtp[0] & 0x10) != 0;
        let mut off = 12 + csrc_count * 4;
        if has_ext && off + 4 <= rtp.len() {
            let ext_words = u16::from_be_bytes([rtp[off + 2], rtp[off + 3]]) as usize;
            off += 4 + ext_words * 4;
        }
        if off >= rtp.len() {
            continue;
        }
        let payload = &rtp[off..];
        let to_write = if is_mp2t {
            check_mpegts_scrambling(payload)?;
            payload.to_vec()
        } else {
            depkt.push_rtp_payload(payload)
        };
        if !to_write.is_empty() {
            file.write_all(&to_write)
                .map_err(|e| format!("Write RTSP stream payload: {e}"))?;
            bytes_written += to_write.len() as u64;
        }
        packets += 1;
    }

    let _ = send_req(&mut stream, "TEARDOWN", url, &sess_hdr, &mut cseq);
    Ok(StreamIngestSummary {
        protocol: StreamProtocol::Rtsp,
        selected_variant: Some(if is_mp2t { "RTP/MP2T" } else { "RTP/H264" }.into()),
        output_files: vec![path],
        subtitle_files: Vec::new(),
        extra_audio_files: Vec::new(),
        segments_captured: packets,
        parallel_workers_used: 1,
        bytes_written,
        aes128_decrypted_segments: 0,
        episodes_split: 1,
    })
}

/// Progress snapshot emitted during direct network stream capture.
#[derive(Clone, Debug)]
pub struct StreamProgress {
    pub protocol: StreamProtocol,
    pub segments_captured: usize,
    pub bytes_written: u64,
    pub episodes_split: usize,
    pub note: String,
}

/// Execute a direct network stream capture (`HLS`, `DASH`, `RTSP`, or `MPEG-TS`)
/// and write organized output files into `config.library_root`.
/// Honors optional scheduled start (`schedule_start_unix_secs`) and scheduled
/// stop duration (`schedule_duration_secs`) cooperatively.
pub fn capture_stream(
    url: &str,
    config: &StreamIngestConfig,
    stop: &AtomicBool,
) -> R<StreamIngestSummary> {
    if let Some(start_unix) = config.schedule_start_unix_secs {
        loop {
            if stop.load(Ordering::Relaxed) {
                return Err("Scheduled stream capture cancelled before start time".into());
            }
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            if now >= start_unix {
                break;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }
    let deadline = config
        .schedule_duration_secs
        .map(|s| Instant::now() + Duration::from_secs(s));
    match StreamProtocol::detect(url)? {
        StreamProtocol::Hls => ingest_hls(url, config, stop, deadline),
        StreamProtocol::Dash => ingest_dash(url, config, stop, deadline),
        StreamProtocol::Rtsp => ingest_rtsp(url, config, stop),
        StreamProtocol::MpegTsHttp => ingest_mpegts_http(url, config, stop),
        StreamProtocol::MpegTsUdp => ingest_mpegts_udp(url, config, stop),
    }
}

/// Execute a direct network stream capture while reporting protocol & completion
/// progress to the desktop GUI or headless caller.
pub fn capture_stream_with_progress(
    url: &str,
    config: &StreamIngestConfig,
    stop: &AtomicBool,
    mut on_progress: impl FnMut(&StreamProgress),
) -> R<StreamIngestSummary> {
    let protocol = StreamProtocol::detect(url)?;
    on_progress(&StreamProgress {
        protocol,
        segments_captured: 0,
        bytes_written: 0,
        episodes_split: 0,
        note: format!("Connecting ({})…", protocol.label()),
    });
    let summary = capture_stream(url, config, stop)?;
    on_progress(&StreamProgress {
        protocol: summary.protocol,
        segments_captured: summary.segments_captured,
        bytes_written: summary.bytes_written,
        episodes_split: summary.episodes_split,
        note: format!(
            "Captured {} segment(s), {:.2} MiB ({} file(s))",
            summary.segments_captured,
            summary.bytes_written as f64 / (1024.0 * 1024.0),
            summary.output_files.len()
        ),
    });
    Ok(summary)
}

/// Extract elementary H.264 Annex-B bytes from a 188-byte MPEG-TS payload
/// (used by Studio `SourceKind::NetworkStream` to decode live TS/HLS feeds).
pub fn extract_h264_annex_b_from_mpegts(ts_bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let Some(first_sync) = ts_bytes.iter().position(|&b| b == 0x47) else {
        return out;
    };
    let mut pmt_pid: Option<u16> = None;
    let mut h264_pid: Option<u16> = None;
    let mut off = first_sync;
    while off + 188 <= ts_bytes.len() {
        if ts_bytes[off] != 0x47 {
            off += 1;
            continue;
        }
        let pkt = &ts_bytes[off..off + 188];
        off += 188;
        let pusi = (pkt[1] & 0x40) != 0;
        let pid = (((pkt[1] & 0x1F) as u16) << 8) | (pkt[2] as u16);
        let afc = (pkt[3] >> 4) & 0x03;
        if afc == 0 || afc == 2 {
            continue;
        }
        let mut pos = 4usize;
        if afc == 3 {
            let af_len = pkt[4] as usize;
            pos = 5 + af_len;
        }
        if pos >= 188 {
            continue;
        }
        let payload = &pkt[pos..];
        if pid == 0 && pusi && payload.len() >= 13 {
            // PAT -> find first program PMT PID
            let ptr = payload[0] as usize;
            let s = 1 + ptr;
            if s + 12 <= payload.len() && payload[s] == 0x00 {
                let mut entry = s + 8;
                while entry + 4 <= payload.len() {
                    let prog = u16::from_be_bytes([payload[entry], payload[entry + 1]]);
                    let candidate =
                        (((payload[entry + 2] & 0x1F) as u16) << 8) | (payload[entry + 3] as u16);
                    if prog != 0 {
                        pmt_pid = Some(candidate);
                        break;
                    }
                    entry += 4;
                }
            }
        } else if Some(pid) == pmt_pid && pusi && payload.len() >= 14 {
            // PMT -> locate H.264 stream_type 0x1B
            let ptr = payload[0] as usize;
            let s = 1 + ptr;
            if s + 12 <= payload.len() && payload[s] == 0x02 {
                let sec_len =
                    ((((payload[s + 1] & 0x0F) as usize) << 8) | (payload[s + 2] as usize))
                        .min(payload.len().saturating_sub(s + 3));
                let sec_end = (s + 3 + sec_len).saturating_sub(4);
                let prog_info_len =
                    (((payload[s + 10] & 0x0F) as usize) << 8) | (payload[s + 11] as usize);
                let mut cur = s + 12 + prog_info_len;
                while cur + 5 <= sec_end {
                    let st = payload[cur];
                    let es_pid =
                        (((payload[cur + 1] & 0x1F) as u16) << 8) | (payload[cur + 2] as u16);
                    let es_info_len =
                        (((payload[cur + 3] & 0x0F) as usize) << 8) | (payload[cur + 4] as usize);
                    if st == 0x1B {
                        h264_pid = Some(es_pid);
                        break;
                    }
                    cur += 5 + es_info_len;
                }
            }
        } else if Some(pid) == h264_pid || (h264_pid.is_none() && pid >= 0x0100 && pid < 0x1FFF) {
            if pusi && payload.len() >= 9 && payload[0] == 0 && payload[1] == 0 && payload[2] == 1 {
                let sid = payload[3];
                if (0xE0..=0xEF).contains(&sid) {
                    if h264_pid.is_none() {
                        h264_pid = Some(pid);
                    }
                    let hdr_len = payload[8] as usize;
                    let es_start = 9 + hdr_len;
                    if es_start < payload.len() {
                        out.extend_from_slice(&payload[es_start..]);
                    }
                }
            } else if Some(pid) == h264_pid {
                out.extend_from_slice(payload);
            }
        }
    }
    out
}

/// CLI entrypoint (`disc-library --stream-ingest <url> --out <dir> --title <name>`).
pub fn cli(args: &[String]) -> R<String> {
    let url = args
        .get(2)
        .filter(|s| !s.starts_with("--"))
        .ok_or("Usage: disc-library --stream-ingest <url> [--out <library_dir>] [--title <name>] [--parallel <n>] [--max-height <h>] [--max-segments <n>] [--duration <secs>] [--start-at <unix_secs>] [--no-subtitles] [--no-extra-audio]")?;
    let mut out_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut title = "Stream Capture".to_owned();
    let mut cfg = StreamIngestConfig::new(out_dir.clone(), title.clone());
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--title" if i + 1 < args.len() => {
                title = args[i + 1].clone();
                i += 2;
            }
            "--max-segments" if i + 1 < args.len() => {
                cfg.max_segments = args[i + 1].parse().ok();
                i += 2;
            }
            "--parallel" if i + 1 < args.len() => {
                cfg.parallel_segments = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| "Invalid --parallel worker count")?;
                i += 2;
            }
            "--max-height" if i + 1 < args.len() => {
                cfg.max_height = args[i + 1].parse().ok();
                i += 2;
            }
            "--duration" if i + 1 < args.len() => {
                cfg.schedule_duration_secs = Some(
                    args[i + 1]
                        .parse::<u64>()
                        .map_err(|_| "Invalid --duration seconds")?,
                );
                i += 2;
            }
            "--start-at" if i + 1 < args.len() => {
                cfg.schedule_start_unix_secs = Some(
                    args[i + 1]
                        .parse::<u64>()
                        .map_err(|_| "Invalid --start-at unix timestamp")?,
                );
                i += 2;
            }
            "--no-subtitles" => {
                cfg.capture_subtitles = false;
                i += 1;
            }
            "--no-extra-audio" => {
                cfg.capture_extra_audio_tracks = false;
                i += 1;
            }
            _ => i += 1,
        }
    }
    cfg.library_root = out_dir;
    cfg.title = title;
    let stop = AtomicBool::new(false);
    let summary = capture_stream(url, &cfg, &stop)?;
    Ok(serde_json::json!({
        "protocol": summary.protocol.label(),
        "variant": summary.selected_variant,
        "segments_captured": summary.segments_captured,
        "parallel_workers_used": summary.parallel_workers_used,
        "bytes_written": summary.bytes_written,
        "aes128_decrypted_segments": summary.aes128_decrypted_segments,
        "episodes_split": summary.episodes_split,
        "output_files": summary.output_files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
        "subtitle_files": summary.subtitle_files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
        "extra_audio_files": summary.extra_audio_files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
    })
    .to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::net::TcpListener;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "disc-lib-stream-ingest-{}-{tag}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn spawn_http_server(
        routes: HashMap<String, Vec<u8>>,
        max_requests: usize,
    ) -> (u16, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            for _ in 0..max_requests {
                let Ok((mut s, _)) = listener.accept() else {
                    break;
                };
                let mut req = [0u8; 2048];
                let n = s.read(&mut req).unwrap_or(0);
                let first_line = String::from_utf8_lossy(&req[..n])
                    .lines()
                    .next()
                    .unwrap_or("")
                    .to_owned();
                let path = first_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .to_owned();
                if let Some(body) = routes.get(&path) {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = s.write_all(hdr.as_bytes());
                    let _ = s.write_all(body);
                } else {
                    let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                }
            }
        });
        (port, handle)
    }

    fn make_ts_packet(pid: u16, tsc: u8, payload_byte: u8) -> [u8; 188] {
        let mut pkt = [payload_byte; 188];
        pkt[0] = 0x47;
        pkt[1] = ((pid >> 8) & 0x1F) as u8;
        pkt[2] = (pid & 0xFF) as u8;
        pkt[3] = ((tsc & 0x03) << 6) | 0x10;
        pkt
    }

    #[test]
    fn hls_master_aes128_decrypt_episode_autosplit_and_drm_rejection_work_e2e() {
        let key: [u8; 16] = *b"0123456789ABCDEF";
        let iv_seq0: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10];
        let iv_seq1: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11];
        let seg0_plain = make_ts_packet(0x0100, 0, 0xAA);
        let seg1_plain = make_ts_packet(0x0100, 0, 0xBB);
        let seg0_enc = aes128_cbc_encrypt(&seg0_plain, &key, &iv_seq0);
        let seg1_enc = aes128_cbc_encrypt(&seg1_plain, &key, &iv_seq1);

        let master = "\
#EXTM3U
#EXT-X-STREAM-INF:BANDWIDTH=1500000,RESOLUTION=1280x720
low.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=8000000,RESOLUTION=1920x1080
high.m3u8
";
        let high_media = "\
#EXTM3U
#EXT-X-TARGETDURATION:6
#EXT-X-MEDIA-SEQUENCE:10
#EXT-X-KEY:METHOD=AES-128,URI=\"key.bin\"
#EXTINF:6.0,
seg0.ts
#EXT-X-DISCONTINUITY
#EXTINF:6.0,
seg1.ts
#EXT-X-ENDLIST
";
        let drm_media = "\
#EXTM3U
#EXT-X-KEY:METHOD=SAMPLE-AES,KEYFORMAT=\"com.apple.streamingkeydelivery\",URI=\"skd://drm\"
#EXTINF:6.0,
seg0.ts
#EXT-X-ENDLIST
";

        let mut routes = HashMap::new();
        routes.insert("/master.m3u8".into(), master.as_bytes().to_vec());
        routes.insert("/high.m3u8".into(), high_media.as_bytes().to_vec());
        routes.insert("/key.bin".into(), key.to_vec());
        routes.insert("/seg0.ts".into(), seg0_enc);
        routes.insert("/seg1.ts".into(), seg1_enc);
        routes.insert("/drm.m3u8".into(), drm_media.as_bytes().to_vec());

        let (port, srv) = spawn_http_server(routes, 6);
        let dir = temp_dir("hls");
        let cfg = StreamIngestConfig::new(dir.clone(), "Nature Doc S01E01");
        let stop = AtomicBool::new(false);

        let summary =
            capture_stream(&format!("http://127.0.0.1:{port}/master.m3u8"), &cfg, &stop).unwrap();
        assert_eq!(summary.protocol, StreamProtocol::Hls);
        assert!(summary
            .selected_variant
            .as_deref()
            .is_some_and(|v| v.contains("1920x1080")));
        assert_eq!(summary.segments_captured, 2);
        assert_eq!(summary.aes128_decrypted_segments, 2);
        assert_eq!(summary.episodes_split, 2);
        assert_eq!(summary.output_files.len(), 2);
        assert!(summary.output_files[0].to_string_lossy().contains("S01E01"));
        assert!(summary.output_files[1].to_string_lossy().contains("S01E02"));
        assert_eq!(fs::read(&summary.output_files[0]).unwrap(), seg0_plain);
        assert_eq!(fs::read(&summary.output_files[1]).unwrap(), seg1_plain);

        // DRM-encrypted SAMPLE-AES playlist MUST fail loudly.
        let drm_err =
            capture_stream(&format!("http://127.0.0.1:{port}/drm.m3u8"), &cfg, &stop).unwrap_err();
        assert!(drm_err.contains("DRM-encrypted"), "got: {drm_err}");

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mpeg_dash_mpd_captures_highest_representation_and_rejects_widevine_drm() {
        let mpd = r#"<?xml version="1.0"?>
<MPD type="static">
  <Period>
    <AdaptationSet mimeType="video/mp4">
      <SegmentTemplate initialization="init_$RepresentationID$.mp4" media="seg_$RepresentationID$_$Number%03d$.m4s" startNumber="1" timescale="1000">
        <SegmentTimeline>
          <S t="0" d="2000" r="1"/>
        </SegmentTimeline>
      </SegmentTemplate>
      <Representation id="sd" bandwidth="1500000" width="854" height="480"/>
      <Representation id="uhd" bandwidth="15000000" width="3840" height="2160"/>
    </AdaptationSet>
  </Period>
</MPD>"#;
        let drm_mpd = r#"<MPD><ContentProtection schemeIdUri="urn:uuid:edef8ba9-79d6-4ace-a3c8-27dcd51d21ed"/></MPD>"#;
        assert!(check_dash_drm(drm_mpd).unwrap_err().contains("Widevine"));

        let mut routes = HashMap::new();
        routes.insert("/stream.mpd".into(), mpd.as_bytes().to_vec());
        routes.insert("/init_uhd.mp4".into(), b"FTYP_INIT".to_vec());
        routes.insert("/seg_uhd_001.m4s".into(), b"MOOF_1".to_vec());
        routes.insert("/seg_uhd_002.m4s".into(), b"MOOF_2".to_vec());

        let (port, srv) = spawn_http_server(routes, 4);
        let dir = temp_dir("dash");
        let cfg = StreamIngestConfig::new(dir.clone(), "Space Odyssey (2025)");
        let stop = AtomicBool::new(false);

        let summary =
            capture_stream(&format!("http://127.0.0.1:{port}/stream.mpd"), &cfg, &stop).unwrap();
        assert_eq!(summary.protocol, StreamProtocol::Dash);
        assert!(summary
            .selected_variant
            .as_deref()
            .is_some_and(|v| v.contains("3840x2160")));
        assert_eq!(summary.segments_captured, 2);
        assert!(summary.output_files[0].to_string_lossy().contains("Movies"));
        assert_eq!(
            fs::read(&summary.output_files[0]).unwrap(),
            b"FTYP_INITMOOF_1MOOF_2"
        );

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rtsp_interleaved_h264_fua_reassembly_and_teardown_work_e2e() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let read_cmd = |s: &mut TcpStream| -> String {
                let mut raw = Vec::new();
                let mut b = [0u8; 1];
                while s.read_exact(&mut b).is_ok() {
                    raw.push(b[0]);
                    if raw.len() >= 4 && &raw[raw.len() - 4..] == b"\r\n\r\n" {
                        break;
                    }
                }
                String::from_utf8_lossy(&raw).into_owned()
            };
            // OPTIONS
            let _ = read_cmd(&mut s);
            s.write_all(b"RTSP/1.0 200 OK\r\nCSeq: 1\r\nPublic: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n\r\n").unwrap();
            // DESCRIBE with sprop-parameter-sets (SPS=[0x67,0x42,0x00,0x1F], PPS=[0x68,0xCE])
            let _ = read_cmd(&mut s);
            let sdp = "v=0\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\na=fmtp:96 sprop-parameter-sets=Z0IAHw==,aM4=\r\na=control:track1\r\n";
            s.write_all(format!("RTSP/1.0 200 OK\r\nCSeq: 2\r\nContent-Type: application/sdp\r\nContent-Length: {}\r\n\r\n{sdp}", sdp.len()).as_bytes()).unwrap();
            // SETUP
            let _ = read_cmd(&mut s);
            s.write_all(b"RTSP/1.0 200 OK\r\nCSeq: 3\r\nSession: 424242\r\nTransport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n\r\n").unwrap();
            // PLAY -> send 2 FU-A interleaved RTP fragments reconstructing IDR NAL `[0x65, 0x11, 0x22, 0x33, 0x44]`
            let _ = read_cmd(&mut s);
            s.write_all(b"RTSP/1.0 200 OK\r\nCSeq: 4\r\nSession: 424242\r\n\r\n").unwrap();
            let send_rtp = |s: &mut TcpStream, payload: &[u8]| {
                let mut pkt = vec![0x80, 96, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1];
                pkt.extend_from_slice(payload);
                let mut frame = vec![b'$', 0u8];
                frame.extend_from_slice(&(pkt.len() as u16).to_be_bytes());
                frame.extend_from_slice(&pkt);
                s.write_all(&frame).unwrap();
            };
            // FU-A start (0x7C = NRI=3|28, 0x85 = S=1|IDR=5) + [0x11, 0x22]
            send_rtp(&mut s, &[0x7C, 0x85, 0x11, 0x22]);
            // FU-A end   (0x7C, 0x45 = E=1|IDR=5) + [0x33, 0x44]
            send_rtp(&mut s, &[0x7C, 0x45, 0x33, 0x44]);
            // TEARDOWN
            let td = read_cmd(&mut s);
            assert!(td.starts_with("TEARDOWN"));
            s.write_all(b"RTSP/1.0 200 OK\r\nCSeq: 5\r\nSession: 424242\r\n\r\n").unwrap();
        });

        let dir = temp_dir("rtsp");
        let mut cfg = StreamIngestConfig::new(dir.clone(), "Studio Cam");
        cfg.max_segments = Some(2);
        let stop = AtomicBool::new(false);
        let summary =
            capture_stream(&format!("rtsp://127.0.0.1:{port}/live"), &cfg, &stop).unwrap();
        assert_eq!(summary.protocol, StreamProtocol::Rtsp);
        assert_eq!(summary.segments_captured, 2);
        let bytes = fs::read(&summary.output_files[0]).unwrap();
        assert_eq!(
            bytes,
            vec![
                0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1F, // SPS from SDP
                0, 0, 0, 1, 0x68, 0xCE,             // PPS from SDP
                0, 0, 0, 1, 0x65, 0x11, 0x22, 0x33, 0x44, // Reassembled FU-A IDR
            ]
        );
        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mpegts_scrambling_and_drm_black_frame_guard_catch_protected_streams() {
        let mut clean = Vec::new();
        for _ in 0..8 {
            clean.extend_from_slice(&make_ts_packet(0x0100, 0, 0x55));
        }
        assert!(check_mpegts_scrambling(&clean).is_ok());

        let mut scrambled = Vec::new();
        for _ in 0..8 {
            scrambled.extend_from_slice(&make_ts_packet(0x0100, 0b10, 0x55));
        }
        assert!(check_mpegts_scrambling(&scrambled)
            .unwrap_err()
            .contains("Encrypted/scrambled"));

        let mut guard = DrmBlackFrameGuard::new(10, 3);
        guard.observe(4, 6, true).unwrap();
        guard.observe(3, 5, true).unwrap();
        assert!(!guard.is_tripped());
        let err = guard.observe(2, 4, true).unwrap_err();
        assert!(err.contains("DRM black-frame guard tripped"));
        assert!(guard.is_tripped());
    }

    fn spawn_concurrent_http_server(
        routes: HashMap<String, Vec<u8>>,
        max_requests: usize,
        per_segment_delay: Duration,
    ) -> (u16, std::sync::Arc<AtomicUsize>, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let routes = std::sync::Arc::new(routes);
        let active = std::sync::Arc::new(AtomicUsize::new(0));
        let max_concurrent = std::sync::Arc::new(AtomicUsize::new(0));
        let max_c_ret = max_concurrent.clone();
        let handle = std::thread::spawn(move || {
            let mut workers = Vec::with_capacity(max_requests);
            for _ in 0..max_requests {
                let Ok((mut s, _)) = listener.accept() else {
                    break;
                };
                let _ = s.set_nodelay(true);
                let r = routes.clone();
                let act = active.clone();
                let peak = max_concurrent.clone();
                workers.push(std::thread::spawn(move || {
                    let mut req = [0u8; 2048];
                    let n = s.read(&mut req).unwrap_or(0);
                    let first_line = String::from_utf8_lossy(&req[..n])
                        .lines()
                        .next()
                        .unwrap_or("")
                        .to_owned();
                    let path = first_line
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or("/")
                        .to_owned();
                    if path.contains("seg") && !per_segment_delay.is_zero() {
                        let cur = act.fetch_add(1, Ordering::SeqCst) + 1;
                        let mut prev = peak.load(Ordering::SeqCst);
                        while cur > prev {
                            match peak.compare_exchange(
                                prev,
                                cur,
                                Ordering::SeqCst,
                                Ordering::SeqCst,
                            ) {
                                Ok(_) => break,
                                Err(p) => prev = p,
                            }
                        }
                        std::thread::sleep(per_segment_delay);
                        act.fetch_sub(1, Ordering::SeqCst);
                    }
                    let mut resp = Vec::new();
                    if let Some(body) = r.get(&path) {
                        resp.extend_from_slice(
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            )
                            .as_bytes(),
                        );
                        resp.extend_from_slice(body);
                    } else {
                        resp.extend_from_slice(
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                    }
                    let _ = s.write_all(&resp);
                }));
            }
            for w in workers {
                let _ = w.join();
            }
        });
        (port, max_c_ret, handle)
    }

    #[test]
    fn four_x_parallel_hls_and_dash_capture_with_subtitles_and_extra_audio_tracks() {
        // 8 delayed HLS segments + WebVTT subtitle rendition + alternate Spanish audio rendition.
        let mut routes = HashMap::new();
        let master = "\
#EXTM3U
#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aud\",NAME=\"Spanish\",LANGUAGE=\"es\",URI=\"audio_es.m3u8\"
#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID=\"subs\",NAME=\"English\",LANGUAGE=\"en\",URI=\"sub_en.m3u8\"
#EXT-X-STREAM-INF:BANDWIDTH=6000000,RESOLUTION=1920x1080,AUDIO=\"aud\",SUBTITLES=\"subs\"
video.m3u8
";
        let mut video_pl = String::from("#EXTM3U\n#EXT-X-TARGETDURATION:4\n");
        let mut expected_video = Vec::new();
        for i in 0..8usize {
            let pkt = make_ts_packet(0x0100, 0, (0x10 + i) as u8);
            expected_video.extend_from_slice(&pkt);
            let name = format!("seg{i}.ts");
            routes.insert(format!("/{name}"), pkt.to_vec());
            video_pl.push_str(&format!("#EXTINF:4.0,\n{name}\n"));
        }
        video_pl.push_str("#EXT-X-ENDLIST\n");

        let sub_pl = "#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4.0,\nsub0.vtt\n#EXT-X-ENDLIST\n";
        let sub_vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:03.500\nHello parallel world\n";
        let aud_pl = "#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4.0,\naud_es0.ts\n#EXT-X-ENDLIST\n";
        let aud_pkt = make_ts_packet(0x0101, 0, 0xCC);

        routes.insert("/master.m3u8".into(), master.as_bytes().to_vec());
        routes.insert("/video.m3u8".into(), video_pl.as_bytes().to_vec());
        routes.insert("/sub_en.m3u8".into(), sub_pl.as_bytes().to_vec());
        routes.insert("/sub0.vtt".into(), sub_vtt.as_bytes().to_vec());
        routes.insert("/audio_es.m3u8".into(), aud_pl.as_bytes().to_vec());
        routes.insert("/aud_es0.ts".into(), aud_pkt.to_vec());

        // 1x sequential baseline vs 4x parallel with 120 ms server segment latency:
        // 1x takes >= 960 ms (peak concurrency 1); 4x parallel achieves peak concurrency == 4 and ~3-4x speedup!
        let delay = Duration::from_millis(120);
        let (port_1x, peak_1x, srv_1x) = spawn_concurrent_http_server(routes.clone(), 14, delay);
        let dir_1x = temp_dir("hls-1x");
        let mut cfg_1x = StreamIngestConfig::new(dir_1x.clone(), "Parallel Proof (2026)");
        cfg_1x.parallel_segments = 1;
        let stop = AtomicBool::new(false);
        let t1 = Instant::now();
        let sum_1x =
            capture_stream(&format!("http://127.0.0.1:{port_1x}/master.m3u8"), &cfg_1x, &stop)
                .expect("1x HLS capture");
        let dur_1x = t1.elapsed();
        srv_1x.join().unwrap();

        let (port_4x, peak_4x, srv_4x) = spawn_concurrent_http_server(routes, 14, delay);
        let dir_4x = temp_dir("hls-4x");
        let cfg_4x = StreamIngestConfig::new(dir_4x.clone(), "Parallel Proof (2026)");
        assert_eq!(cfg_4x.parallel_segments, 4);
        let t4 = Instant::now();
        let sum_4x =
            capture_stream(&format!("http://127.0.0.1:{port_4x}/master.m3u8"), &cfg_4x, &stop)
                .expect("4x HLS capture");
        let dur_4x = t4.elapsed();
        srv_4x.join().unwrap();

        let p1 = peak_1x.load(Ordering::SeqCst);
        let p4 = peak_4x.load(Ordering::SeqCst);
        eprintln!(
            "[4x PARALLEL STREAM BENCH] 1x={:.1}ms (peak_inflight={p1}) vs 4x={:.1}ms (peak_inflight={p4}, speedup={:.2}x)",
            dur_1x.as_secs_f64() * 1000.0,
            dur_4x.as_secs_f64() * 1000.0,
            dur_1x.as_secs_f64() / dur_4x.as_secs_f64().max(0.001)
        );
        assert_eq!(p1, 1, "1x baseline must fetch strictly sequentially");
        assert!(p4 >= 3, "4x parallel capture must sustain >= 3 concurrent in-flight fetches, got {p4}");
        assert_eq!(sum_4x.parallel_workers_used, 4);
        assert_eq!(sum_4x.segments_captured, 8);
        assert_eq!(
            fs::read(&sum_4x.output_files[0]).unwrap(),
            expected_video,
            "4x parallel segmented capture must assemble bytes in exact sequence order"
        );
        assert_eq!(
            fs::read(&sum_1x.output_files[0]).unwrap(),
            fs::read(&sum_4x.output_files[0]).unwrap()
        );
        assert!(
            dur_4x * 2 < dur_1x,
            "4x parallel capture ({dur_4x:?}) must achieve >2x measured speedup over 1x ({dur_1x:?})"
        );
        assert_eq!(sum_4x.subtitle_files.len(), 1);
        let srt = fs::read_to_string(&sum_4x.subtitle_files[0]).unwrap();
        assert!(srt.contains("00:00:01,000 --> 00:00:03,500") && srt.contains("Hello parallel world"));
        assert_eq!(sum_4x.extra_audio_files.len(), 1);
        assert_eq!(fs::read(&sum_4x.extra_audio_files[0]).unwrap(), aud_pkt);

        let _ = fs::remove_dir_all(&dir_1x);
        let _ = fs::remove_dir_all(&dir_4x);
    }
}
