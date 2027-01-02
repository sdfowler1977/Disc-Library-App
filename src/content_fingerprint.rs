//! The structural fingerprint and the content digest of a file.
//!
//! The two hashes here are the ones the catalog and the music-video ripper
//! both need: the fingerprint is a cheap first pass over a large file, and
//! the digest is the final word. Both are computed from the file's own
//! bytes, so two copies of the same recording answer alike whichever
//! surface asks.
//!
//! The implementation lives here so that every caller reads the same
//! algorithm: a file that the catalog holds and a clip that the ripper
//! produced are compared by the same rule.

use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

/// Bytes read per chunk while a file is hashed.
const CHUNK: usize = 1024 * 1024;

/// The window sampled at the head, the middle and the tail of a file for
/// its structural fingerprint.
const FINGERPRINT_WINDOW: u64 = 64 * 1024;

/// The full content digest of a file: the SHA-256 of every byte, read in
/// fixed-size chunks so a large rip is never held in memory.
pub fn content_digest(path: &std::path::Path) -> Result<String, String> {
    content_digest_with_check(path, || Ok(()))
}

/// Allow a media job to stop between reads of a feature-length source.
pub fn content_digest_with_check(
    path: &std::path::Path,
    check: impl Fn() -> Result<(), String>,
) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; CHUNK];
    loop {
        check()?;
        let read = file
            .read(&mut buffer)
            .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

/// The structural fingerprint of a file: its size together with the
/// digest of a window at the head, the middle and the tail.
///
/// Two files with the same fingerprint and size share those sampled
/// regions byte for byte. The fingerprint proves that much and no more:
/// bytes outside the windows may differ, and a re-encoded file shares
/// nothing with its source. It is a cheap first pass over a large
/// library; the content digest is the final word.
pub fn fingerprint(path: &std::path::Path, size: u64) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut digest = Sha256::new();
    digest.update(size.to_be_bytes());
    let middle = size / 2;
    let windows = [
        0u64,
        middle.saturating_sub(FINGERPRINT_WINDOW / 2),
        size.saturating_sub(FINGERPRINT_WINDOW),
    ];
    for start in windows {
        let len = FINGERPRINT_WINDOW.min(size.saturating_sub(start));
        let mut window = vec![0u8; len as usize];
        if len > 0 {
            file.seek(SeekFrom::Start(start))
                .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
            file.read_exact(&mut window)
                .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        }
        digest.update(&window);
    }
    Ok(format!("{:x}", digest.finalize()))
}

