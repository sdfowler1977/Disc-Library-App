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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_files_with_the_same_bytes_answer_alike() {
        let directory = std::env::temp_dir().join("disc-library-content-fingerprint");
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).expect("the directory is made");
        let first = directory.join("first.bin");
        let second = directory.join("second.bin");
        let body = b"the same bytes in two files".to_vec();
        std::fs::write(&first, &body).expect("the first file is written");
        std::fs::write(&second, &body).expect("the second file is written");
        let size = body.len() as u64;
        assert_eq!(
            fingerprint(&first, size).expect("the fingerprint is taken"),
            fingerprint(&second, size).expect("the fingerprint is taken")
        );
        assert_eq!(
            content_digest(&first).expect("the digest is taken"),
            content_digest(&second).expect("the digest is taken")
        );
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn two_files_with_different_bytes_answer_differently() {
        let directory = std::env::temp_dir().join("disc-library-content-fingerprint-differ");
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).expect("the directory is made");
        let first = directory.join("first.bin");
        let second = directory.join("second.bin");
        std::fs::write(&first, b"one body").expect("the first file is written");
        std::fs::write(&second, b"another body").expect("the second file is written");
        assert_ne!(
            fingerprint(&first, 8).expect("the fingerprint is taken"),
            fingerprint(&second, 12).expect("the fingerprint is taken")
        );
        assert_ne!(
            content_digest(&first).expect("the digest is taken"),
            content_digest(&second).expect("the digest is taken")
        );
        let _ = std::fs::remove_dir_all(&directory);
    }
}
