//! Document resource loading with separate local and network trust boundaries.
use std::path::{Component, Path, PathBuf};

/// Resolve one reference against the document location.
pub fn resolve_reference(base: &str, reference: &str) -> String {
    let reference = reference.trim();
    if reference.is_empty() {
        return base.to_string();
    }
    let lower = reference.to_ascii_lowercase();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("file://")
        || lower.starts_with("data:")
    {
        return reference.to_string();
    }
    if reference.starts_with("//") {
        if let Some((scheme, _)) = base.split_once("://") {
            return format!("{scheme}:{reference}");
        }
    }
    if reference.starts_with('/') {
        if let Some((scheme, rest)) = base.split_once("://") {
            if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
                return format!(
                    "{scheme}://{}{}",
                    rest.split('/').next().unwrap_or(""),
                    reference
                );
            }
        }
        return reference.to_string();
    }
    if let Some((scheme, rest)) = base.split_once("://") {
        if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
            let authority = rest.split('/').next().unwrap_or("");
            let path = rest[authority.len()..]
                .split(['?', '#'])
                .next()
                .unwrap_or("");
            let dir = path.rsplit_once('/').map(|(p, _)| p).unwrap_or("");
            return format!("{scheme}://{authority}{dir}/{reference}");
        }
    }
    let path = local_path(base).unwrap_or_else(|_| PathBuf::from(base));
    path.parent()
        .unwrap_or(Path::new(""))
        .join(reference)
        .to_string_lossy()
        .into_owned()
}

fn local_path(input: &str) -> super::R<PathBuf> {
    if let Some(rest) = input.strip_prefix("file://") {
        let path = if let Some(path) = rest.strip_prefix("localhost/") {
            format!("/{path}")
        } else {
            rest.to_owned()
        };
        if !path.starts_with('/') {
            return Err("File URL must name an absolute local path".into());
        }
        return Ok(PathBuf::from(percent_decode(&path)?));
    }
    if input.contains("://") || input.to_ascii_lowercase().starts_with("data:") {
        return Err("Document is not a local file".into());
    }
    Ok(PathBuf::from(input))
}

fn percent_decode(input: &str) -> super::R<String> {
    let mut bytes = Vec::new();
    let mut it = input.as_bytes().iter().copied();
    while let Some(c) = it.next() {
        if c == b'%' {
            let a = it.next().ok_or("Incomplete file URL escape")?;
            let b = it.next().ok_or("Incomplete file URL escape")?;
            let hex = |x: u8| (x as char).to_digit(16).ok_or("Invalid file URL escape");
            let value = (hex(a)? * 16 + hex(b)?) as u8;
            if value == 0 {
                return Err("NUL in file URL".into());
            }
            bytes.push(value);
        } else {
            bytes.push(c);
        }
    }
    String::from_utf8(bytes).map_err(|_| "File URL is not UTF-8".into())
}

fn read_local(path: &Path, root: Option<&Path>) -> super::R<Vec<u8>> {
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err("Parent traversal in file path".into());
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| e.to_string())?
            .join(path)
    };
    let mut cursor = PathBuf::new();
    for component in absolute.components() {
        cursor.push(component);
        if std::fs::symlink_metadata(&cursor)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false)
        {
            return Err("Symbolic links are not permitted in document paths".into());
        }
    }
    let canonical = absolute
        .canonicalize()
        .map_err(|e| format!("reading {}: {e}", absolute.display()))?;
    if let Some(root) = root {
        let root = root.canonicalize().map_err(|e| e.to_string())?;
        if !canonical.starts_with(root) {
            return Err("Reference escapes local document directory".into());
        }
    }
    std::fs::read(&canonical).map_err(|e| format!("reading {}: {e}", canonical.display()))
}

/// Load an explicitly selected document or resource.
pub fn load_resource(url: &str) -> super::R<Vec<u8>> {
    let url = url.trim();
    if url.is_empty() {
        return Err("A web page source needs a url".into());
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        return crate::stream_ingest::fetch_public_web_url(url, super::FETCH_TIMEOUT);
    }
    if let Some((header, body)) = url.strip_prefix("data:").and_then(|s| s.split_once(',')) {
        return if header.to_ascii_lowercase().contains(";base64") {
            decode_base64(body).ok_or("Invalid base64 data URL".into())
        } else {
            Ok(body.as_bytes().to_vec())
        };
    }
    let path = local_path(url)?;
    read_local(&path, None)
}

/// Load a reference using the document's authority, not the reference's authority.
pub(super) fn load_reference(document: &str, resolved: &str) -> super::R<Vec<u8>> {
    let lower = resolved.to_ascii_lowercase();
    if lower.starts_with("data:") {
        return load_resource(resolved);
    }
    if document.starts_with("http://") || document.starts_with("https://") {
        if !lower.starts_with("http://") && !lower.starts_with("https://") {
            return Err("Remote document cannot read local files".into());
        }
        return load_resource(resolved);
    }
    let document_path = local_path(document)?;
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return load_resource(resolved);
    }
    let path = local_path(resolved)?;
    let root = document_path.parent().unwrap_or(Path::new("."));
    read_local(&path, Some(root))
}

fn decode_base64(text: &str) -> Option<Vec<u8>> {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut accumulator = 0u32;
    let mut held = 0u32;
    let mut out = Vec::new();
    for character in text.bytes() {
        if character == b'=' {
            break;
        }
        let value = ALPHABET.iter().position(|entry| *entry == character)? as u32;
        accumulator = (accumulator << 6) | value;
        held += 6;
        if held >= 8 {
            held -= 8;
            out.push(((accumulator >> held) & 0xff) as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn remote_cannot_read_files() {
        assert!(load_reference("https://example.org/page", "file:///etc/passwd").is_err());
        assert!(load_reference("https://example.org/page", "/etc/passwd").is_err());
    }
    #[test]
    fn local_relative_read_and_traversal() {
        let root = std::env::temp_dir().join(format!("disc-resource-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("page.html"), "page").unwrap();
        std::fs::write(root.join("image.bin"), "image").unwrap();
        let doc = root.join("page.html").to_string_lossy().into_owned();
        assert_eq!(
            load_reference(&doc, &resolve_reference(&doc, "image.bin")).unwrap(),
            b"image"
        );
        assert!(load_reference(&doc, &format!("{}/../outside", root.display())).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }
}
