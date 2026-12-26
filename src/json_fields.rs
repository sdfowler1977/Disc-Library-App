//! Duplicate field checks before JSON object deserialization.

pub fn check_no_duplicate_keys(raw: &[u8]) -> Result<(), String> {
    let Ok(text) = std::str::from_utf8(raw) else {
        return Ok(());
    };
    let bytes = text.as_bytes();
    let mut stack: Vec<Option<(std::collections::BTreeSet<String>, bool)>> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b'{' => {
                if let Some(Some((_, exp))) = stack.last_mut() {
                    *exp = false;
                }
                stack.push(Some((std::collections::BTreeSet::new(), true)));
                i += 1;
            }
            b'}' => {
                let _ = stack.pop();
                i += 1;
            }
            b'[' => {
                if let Some(Some((_, exp))) = stack.last_mut() {
                    *exp = false;
                }
                stack.push(None);
                i += 1;
            }
            b']' => {
                let _ = stack.pop();
                i += 1;
            }
            b',' => {
                if let Some(Some((_, exp))) = stack.last_mut() {
                    *exp = true;
                }
                i += 1;
            }
            b'"' => {
                let start = i;
                i += 1;
                while i < bytes.len() {
                    match bytes[i] {
                        b'\\' => i = (i + 2).min(bytes.len()),
                        b'"' => {
                            i += 1;
                            break;
                        }
                        _ => i += 1,
                    }
                }
                if let Some(Some((seen, exp))) = stack.last_mut() {
                    if *exp {
                        *exp = false;
                        if let Ok(decoded) = serde_json::from_str::<String>(&text[start..i]) {
                            if !seen.insert(decoded.clone()) {
                                return Err(format!("Duplicate JSON key {decoded:?}"));
                            }
                        }
                    }
                }
            }
            _ => i += 1,
        }
    }
    Ok(())
}
