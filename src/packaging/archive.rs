//! The Unix `ar` archive container, the shell every Debian package is built
//! in: a global `!<arch>` banner, then one header and one padded body per
//! member. The writer and reader carry no external tool: Debian, and the test
//! harnesses that check it, never spawn `ar`.

/// The global archive banner.
const BANNER: &[u8; 8] = b"!<arch>\n";

/// The two-byte magic that terminates every member header.
const HEADER_MAGIC: [u8; 2] = [b'`', b'\n'];

/// One archive member: a name and its bytes.
pub struct ArMember<'a> {
    pub name: &'a str,
    pub data: &'a [u8],
    pub mode: u32,
}

/// Write one space-padded fixed-width field.
fn write_field(field: &mut [u8], text: &str) {
    let bytes = text.as_bytes();
    let count = bytes.len().min(field.len());
    field[..count].copy_from_slice(&bytes[..count]);
    for slot in &mut field[count..] {
        *slot = b' ';
    }
}

/// Read one fixed-width field, trimming the padding.
fn read_field(field: &[u8]) -> Result<String, String> {
    let text = std::str::from_utf8(field).map_err(|e| format!("The ar field is not text: {e}"))?;
    Ok(text.trim().to_string())
}

/// Build an ar archive: the banner, then one member per entry. A member name
/// longer than sixteen bytes travels in the count scheme - the name field
/// holds `/count`, the name bytes and one padding byte follow the header, and
/// the size field still counts only the member body. Member bodies are padded
/// to an even size with a newline, as the format requires.
pub fn build(members: &[ArMember]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(BANNER);
    for member in members {
        let name = member.name.as_bytes();
        let long = name.len() > 16;
        let mut header = [0u8; 60];
        if long {
            write_field(&mut header[..16], &format!("/{}\n", name.len()));
        } else {
            write_field(&mut header[..16], member.name);
        }
        write_field(&mut header[16..28], "0");
        write_field(&mut header[28..34], "0");
        write_field(&mut header[34..40], "0");
        write_field(&mut header[40..48], &format!("{:o}", member.mode));
        write_field(&mut header[48..58], &member.data.len().to_string());
        header[58..60].copy_from_slice(&HEADER_MAGIC);
        out.extend_from_slice(&header);
        if long {
            out.extend_from_slice(name);
            if name.len() % 2 != 0 {
                out.push(b' ');
            }
        }
        out.extend_from_slice(member.data);
        if member.data.len() % 2 != 0 {
            out.push(b'\n');
        }
    }
    out
}

/// One member read back from an archive.
#[derive(Debug)]
pub struct ParsedMember {
    pub name: String,
    pub mode: u32,
    pub data: Vec<u8>,
}

/// Parse an ar archive and return its members in order.
pub fn parse(data: &[u8]) -> Result<Vec<ParsedMember>, String> {
    if data.len() < BANNER.len() {
        return Err("The ar archive is shorter than its banner".into());
    }
    if &data[..BANNER.len()] != BANNER {
        return Err("The ar archive does not open with the arch banner".into());
    }
    let mut members = Vec::new();
    let mut offset = BANNER.len();
    while offset < data.len() {
        if offset + 60 > data.len() {
            return Err("An ar member header is truncated".into());
        }
        let header = &data[offset..offset + 60];
        if header[58..60] != HEADER_MAGIC {
            return Err(format!(
                "The ar member header at byte {offset} lacks the backslash-newline magic"
            ));
        }
        let name_field = read_field(&header[..16])?;
        let mode = read_field(&header[40..48])?;
        let size: usize = read_field(&header[48..58])?
            .parse()
            .map_err(|e| format!("The ar member size is not a number: {e}"))?;
        let body = offset + 60;
        let (name, data_start) = if let Some(length) = name_field.strip_prefix('/') {
            let count: usize = length
                .trim()
                .parse()
                .map_err(|e| format!("The ar long-name length is not a number: {e}"))?;
            if body + count > data.len() {
                return Err("An ar long-name block runs past the archive".into());
            }
            let name = String::from_utf8_lossy(&data[body..body + count]).trim().to_string();
            (name, body + count + count % 2)
        } else {
            (name_field, body)
        };
        if data_start + size > data.len() {
            return Err("An ar member body runs past the archive".into());
        }
        members.push(ParsedMember {
            name,
            mode: u32::from_str_radix(&mode, 8).unwrap_or(0),
            data: data[data_start..data_start + size].to_vec(),
        });
        offset = data_start + size;
        if size % 2 != 0 {
            offset += 1;
        }
    }
    Ok(members)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_archive_round_trips_through_the_reader() {
        let members = vec![
            ArMember { name: "debian-binary", data: b"2.0\n", mode: 0o100644 },
            ArMember { name: "control.tar.gz", data: b"compressed control", mode: 0o100644 },
            ArMember { name: "data.tar.gz", data: b"compressed data with odd length", mode: 0o100644 },
        ];
        let archive = build(&members);
        assert!(archive.starts_with(BANNER));
        let parsed = parse(&archive).expect("the archive parses");
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0].name, "debian-binary");
        assert_eq!(parsed[0].data, b"2.0\n");
        assert_eq!(parsed[0].mode, 0o100644);
        assert_eq!(parsed[1].name, "control.tar.gz");
        assert_eq!(parsed[2].name, "data.tar.gz");
        assert_eq!(parsed[2].data, b"compressed data with odd length");
    }

    #[test]
    fn a_missing_banner_is_refused() {
        let error = parse(b"not an ar archive at all").expect_err("the banner is refused");
        assert!(error.contains("banner"), "{error}");
    }

    #[test]
    fn a_long_name_uses_the_count_scheme() {
        let name = "a.member.name.that.is.long.tar.gz";
        let members = vec![ArMember { name, data: b"payload", mode: 0o100644 }];
        let archive = build(&members);
        let parsed = parse(&archive).expect("the archive parses");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, name);
        assert_eq!(parsed[0].data, b"payload");
    }
}