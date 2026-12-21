//! Broadcast caption and timed-text interchange.
use super::{Cea608, Cea708, Cue, R};

const FRAME_NUM: u64 = 30_000;
const FRAME_DEN_MS: u64 = 1_001_000;

fn frame_ms(frame: u64) -> u64 {
    ((frame as u128 * FRAME_DEN_MS as u128 + (FRAME_NUM / 2) as u128) / FRAME_NUM as u128)
        .min(u64::MAX as u128) as u64
}

fn ms_frame(ms: u64) -> u64 {
    ((ms as u128 * FRAME_NUM as u128 + (FRAME_DEN_MS / 2) as u128) / FRAME_DEN_MS as u128)
        .min(u64::MAX as u128) as u64
}

fn parse_frame_time(value: &str) -> R<u64> {
    let (clock, sep, ff) = if let Some((a, b)) = value.rsplit_once(';') {
        (a, ';', b)
    } else if let Some((a, b)) = value.rsplit_once(':') {
        (a, ':', b)
    } else {
        return Err(format!("invalid caption timecode: {value}"));
    };
    let parts: Vec<_> = clock.split(':').collect();
    if parts.len() != 3
        || parts
            .iter()
            .any(|s| s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()))
        || ff.is_empty()
        || !ff.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(format!("invalid caption timecode: {value}"));
    }
    let parse = |s: &str| {
        s.parse::<u64>()
            .map_err(|_| format!("caption timecode overflow: {value}"))
    };
    let (h, m, s, f) = (
        parse(parts[0])?,
        parse(parts[1])?,
        parse(parts[2])?,
        parse(ff)?,
    );
    if m > 59 || s > 59 || f > 29 || (sep == ';' && m % 10 != 0 && s == 0 && f < 2) {
        return Err(format!("invalid caption timecode frame: {value}"));
    }
    let minutes = h
        .checked_mul(60)
        .and_then(|n| n.checked_add(m))
        .ok_or("caption timecode overflow")?;
    let nominal = h
        .checked_mul(108_000)
        .and_then(|n| n.checked_add(m * 1800))
        .and_then(|n| n.checked_add(s * 30 + f))
        .ok_or("caption timecode overflow")?;
    let frames = if sep == ';' {
        nominal.saturating_sub(2 * (minutes - minutes / 10))
    } else {
        nominal
    };
    Ok(frame_ms(frames))
}

fn format_frame_time(ms: u64) -> String {
    let frames = ms_frame(ms);
    let ten = frames / 17_982;
    let rem = frames % 17_982;
    let dropped = 18 * ten + 2 * (rem.saturating_sub(2) / 1798);
    let label = frames.saturating_add(dropped);
    format!(
        "{:02}:{:02}:{:02};{:02}",
        label / 108_000,
        (label / 1800) % 60,
        (label / 30) % 60,
        label % 30
    )
}

fn odd_parity(value: u8) -> u8 {
    let seven = value & 0x7f;
    seven | if seven.count_ones() % 2 == 0 { 0x80 } else { 0 }
}

fn append_word(out: &mut String, a: u8, b: u8) {
    if !out.ends_with('\t') {
        out.push(' ');
    }
    out.push_str(&format!("{:02x}{:02x}", odd_parity(a), odd_parity(b)));
}

fn cea608_words(ch: char) -> Option<Vec<(u8, u8)>> {
    for code in 0x20..=0x7f {
        if super::cea608_basic(code) == ch {
            return Some(vec![(code, 0)]);
        }
    }
    for code in 0x30..=0x3f {
        if super::cea608_special(code) == ch {
            return Some(vec![(0x11, code)]);
        }
    }
    for family in [0x12, 0x13] {
        for code in 0x20..=0x3f {
            if super::cea608_extended(family, code) == ch {
                return Some(vec![(b'?', 0), (family, code)]);
            }
        }
    }
    None
}

fn line_words(line: &str, second_channel: bool) -> Option<Vec<(u8, u8)>> {
    let mut out = Vec::new();
    let mut pending = None;
    for ch in line.chars() {
        let words = cea608_words(ch)?;
        if words.len() == 1 && words[0].0 >= 0x20 {
            let byte = words[0].0;
            if let Some(first) = pending.take() {
                out.push((first, byte));
            } else {
                pending = Some(byte);
            }
            continue;
        }
        if let Some(first) = pending.take() {
            out.push((first, 0));
        }
        for (a, b) in words {
            out.push((if second_channel && a < 0x20 { a + 8 } else { a }, b));
        }
    }
    if let Some(first) = pending {
        out.push((first, 0));
    }
    Some(out)
}

fn cue_text(cue: &super::Cea608Cue) -> Cue {
    cue_text_field(cue, 0)
}

fn cue_text_field(cue: &super::Cea608Cue, field_offset: u8) -> Cue {
    let mut result = Cue::new(cue.start_ms, cue.end_ms, cue.rows.join("\n"));
    result.identifier = Some(format!("CC{}", cue.channel + field_offset));
    result
}

/// Parse Scenarist SCC's frame-timed 608 words, retaining the caption channel in each cue identifier.
pub fn parse_scc(input: &str) -> R<Vec<Cue>> {
    let mut decoders = [Cea608::new(1), Cea608::new(2)];
    let mut cues = Vec::new();
    let mut last = 0;
    let mut saw_header = false;
    for (line_no, line) in input.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("Scenarist_SCC") {
            saw_header = true;
            continue;
        }
        let (clock, words) = line
            .split_once(char::is_whitespace)
            .ok_or_else(|| format!("SCC line {} has no data", line_no + 1))?;
        let start = parse_frame_time(clock)?;
        for (offset, word) in words.split_whitespace().enumerate() {
            if word.len() != 4 || !word.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!("SCC line {} contains invalid word", line_no + 1));
            }
            let a = u8::from_str_radix(&word[..2], 16).map_err(|e| e.to_string())?;
            let b = u8::from_str_radix(&word[2..], 16).map_err(|e| e.to_string())?;
            let at = frame_ms(ms_frame(start).saturating_add(offset as u64));
            last = last.max(at);
            for decoder in &mut decoders {
                cues.extend(decoder.feed(&[(a, b)], at).iter().map(cue_text));
            }
        }
    }
    if !saw_header {
        return Err("missing Scenarist_SCC header".into());
    }
    for decoder in &mut decoders {
        cues.extend(decoder.flush(last.saturating_add(1)).iter().map(cue_text));
    }
    cues.sort_by_key(|c| c.start_ms);
    Ok(cues)
}

/// Encode representable 608 text as pop-on SCC captions on CC1 or CC2.
/// Inputs must first pass the checked writer's representability check.
fn scc_events(cues: &[Cue]) -> R<Vec<(u64, (u8, u8))>> {
    let mut plans = Vec::new();
    let mut ordered: Vec<&Cue> = cues.iter().collect();
    ordered.sort_by_key(|cue| cue.start_ms);
    for cue in ordered {
        let channel = if cue.identifier.as_deref() == Some("CC2") {
            0x1c
        } else {
            0x14
        };
        let text = cue.plain_text();
        let lines: Vec<&str> = text.lines().collect();
        let mut words = vec![(channel, 0x20), (channel, 0x2e)];
        for (index, line) in lines.iter().enumerate() {
            let row = 15 - lines.len() + index;
            let (base, row_code) = [
                (0x11, 0x40),
                (0x11, 0x60),
                (0x12, 0x40),
                (0x12, 0x60),
                (0x15, 0x40),
                (0x15, 0x60),
                (0x16, 0x40),
                (0x16, 0x60),
                (0x17, 0x40),
                (0x17, 0x60),
                (0x10, 0x40),
                (0x13, 0x40),
                (0x13, 0x60),
                (0x14, 0x40),
                (0x14, 0x60),
            ][row];
            words.push((if channel == 0x1c { base + 8 } else { base }, row_code));
            words.extend(
                line_words(line, channel == 0x1c).ok_or("unrepresentable CEA-608 character")?,
            );
        }
        words.push((channel, 0x2f));
        plans.push((ms_frame(cue.start_ms), ms_frame(cue.end_ms), channel, words));
    }
    let mut occupied = std::collections::HashSet::new();
    for (start, end, _, _) in &plans {
        if !occupied.insert(*start) || !occupied.insert(*end) {
            return Err("two SCC display events require the same frame".into());
        }
    }
    let mut events = Vec::new();
    let mut prior = [None, None];
    for (start, end, channel, words) in &plans {
        let channel_index = if *channel == 0x1c { 1 } else { 0 };
        // The words that load a caption live on the frames before it
        // appears. A cue at frame zero holds no frames before it, so the
        // words that do not fit share frame zero itself: the reader
        // carries every word of a frame in the order the file holds it,
        // and a cue's own words are written before the command that shows
        // it, so a cue at zero keeps its timing.
        let mut candidate = start.checked_sub(1);
        let mut placed: Vec<(u64, (u8, u8))> = Vec::new();
        for word in words[..words.len() - 1].iter().rev() {
            let mut frame = candidate.unwrap_or(0);
            while occupied.contains(&frame) && frame > 0 {
                frame -= 1;
            }
            if prior[channel_index].is_some_and(|bound| frame <= bound) {
                return Err("SCC cue has insufficient frames after the preceding caption".into());
            }
            occupied.insert(frame);
            placed.push((frame, *word));
            candidate = frame.checked_sub(1);
        }
        placed.reverse();
        events.extend(placed);
        events.push((*start, *words.last().ok_or("empty SCC word stream")?));
        events.push((*end, (*channel, 0x2c)));
        prior[channel_index] = Some(*start);
    }
    events.sort_by_key(|event| event.0);
    Ok(events)
}

fn encode_scc(cues: &[Cue]) -> String {
    let mut out = String::from("Scenarist_SCC V1.0\n\n");
    for (frame, (a, b)) in scc_events(cues).expect("checked SCC schedule") {
        out.push_str(&format_frame_time(frame_ms(frame)));
        out.push('\t');
        append_word(&mut out, a, b);
        out.push('\n');
    }
    out
}

pub fn parse_mcc(input: &str) -> R<Vec<Cue>> {
    if !input.contains("File Format=MacCaption_MCC") {
        return Err("missing MCC header".into());
    }
    let mut decoders = [
        Cea608::new(1),
        Cea608::new(2),
        Cea608::new(1),
        Cea608::new(2),
    ];
    let mut cues = Vec::new();
    let mut digital: Vec<Cea708> = (0..64).map(|_| Cea708::new()).collect();
    let mut dtv = Vec::<u8>::new();
    let mut dtv_expected = 0usize;
    let mut last = 0;
    for line in input.lines() {
        let Some((time, data)) = line.split_once('\t') else {
            continue;
        };
        if !time.contains(':') {
            continue;
        }
        let at = parse_frame_time(time)?;
        last = last.max(at);
        let bytes = expand_mcc(data)?;
        if bytes.len() < 6 || bytes[0..2] != [0x61, 0x01] {
            return Err("MCC line lacks CEA-708 ancillary header".into());
        }
        let size = bytes[2] as usize;
        if bytes.len() < size + 4 {
            return Err("truncated MCC ancillary packet".into());
        }
        let triplets = cdp_triplets(&bytes[3..3 + size])?;
        for triplet in triplets {
            if triplet[0] & 0x06 == 0x04 && triplet[1..] != [0x80, 0x80] {
                let field = (triplet[0] & 1) as usize;
                for decoder in &mut decoders[field * 2..field * 2 + 2] {
                    cues.extend(
                        decoder
                            .feed(&[(triplet[1], triplet[2])], at)
                            .iter()
                            .map(|cue| cue_text_field(cue, (field * 2) as u8)),
                    );
                }
            } else if triplet[0] & 0x07 == 0x07 {
                let size = (triplet[1] & 0x3f) as usize;
                dtv_expected = if size == 0 { 127 } else { size * 2 - 1 };
                dtv.clear();
                dtv.push(triplet[2]);
            } else if triplet[0] & 0x07 == 0x06 && dtv_expected > dtv.len() {
                dtv.extend([triplet[1], triplet[2]]);
            }
            if dtv_expected > 0 && dtv.len() >= dtv_expected {
                dtv.truncate(dtv_expected);
                let mut pos = 0;
                while pos < dtv.len() {
                    let start = pos;
                    let header = dtv[pos];
                    pos += 1;
                    let mut service = (header >> 5) & 7;
                    let length = (header & 0x1f) as usize;
                    if service == 7 {
                        let Some(id) = dtv.get(pos) else {
                            break;
                        };
                        service = id & 0x3f;
                        pos += 1;
                    }
                    let end = pos.saturating_add(length);
                    if end > dtv.len() {
                        return Err("truncated MCC service block".into());
                    }
                    if service > 0 && length > 0 {
                        for event in digital[service as usize].feed(&dtv[start..end], at, service) {
                            let mut cue = Cue::new(event.start_ms, event.end_ms, event.text);
                            cue.identifier = Some(format!("SERVICE{}", event.service));
                            cues.push(cue);
                        }
                    }
                    pos = end;
                }
                dtv.clear();
                dtv_expected = 0;
            }
        }
    }
    for (index, decoder) in decoders.iter_mut().enumerate() {
        cues.extend(
            decoder
                .flush(last.saturating_add(1))
                .iter()
                .map(|cue| cue_text_field(cue, if index >= 2 { 2 } else { 0 })),
        );
    }
    for (service, decoder) in digital.iter_mut().enumerate().skip(1) {
        for event in decoder.flush(last.saturating_add(1), service as u8) {
            let mut cue = Cue::new(event.start_ms, event.end_ms, event.text);
            cue.identifier = Some(format!("SERVICE{}", event.service));
            cues.push(cue);
        }
    }
    cues.sort_by_key(|c| c.start_ms);
    Ok(cues)
}

/// Write 608 cues in MCC ancillary packets with valid CDP framing and checksums.
fn analog_field_cues(cues: &[Cue], field: u8) -> Vec<Cue> {
    cues.iter()
        .filter(|cue| service_number(cue).is_none())
        .filter(|cue| {
            if field == 2 {
                matches!(cue.identifier.as_deref(), Some("CC3" | "CC4"))
            } else {
                !matches!(cue.identifier.as_deref(), Some("CC3" | "CC4"))
            }
        })
        .map(|cue| {
            let mut analog = cue.clone();
            analog.identifier = Some(
                if matches!(cue.identifier.as_deref(), Some("CC2" | "CC4")) {
                    "CC2"
                } else {
                    "CC1"
                }
                .into(),
            );
            analog
        })
        .collect()
}

fn encode_mcc(cues: &[Cue]) -> String {
    let mut out = String::from("File Format=MacCaption_MCC V1.0\nTime Code Rate=30DF\n\n");
    let mut events: Vec<(u64, Option<([u8; 2], u8)>, Option<(u8, Vec<u8>)>)> = Vec::new();
    for field in [1, 2] {
        let analog = analog_field_cues(cues, field);
        for (frame, (a, b)) in scc_events(&analog).expect("checked 608 field schedule") {
            events.push((frame, Some(([odd_parity(a), odd_parity(b)], field)), None));
        }
    }
    for cue in cues {
        let Some(service) = service_number(cue) else {
            continue;
        };
        let commands = digital_commands(cue);
        let first_frame = ms_frame(cue.start_ms).saturating_sub(commands.len() as u64 - 1);
        for (offset, command) in commands.into_iter().enumerate() {
            events.push((
                first_frame.saturating_add(offset as u64),
                None,
                Some((service, command)),
            ));
        }
        events.push((ms_frame(cue.end_ms), None, Some((service, vec![0x8a, 1]))));
    }
    events.sort_by_key(|event| event.0);
    let mut sequence = 0u16;
    for (frame, analog, digital) in events {
        if let Some((word, field)) = analog {
            out.push_str(&mcc_line(frame, word, sequence, field));
        }
        if let Some((service, command)) = digital {
            out.push_str(&ancillary_line(
                frame,
                cdp_for_dtv(service, &command, sequence),
            ));
        }
        sequence = sequence.wrapping_add(1);
    }
    out
}

fn expand_mcc(data: &str) -> R<Vec<u8>> {
    let mut bytes = Vec::new();
    let mut high = None;
    for ch in data.chars().filter(|c| !c.is_ascii_whitespace()) {
        if let Some(value) = ch.to_digit(16) {
            if let Some(h) = high.take() {
                bytes.push((h << 4 | value) as u8);
            } else {
                high = Some(value);
            }
            continue;
        }
        if high.is_some() {
            return Err("MCC alias splits a hex byte".into());
        }
        match ch {
            'G'..='O' => {
                for _ in 0..=(ch as u8 - b'G') {
                    bytes.extend([0xfa, 0, 0]);
                }
            }
            'P' => bytes.extend([0xfb, 0x80, 0x80]),
            'Q' => bytes.extend([0xfc, 0x80, 0x80]),
            'R' => bytes.extend([0xfd, 0x80, 0x80]),
            'S' => bytes.extend([0x96, 0x69]),
            'T' => bytes.extend([0x61, 0x01]),
            'U' => bytes.extend([0xe1, 0, 0, 0]),
            'Z' => bytes.push(0),
            _ => return Err(format!("unknown MCC alias {ch}")),
        }
    }
    if high.is_some() {
        return Err("MCC payload has odd hex digit count".into());
    }
    Ok(bytes)
}

fn cdp_triplets(bytes: &[u8]) -> R<&[[u8; 3]]> {
    if bytes.len() < 12 || bytes[0..2] != [0x96, 0x69] || bytes[2] as usize != bytes.len() {
        return Err("invalid MCC CDP header or length".into());
    }
    if bytes.iter().fold(0u8, |sum, b| sum.wrapping_add(*b)) != 0 {
        return Err("invalid MCC CDP checksum".into());
    }
    let pos = if bytes.get(7) == Some(&0x72) {
        7
    } else {
        bytes
            .iter()
            .enumerate()
            .skip(7)
            .find_map(|(i, b)| (*b == 0x72).then_some(i))
            .ok_or("MCC CDP lacks caption section")?
    };
    let count = (bytes
        .get(pos + 1)
        .ok_or("truncated MCC CDP caption section")?
        & 0x1f) as usize;
    let start = pos + 2;
    let end = start + count * 3;
    if end > bytes.len() || bytes.get(end) != Some(&0x74) {
        return Err("invalid MCC CDP caption payload".into());
    }
    let raw = &bytes[start..end];
    let (chunks, suffix) = raw.as_chunks::<3>();
    if !suffix.is_empty() {
        return Err("invalid MCC CDP triplets".into());
    }
    Ok(chunks)
}

fn cdp_for_608(word: [u8; 2], sequence: u16, field: u8) -> Vec<u8> {
    let mut cdp = vec![
        0x96,
        0x69,
        0,
        0x4f,
        0x43,
        (sequence >> 8) as u8,
        sequence as u8,
        0x72,
        0xf4,
    ];
    cdp.extend(if field == 2 {
        [0xfc, 0x80, 0x80]
    } else {
        [0xfc, word[0], word[1]]
    });
    cdp.extend(if field == 2 {
        [0xfd, word[0], word[1]]
    } else {
        [0xfd, 0x80, 0x80]
    });
    for _ in 0..18 {
        cdp.extend([0xfa, 0, 0]);
    }
    cdp.extend([0x74, (sequence >> 8) as u8, sequence as u8]);
    cdp.push(0);
    cdp[2] = cdp.len() as u8;
    let sum = cdp.iter().fold(0u8, |a, b| a.wrapping_add(*b));
    *cdp.last_mut().expect("CDP checksum slot") = 0u8.wrapping_sub(sum);
    cdp
}

fn mcc_line(frame: u64, word: [u8; 2], sequence: u16, field: u8) -> String {
    let cdp = cdp_for_608(word, sequence, field);
    let mut anc = vec![0x61, 0x01, cdp.len() as u8];
    anc.extend(cdp);
    let sum = anc.iter().fold(0u8, |a, b| a.wrapping_add(*b));
    anc.push(0u8.wrapping_sub(sum));
    let mut encoded = String::new();
    for byte in anc {
        encoded.push_str(&format!("{byte:02X}"));
    }
    format!("{}\t{}\n", format_frame_time(frame_ms(frame)), encoded)
}

fn cdp_for_dtv(service: u8, command: &[u8], sequence: u16) -> Vec<u8> {
    let mut cdp = cdp_for_608([0x80, 0x80], sequence, 1);
    let mut payload = Vec::with_capacity(command.len() + 4);
    let header_len = command.len() + if service > 6 { 2 } else { 1 };
    payload.push((if service > 6 { 7 } else { service } << 5) | command.len() as u8);
    if service > 6 {
        payload.push(service);
    }
    payload.extend_from_slice(command);
    if header_len % 2 == 0 {
        payload.push(0);
    }
    let size = payload.len().div_ceil(2);
    let mut triplets = Vec::with_capacity(size);
    triplets.push([0xff, ((sequence as u8 & 3) << 6) | size as u8, payload[0]]);
    for pair in payload[1..].chunks(2) {
        triplets.push([0xfe, pair[0], *pair.get(1).unwrap_or(&0)]);
    }
    for (index, triplet) in triplets.iter().enumerate() {
        cdp[15 + index * 3..18 + index * 3].copy_from_slice(triplet);
    }
    let final_index = cdp.len() - 1;
    cdp[final_index] = 0;
    let sum = cdp.iter().fold(0u8, |a, b| a.wrapping_add(*b));
    cdp[final_index] = 0u8.wrapping_sub(sum);
    cdp
}

fn ancillary_line(frame: u64, cdp: Vec<u8>) -> String {
    let mut anc = vec![0x61, 0x01, cdp.len() as u8];
    anc.extend(cdp);
    let sum = anc.iter().fold(0u8, |a, b| a.wrapping_add(*b));
    anc.push(0u8.wrapping_sub(sum));
    let mut encoded = String::new();
    for byte in anc {
        encoded.push_str(&format!("{byte:02X}"));
    }
    format!("{}\t{}\n", format_frame_time(frame_ms(frame)), encoded)
}

fn service_number(cue: &Cue) -> Option<u8> {
    cue.identifier
        .as_deref()?
        .strip_prefix("SERVICE")?
        .parse::<u8>()
        .ok()
        .filter(|n| (1..=63).contains(n))
}

fn digital_commands(cue: &Cue) -> Vec<Vec<u8>> {
    let mut blocks = vec![vec![0x98, 0, 0, 0, 14, 63, 0, 0x88, 1]];
    for (row, line) in cue.plain_text().lines().enumerate() {
        for (part, chunk) in line.chars().collect::<Vec<_>>().chunks(20).enumerate() {
            let mut block = vec![0x92, row as u8, (part * 20) as u8];
            block.extend(chunk.iter().map(|c| *c as u8));
            blocks.push(block);
        }
    }
    blocks.push(vec![0x89, 1]);
    blocks
}

fn check_broadcast_cue(cue: &Cue, digital: bool) -> R<()> {
    if cue.end_ms <= cue.start_ms {
        return Err("broadcast cue must have positive duration".into());
    }
    let text = cue.plain_text();
    if text.trim().is_empty() {
        return Err("broadcast cue has no visible text".into());
    }
    if text.ends_with('\n') {
        return Err("broadcast cue has an unrepresentable trailing line break".into());
    }
    let lines: Vec<_> = text.lines().collect();
    let width = if digital { 64 } else { 32 };
    if lines.len() > 15 || lines.iter().any(|line| line.chars().count() > width) {
        return Err(format!("caption exceeds 15 rows or {width} columns"));
    }
    for ch in text.chars() {
        if ch == '\n' {
            continue;
        }
        if !digital && cea608_words(ch).is_none() {
            return Err(format!(
                "character U+{:04X} is not representable in basic CEA-608",
                ch as u32
            ));
        }
        if digital
            && ((ch as u32) < 0x20 || (ch as u32) > 0xff || (0x7f..0xa0).contains(&(ch as u32)))
        {
            return Err(format!(
                "character U+{:04X} is not representable in this CEA-708 profile",
                ch as u32
            ));
        }
    }
    Ok(())
}

/// Encode SCC only when every cue fits the supported CEA-608 character grid and timing.
pub fn try_write_scc(cues: &[Cue]) -> R<String> {
    for cue in cues {
        if let Some(identifier) = &cue.identifier {
            if matches!(identifier.as_str(), "CC3" | "CC4") || identifier.starts_with("SERVICE") {
                return Err(format!(
                    "SCC cannot represent caption identifier {identifier}"
                ));
            }
        }
        check_broadcast_cue(cue, false)?;
        scc_events(&[cue.clone()])?;
    }
    scc_events(cues)?;
    Ok(encode_scc(cues))
}

/// Convenience SCC writer for already validated cues. Use `try_write_scc` for user input.
pub fn write_scc(cues: &[Cue]) -> String {
    try_write_scc(cues).expect("SCC cues must be representable")
}

/// Encode MCC only when every cue fits its CEA-608 or CEA-708 service profile.
pub fn try_write_mcc(cues: &[Cue]) -> R<String> {
    for cue in cues {
        let digital = service_number(cue).is_some();
        if let Some(identifier) = &cue.identifier {
            if !digital && identifier.starts_with("SERVICE") {
                return Err(format!(
                    "MCC cannot represent caption identifier {identifier}"
                ));
            }
        }
        check_broadcast_cue(cue, digital)?;
        let preroll = if digital {
            digital_commands(cue).len()
        } else {
            scc_events(&[cue.clone()])?.len() - 1
        };
        if ms_frame(cue.start_ms) < preroll as u64 - 1 {
            return Err("MCC cue starts before its data can be transmitted".into());
        }
    }
    for field in [1, 2] {
        scc_events(&analog_field_cues(cues, field))?;
    }
    Ok(encode_mcc(cues))
}

/// Convenience MCC writer for already validated cues. Use `try_write_mcc` for user input.
pub fn write_mcc(cues: &[Cue]) -> String {
    try_write_mcc(cues).expect("MCC cues must be representable")
}
