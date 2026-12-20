//! MPEG Layer III frame extraction with local main-data reconstruction.
//!
//! A frame may borrow Huffman bytes from earlier frames. For a cut, each output
//! frame is emitted at the maximum legal bitrate with its own referenced main
//! data and a zero reservoir pointer. Frames that cannot fit independently
//! are rejected rather than returning a truncated or misleading recording.

struct Frame {
    header: [u8; 4],
    side: Vec<u8>,
    data_start: usize,
    data_bits: usize,
    time: f64,
    duration: f64,
    rate: u32,
    metadata: bool,
}

fn read_bits(data: &[u8], offset: &mut usize, count: usize) -> Option<u32> {
    if *offset + count > data.len() * 8 {
        return None;
    }
    let mut value = 0u32;
    for _ in 0..count {
        value = (value << 1) | u32::from(data[*offset / 8] >> (7 - *offset % 8) & 1);
        *offset += 1;
    }
    Some(value)
}

fn header_info(h: &[u8; 4]) -> Option<(usize, usize, u32, u32, u32, bool, usize)> {
    let raw = u32::from_be_bytes(*h);
    if raw >> 21 != 0x7ff || (raw >> 19) & 3 == 1 || (raw >> 17) & 3 != 1 {
        return None;
    }
    let version = (raw >> 19) & 3;
    let bitrate_index = (raw >> 12) & 15;
    let rate_index = (raw >> 10) & 3;
    if bitrate_index == 0 || bitrate_index == 15 || rate_index == 3 {
        return None;
    }
    let rates = [44_100, 48_000, 32_000];
    let rate = rates[rate_index as usize]
        >> match version {
            3 => 0,
            2 => 1,
            0 => 2,
            _ => return None,
        };
    let kbps = if version == 3 {
        [
            0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
        ][bitrate_index as usize]
    } else {
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160][bitrate_index as usize]
    };
    let samples = if version == 3 { 1152 } else { 576 };
    let coefficient = if version == 3 { 144_000 } else { 72_000 };
    let size = (coefficient * kbps / rate + ((raw >> 9) & 1)) as usize;
    let mono = ((raw >> 6) & 3) == 3;
    let side_size = if version == 3 {
        if mono { 17 } else { 32 }
    } else if mono {
        9
    } else {
        17
    };
    let has_crc = ((raw >> 16) & 1) == 0;
    if size < 4 + usize::from(has_crc) * 2 + side_size {
        return None;
    }
    Some((
        size,
        side_size,
        rate,
        samples,
        version,
        has_crc,
        if mono { 1 } else { 2 },
    ))
}

fn side_data(side: &[u8], version: u32, channels: usize) -> Option<(usize, usize)> {
    let mut offset = 0;
    let reservoir = read_bits(side, &mut offset, if version == 3 { 9 } else { 8 })? as usize;
    let private = if version == 3 {
        if channels == 1 { 5 } else { 3 }
    } else if channels == 1 {
        1
    } else {
        2
    };
    offset += private;
    if version == 3 {
        offset += channels * 4;
    }
    let mut bits = 0usize;
    let entries = channels * if version == 3 { 2 } else { 1 };
    for _ in 0..entries {
        bits += read_bits(side, &mut offset, 12)? as usize;
        offset += if version == 3 { 47 } else { 51 };
    }
    if offset > side.len() * 8 {
        return None;
    }
    Some((reservoir, bits))
}

fn skip_id3(input: &[u8]) -> Result<usize, String> {
    if input.len() < 10 || &input[..3] != b"ID3" {
        return Ok(0);
    }
    if input[6..10].iter().any(|x| x & 0x80 != 0) {
        return Err("invalid ID3 size".into());
    }
    let size = input[6..10]
        .iter()
        .fold(0usize, |n, &x| (n << 7) | x as usize);
    let total = 10 + size + if input[5] & 0x10 != 0 { 10 } else { 0 };
    if total > input.len() {
        return Err("truncated ID3 tag".into());
    }
    Ok(total)
}

pub(super) fn cut(input: &[u8], start_seconds: f64, end_seconds: f64) -> Result<Vec<u8>, String> {
    if !start_seconds.is_finite()
        || !end_seconds.is_finite()
        || start_seconds < 0.0
        || end_seconds <= start_seconds
    {
        return Err("invalid MP3 cut range".into());
    }
    let mut position = skip_id3(input)?;
    let mut frames = Vec::new();
    let mut payload = Vec::new();
    let mut time = 0.0;
    while position + 4 <= input.len() {
        let header: [u8; 4] = input[position..position + 4].try_into().unwrap();
        let Some((size, side_size, rate, samples, version, has_crc, channels)) =
            header_info(&header)
        else {
            if frames.is_empty() {
                position += 1;
                continue;
            }
            break;
        };
        if position + size > input.len() {
            return Err("truncated MP3 frame".into());
        }
        let side_start = position + 4 + if has_crc { 2 } else { 0 };
        let side_end = side_start + side_size;
        let side = input[side_start..side_end].to_vec();
        let (reservoir, data_bits) =
            side_data(&side, version, channels).ok_or("invalid MP3 side information")?;
        let payload_start = side_end;
        let data_start = payload
            .len()
            .checked_sub(reservoir)
            .ok_or("MP3 reservoir precedes stream")?;
        let metadata = frames.is_empty()
            && input[side_end..position + size]
                .windows(4)
                .any(|w| w == b"Xing" || w == b"Info");
        let duration = samples as f64 / rate as f64;
        frames.push(Frame {
            header,
            side,
            data_start,
            data_bits,
            time,
            duration,
            rate,
            metadata,
        });
        payload.extend_from_slice(&input[payload_start..position + size]);
        if !metadata {
            time += duration;
        }
        position += size;
    }
    if frames.is_empty() {
        return Err("no MPEG Layer III frames".into());
    }
    let mut output = Vec::new();
    for frame in &frames {
        if frame.metadata
            || frame.time + frame.duration <= start_seconds
            || frame.time >= end_seconds
        {
            continue;
        }
        let version = (frame.header[1] >> 3) & 3;
        let mut header = frame.header;
        header[1] |= 1; // omit CRC after changing side information
        header[2] = (header[2] & 0x0f) | 0xe0; // maximum legal bitrate index
        let (_, side_size, _, _, _, _, _) =
            header_info(&header).ok_or("invalid output MP3 header")?;
        let coefficient = if version == 3 { 144_000 } else { 72_000 };
        let bitrate = if version == 3 { 320 } else { 160 };
        let size = (coefficient * bitrate / frame.rate + u32::from(header[2] & 2 != 0)) as usize;
        let capacity = size - 4 - side_size;
        let bytes_needed = frame.data_bits.div_ceil(8);
        if bytes_needed > capacity {
            return Err(
                "MP3 frame requires more than the maximum independent frame capacity".into(),
            );
        }
        let end = frame
            .data_start
            .checked_add(bytes_needed)
            .ok_or("MP3 main data overflow")?;
        if end > payload.len() {
            return Err("truncated MP3 reservoir data".into());
        }
        let mut side = frame.side.clone();
        side[0] = 0;
        if version == 3 {
            side[1] &= 0x7f;
        }
        output.extend_from_slice(&header);
        output.extend_from_slice(&side);
        output.extend_from_slice(&payload[frame.data_start..end]);
        output.resize(output.len() + capacity - bytes_needed, 0);
    }
    if output.is_empty() {
        return Err("MP3 cut contains no audio frames".into());
    }
    Ok(output)
}
