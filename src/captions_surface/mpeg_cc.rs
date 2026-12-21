//! MPEG program-stream and MPEG-2 picture caption transport.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Pair {
    pub at_ms: u64,
    pub field: u8,
    pub first: u8,
    pub second: u8,
}

fn start_code(data: &[u8], from: usize) -> Option<usize> {
    data.get(from..)?
        .windows(3)
        .position(|w| w == [0, 0, 1])
        .map(|p| from + p)
}

fn pts_ms(bytes: &[u8]) -> Option<u64> {
    let b = bytes.get(..5)?;
    if b[0] & 1 == 0 || b[2] & 1 == 0 || b[4] & 1 == 0 {
        return None;
    }
    let ticks = (u64::from((b[0] >> 1) & 7) << 30)
        | (u64::from(b[1]) << 22)
        | (u64::from((b[2] >> 1) & 0x7f) << 15)
        | (u64::from(b[3]) << 7)
        | u64::from((b[4] >> 1) & 0x7f);
    Some(ticks.saturating_mul(1000) / 90_000)
}

fn frame_ms(frames: i128, rate: (i128, i128)) -> i128 {
    (frames * 1000 * rate.1 + rate.0 / 2) / rate.0
}

fn picture_data(data: &[u8], marks: &[(usize, Option<u64>)], output: &mut Vec<Pair>) {
    let mut from = 0;
    let mut mark = 0;
    let mut anchored_mark = None;
    let mut rate = (30_000i128, 1001i128);
    let mut base_ms = None;
    let mut reference = 0i128;
    let mut gop_frames = 0i128;
    let mut origin_frames = 0i128;
    let mut pts_offset_ms = 0i128;
    while let Some(pos) = start_code(data, from) {
        if pos + 4 > data.len() {
            break;
        }
        let next = start_code(data, pos + 4).unwrap_or(data.len());
        while mark + 1 < marks.len() && marks[mark + 1].0 <= pos {
            mark += 1;
        }
        let code = data[pos + 3];
        if code == 0xb3 && pos + 8 <= data.len() {
            rate = match data[pos + 7] & 0x0f {
                1 => (24_000, 1001),
                2 => (24, 1),
                3 => (25, 1),
                4 => (30_000, 1001),
                5 => (30, 1),
                6 => (50, 1),
                7 => (60_000, 1001),
                8 => (60, 1),
                _ => rate,
            };
        }
        if code == 0xb8 {
            origin_frames += gop_frames;
            base_ms = Some(pts_offset_ms + frame_ms(origin_frames, rate));
            gop_frames = 0;
            reference = 0;
        }
        if code == 0x00 && pos + 6 <= data.len() {
            reference = i128::from((u16::from(data[pos + 4]) << 2) | u16::from(data[pos + 5] >> 6));
            gop_frames = gop_frames.max(reference + 1);
            if anchored_mark != Some(mark) {
                if let Some(pts) = marks.get(mark).and_then(|m| m.1) {
                    base_ms = Some(i128::from(pts) - frame_ms(reference, rate));
                    pts_offset_ms = base_ms.unwrap_or(0) - frame_ms(origin_frames, rate);
                    anchored_mark = Some(mark);
                }
            }
            base_ms.get_or_insert(0);
        }
        let at_ms = base_ms
            .map(|base| {
                u64::try_from((base + frame_ms(reference, rate)).max(0)).unwrap_or(u64::MAX)
            })
            .unwrap_or_else(|| marks.get(mark).and_then(|m| m.1).unwrap_or(0));
        if code == 0xb2 {
            let body = &data[pos + 4..next];
            if body.starts_with(b"GA94\x03") {
                ga94(&body[5..], at_ms, output);
            } else if body.starts_with(b"CC\x01") {
                dvd_cc(&body[3..], at_ms, rate, output);
            }
        }
        from = next;
    }
}

fn ga94(data: &[u8], at_ms: u64, output: &mut Vec<Pair>) {
    if data.len() < 2 || data[0] & 0x40 == 0 {
        return;
    }
    let count = usize::from(data[0] & 0x1f);
    let offset = 2;
    if data.len() < offset + count * 3 {
        return;
    }
    for triple in data[offset..offset + count * 3].chunks_exact(3) {
        if triple[0] & 0xf8 != 0xf8 || triple[0] & 4 == 0 {
            continue;
        }
        output.push(Pair {
            at_ms,
            field: triple[0] & 3,
            first: triple[1],
            second: triple[2],
        });
    }
}

fn dvd_cc(data: &[u8], at_ms: u64, rate: (i128, i128), output: &mut Vec<Pair>) {
    // DVD-Video user data: packed field count follows the 0xf8 marker.
    if data.len() < 2 || data[0] != 0xf8 {
        return;
    }
    let count = usize::from(data[1] & 0x3f);
    if data.len() < 2 + count * 3 {
        return;
    }
    let mut first_field = data[1] & 0x80 != 0;
    let mut previous = 0xff;
    for (index, triple) in data[2..2 + count * 3].chunks_exact(3).enumerate() {
        if triple[0] & 0xfe != 0xfe {
            break;
        }
        if triple[0] != previous {
            first_field = triple[0] & 1 != 0;
        }
        output.push(Pair {
            at_ms: at_ms.saturating_add(
                u64::try_from(frame_ms((index / 2) as i128, rate)).unwrap_or(u64::MAX),
            ),
            field: if first_field { 0 } else { 1 },
            first: triple[1],
            second: triple[2],
        });
        previous = triple[0];
        first_field = !first_field;
    }
}

/// Extract complete caption pairs. Unframed MPEG-2 video is accepted as well.
pub(super) fn scan(data: &[u8]) -> Vec<Pair> {
    let mut output = Vec::new();
    let mut video = Vec::new();
    let mut marks = Vec::new();
    let mut from = 0;
    while let Some(pos) = start_code(data, from) {
        if pos + 6 > data.len() {
            break;
        }
        let id = data[pos + 3];
        if !(0xe0..=0xef).contains(&id) {
            from = pos + 4;
            continue;
        }
        let len = (usize::from(data[pos + 4]) << 8) | usize::from(data[pos + 5]);
        let end = if len == 0 {
            start_code(data, pos + 6)
                .and_then(|n| {
                    // A zero-length video PES ends at the next packet start, not a
                    // picture start. Search ahead until a stream/pack code appears.
                    let mut cursor = n;
                    loop {
                        if cursor + 4 > data.len() {
                            break None;
                        }
                        if data[cursor + 3] >= 0xb9 {
                            break Some(cursor);
                        }
                        cursor = match start_code(data, cursor + 4) {
                            Some(p) => p,
                            None => break None,
                        };
                    }
                })
                .unwrap_or(data.len())
        } else {
            pos.saturating_add(6).saturating_add(len).min(data.len())
        };
        if pos + 9 > end {
            from = end.max(pos + 4);
            continue;
        }
        let (start, at_ms) = if data[pos + 6] & 0xc0 == 0x80 {
            let header = usize::from(data[pos + 8]);
            let start = pos + 9 + header;
            let at = if data[pos + 7] & 0xc0 >= 0x80 {
                pts_ms(&data[pos + 9..end])
            } else {
                None
            };
            (start, at)
        } else {
            (pos + 6, None)
        };
        if start <= end {
            marks.push((video.len(), at_ms));
            video.extend_from_slice(&data[start..end]);
        }
        from = end.max(pos + 4);
    }
    if video.is_empty() {
        picture_data(data, &[], &mut output);
    } else {
        picture_data(&video, &marks, &mut output);
    }
    output.sort_by_key(|pair| pair.at_ms);
    output
}

/// Scan caption pairs out of an elementary stream assembled from the
/// samples of a container.
///
/// Every mark gives the offset one sample starts at together with the
/// presentation time that sample carries in the container, so the pairs
/// follow the timeline of the container instead of the frame count of the
/// stream.
pub(super) fn scan_samples(data: &[u8], marks: &[(usize, Option<u64>)]) -> Vec<Pair> {
    let mut output = Vec::new();
    picture_data(data, marks, &mut output);
    output.sort_by_key(|pair| pair.at_ms);
    output
}

pub(super) fn analog(pairs: &[Pair], channel: u8) -> Vec<(Vec<u8>, u64)> {
    let field = if channel <= 2 { 0 } else { 1 };
    pairs
        .iter()
        .filter(|p| p.field == field)
        .map(|p| (vec![p.first, p.second], p.at_ms))
        .collect()
}

pub(super) fn digital(pairs: &[Pair], wanted: u8) -> Vec<(Vec<u8>, u64, u8)> {
    let mut out = Vec::new();
    let mut packet = Vec::new();
    let mut expected = 0usize;
    for pair in pairs {
        match pair.field {
            3 => {
                packet.clear();
                expected = usize::from(pair.first & 0x3f);
                expected = if expected == 0 { 127 } else { expected * 2 - 1 };
                packet.push(pair.second);
            }
            2 if expected > 0 => {
                packet.push(pair.first);
                packet.push(pair.second);
            }
            _ => continue,
        }
        if expected > 0 && packet.len() >= expected {
            let mut i = 0;
            while i < expected {
                let block_start = i;
                let header = packet[i];
                i += 1;
                let mut service = header >> 5;
                let size = usize::from(header & 0x1f);
                if service == 7 {
                    if i >= expected {
                        break;
                    }
                    service = packet[i] & 0x3f;
                    i += 1;
                }
                if size == 0 {
                    continue;
                }
                if i + size > expected {
                    break;
                }
                if service == wanted {
                    out.push((packet[block_start..i + size].to_vec(), pair.at_ms, service));
                }
                i += size;
            }
            packet.clear();
            expected = 0;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ga94_pair_and_pts() {
        let video = b"\0\0\x01\xb2GA94\x03\x41\xff\xfcHI\xff";
        let mut pes = vec![
            0, 0, 1, 0xe0, 0, 0, 0x80, 0x80, 5, 0x21, 0, 0x05, 0xbf, 0x21,
        ];
        pes.extend_from_slice(video);
        assert_eq!(
            scan(&pes),
            vec![Pair {
                at_ms: 1000,
                field: 0,
                first: b'H',
                second: b'I'
            }]
        );
        let mut em_flag = Vec::new();
        ga94(&[0xc1, 0xff, 0xfc, b'H', b'I', 0xff, 0x80], 0, &mut em_flag);
        assert_eq!(em_flag.len(), 1);
    }

    #[test]
    fn dvd_field_order_and_digital_extended_service() {
        let dvd = b"\0\0\x01\xb2CC\x01\xf8\x82\xffHI\xfeJK";
        let dvd_pairs = scan(dvd);
        assert_eq!(
            dvd_pairs.iter().map(|p| p.field).collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(analog(&dvd_pairs, 3), vec![(b"JK".to_vec(), 0)]);

        let digital_pairs = [
            Pair {
                at_ms: 40,
                field: 3,
                first: 0x03,
                second: 0xe2,
            },
            Pair {
                at_ms: 40,
                field: 2,
                first: 0x09,
                second: b'A',
            },
            Pair {
                at_ms: 40,
                field: 2,
                first: b'B',
                second: 0,
            },
        ];
        assert_eq!(
            digital(&digital_pairs, 9),
            vec![(vec![0xe2, 0x09, b'A', b'B'], 40, 9)]
        );
    }

    #[test]
    fn elementary_video_uses_gop_display_time() {
        let mut video = vec![0, 0, 1, 0xb3, 0, 0, 0, 4];
        for gop in 0..4 {
            video.extend_from_slice(&[0, 0, 1, 0xb8, 0, 0, 0, 0]);
            let frames = if gop == 3 { 3 } else { 15 };
            for reference in 0..frames {
                video.extend_from_slice(&[0, 0, 1, 0, reference >> 2, (reference & 3) << 6]);
                if (gop, reference) == (0, 7) || (gop, reference) == (3, 2) {
                    video.extend_from_slice(b"\0\0\x01\xb2GA94\x03\x41\xff\xfcHI\xff");
                }
            }
        }
        assert_eq!(
            scan(&video).iter().map(|p| p.at_ms).collect::<Vec<_>>(),
            vec![234, 1569]
        );
    }

    #[test]
    fn dvd_block_advances_one_time_per_field_pair() {
        let dvd = b"\0\0\x01\xb3\0\0\0\x04\0\0\x01\xb8\0\0\0\0\0\0\x01\0\0\0\0\0\0\0\x01\xb2CC\x01\xf8\x86\xffAB\xfeCD\xffEF\xfeGH\xffIJ\xfeKL";
        let pairs = scan(dvd);
        assert_eq!(
            pairs.iter().map(|p| p.at_ms).collect::<Vec<_>>(),
            vec![0, 0, 33, 33, 67, 67]
        );
    }

    #[test]
    fn zero_pts_is_a_real_anchor() {
        let mut pes = vec![0, 0, 1, 0xe0, 0, 0, 0x80, 0x80, 5, 0x21, 0, 1, 0, 1];
        pes.extend_from_slice(&[0, 0, 1, 0, 1, 0xc0]); // reference 7
        pes.extend_from_slice(b"\0\0\x01\xb2GA94\x03\x41\xff\xfcHI\xff");
        pes.extend_from_slice(&[0, 0, 1, 0, 2, 0]); // reference 8
        pes.extend_from_slice(b"\0\0\x01\xb2GA94\x03\x41\xff\xfcJK\xff");
        assert_eq!(
            scan(&pes).iter().map(|p| p.at_ms).collect::<Vec<_>>(),
            vec![0, 33]
        );
    }

    #[test]
    fn caption_pairs_follow_display_time() {
        let mut video = vec![0, 0, 1, 0xb3, 0, 0, 0, 4, 0, 0, 1, 0xb8, 0, 0, 0, 0];
        for (reference, text) in [(1u8, b"AB"), (0u8, b"CD")] {
            video.extend_from_slice(&[0, 0, 1, 0, reference >> 2, (reference & 3) << 6]);
            video.extend_from_slice(b"\0\0\x01\xb2GA94\x03\x41\xff\xfc");
            video.extend_from_slice(text);
            video.push(0xff);
        }
        assert_eq!(
            scan(&video)
                .iter()
                .map(|p| (p.at_ms, p.first))
                .collect::<Vec<_>>(),
            vec![(0, b'C'), (33, b'A')]
        );
    }

    #[test]
    fn container_samples_are_timed_by_their_own_marks() {
        let mut first = vec![0, 0, 1, 0, 0, 0];
        first.extend_from_slice(b"\0\0\x01\xb2GA94\x03\x41\xff\xfcAB\xff");
        let mut second = vec![0, 0, 1, 0, 0, 0];
        second.extend_from_slice(b"\0\0\x01\xb2GA94\x03\x41\xff\xfcCD\xff");
        let marks = [(0, Some(1_000)), (first.len(), Some(2_500))];
        let mut data = first;
        data.extend_from_slice(&second);
        let pairs = scan_samples(&data, &marks);
        assert_eq!(
            pairs
                .iter()
                .map(|p| (p.at_ms, p.first, p.second))
                .collect::<Vec<_>>(),
            vec![(1_000, b'A', b'B'), (2_500, b'C', b'D')]
        );
    }
}
