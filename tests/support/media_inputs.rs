//! Playable audio/video inputs shared by ingest and mastering tests.
use disc_library::media_pipeline::{
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RealH264Encoder},
    types::MemoryPolicy,
};
use std::{fs, path::Path};
const WIDTH: usize = 160;
const HEIGHT: usize = 120;
const SAMPLE_RATE: u32 = 48_000;

/// The picture of one frame of the fixture.
pub(super) fn picture(index: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y = vec![0u8; WIDTH * HEIGHT];
    let mut u = vec![128u8; (WIDTH / 2) * (HEIGHT / 2)];
    let mut v = vec![128u8; (WIDTH / 2) * (HEIGHT / 2)];
    for row in 0..HEIGHT {
        for column in 0..WIDTH {
            y[row * WIDTH + column] = ((index * 23 + row * 7 + column * 3) % 200 + 20) as u8;
        }
    }
    for sample in 0..u.len() {
        u[sample] = (90 + sample % 50) as u8;
        v[sample] = (170 - sample % 40) as u8;
    }
    (y, u, v)
}

/// The sound of the fixture: a steady tone on both channels of the first
/// track and a slower one on the second.
pub(super) fn tone(sample_rate: u32, milliseconds: u64, hz: f32, phase: f32) -> Vec<f32> {
    let count = (milliseconds * u64::from(sample_rate) / 1_000) as usize;
    (0..count)
        .map(|index| {
            let time = index as f32 / sample_rate as f32;
            (time * hz * std::f32::consts::TAU + phase).sin() * 0.5
        })
        .collect()
}

// RIFF AVI uses 32-bit chunk sizes. The fixed byte slices below follow
// AVIMAINHEADER (56), AVISTREAMHEADER (56), BITMAPINFOHEADER (40) and
// PCM WAVEFORMAT (16) offsets. Stereo PCM16 uses four bytes per frame.
pub(super) fn build_avi_i420_pcm(
    path: &Path,
    width: usize,
    height: usize,
    frame_count: usize,
    fps: u32,
) {
    let mut movi_body = Vec::new();
    movi_body.extend_from_slice(b"movi");
    let ylen = width * height;
    let clen = (width / 2) * (height / 2);
    let mut all_pcm_bytes = Vec::new();
    let samples_per_frame = (SAMPLE_RATE / fps) as usize;
    for i in 0..frame_count {
        let mut frame = Vec::with_capacity(ylen + 2 * clen);
        for row in 0..height {
            for col in 0..width {
                frame.push(((i * 19 + row * 5 + col * 3) % 180 + 24) as u8);
            }
        }
        frame.resize(ylen + clen, 110);
        frame.resize(ylen + 2 * clen, 150);
        movi_body.extend_from_slice(b"00dc");
        movi_body.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        movi_body.extend_from_slice(&frame);
        if frame.len() % 2 == 1 {
            movi_body.push(0);
        }

        let mut pcm_chunk = Vec::with_capacity(samples_per_frame * 2 * 2);
        for s in 0..samples_per_frame {
            let t = ((i * samples_per_frame + s) as f32) / SAMPLE_RATE as f32;
            let val = ((t * 440.0 * std::f32::consts::TAU).sin() * 16_000.0).round() as i16;
            pcm_chunk.extend_from_slice(&val.to_le_bytes());
            pcm_chunk.extend_from_slice(&(-val).to_le_bytes());
        }
        all_pcm_bytes.extend_from_slice(&pcm_chunk);
        movi_body.extend_from_slice(b"01wb");
        movi_body.extend_from_slice(&(pcm_chunk.len() as u32).to_le_bytes());
        movi_body.extend_from_slice(&pcm_chunk);
        if pcm_chunk.len() % 2 == 1 {
            movi_body.push(0);
        }
    }

    let mut avih = vec![0u8; 56];
    avih[0..4].copy_from_slice(&(1_000_000u32 / fps).to_le_bytes());
    avih[16..20].copy_from_slice(&(frame_count as u32).to_le_bytes());
    avih[24..28].copy_from_slice(&2u32.to_le_bytes());
    avih[32..36].copy_from_slice(&(width as u32).to_le_bytes());
    avih[36..40].copy_from_slice(&(height as u32).to_le_bytes());

    let mut v_strh = vec![0u8; 56];
    v_strh[0..4].copy_from_slice(b"vids");
    v_strh[4..8].copy_from_slice(b"I420");
    v_strh[20..24].copy_from_slice(&1u32.to_le_bytes());
    v_strh[24..28].copy_from_slice(&fps.to_le_bytes());
    v_strh[32..36].copy_from_slice(&(frame_count as u32).to_le_bytes());

    let mut v_strf = vec![0u8; 40];
    v_strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    v_strf[4..8].copy_from_slice(&(width as u32).to_le_bytes());
    v_strf[8..12].copy_from_slice(&(height as u32).to_le_bytes());
    v_strf[12..14].copy_from_slice(&1u16.to_le_bytes());
    v_strf[14..16].copy_from_slice(&12u16.to_le_bytes());
    v_strf[16..20].copy_from_slice(b"I420");

    let mut v_strl = Vec::new();
    v_strl.extend_from_slice(b"strl");
    v_strl.extend_from_slice(b"strh");
    v_strl.extend_from_slice(&(v_strh.len() as u32).to_le_bytes());
    v_strl.extend_from_slice(&v_strh);
    v_strl.extend_from_slice(b"strf");
    v_strl.extend_from_slice(&(v_strf.len() as u32).to_le_bytes());
    v_strl.extend_from_slice(&v_strf);

    let mut a_strh = vec![0u8; 56];
    a_strh[0..4].copy_from_slice(b"auds");
    a_strh[20..24].copy_from_slice(&1u32.to_le_bytes());
    a_strh[24..28].copy_from_slice(&SAMPLE_RATE.to_le_bytes());
    a_strh[32..36].copy_from_slice(&((all_pcm_bytes.len() / 4) as u32).to_le_bytes());

    let mut a_strf = vec![0u8; 16];
    a_strf[0..2].copy_from_slice(&1u16.to_le_bytes()); // PCM
    a_strf[2..4].copy_from_slice(&2u16.to_le_bytes()); // stereo
    a_strf[4..8].copy_from_slice(&SAMPLE_RATE.to_le_bytes());
    a_strf[8..12].copy_from_slice(&(SAMPLE_RATE * 4).to_le_bytes());
    a_strf[12..14].copy_from_slice(&4u16.to_le_bytes());
    a_strf[14..16].copy_from_slice(&16u16.to_le_bytes());

    let mut a_strl = Vec::new();
    a_strl.extend_from_slice(b"strl");
    a_strl.extend_from_slice(b"strh");
    a_strl.extend_from_slice(&(a_strh.len() as u32).to_le_bytes());
    a_strl.extend_from_slice(&a_strh);
    a_strl.extend_from_slice(b"strf");
    a_strl.extend_from_slice(&(a_strf.len() as u32).to_le_bytes());
    a_strl.extend_from_slice(&a_strf);

    let mut hdrl = Vec::new();
    hdrl.extend_from_slice(b"hdrl");
    hdrl.extend_from_slice(b"avih");
    hdrl.extend_from_slice(&(avih.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&avih);
    hdrl.extend_from_slice(b"LIST");
    hdrl.extend_from_slice(&(v_strl.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&v_strl);
    hdrl.extend_from_slice(b"LIST");
    hdrl.extend_from_slice(&(a_strl.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&a_strl);

    let mut riff = Vec::new();
    riff.extend_from_slice(b"RIFF");
    riff.extend_from_slice(&0u32.to_le_bytes());
    riff.extend_from_slice(b"AVI ");
    riff.extend_from_slice(b"LIST");
    riff.extend_from_slice(&(hdrl.len() as u32).to_le_bytes());
    riff.extend_from_slice(&hdrl);
    riff.extend_from_slice(b"LIST");
    riff.extend_from_slice(&(movi_body.len() as u32).to_le_bytes());
    riff.extend_from_slice(&movi_body);
    let riff_size = (riff.len() - 8) as u32;
    riff[4..8].copy_from_slice(&riff_size.to_le_bytes());
    fs::write(path, &riff).expect("write AVI");
}

pub(super) fn build_flv_h264_aac(path: &Path, duration_ms: u32) {
    use disc_library::media_pipeline::aac_lc::encode_aac_lc_frame;

    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, 25, 2_000);
    config.keyframe_interval = 25;
    let mut encoder = RealH264Encoder::with_config(config);

    let mut out = Vec::new();
    out.extend_from_slice(b"FLV");
    out.push(1);
    out.push(0x05); // video + audio
    out.extend_from_slice(&9u32.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());

    let push_tag = |out: &mut Vec<u8>, tag_type: u8, ts_ms: u32, payload: &[u8]| {
        out.push(tag_type);
        // FLV tag header: UI24 DataSize, UI24 Timestamp + UI8 extension.
        let sz = u32::try_from(payload.len()).unwrap();
        assert!(sz < 1 << 24);
        out.push(((sz >> 16) & 0xFF) as u8);
        out.push(((sz >> 8) & 0xFF) as u8);
        out.push((sz & 0xFF) as u8);
        out.push(((ts_ms >> 16) & 0xFF) as u8);
        out.push(((ts_ms >> 8) & 0xFF) as u8);
        out.push((ts_ms & 0xFF) as u8);
        out.push(((ts_ms >> 24) & 0xFF) as u8);
        out.extend_from_slice(&[0, 0, 0]);
        out.extend_from_slice(payload);
        out.extend_from_slice(&((11 + payload.len()) as u32).to_be_bytes());
    };

    // AVC sequence header (avcC)
    let mut seq_body = vec![0x17, 0x00, 0x00, 0x00, 0x00];
    seq_body.extend_from_slice(&encoder.avcc_record());
    push_tag(&mut out, 9, 0, &seq_body);

    // AAC sequence header (48 kHz stereo AAC-LC = 0x11 0x90)
    push_tag(&mut out, 8, 0, &[0xAF, 0x00, 0x11, 0x90]);

    // Variable-frame-rate video tags: 6 frames at [0, 40, 80, 160, 200, 280] ms.
    let mut pts_list = vec![0u32, 40, 80, 160, 200, 280];
    pts_list.extend((320..duration_ms).step_by(40));
    for (idx, &ts_ms) in pts_list.iter().enumerate() {
        let (y, u, v) = picture(idx);
        let (coded, _) =
            encoder.encode_yuv420p(&topology, &y, &u, &v, u64::from(ts_ms) * 1_000, idx == 0);
        let mut body = Vec::with_capacity(5 + coded.avcc_sample.len());
        body.push(if coded.keyframe { 0x17 } else { 0x27 });
        body.push(0x01); // NALU
        body.extend_from_slice(&[0, 0, 0]); // CTS = 0
        body.extend_from_slice(&coded.avcc_sample);
        push_tag(&mut out, 9, ts_ms, &body);
    }

    let aac_pcm: Vec<i16> = tone(SAMPLE_RATE, u64::from(duration_ms), 440.0, 0.0)
        .into_iter()
        .flat_map(|s| {
            let v = (s * 24_000.0).round() as i16;
            [v, -v]
        })
        .collect();
    let mut history = vec![[0.0; 1024]; 2];
    for (idx, chunk) in aac_pcm.chunks_exact(1024 * 2).enumerate() {
        let au = encode_aac_lc_frame(chunk, &mut history, 2, SAMPLE_RATE, 192);
        let mut body = Vec::with_capacity(2 + au.len());
        body.extend_from_slice(&[0xAF, 0x01]);
        body.extend_from_slice(&au);
        let ts_ms = (idx as u64 * 1024 * 1_000 / u64::from(SAMPLE_RATE)) as u32;
        push_tag(&mut out, 8, ts_ms, &body);
    }

    fs::write(path, &out).expect("write FLV");
}

pub(super) fn build_mpeg_ps_vob(path: &Path, frame_count: u32, audio_ac3: &[u8]) {
    use disc_library::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};

    let video_es = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 160,
        height: 128,
        aspect: VideoAspect::Ratio4x3,
        frame_count,
        telecined: false,
        letterboxed: false,
        luma_level: 3,
    });
    let mut dvd_audio = vec![0x80, 0x01, 0x00, 0x01];
    dvd_audio.extend_from_slice(audio_ac3);

    let mut ps = vec![
        0x00, 0x00, 0x01, 0xBA, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x01, 0x89, 0xC3, 0xF8,
    ];
    for (stream_id, payload) in [
        (0xE0u8, video_es.as_slice()),
        (0xBDu8, dvd_audio.as_slice()),
    ] {
        // ISO/IEC 13818-1 PES_packet_length is 16 bits and includes the
        // three bytes of optional-header flags and length below.
        for chunk in payload.chunks(usize::from(u16::MAX) - 3) {
            ps.extend_from_slice(&[0x00, 0x00, 0x01, stream_id]);
            ps.extend_from_slice(&((chunk.len() + 3) as u16).to_be_bytes());
            ps.extend_from_slice(&[0x80, 0x00, 0x00]);
            ps.extend_from_slice(chunk);
        }
    }
    fs::write(path, &ps).expect("write MPEG-2 PS VOB");
}

// ISO/IEC 13818-1: PTS is 33 bits at 90 kHz in five bytes. TS packets
// are 188 bytes with a 4-byte header (13-bit PID, 4-bit continuity) and
// 184 payload bytes. Adaptation length and flags each occupy one byte.
fn encode_pes_pts(pts_90k: u64) -> [u8; 5] {
    let p = pts_90k & ((1u64 << 33) - 1);
    [
        0x21 | (((p >> 30) as u8 & 0x07) << 1),
        ((p >> 22) & 0xFF) as u8,
        0x01 | (((p >> 15) as u8 & 0x7F) << 1),
        ((p >> 7) & 0xFF) as u8,
        0x01 | (((p as u8) & 0x7F) << 1),
    ]
}

fn push_ts_packets(
    out: &mut Vec<u8>,
    m2ts: bool,
    pid: u16,
    cc: &mut u8,
    mut payload: &[u8],
    first_pusi: bool,
) {
    let mut is_first = first_pusi;
    while !payload.is_empty() || is_first {
        let mut pkt = [0xFFu8; 188];
        pkt[0] = 0x47;
        pkt[1] = ((pid >> 8) as u8 & 0x1F) | if is_first { 0x40 } else { 0 };
        pkt[2] = (pid & 0xFF) as u8;
        let take = payload.len().min(184);
        if take == 184 {
            pkt[3] = 0x10 | (*cc & 0x0F);
            pkt[4..188].copy_from_slice(&payload[..184]);
            payload = &payload[184..];
        } else {
            let pad = 184 - take;
            pkt[3] = 0x30 | (*cc & 0x0F);
            pkt[4] = (pad - 1) as u8;
            if pad >= 2 {
                pkt[5] = 0x00;
            }
            let start = 4 + pad;
            pkt[start..start + take].copy_from_slice(&payload[..take]);
            payload = &payload[take..];
        }
        *cc = (*cc + 1) & 0x0F;
        is_first = false;
        if m2ts {
            out.extend_from_slice(&[0, 0, 0, 0]);
        }
        out.extend_from_slice(&pkt);
    }
}

pub(super) fn build_mpeg_ts_file(
    path: &Path,
    m2ts: bool,
    video_stream_type: u8,
    video_units: &[(Option<u64>, Vec<u8>)],
    audio_stream_type: u8,
    audio_units: &[(Option<u64>, Vec<u8>)],
) {
    let mut out = Vec::new();
    let mut cc_pat = 0u8;
    let mut cc_pmt = 0u8;
    let mut cc_vid = 0u8;
    let mut cc_aud = 0u8;

    // PAT: program 1 -> PMT PID 0x0100
    let pat = [
        0x00, // pointer_field
        0x00, 0xB0, 0x0D, // table_id=0, section_len=13
        0x00, 0x01, 0xC1, 0x00, 0x00, // tsid=1, current=1
        0x00, 0x01, 0xE1, 0x00, // prog=1 -> PID 0x0100
        0x00, 0x00, 0x00, 0x00, // CRC placeholder
    ];
    push_ts_packets(&mut out, m2ts, 0x0000, &mut cc_pat, &pat, true);

    // PMT: PCR=0x0101, video PID=0x0101, optional audio PID=0x0102 with ISO 639 lang "eng"
    let mut pmt_body = vec![
        0x00,
        0x01,
        0xC1,
        0x00,
        0x00, // prog=1, current=1
        0xE1,
        0x01, // PCR PID 0x0101
        0xF0,
        0x00, // program_info_len=0
        video_stream_type,
        0xE1,
        0x01,
        0xF0,
        0x00,
    ];
    if !audio_units.is_empty() {
        pmt_body.extend_from_slice(&[
            audio_stream_type,
            0xE1,
            0x02,
            0xF0,
            0x06,
            0x0A,
            0x04,
            b'e',
            b'n',
            b'g',
            0x00,
        ]);
    }
    pmt_body.extend_from_slice(&[0, 0, 0, 0]); // CRC placeholder
    let sec_len = pmt_body.len() as u16;
    let mut pmt = vec![
        0x00, // pointer_field
        0x02,
        0xB0 | ((sec_len >> 8) as u8 & 0x0F),
        (sec_len & 0xFF) as u8,
    ];
    pmt.extend_from_slice(&pmt_body);
    push_ts_packets(&mut out, m2ts, 0x0100, &mut cc_pmt, &pmt, true);

    let emit_pes =
        |out: &mut Vec<u8>, pid: u16, stream_id: u8, cc: &mut u8, pts: Option<u64>, data: &[u8]| {
            let mut pes = Vec::with_capacity(14 + data.len());
            pes.extend_from_slice(&[0x00, 0x00, 0x01, stream_id]);
            let opt_len = if pts.is_some() { 5usize } else { 0 };
            let body_len = 3 + opt_len + data.len();
            let pes_len = if body_len <= 0xFFFF {
                body_len as u16
            } else {
                0
            };
            pes.extend_from_slice(&pes_len.to_be_bytes());
            pes.push(0x80);
            pes.push(if pts.is_some() { 0x80 } else { 0x00 });
            pes.push(opt_len as u8);
            if let Some(p) = pts {
                pes.extend_from_slice(&encode_pes_pts(p));
            }
            pes.extend_from_slice(data);
            push_ts_packets(out, m2ts, pid, cc, &pes, true);
        };

    let max_len = video_units.len().max(audio_units.len());
    for i in 0..max_len {
        if let Some((pts, data)) = video_units.get(i) {
            emit_pes(&mut out, 0x0101, 0xE0, &mut cc_vid, *pts, data);
        }
        if let Some((pts, data)) = audio_units.get(i) {
            let sid = if audio_stream_type == 0x81 {
                0xBD
            } else {
                0xC0
            };
            emit_pes(&mut out, 0x0102, sid, &mut cc_aud, *pts, data);
        }
    }
    fs::write(path, &out).expect("write MPEG-TS");
}

// AVC sample lengths use four big-endian bytes in this fixture.
// ADTS (ISO/IEC 13818-7) uses a 4-bit rate index, 3-bit channel config
// and 13-bit frame length including the 7-byte header without CRC.
pub(super) fn avcc_sample_to_annexb(sample: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(sample.len() + 16);
    let mut pos = 0usize;
    while pos + 4 <= sample.len() {
        let len = u32::from_be_bytes(sample[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + len > sample.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&sample[pos..pos + len]);
        pos += len;
    }
    out
}

pub(super) fn wrap_adts_frame(raw_aac: &[u8], sample_rate_idx: u8, channels: u8) -> Vec<u8> {
    let frame_len = raw_aac.len() + 7;
    let mut out = Vec::with_capacity(frame_len);
    out.push(0xFF);
    out.push(0xF1); // MPEG-4, Layer 0, no CRC
    out.push(((1u8) << 6) | ((sample_rate_idx & 0x0F) << 2) | ((channels >> 2) & 0x01));
    out.push(((channels & 0x03) << 6) | (((frame_len >> 11) & 0x03) as u8));
    out.push(((frame_len >> 3) & 0xFF) as u8);
    out.push((((frame_len & 0x07) as u8) << 5) | 0x1F);
    out.push(0xFC);
    out.extend_from_slice(raw_aac);
    out
}
