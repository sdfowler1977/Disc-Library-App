use super::*;
use disc_library::{
    audio_codecs::{self as audio, PcmTrack},
    media_pipeline::{ac3, mkv, mp2, mp4},
};

pub struct Sound {
    pub pcm: PcmTrack,
    pub codec: &'static str,
    pub kbps: u32,
}
pub fn tone(
    codec: &'static str,
    hz: f32,
    rate: u32,
    channels: usize,
    duration: f32,
    level: f32,
) -> Sound {
    let samples = interleaved(&tone_samples(&[hz], rate, duration, level), channels);
    Sound {
        pcm: pcm_track(samples, rate, channels, "Audio", *b"und"),
        codec,
        kbps: if codec == "aac" { 128 } else { 192 },
    }
}
impl Sound {
    pub fn named(mut self, lang: [u8; 3], name: &str) -> Self {
        self.pcm.language = lang;
        self.pcm.name = name.into();
        self
    }
    pub fn bitrate(mut self, kbps: u32) -> Self {
        self.kbps = kbps;
        self
    }
    pub fn packets(&self) -> (Vec<u8>, Vec<(Vec<u8>, u32)>) {
        let p = &self.pcm;
        match self.codec {
            "aac" | "main" | "transient" => {
                let (mut frames, mut config) =
                    encode_aac(&p.samples, p.sample_rate, p.channels, self.kbps);
                if self.codec == "transient" {
                    // A stereo transition into eight short windows, followed by long-stop.
                    // The transition packets use zero spectral bands at the quiet lead-in.
                    for seq in 1..=3 {
                        let mut b = fields::Bits::default();
                        b.put(1, 3);
                        b.put(0, 4);
                        b.put(1, 1);
                        b.put(0, 1);
                        b.put(seq, 2);
                        b.put(0, 1);
                        b.put(0, if seq == 2 { 11 } else { 7 });
                        b.put(0, 2);
                        for _ in 0..2 {
                            b.put(100, 8);
                            b.put(0, 3);
                        }
                        b.put(7, 3);
                        frames[seq as usize] = b.bytes;
                    }
                }
                if self.codec == "main" {
                    config[0] = (config[0] & 7) | 8;
                }
                (
                    config.to_vec(),
                    frames.into_iter().map(|x| (x, 1024)).collect(),
                )
            }
            "ac3" => {
                let bytes =
                    ac3::encode_pcm(&p.samples, p.channels, p.sample_rate, self.kbps).unwrap();
                (
                    vec![],
                    ac3::split_syncframes(&bytes)
                        .frames
                        .into_iter()
                        .map(|x| (x, 1536))
                        .collect(),
                )
            }
            "mp2" => {
                let bytes = audio::mpeg_audio::encode_mp2(p, self.kbps).unwrap();
                (
                    vec![],
                    mp2::split_syncframes(&bytes)
                        .frames
                        .into_iter()
                        .map(|x| (x, 1152))
                        .collect(),
                )
            }
            "alac" => audio::alac::encode_alac_packets(p).unwrap(),
            "flac" => audio::flac::encode_flac_packets(p).unwrap(),
            "vorbis" => {
                let (headers, packets) = audio::ogg::encode_vorbis_packets(p, self.kbps).unwrap();
                let mut last = 0;
                (
                    {
                        let mut h = vec![2];
                        for x in &headers[..2] {
                            h.extend(std::iter::repeat_n(255, x.len() / 255));
                            h.push((x.len() % 255) as u8);
                        }
                        h.extend(headers.concat());
                        h
                    },
                    packets
                        .into_iter()
                        .map(|(x, g)| {
                            let n = g - last;
                            last = g;
                            (x, n as u32)
                        })
                        .collect(),
                )
            }
            other => panic!("unsupported audio {other}"),
        }
    }
}

pub fn avc(w: usize, h: usize, n: usize, fps: u32, profile: u8, cabac: bool, b: u8) -> H264Encode {
    let mut cfg = H264EncoderConfig::new(w, h, fps, 8000);
    cfg.rate_control = RateControlMode::Cqp { qp: 1 };
    cfg.profile_idc = Some(profile);
    cfg.use_cabac = cabac;
    cfg.max_ref_frames = if profile == 66 {
        1
    } else if b == 3 {
        4
    } else {
        3
    };
    cfg.b_frames = b;
    cfg.keyframe_interval = 12;
    cfg.set_frame_rate(fps, 1);
    encode_h264(&cfg, &pattern_frames(&PatternSpec::new(w, h, n)))
}
pub fn movie(
    path: &Path,
    video: Option<&H264Encode>,
    fps: u32,
    sounds: &[Sound],
    subtitle: Option<&str>,
) {
    let (w, h) = video
        .map(|v| (v.width as u32, v.height as u32))
        .unwrap_or((0, 0));
    let mut writer = Mp4Writer::create(path, w, h, fps, &MediaTags::default(), &[]).unwrap();
    if path.extension().unwrap() == "m4a" {
        writer.set_brand(Mp4Brand::M4a);
    }
    if let Some(v) = video {
        writer.set_video_config(v.avcc_record.clone());
        for (i, s) in v.samples.iter().enumerate() {
            writer
                .write_video_sample_at(s, v.keyframes[i], v.offsets[i])
                .unwrap();
        }
    }
    for (i, sound) in sounds.iter().enumerate() {
        let p = &sound.pcm;
        let (name, lang, rate, ch) = (&p.name, p.language, p.sample_rate, p.channels as u16);
        if sound.codec == "pcm" {
            let track = writer.add_audio(AudioTrackSpec::pcm(
                name,
                lang,
                rate,
                ch,
                mp4::PcmDepth::Bits16,
            ));
            writer.write_pcm_samples(track, &p.samples).unwrap();
            continue;
        }
        let (private, packets) = sound.packets();
        let spec = match sound.codec {
            "aac" | "main" | "transient" => {
                AudioTrackSpec::aac(name, lang, rate, ch, private.try_into().unwrap())
            }
            "ac3" => AudioTrackSpec::ac3(name, lang, rate, ch),
            "alac" => AudioTrackSpec::alac(name, lang, rate, ch, private),
            _ => panic!("unknown movie sound"),
        };
        let track = writer.add_audio(spec);
        writer.set_audio_default(track, i == 0);
        for (packet, n) in packets {
            writer
                .write_audio_sample_with_duration(track, &packet, n)
                .unwrap();
        }
    }
    if let Some(text) = subtitle {
        let track = writer.add_text_subtitle(mp4::SubtitleTrackSpec {
            name: "Captions".into(),
            language_iso639_2: *b"eng",
            width: w,
            height: h,
            palette_yuv: [0; 64],
            enabled: true,
        });
        let mut bytes = (text.len() as u16).to_be_bytes().to_vec();
        bytes.extend(text.as_bytes());
        writer.write_subtitle_sample(track, 0, 200, &bytes).unwrap();
    }
    writer.finish().unwrap();
}

pub fn matroska(path: &Path, video: Option<&H264Encode>, sounds: &[Sound], streaming: bool) {
    let mut tracks = vec![];
    let mut blocks = vec![];
    let mut duration = 0;
    if let Some(v) = video {
        tracks.push(mkv_video_track(
            1,
            "V_MPEG4/ISO/AVC",
            v.avcc_record.clone(),
            v.width as u32,
            v.height as u32,
            *b"und",
            "Video",
            true,
            40_000_000,
        ));
        for (i, s) in v.samples.iter().enumerate() {
            let pts_ms = (i as i64 + i64::from(v.offsets[i])) as u64 * 40;
            blocks.push((
                i as u64 * 40,
                MkvBlockInput {
                    track_number: 1,
                    pts_ms,
                    keyframe: v.keyframes[i],
                    data: s.clone(),
                },
            ));
        }
        duration = v.samples.len() as u64 * 40;
    }
    for (i, s) in sounds.iter().enumerate() {
        let p = &s.pcm;
        let id = match s.codec {
            "aac" => "A_AAC",
            "mp2" => "A_MPEG/L2",
            "flac" => "A_FLAC",
            "vorbis" => "A_VORBIS",
            "ac3" => "A_AC3",
            _ => panic!(),
        };
        let (mut private, packets) = s.packets();
        if s.codec == "aac" && p.sample_rate == 22050 {
            private.extend([0x56, 0xe5, 0]);
        }
        let number = tracks.len() as u64 + 1;
        tracks.push(mkv_audio_track(
            number,
            id,
            private,
            p.sample_rate,
            p.channels as u16,
            p.language,
            &p.name,
            i == 0,
        ));
        let mut pos = 0u64;
        for (data, n) in packets {
            let pts_ms = pos * 1000 / u64::from(p.sample_rate);
            blocks.push((
                pts_ms,
                MkvBlockInput {
                    track_number: number,
                    pts_ms,
                    keyframe: true,
                    data,
                },
            ));
            pos += u64::from(n);
        }
        duration = duration.max(p.frames() as u64 * 1000 / u64::from(p.sample_rate));
    }
    blocks.sort_by_key(|x| x.0);
    let blocks: Vec<_> = blocks.into_iter().map(|x| x.1).collect();
    if streaming {
        write_mkv_streaming(path, "Stream", &tracks, &blocks, None);
    } else {
        write_mkv_seeks(path, "Program", &tracks, &blocks, Some(duration), None);
    }
}

pub fn elementary(path: &Path, s: &Sound) {
    let data = match s.codec {
        "aac" => {
            let (frames, _) = encode_aac(&s.pcm.samples, s.pcm.sample_rate, s.pcm.channels, s.kbps);
            adts_frames(&frames, s.pcm.sample_rate, s.pcm.channels).concat()
        }
        "mp2" => audio::mpeg_audio::encode_mp2(&s.pcm, s.kbps).unwrap(),
        "mp3" => audio::mpeg_audio::encode_mp3(&s.pcm, s.kbps).unwrap(),
        "flac" => audio::flac::encode_flac(&s.pcm).unwrap(),
        _ => panic!(),
    };
    fs::write(path, data).unwrap();
}

pub fn from_wav(path: &Path, codec: &'static str, rate: u32, kbps: u32) -> Sound {
    let (sr, ch, samples) = read_wav(path);
    let samples = audio::resample_f32(&samples, ch as usize, sr, rate);
    Sound {
        pcm: PcmTrack::new(rate, ch as usize, samples),
        codec,
        kbps,
    }
}

// Move the movie index after the payload, preserving all sample offsets.
pub fn trailing_index(path: &Path) {
    fn adjust(bytes: &mut [u8], shift: u32) {
        let mut at = 0;
        while at + 8 <= bytes.len() {
            let n = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
            assert!(n >= 8 && at + n <= bytes.len());
            match &bytes[at + 4..at + 8] {
                b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" => {
                    adjust(&mut bytes[at + 8..at + n], shift)
                }
                b"stco" => {
                    for x in bytes[at + 16..at + n].chunks_exact_mut(4) {
                        let old = u32::from_be_bytes(x[..].try_into().unwrap());
                        x.copy_from_slice(&(old - shift).to_be_bytes());
                    }
                }
                b"co64" => {
                    for x in bytes[at + 16..at + n].chunks_exact_mut(8) {
                        let old = u64::from_be_bytes(x[..].try_into().unwrap());
                        x.copy_from_slice(&(old - u64::from(shift)).to_be_bytes());
                    }
                }
                _ => (),
            }
            at += n;
        }
    }
    let mut bytes = fs::read(path).unwrap();
    let start = u32::from_be_bytes(bytes[..4].try_into().unwrap()) as usize;
    assert_eq!(&bytes[start + 4..start + 8], b"moov");
    let n = u32::from_be_bytes(bytes[start..start + 4].try_into().unwrap());
    let mut index: Vec<_> = bytes.drain(start..start + n as usize).collect();
    adjust(&mut index, n);
    // MOV sound descriptions may put the elementary-stream descriptor in a
    // wave extension. Expand the trailing index only, leaving media offsets
    // intact. Each enclosing atom must include the extra bytes in its size.
    if path.extension().is_some_and(|ext| ext == "mov") {
        fn nested(data: &[u8]) -> Vec<u8> {
            let mut out = vec![];
            let mut input = data;
            while !input.is_empty() {
                let len = u32::from_be_bytes(input[..4].try_into().unwrap()) as usize;
                let kind = &input[4..8];
                let body = &input[8..len];
                let prefix = match kind {
                    b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" => Some(0),
                    b"stsd" => Some(8),
                    b"mp4a" => Some(28),
                    _ => None,
                };
                if let Some(skip) = prefix {
                    let children = nested(&body[skip..]);
                    out.extend(((8 + skip + children.len()) as u32).to_be_bytes());
                    out.extend(kind);
                    out.extend(&body[..skip]);
                    out.extend(children);
                } else if kind == b"esds" {
                    out.extend(((8 + 12 + len + 8) as u32).to_be_bytes());
                    out.extend(b"wave");
                    out.extend(12u32.to_be_bytes());
                    out.extend(b"frmamp4a");
                    out.extend(&input[..len]);
                    out.extend(8u32.to_be_bytes());
                    out.extend([0; 4]);
                } else {
                    out.extend(&input[..len]);
                }
                input = &input[len..];
            }
            out
        }
        index = nested(&index);
    }
    bytes.extend(index);
    fs::write(path, bytes).unwrap();
}

pub fn annex(v: &H264Encode, i: usize) -> Vec<u8> {
    let mut out = vec![0, 0, 0, 1, 9, 0xf0];
    if v.keyframes[i] {
        let mut r = &v.avcc_record[5..];
        for _ in 0..2 {
            let count = r[0] & 31;
            r = &r[1..];
            for _ in 0..count {
                let len = u16::from_be_bytes(r[..2].try_into().unwrap()) as usize;
                out.extend([0, 0, 0, 1]);
                out.extend(&r[2..2 + len]);
                r = &r[2 + len..];
            }
        }
    }
    let mut r = &v.samples[i][..];
    while !r.is_empty() {
        let len = u32::from_be_bytes(r[..4].try_into().unwrap()) as usize;
        out.extend([0, 0, 0, 1]);
        out.extend(&r[4..4 + len]);
        r = &r[4 + len..];
    }
    out
}

pub fn mpeg_video(w: u16, h: u16, n: u32, rate_code: u8) -> Vec<u8> {
    use disc_library::media_pipeline::mpeg2::*;
    let mut es = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: w,
        height: h,
        aspect: VideoAspect::Ratio4x3,
        frame_count: n,
        telecined: false,
        letterboxed: true,
        luma_level: 7,
    });
    for i in 0..es.len() - 8 {
        if es[i..i + 4] == [0, 0, 1, 0xb3] {
            es[i + 7] = (es[i + 7] & 0xf0) | rate_code;
        }
    }
    es
}

pub fn mpeg(path: &Path, video: Option<(u16, u16, u32, u8)>, sounds: &[Sound]) {
    let mut streams = vec![];
    if let Some((w, h, n, rate)) = video {
        let es = mpeg_video(w, h, n, rate);
        let step = match rate {
            1 => 3753,
            3 => 3600,
            4 => 3003,
            5 => 3000,
            _ => panic!(),
        };
        let mut starts: Vec<_> = es
            .windows(4)
            .enumerate()
            .filter(|(_, b)| *b == [0, 0, 1, 0])
            .map(|(i, _)| i)
            .collect();
        assert_eq!(starts.len(), n as usize);
        starts[0] = 0;
        starts.push(es.len());
        let pes = starts
            .windows(2)
            .enumerate()
            .map(|(i, w)| TsPes {
                data: es[w[0]..w[1]].to_vec(),
                pts: Some(9000 + i as u64 * step),
                dts: None,
            })
            .collect();
        streams.push(TsStream {
            pid: 0x1011,
            stream_type: 2,
            language: None,
            pes,
        });
    }
    for (i, s) in sounds.iter().enumerate() {
        streams.push(audio_stream(s, 0x1100 + i as u16));
    }
    match path.extension().unwrap().to_str().unwrap() {
        "ts" | "mts" | "m2ts" => fs::write(
            path,
            mux_ts(
                &streams,
                streams[0].pid,
                path.extension().unwrap() == "m2ts",
            ),
        )
        .unwrap(),
        _ => {
            let mut out = vec![];
            let mut order = vec![];
            for s in &streams {
                for p in &s.pes {
                    order.push((p.pts, s.stream_type, s.pid, p));
                }
            }
            order.sort_by_key(|x| x.0);
            for (_, ty, pid, p) in order {
                out.extend(PS_PACK);
                if ty == 0x81 {
                    let mut data = vec![0x80 + (pid - 0x1100) as u8, 1, 0, 1];
                    data.extend(&p.data);
                    write_ps_pes(
                        &mut out,
                        0xbd,
                        &TsPes {
                            pts: p.pts,
                            dts: None,
                            data,
                        },
                    );
                } else {
                    write_ps_pes(&mut out, if ty == 2 { 0xe0 } else { 0xc0 }, p);
                }
            }
            out.extend([0, 0, 1, 0xb9]);
            fs::write(path, out).unwrap();
        }
    }
}
fn audio_stream(s: &Sound, pid: u16) -> TsStream {
    let (_, packets) = s.packets();
    let mut pos = 0u64;
    let pes = packets
        .into_iter()
        .map(|(data, n)| {
            let pts = Some(9000 + pos * 90000 / u64::from(s.pcm.sample_rate));
            pos += u64::from(n);
            let data = if s.codec == "aac" {
                adts_frames(&[data], s.pcm.sample_rate, s.pcm.channels).remove(0)
            } else {
                data
            };
            TsPes {
                pts,
                dts: None,
                data,
            }
        })
        .collect();
    TsStream {
        pid,
        stream_type: match s.codec {
            "aac" => 15,
            "mp2" => 3,
            "ac3" => 0x81,
            _ => panic!(),
        },
        language: Some(s.pcm.language),
        pes,
    }
}
pub fn avc_ts(path: &Path, video: &H264Encode, sound: &Sound) {
    let pes = (0..video.samples.len())
        .map(|i| TsPes {
            data: annex(video, i),
            pts: Some(18000 + (i as i64 + i64::from(video.offsets[i])) as u64 * 3600),
            dts: Some(i as u64 * 3600),
        })
        .collect();
    let mut audio = audio_stream(sound, 0x101);
    for p in &mut audio.pes {
        *p.pts.as_mut().unwrap() += 9000;
    }
    fs::write(
        path,
        mux_ts(
            &[
                TsStream {
                    pid: 0x100,
                    stream_type: 27,
                    language: None,
                    pes,
                },
                audio,
            ],
            0x100,
            false,
        ),
    )
    .unwrap();
}
pub fn flash(path: &Path, v: &H264Encode, s: &Sound) {
    fn tag(out: &mut Vec<u8>, ty: u8, ms: u32, prefix: &[u8], payload: &[u8]) {
        let n = (prefix.len() + payload.len()) as u32;
        out.push(ty);
        out.extend(&n.to_be_bytes()[1..]);
        out.extend(&ms.to_be_bytes()[1..]);
        out.extend([0; 4]);
        out.extend(prefix);
        out.extend(payload);
        out.extend((n + 11).to_be_bytes());
    }
    let mut out = b"FLV\x01\x05\0\0\0\x09\0\0\0\0".to_vec();
    let (asc, audio) = s.packets();
    tag(&mut out, 9, 0, &[0x17, 0, 0, 0, 0], &v.avcc_record);
    tag(&mut out, 8, 0, &[0xaf, 0], &asc);
    let mut a = 0;
    for (i, packet) in v.samples.iter().enumerate() {
        tag(
            &mut out,
            9,
            i as u32 * 40,
            &[if v.keyframes[i] { 0x17 } else { 0x27 }, 1, 0, 0, 0],
            packet,
        );
        while a < audio.len() && a * 1024000 / (s.pcm.sample_rate as usize) < (i + 1) * 40 {
            tag(
                &mut out,
                8,
                (a * 1024000 / s.pcm.sample_rate as usize) as u32,
                &[0xaf, 1],
                &audio[a].0,
            );
            a += 1;
        }
    }
    fs::write(path, out).unwrap();
}

pub fn avi(path: &Path, w: u32, h: u32, frames: &[Vec<u8>], dv: bool, pcm: &PcmTrack) {
    fn chunk(tag: &[u8], data: &[u8]) -> Vec<u8> {
        let mut b = tag.to_vec();
        b.extend((data.len() as u32).to_le_bytes());
        b.extend(data);
        if data.len() % 2 != 0 {
            b.push(0);
        }
        b
    }
    fn words(a: &[u32]) -> Vec<u8> {
        a.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    let list = |name: &[u8], data: &[u8]| chunk(b"LIST", &[name, data].concat());
    let n = frames.len() as u32;
    let (den, num) = if dv { (1001, 30000) } else { (1, 25) };
    let mut hd = chunk(
        b"avih",
        &words(&[
            1000000 * den / num,
            0,
            0,
            0x10,
            n,
            0,
            2,
            w * h * 3,
            w,
            h,
            0,
            0,
            0,
            0,
        ]),
    );
    let codec = if dv { b"dvsd" } else { b"H264" };
    let mut st = b"vids".to_vec();
    st.extend(codec);
    st.extend(words(&[
        0,
        0,
        0,
        den,
        num,
        0,
        n,
        w * h * 3,
        u32::MAX,
        0,
        0,
        w | (h << 16),
    ]));
    let mut fmt = words(&[40, w, h, 1 | (24 << 16)]);
    fmt.extend(codec);
    fmt.extend(words(&[w * h * 3, 0, 0, 0, 0]));
    hd.extend(list(
        b"strl",
        &[chunk(b"strh", &st), chunk(b"strf", &fmt)].concat(),
    ));
    let align = pcm.channels as u32 * 2;
    let rate = pcm.sample_rate;
    let mut st = b"auds".to_vec();
    st.extend(words(&[
        0,
        0,
        0,
        0,
        align,
        rate * align,
        0,
        pcm.frames() as u32,
        align * 2048,
        u32::MAX,
        align,
        0,
        0,
    ]));
    let fmt = words(&[
        1 | ((pcm.channels as u32) << 16),
        rate,
        align * rate,
        align | (16 << 16),
    ]);
    hd.extend(list(
        b"strl",
        &[chunk(b"strh", &st), chunk(b"strf", &fmt)].concat(),
    ));
    let mut movi = vec![];
    let mut idx = vec![];
    for (i, frame) in frames.iter().enumerate() {
        let boundary = |k: usize| k * pcm.frames() / frames.len() * pcm.channels;
        let a: Vec<_> = pcm.samples[boundary(i)..boundary(i + 1)]
            .iter()
            .flat_map(|s| ((s * 32767.) as i16).to_le_bytes())
            .collect();
        for (tag, b) in [(b"00dc", frame), (b"01wb", &a)] {
            idx.extend(tag);
            idx.extend(words(&[
                if dv || i == 0 || tag == b"01wb" {
                    16
                } else {
                    0
                },
                4 + movi.len() as u32,
                b.len() as u32,
            ]));
            movi.extend(chunk(tag, b));
        }
    }
    fs::write(
        path,
        chunk(
            b"RIFF",
            &[
                b"AVI ".to_vec(),
                list(b"hdrl", &hd),
                list(b"movi", &movi),
                chunk(b"idx1", &idx),
            ]
            .concat(),
        ),
    )
    .unwrap();
}
