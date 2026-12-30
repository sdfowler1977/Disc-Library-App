use super::*;
use disc_library::{
    audio_codecs::{aiff, ogg},
    media_pipeline::{ac3, hevc},
};
use serde_json::{json, Value};

pub(super) fn hevc_frames(config: &[u8], packets: &[Vec<u8>]) -> Vec<DecodedPicture> {
    let (_, _, frames) = hevc::decode_hvcc_samples_yuv420p(config, packets).expect("HEVC samples");
    assert_eq!(frames.len(), packets.len());
    frames
        .into_iter()
        .map(|f| DecodedPicture {
            width: f.width,
            height: f.height,
            y: f.y,
            u: f.u,
            v: f.v,
        })
        .collect()
}
pub(super) fn ts_audio(codec: Codec, data: &[u8]) -> (u32, u16) {
    match codec {
        Codec::Aac => aac_lc::validate_aac_lc_config(&adts_config(data)).unwrap(),
        Codec::Ac3 => {
            let h = ac3::parse_frame_header(data).unwrap();
            (h.sample_rate, h.channels)
        }
        _ => (0, 0),
    }
}
pub fn png(path: &Path) -> (usize, usize, Vec<u8>) {
    let pic = disc_library::web_page::decode_png(&fs::read(path).unwrap()).unwrap();
    (
        pic.width as usize,
        pic.height as usize,
        pic.pixels.iter().flat_map(|p| [p.r, p.g, p.b]).collect(),
    )
}
pub fn rgb(p: &DecodedPicture) -> Vec<u8> {
    let mut out = vec![];
    for (i, &y) in p.y.iter().enumerate() {
        let c = i / p.width / 2 * (p.width / 2) + i % p.width / 2;
        let (y, u, v) = (
            (f32::from(y) - 16.) * 1.164,
            f32::from(p.u[c]) - 128.,
            f32::from(p.v[c]) - 128.,
        );
        out.extend(
            [y + 1.596 * v, y - 0.392 * u - 0.813 * v, y + 2.017 * u].map(|x| x.round() as u8),
        );
    }
    out
}

pub(super) fn wave(bytes: &[u8]) -> (u32, u16, Vec<f32>, &'static str) {
    assert_eq!(&bytes[..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    let mut rest = &bytes[12..];
    let mut fmt = &[][..];
    let mut data = &[][..];
    while rest.len() >= 8 {
        let n = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
        match &rest[..4] {
            b"fmt " => fmt = &rest[8..8 + n],
            b"data" => data = &rest[8..8 + n],
            _ => (),
        }
        rest = &rest[8 + n + (n & 1)..];
    }
    let word = |i| u16::from_le_bytes(fmt[i..i + 2].try_into().unwrap());
    let code = if word(0) == 0xfffe { word(24) } else { word(0) };
    let rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
    let channels = word(2);
    let (samples, codec) = match (code, word(14)) {
        (1, 16) => (pcm_bytes_to_f32(data, false), "pcm_s16le"),
        (1, 24) => (
            data.chunks_exact(3)
                .map(|b| i32::from_le_bytes([0, b[0], b[1], b[2]]) as f32 / 2147483648.)
                .collect(),
            "pcm_s24le",
        ),
        (3, 32) => (
            data.chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect(),
            "pcm_f32le",
        ),
        x => panic!("unrecognized WAVE format {x:?}"),
    };
    assert!(!samples.is_empty() && samples.len() % channels as usize == 0);
    (rate, channels, samples, codec)
}

fn be(b: &[u8]) -> usize {
    u32::from_be_bytes(b[..4].try_into().unwrap()) as usize
}
fn atoms(mut b: &[u8]) -> Vec<(&[u8], &[u8], usize)> {
    let mut pos = 0;
    let mut out = vec![];
    while !b.is_empty() {
        let (h, n) = match be(b) {
            0 => (8, b.len()),
            1 => (
                16,
                u64::from_be_bytes(b[8..16].try_into().unwrap()) as usize,
            ),
            n => (8, n),
        };
        out.push((&b[4..8], &b[h..n], pos));
        pos += n;
        b = &b[n..];
    }
    out
}
fn atom<'a>(b: &'a [u8], name: &[u8]) -> &'a [u8] {
    atoms(b).into_iter().find(|a| a.0 == name).unwrap().1
}

#[derive(Default)]
struct AudioPackets {
    asc: Vec<u8>,
    frames: Vec<Vec<u8>>,
}

#[derive(Default)]
struct AvPackets {
    avcc: Vec<u8>,
    video: Vec<Vec<u8>>,
    audio: std::collections::BTreeMap<usize, AudioPackets>,
    duration: u64,
}
impl AvPackets {
    fn decode(&self) -> DecodedMedia {
        let video = decode_h264_samples(&self.avcc, &self.video);
        let mut audio = vec![];
        for track in self.audio.values() {
            let (rate, ch) = aac_lc::validate_aac_lc_config(&track.asc).unwrap();
            assert!(!track.frames.is_empty());
            audio.push(aac_lc::decode_audio_with_rate(&track.frames, ch as usize, rate).unwrap());
        }
        assert!(!video.is_empty());
        DecodedMedia { video, audio }
    }
    fn probe(&self) -> Probe {
        let first = decode_h264_samples(&self.avcc, &self.video[..1])
            .pop()
            .unwrap();
        let mut streams = vec![ProbeStream {
            kind: ProbeKind::Video,
            codec: "avc1".into(),
            width: first.width as u32,
            height: first.height as u32,
            sample_rate: 0,
            channels: 0,
            language: None,
            frames: self.video.len(),
        }];
        for track in self.audio.values() {
            let (rate, ch) = aac_lc::validate_aac_lc_config(&track.asc).unwrap();
            streams.push(ProbeStream {
                kind: ProbeKind::Audio,
                codec: "mp4a".into(),
                width: 0,
                height: 0,
                sample_rate: rate,
                channels: ch,
                language: None,
                frames: track.frames.len(),
            });
        }
        Probe {
            streams,
            duration_ms: self.duration,
            chapters: vec![],
        }
    }
}
fn flv(bytes: &[u8]) -> AvPackets {
    assert_eq!(&bytes[..4], b"FLV\x01");
    let mut pos = be(&bytes[5..]) + 4;
    let mut p = AvPackets::default();
    while pos < bytes.len() {
        let tag = &bytes[pos..];
        let size = be(tag) & 0xffffff;
        let data = &tag[11..11 + size];
        p.duration = p
            .duration
            .max(((be(&tag[4..]) >> 8) | ((tag[7] as usize) << 24)) as u64);
        match tag[0] {
            9 => {
                assert_eq!(data[0] & 15, 7);
                match data[1] {
                    0 => p.avcc = data[5..].to_vec(),
                    1 => p.video.push(data[5..].to_vec()),
                    2 => (),
                    _ => panic!(),
                }
            }
            8 => {
                let (id, kind, payload) = if data[0] == 0x95 {
                    // Enhanced FLV OneTrack carries the codec and track
                    // number before every AAC sequence header and frame.
                    assert_eq!(&data[2..6], b"mp4a");
                    assert_ne!(data[6], 0);
                    (usize::from(data[6]), data[1], &data[7..])
                } else {
                    assert_eq!(data[0] >> 4, 10);
                    (0, data[1], &data[2..])
                };
                let track = p.audio.entry(id).or_default();
                match kind {
                    0 => track.asc = payload.to_vec(),
                    1 => {
                        assert!(!track.asc.is_empty() && !payload.is_empty());
                        track.frames.push(payload.to_vec());
                    }
                    _ => panic!("unsupported FLV audio packet {kind}"),
                }
            }
            18 => (),
            _ => panic!("unexpected FLV tag"),
        }
        assert_eq!(be(&tag[11 + size..]), 11 + size);
        pos += 15 + size;
    }
    p
}

fn fragments(bytes: &[u8]) -> AvPackets {
    let mut p = AvPackets::default();
    let mut ids = std::collections::HashMap::new();
    for (_, trak, _) in atoms(atom(bytes, b"moov"))
        .into_iter()
        .filter(|x| x.0 == b"trak")
    {
        let tk = atom(trak, b"tkhd");
        let id = be(&tk[if tk[0] == 1 { 20 } else { 12 }..]);
        let mdia = atom(trak, b"mdia");
        let md = atom(mdia, b"mdhd");
        let scale = be(&md[if md[0] == 1 { 20 } else { 12 }..]);
        let stsd = atom(atom(atom(mdia, b"minf"), b"stbl"), b"stsd");
        let (name, entry, _) = atoms(&stsd[8..])[0];
        match name {
            b"avc1" => p.avcc = atom(&entry[78..], b"avcC").to_vec(),
            b"mp4a" => {
                let es = atom(&entry[28..], b"esds");
                let mut i = es
                    .windows(2)
                    .position(|x| x == [5, 2] || x == [5, 128])
                    .expect("AAC descriptor")
                    + 1;
                while es[i] & 128 != 0 {
                    i += 1;
                }
                p.audio.entry(id).or_default().asc = es[i + 1..i + 1 + es[i] as usize].to_vec();
            }
            _ => panic!("unsupported fragment entry {name:?}"),
        }
        ids.insert(id, (name == b"avc1", scale));
    }
    for (_, moof, start) in atoms(bytes).into_iter().filter(|x| x.0 == b"moof") {
        for (_, traf, _) in atoms(moof).into_iter().filter(|x| x.0 == b"traf") {
            let h = atom(traf, b"tfhd");
            let flags = be(h);
            let id = be(&h[4..]);
            let (video, scale) = ids[&id];
            let mut k = 8;
            let base = if flags & 1 != 0 {
                k += 8;
                u64::from_be_bytes(h[8..16].try_into().unwrap()) as usize
            } else {
                start
            };
            if flags & 2 != 0 {
                k += 4;
            }
            let dur = if flags & 8 != 0 {
                k += 4;
                be(&h[k - 4..])
            } else {
                0
            };
            let size = if flags & 16 != 0 { be(&h[k..]) } else { 0 };
            let tfdt = atom(traf, b"tfdt");
            let mut tick = if tfdt[0] == 1 {
                u64::from_be_bytes(tfdt[4..12].try_into().unwrap())
            } else {
                be(&tfdt[4..]) as u64
            };
            let mut off = base;
            for (_, run, _) in atoms(traf).into_iter().filter(|x| x.0 == b"trun") {
                let f = be(run);
                let mut i = 8;
                if f & 1 != 0 {
                    off = base
                        .checked_add_signed(be(&run[i..]) as i32 as isize)
                        .unwrap();
                    i += 4
                }
                if f & 4 != 0 {
                    i += 4;
                }
                for _ in 0..be(&run[4..]) {
                    let mut field = |mask, default| {
                        if f & mask != 0 {
                            i += 4;
                            be(&run[i - 4..])
                        } else {
                            default
                        }
                    };
                    tick += field(256, dur) as u64;
                    let n = field(512, size);
                    field(1024, 0);
                    field(2048, 0);
                    assert!(n > 0);
                    (if video {
                        &mut p.video
                    } else {
                        &mut p.audio.get_mut(&id).unwrap().frames
                    })
                    .push(bytes[off..off + n].to_vec());
                    off += n;
                }
                assert_eq!(i, run.len());
            }
            p.duration = p.duration.max(tick * 1000 / scale as u64);
        }
    }
    p
}
fn packet_file(bytes: &[u8]) -> Option<AvPackets> {
    if bytes.starts_with(b"FLV") {
        Some(flv(bytes))
    } else if bytes.get(4..8) == Some(b"ftyp") && atoms(bytes).iter().any(|a| a.0 == b"moof") {
        Some(fragments(bytes))
    } else {
        None
    }
}

fn audio_file(bytes: &[u8]) -> Option<(&'static str, &'static str, PcmTrack, u32)> {
    use disc_library::audio_codecs::{flac, mpeg_audio};
    if bytes.starts_with(b"RIFF") {
        let (sr, ch, samples, c) = wave(bytes);
        Some(("wav", c, PcmTrack::new(sr, ch as usize, samples), 0))
    } else if bytes.starts_with(b"FORM") {
        let codec = match &bytes[8..12] {
            b"AIFF" => "pcm_s24be",
            b"AIFC" => "pcm_f32be",
            _ => panic!(),
        };
        Some(("aiff", codec, aiff::decode_aiff(bytes).unwrap(), 0))
    } else if bytes.starts_with(b"fLaC") {
        Some(("flac", "flac", flac::decode_flac(bytes).unwrap(), 0))
    } else if bytes.starts_with(b"OggS") {
        let codec = if bytes.windows(8).any(|x| x == b"OpusHead") {
            "opus"
        } else {
            "vorbis"
        };
        Some(("ogg", codec, ogg::decode_ogg(bytes).unwrap().remove(0), 0))
    } else if bytes.starts_with(&[11, 119]) {
        let d = ac3_pcm(bytes);
        Some((
            "ac3",
            "ac3",
            PcmTrack::new(d.sample_rate, d.channels as usize, d.samples),
            0,
        ))
    } else if bytes[0] == 255 && bytes[1] & 0xf6 == 0xf0 {
        let (sr, ch) = ts_audio(Codec::Aac, bytes);
        let samples = aac_lc::decode_audio_with_rate(&split_adts(bytes), ch as usize, sr).unwrap();
        Some(("aac", "aac", PcmTrack::new(sr, ch as usize, samples), 0))
    } else if bytes[0] == 255 && bytes[1] & 0xe0 == 0xe0 || bytes.starts_with(b"ID3") {
        let start = if bytes.starts_with(b"ID3") {
            10 + bytes[6..10]
                .iter()
                .fold(0usize, |n, x| n * 128 + *x as usize)
        } else {
            0
        };
        let h = &bytes[start..];
        let (codec, br) = match (h[1] >> 1) & 3 {
            1 => (
                "mp3",
                (if h[1] & 24 == 24 {
                    [
                        0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
                    ]
                } else {
                    [
                        0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0,
                    ]
                })[(h[2] >> 4) as usize]
                    * 1000,
            ),
            2 => (
                "mp2",
                disc_library::media_pipeline::mp2::parse_frame_header(h)
                    .unwrap()
                    .bitrate_kbps
                    * 1000,
            ),
            _ => panic!(),
        };
        Some((
            "mp3",
            codec,
            mpeg_audio::decode_mpeg_audio(bytes).unwrap(),
            br,
        ))
    } else {
        None
    }
}

pub fn describe(path: &Path) -> Value {
    let bytes = fs::read(path).unwrap();
    if bytes.starts_with(b"OggS") {
        let tracks = ogg::decode_ogg(&bytes).unwrap();
        let streams:Vec<_>=tracks.iter().map(|p|json!({"codec_type":"audio","codec_name":if bytes.windows(8).any(|w|w==b"OpusHead"){"opus"}else{"vorbis"},"channels":p.channels,"sample_rate":p.sample_rate})).collect();
        return json!({"format":{"format_name":"ogg","duration":(tracks[0].frames() as f64/tracks[0].sample_rate as f64).to_string()},"streams":streams});
    }
    if let Some((format, codec, p, br)) = audio_file(&bytes) {
        return json!({"format":{"format_name":format,"duration":(p.frames()as f64/p.sample_rate as f64).to_string()},"streams":[{"codec_name":codec,"codec_type":"audio","sample_rate":p.sample_rate,"channels":p.channels,"bit_rate":br.to_string()}]});
    }
    let mut info = vec![];
    let (format, p) = if let Some(packet) = packet_file(&bytes) {
        (
            if bytes.starts_with(b"FLV") {
                "flv"
            } else {
                "mov,mp4,m4a"
            },
            packet.probe(),
        )
    } else if bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        let flags = mkv_default_flags(path);
        for t in read_mkv(path).tracks {
            info.push((
                t.language,
                t.name,
                flags.iter().find(|x| x.0 == t.track_number).unwrap().1,
            ));
        }
        ("matroska,webm", probe_mkv(path))
    } else if &bytes[4..8] == b"ftyp" {
        for t in mp4_read_tracks(path) {
            info.push((t.language, t.name, t.enabled));
        }
        ("mov,mp4,m4a", probe_mp4(path))
    } else {
        ("mpegts", probe_ts(path))
    };
    let streams:Vec<_>=p.streams.iter().enumerate().map(|(i,s)|{
        let codec=match s.codec.as_str(){
            "avc1"|"avc3"|"V_MPEG4/ISO/AVC"=>"h264","hvc1"|"hev1"|"V_MPEGH/ISO/HEVC"=>"hevc",
            "mp4a"|"A_AAC"=>"aac","ac-3"|"A_AC3"=>"ac3","A_VORBIS"=>"vorbis","A_OPUS"=>"opus",
            "A_FLAC"=>"flac","V_VP8"=>"vp8","V_VP9"=>"vp9","V_AV1"=>"av1",
            "sowt"=>"pcm_s16le","in24"|"s24l"=>"pcm_s24le",other=>other
        };
        let kind=match s.kind{ProbeKind::Video=>"video",ProbeKind::Audio=>"audio",ProbeKind::Subtitle=>"subtitle"};
        let mut item=json!({"codec_name":codec,"codec_type":kind,"width":s.width,"height":s.height,"nb_frames":s.frames.to_string(),"channels":s.channels,"sample_rate":s.sample_rate});
        if let Some((lang,name,enabled))=info.get(i){
            item["tags"]=json!({"language":String::from_utf8_lossy(lang),"title":name});
            item["disposition"]=json!({"default":u8::from(*enabled)});
        }
        item
    }).collect();
    json!({"format":{"format_name":format,"tags":{"major_brand":if &bytes[4..8]==b"ftyp"{std::str::from_utf8(&bytes[8..12]).unwrap()}else{""}},"duration":(p.duration_ms as f64/1000.).to_string()},"streams":streams})
}
pub fn decoded(path: &Path) -> DecodedMedia {
    let bytes = fs::read(path).unwrap();
    let d = if let Some(p) = packet_file(&bytes) {
        p.decode()
    } else if bytes.starts_with(b"OggS") {
        DecodedMedia {
            video: vec![],
            audio: ogg::decode_ogg(&bytes)
                .unwrap()
                .into_iter()
                .map(|p| p.samples)
                .collect(),
        }
    } else if let Some((_, _, p, _)) = audio_file(&bytes) {
        DecodedMedia {
            video: vec![],
            audio: vec![p.samples],
        }
    } else if &bytes[4..8] == b"ftyp" {
        decode_mp4_cleanly(path)
    } else {
        decode_cleanly(path)
    };
    assert!(
        !d.video.is_empty() || !d.audio.is_empty(),
        "empty media {}",
        path.display()
    );
    for a in &d.audio {
        assert!(!a.is_empty() && a.iter().all(|x| x.is_finite()));
    }
    d
}
pub fn verify(path: &Path) {
    decoded(path);
}
pub fn samples(path: &Path, index: usize, channels: usize, rate: u32) -> Vec<f32> {
    let info = describe(path);
    let track = info["streams"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|x| x["codec_type"] == "audio")
        .nth(index)
        .unwrap();
    let ch = track["channels"].as_u64().unwrap() as usize;
    let sr = track["sample_rate"].as_u64().unwrap() as u32;
    let pcm = decoded(path).audio.remove(index);
    let data = if ch == channels {
        pcm
    } else if channels == 1 {
        pcm.chunks_exact(ch)
            .map(|f| f.iter().sum::<f32>() / ch as f32)
            .collect()
    } else {
        assert_eq!(ch, 1);
        interleaved(&pcm, channels)
    };
    if sr == rate {
        data
    } else {
        disc_library::audio_codecs::resample_f32(&data, channels, sr, rate)
    }
}

pub(super) fn ac3_pcm(data: &[u8]) -> PcmTrack {
    let pcm = ac3::decode_pcm(data).unwrap().into_wave();
    let samples = (0..pcm.planes[0].len())
        .flat_map(|i| pcm.planes.iter().map(move |p| f32::from(p[i]) / 32768.))
        .collect();
    PcmTrack::new(pcm.sample_rate, pcm.channels, samples)
}
