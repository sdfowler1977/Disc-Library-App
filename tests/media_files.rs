//! File import, timeline preservation and DVD menu rendering through CLI and RPC.
#[path = "support/media_oracle.rs"]
mod media_oracle;
use disc_library::media_pipeline::{mp4, mpeg2};
use media_oracle::{fields::Bits, fixture as fx};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::Duration,
};

fn root(label: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("media-{label}-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}
fn process(dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", dir);
    cmd
}
fn cli(dir: &Path, args: &[&str]) {
    let out = process(dir).args(args).output().unwrap();
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}
struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn start_mcp_server(dir: &Path) -> (Server, String, String) {
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(dir.join("settings"), rows.join("\n")).unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        process(dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut endpoint = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut endpoint)
        .unwrap();
    let addr = format!("127.0.0.1:{port}");
    assert_eq!(endpoint.trim(), format!("http://{addr}/mcp"));
    let key = fs::read_to_string(dir.join("server.key")).unwrap();
    (server, addr, key)
}

fn mcp_rpc(addr: &str, key: &str, method: &str, params: Value) -> Value {
    let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .unwrap();
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
        key.trim(),
        body.len()
    )
    .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
    reply["result"].clone()
}

fn timeline(path: &Path) -> (i64, i64, i64) {
    if path.extension().unwrap() == "mkv" {
        let parsed = media_oracle::read_mkv(path);
        let v = &parsed.tracks[0];
        let pts: Vec<_> = parsed
            .blocks
            .iter()
            .filter(|b| b.track_number == v.track_number)
            .map(|b| b.pts_ms as i64)
            .collect();
        return (
            pts[0],
            *pts.last().unwrap(),
            (v.default_duration_ns / 1_000_000) as i64,
        );
    }
    let tracks = mp4::read_tracks(path).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    let mut dts = 0;
    let mut timing = vec![];
    for i in 0..video.sizes.len() {
        let pts = dts + i64::from(video.composition_offsets.get(i).copied().unwrap_or(0));
        let duration = i64::from(
            video
                .sample_durations
                .get(i)
                .copied()
                .unwrap_or(video.sample_delta),
        );
        timing.push((pts, duration));
        dts += duration;
    }
    let ms = |t: i64| t * 1000 / i64::from(video.timescale);
    let &(last, duration) = timing.last().unwrap();
    (ms(timing[0].0), ms(last), ms(duration))
}
fn projection(samples: &[f32], hz: f64) -> f64 {
    let (mut sin, mut cos) = (0., 0.);
    for (i, &s) in samples.iter().enumerate() {
        let phase = std::f64::consts::TAU * hz * i as f64 / 48000.;
        sin += s as f64 * phase.sin();
        cos += s as f64 * phase.cos();
    }
    sin.hypot(cos)
}
fn check_media(path: &Path) -> Vec<Vec<f32>> {
    let d = media_oracle::decoded(path);
    assert_eq!(d.video.len(), 25);
    assert!(d.video.windows(2).any(|p| p[0].y != p[1].y));
    assert_eq!(d.audio.len(), 2);
    let info = media_oracle::describe(path);
    let tracks: Vec<_> = info["streams"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["codec_type"] == "audio")
        .collect();
    assert_eq!(tracks.len(), 2);
    for (i, (lang, hz)) in [("eng", 880.), ("fra", 440.)].into_iter().enumerate() {
        assert_eq!(tracks[i]["tags"]["language"], lang, "{path:?}");
        assert_eq!(tracks[i]["disposition"]["default"], u8::from(i == 0));
        let pcm = media_oracle::samples(path, i, 1, 48000);
        let want = projection(&pcm, hz);
        assert!(
            want > pcm.len() as f64 * 0.01 && want > 10. * projection(&pcm, 1320. - hz),
            "{path:?}, track {i}"
        );
    }
    d.audio
}
#[test]
fn filters_and_pipeline_preserve_distinct_tracks_and_timeline() {
    let dir = root("tracks");
    let sounds = |codec| {
        [
            fx::tone(codec, 440., 48000, 1, 1., 0.125).named(*b"fra", "French"),
            fx::tone(codec, 880., 48000, 1, 1., 0.125).named(*b"eng", "English"),
        ]
    };
    let video = fx::avc(320, 240, 25, 25, 66, false, 0);
    let aac = sounds("aac");
    fx::movie(&dir.join("baseline.mp4"), Some(&video), 25, &aac, None);
    fx::matroska(&dir.join("baseline.mkv"), Some(&video), &aac, false);
    for ext in ["mts", "m2ts"] {
        fx::mpeg(
            &dir.join(format!("source.{ext}")),
            Some((320, 240, 25, 3)),
            &sounds("ac3"),
        );
    }
    fs::create_dir_all(dir.join("VIDEO_TS")).unwrap();
    let vob = dir.join("VIDEO_TS/VTS_01_1.VOB");
    fx::mpeg(&vob, Some((720, 576, 25, 3)), &sounds("ac3"));
    let mut ifo = vec![0u8; 2048];
    ifo[..12].copy_from_slice(b"DVDVIDEO-VTS");
    ifo[0x203] = 2;
    for (i, lang) in [b"fr", b"en"].iter().enumerate() {
        let off = 0x204 + i * 8;
        ifo[off] = 4;
        ifo[off + 1] = 1;
        ifo[off + 2..off + 4].copy_from_slice(*lang);
    }
    fs::write(dir.join("VIDEO_TS/VTS_01_0.IFO"), ifo).unwrap();
    for name in [
        "source.mts",
        "source.m2ts",
        "VIDEO_TS/VTS_01_1.VOB",
        "baseline.mp4",
        "baseline.mkv",
    ] {
        let src = dir.join(name);
        let baseline = name.starts_with("baseline");
        let reference = baseline.then(|| media_oracle::decoded(&src));
        for route in ["filter", "pipeline"] {
            let out = dir.join(format!("{name}-{route}.mp4"));
            if route == "filter" {
                cli(
                    &dir,
                    &[
                        "--video-filters",
                        &json!({"source":src,"output":out}).to_string(),
                    ],
                );
            } else {
                cli(
                    &dir,
                    &[
                        "--pipeline",
                        src.to_str().unwrap(),
                        out.to_str().unwrap(),
                        "archival-master",
                        "--cpu",
                    ],
                );
            }
            let decoded = check_media(&out);
            if let Some(source) = &reference {
                assert_eq!(timeline(&src), timeline(&out), "{out:?}");
                let pcm = |a: &[f32]| {
                    a.iter()
                        .map(|x| (x * 32768.).round() as i16)
                        .collect::<Vec<_>>()
                };
                for i in 0..2 {
                    assert!(
                        pcm(&source.audio[1 - i]) == pcm(&decoded[i]),
                        "{out:?} audio {i}"
                    );
                }
            }
        }
    }
}

// Write PAL intra slices with DC-only blocks. The untouched menu is navy,
// with a white frame around the button. All arrow pixels come from the SPU.
fn background() -> Vec<u8> {
    let encoded = fx::mpeg_video(720, 576, 1, 3);
    let header = &encoded[..encoded.windows(4).position(|s| s == [0, 0, 1, 1]).unwrap()];
    let mut picture = header.to_vec();
    for row in 0..36 {
        picture.extend([0, 0, 1, row + 1]);
        let mut bits = Bits::default();
        bits.put(8, 5);
        bits.put(0, 1);
        let mut pred = [128i32; 3];
        for col in 0..45 {
            let border = (4..24).contains(&col)
                && (5..12).contains(&row)
                && (col == 4 || col == 23 || row == 5 || row == 11);
            let color = if border {
                [235, 128, 128]
            } else {
                [29, 184, 119]
            };
            bits.put(3, 2);
            for c in [0, 0, 0, 0, 1, 2] {
                let diff = color[c] - pred[c];
                pred[c] = color[c];
                let n = 32 - diff.unsigned_abs().leading_zeros() as usize;
                let (code, len) = if c == 0 {
                    [
                        (4, 3),
                        (0, 2),
                        (1, 2),
                        (5, 3),
                        (6, 3),
                        (14, 4),
                        (30, 5),
                        (62, 6),
                        (126, 7),
                    ][n]
                } else {
                    [
                        (0, 2),
                        (1, 2),
                        (2, 2),
                        (6, 3),
                        (14, 4),
                        (30, 5),
                        (62, 6),
                        (126, 7),
                        (254, 8),
                    ][n]
                };
                bits.put(code, len);
                bits.put(
                    if diff < 0 {
                        (diff + (1 << n) - 1) as u32
                    } else {
                        diff as u32
                    },
                    n,
                );
                bits.put(2, 2);
            }
        }
        picture.extend(bits.bytes);
    }
    picture
}

fn arrow() -> Vec<u8> {
    let mut packet = vec![0; 4];
    let mut offsets = vec![];
    for field in 0..2 {
        offsets.push(packet.len() as u16);
        for line in (field..54i32).step_by(2) {
            let width = (51 - (line - 26).abs() * 2).max(1) as u32;
            let mut bits = Bits::default();
            for (len, code) in [(width, 1), (52 - width, 0)] {
                bits.put(
                    len * 4 + code,
                    if len < 4 {
                        4
                    } else if len < 16 {
                        8
                    } else {
                        12
                    },
                );
            }
            packet.extend(bits.bytes);
        }
    }
    let ctrl = packet.len() as u16;
    packet[2..4].copy_from_slice(&ctrl.to_be_bytes());
    packet.extend([0, 0]);
    packet.extend(ctrl.to_be_bytes());
    packet.extend([1, 3, 0, 0x10, 4, 0, 0xf0, 5, 6, 0x40, 151, 6, 0xe0, 163, 6]);
    for off in offsets {
        packet.extend(off.to_be_bytes());
    }
    packet.push(255);
    let n = packet.len() as u16;
    packet[..2].copy_from_slice(&n.to_be_bytes());
    packet
}

fn menu(dir: &Path) -> PathBuf {
    let dvd = dir.join("VIDEO_TS");
    fs::create_dir_all(&dvd).unwrap();
    let mut vob = Vec::new();
    let mut pci = vec![0; 0x3d3];
    pci[0x61] = 1;
    pci[0x71] = 1;
    pci[0x76..0x7e].copy_from_slice(&[0, 0x20, 0, 0xf0, 0, 0x30, 0, 0xf0]);
    pci[0x8e..0x94].copy_from_slice(&[0x46, 0x40, 151, 6, 0xe0, 163]);
    let mut nav = media_oracle::PS_PACK.to_vec();
    nav.extend([0, 0, 1, 0xbf, 3, 0xd4, 0]);
    nav.extend(pci);
    let mut sector = |mut packet: Vec<u8>| {
        let padding = 2048 - packet.len() - 6;
        packet.extend([0, 0, 1, 0xbe]);
        packet.extend((padding as u16).to_be_bytes());
        packet.resize(2048, 255);
        vob.extend(packet);
    };
    sector(nav);
    let mut pes = |id: u8, pts: u64, data: &[u8]| {
        for (i, part) in data.chunks(2000).enumerate() {
            let mut pack = media_oracle::PS_PACK.to_vec();
            media_oracle::write_ps_pes(
                &mut pack,
                id,
                &media_oracle::TsPes {
                    pts: (i == 0).then_some(pts),
                    dts: None,
                    data: part.to_vec(),
                },
            );
            sector(pack);
        }
    };
    let mut spu = vec![0x20];
    spu.extend(arrow());
    pes(0xbd, 9000, &spu);
    let picture = background();
    let (_, audio) = fx::tone("ac3", 440., 48000, 2, 1., 0.).packets();
    let mut audio = audio.into_iter().enumerate().peekable();
    for frame in 0..25 {
        let pts = 9000 + frame * 3600;
        pes(0xe0, pts, &picture);
        while audio
            .peek()
            .is_some_and(|(i, _)| 9000 + *i as u64 * 2880 <= pts + 3600)
        {
            let (i, (data, _)) = audio.next().unwrap();
            let mut payload = vec![0x80, 1, 0, 1];
            payload.extend(data);
            pes(0xbd, 9000 + i as u64 * 2880, &payload);
        }
    }
    let mut ifo = vec![0; 4096];
    ifo[..12].copy_from_slice(b"DVDVIDEO-VMG");
    ifo[0xcb] = 1;
    ifo[2049] = 1;
    ifo[2063] = 16;
    let lu = 2064;
    ifo[lu + 1] = 1;
    ifo[lu + 15] = 16;
    let pgc = lu + 16;
    ifo[pgc + 3] = 1;
    ifo[pgc + 0xe9] = 0xec;
    for (i, color) in [
        [0, 16, 128, 128],
        [0, 145, 34, 54],
        [0, 210, 146, 16],
        [0, 81, 240, 90],
    ]
    .iter()
    .enumerate()
    {
        let pos = pgc + 0xa4 + i * 4;
        ifo[pos..pos + 4].copy_from_slice(color);
    }
    let cell = pgc + 0xec;
    ifo[cell + 6] = 1;
    ifo[cell + 7] = 0x40;
    ifo[cell + 20..cell + 24].copy_from_slice(&((vob.len() / 2048 - 1) as u32).to_be_bytes());
    fs::write(dvd.join("VIDEO_TS.IFO"), ifo).unwrap();
    let path = dvd.join("VIDEO_TS.VOB");
    fs::write(&path, vob).unwrap();
    path
}

fn pixel(path: &Path, x: usize, y: usize) -> [u8; 3] {
    let image = disc_library::web_page::decode_png(&fs::read(path).unwrap()).unwrap();
    let p = &image.pixels[image.width as usize * y + x];
    [p.r, p.g, p.b]
}
#[test]
fn menu_highlights_follow_selection_time_and_rpc() {
    let dir = root("menu");
    let vob = menu(&dir);
    let es = fs::read(&vob).unwrap();
    let mut dec = mpeg2::Mpeg2Reader::new();
    dec.push(&es);
    dec.finish();
    let first = dec.next_pictures().unwrap().remove(0);
    let src = disc_library::media_pipeline::color::yuv420p_to_rgb24(
        &first.y,
        &first.cb,
        &first.cr,
        first.width,
        first.height,
    )
    .unwrap();
    let start = (136 * 720 + 115) * 3;
    assert!(src[start] < 10 && src[start + 1] < 10 && src[start + 2] > 100);
    let draw = |state: &str, time: &str| {
        let path = dir.join(format!("{state}-{time}.png"));
        cli(
            &dir,
            &[
                "--dvd-nav",
                "--menu",
                dir.to_str().unwrap(),
                path.to_str().unwrap(),
                state,
                "0",
                time,
            ],
        );
        (pixel(&path, 115, 136), pixel(&path, 20, 20))
    };
    let (selected, back) = draw("selected", "0");
    let (plain, normal) = draw("plain", "0");
    let (active, activated) = draw("activated", "0");
    assert_eq!(back, normal);
    assert_eq!(normal, activated);
    assert!(selected != plain && active != plain && active != selected);
    assert!(selected[0] > 150 && selected[1] > 150 && selected[2] < 80);
    assert!(plain[1] > 80 && plain[1] / 2 > plain[0] && plain[1] / 2 > plain[2]);
    assert!(active[0] > 150 && active[0] / 3 > active[1] && active[0] / 3 > active[2]);
    assert_eq!(draw("selected", "500").0, selected);
    let invalid = dir.join("invalid.png");
    let out = process(&dir)
        .args([
            "--dvd-nav",
            "--menu",
            dir.to_str().unwrap(),
            invalid.to_str().unwrap(),
            "activated",
            "8",
            "500",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success() && !invalid.exists());
    let (_server, addr, key) = start_mcp_server(&dir);
    let rpc = dir.join("rpc.png");
    let result = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({"name":"dvd_nav","arguments":{"action":"menu_picture",
        "source":dir,"output":rpc,"state":"selected","button":0,"millis":0,"menu_title":0,"menu_number":1}}),
    );
    assert!(result.is_object() && result["isError"] != true, "{result}");
    assert_eq!(pixel(&rpc, 115, 136), selected);
}
