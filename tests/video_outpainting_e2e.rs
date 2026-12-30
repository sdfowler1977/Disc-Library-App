//! The only process started by these tests is the shipped command or its local
//! server. Inspect actual media samples separately from operation responses.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;
use disc_library::media_pipeline::{
    aac::AacEncoder,
    aac_lc::decode_audio_with_rate,
    analysis::decode_video_software,
    color::yuv420p_to_rgb24,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
    hevc::{decode_hvcc_precision, HevcPrecisionIntraEncoder},
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer},
    mpeg2::{decode_mpeg2, generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect},
    types::{MediaTags, MemoryPolicy},
};
use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    io::{Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::{Command, Output},
    time::{Duration, Instant},
};

struct Work(PathBuf);
impl Work {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("outpainting-{name}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .current_dir(&self.0)
            .env("DISC_LIBRARY_DATA", &self.0);
        command
    }
    fn raw(&self, req: Value) -> Output {
        self.command()
            .args(["--video-outpainting", &req.to_string()])
            .output()
            .unwrap()
    }
    fn run(&self, req: Value) -> Value {
        success(self.raw(req))
    }
    fn failed(&self, req: Value) -> String {
        let r = self.raw(req);
        assert!(!r.status.success());
        let reason = String::from_utf8(r.stderr).unwrap();
        assert!(
            !reason.is_empty() && !reason.contains("panicked"),
            "{reason}"
        );
        reason
    }
    fn staging(&self) -> bool {
        fs::read_dir(&self.0)
            .unwrap()
            .any(|e| e.unwrap().file_name().to_string_lossy().contains(".tmp-"))
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn success(out: Output) -> Value {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

const W: usize = 64;
const H: usize = 48;
const DELTAS: [u32; 5] = [1001, 1400, 602, 1001, 1001];

fn luma(x: usize, y: usize) -> u8 {
    (16 + (x * 37 + y * 13 + (x * y) % 97) % 220) as u8
}

// Successive windows cut from one moving panorama. Non-uniform durations,
// delayed presentation and two different AAC tracks exercise the remux.
fn movie(path: &Path) {
    let mut writer =
        Mp4Writer::create(path, W as u32, H as u32, 30, &MediaTags::default(), &[]).unwrap();
    writer.set_picture_rate(30000, 1001).unwrap();
    writer.set_color_info(1, 1, 1, false);
    writer.set_video_delay_ms(40).unwrap();
    let mut cfg = H264EncoderConfig::new_rational(W, H, 30000, 1001, 0);
    cfg.rate_control = RateControlMode::Lossless;
    let mut enc = RealH264Encoder::with_config(cfg);
    writer.set_video_config(enc.avcc_record());
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    for (i, delta) in DELTAS.iter().enumerate() {
        let y: Vec<_> = (0..W * H).map(|p| luma(p % W + i * 4, p / W)).collect();
        let u: Vec<_> = (0..W * H / 4)
            .map(|p| 80 + (p % (W / 2) + i * 2) as u8)
            .collect();
        let v: Vec<_> = (0..W * H / 4).map(|p| 172 - (p / (W / 2)) as u8).collect();
        let (frame, _) = enc
            .encode_yuv420p_checked(
                &topology,
                &y,
                &u,
                &v,
                DELTAS[..i].iter().sum::<u32>() as u64 * 1000 / 30,
                true,
            )
            .unwrap();
        assert!(*delta > 0);
        writer.write_video_sample(&frame.avcc_sample, true).unwrap();
    }
    writer.set_video_durations(&DELTAS).unwrap();
    for (lang, freq) in [(*b"eng", 440.0), (*b"fra", 660.0)] {
        let audio = AacEncoder::new(48000, 1, 128);
        let index = writer.add_audio(AudioTrackSpec::aac(
            "Audio",
            lang,
            48000,
            1,
            audio.audio_specific_config(),
        ));
        writer.set_audio_media_start(index, 128).unwrap();
        let pcm = (0..10 * 1024)
            .map(|n| ((n as f64 * std::f64::consts::TAU * freq / 48000.).sin() * 14000.) as i16)
            .collect::<Vec<_>>();
        for sample in audio.encode_pcm(&pcm, 0) {
            writer
                .write_audio_sample_with_duration(
                    index,
                    &sample.data,
                    sample.samples_per_channel as u32,
                )
                .unwrap();
        }
    }
    writer.finish().unwrap();
}

fn verify_movie(source: &Path, output: &Path) {
    let before = mp4::read_tracks(source).unwrap();
    let after = mp4::read_tracks(output).unwrap();
    assert_eq!((before.len(), after.len()), (3, 3));
    for (a, b) in before.iter().zip(&after) {
        assert_eq!(
            (a.handler, a.timescale, a.language, a.enabled),
            (b.handler, b.timescale, b.language, b.enabled)
        );
        assert_eq!(
            a.presentation_timeline().unwrap().samples,
            b.presentation_timeline().unwrap().samples
        );
        assert_eq!(a.sample_durations, b.sample_durations);
        assert_eq!(
            (a.duration_ticks, a.media_start, a.edit_delay_ticks),
            (b.duration_ticks, b.media_start, b.edit_delay_ticks)
        );
        if a.is_audio() {
            assert_eq!(
                (a.aac_config(), a.sample_rate, a.channels),
                (b.aac_config(), b.sample_rate, b.channels)
            );
            let mut original = File::open(source).unwrap();
            let mut extended = File::open(output).unwrap();
            let samples = (0..a.sizes.len())
                .map(|i| {
                    let bytes = mp4::read_sample(&mut extended, b, i).unwrap();
                    assert_eq!(mp4::read_sample(&mut original, a, i).unwrap(), bytes);
                    bytes
                })
                .collect::<Vec<_>>();
            let pcm = decode_audio_with_rate(&samples, b.channels as usize, b.sample_rate).unwrap();
            assert!(pcm.iter().any(|s| s.abs() > 0.001));
        } else {
            assert_eq!(a.color_description, b.color_description);
            assert_eq!(a.composition_offsets, b.composition_offsets);
            assert_eq!(b.sample_durations, DELTAS);
            assert_eq!((b.width, b.height), (80, 48));
        }
    }
    let decoded = decode_video_software(output).unwrap();
    assert_eq!(
        (decoded.width, decoded.height, decoded.frames.len()),
        (80, H, DELTAS.len())
    );
    for (i, frame) in decoded.frames.iter().enumerate() {
        for y in 0..H {
            for x in 0..W {
                assert_eq!(
                    frame.y[y * 80 + x + 8],
                    luma(x + i * 4, y),
                    "frame {i} at {x},{y}"
                );
                assert_eq!(frame.u[y / 2 * 40 + x / 2 + 4], 80 + (x / 2 + i * 2) as u8);
                assert_eq!(frame.v[y / 2 * 40 + x / 2 + 4], 172 - (y / 2) as u8);
            }
            // The centre frame sees all sixteen missing columns in the
            // neighbouring views. Verify the original scene at each coordinate.
            if i == 2 {
                for x in (0..8).chain(72..80) {
                    assert_eq!(
                        frame.y[y * 80 + x],
                        luma(x, y),
                        "revealed column {x} row {y}"
                    );
                }
            }
        }
    }
}

#[test]
fn cli_lossless_pan_preserves_audio_edits_and_variable_picture_clock() {
    let work = Work::new("pan");
    let src = work.0.join("pan.mp4");
    let dst = work.0.join("wide.mp4");
    movie(&src);
    let result = work.run(
        json!({"source":src,"output":dst,"aspect_ratio":"5:3","search_radius":10,"workers":3}),
    );
    assert_eq!(result["audio_tracks"], 2);
    assert_eq!(result["audio"], "copy");
    assert_eq!(result["workers"], 3);
    let execution = &result["execution"];
    assert_eq!(execution["device_id"], "cpu:0");
    assert_eq!(execution["residency"], "system-memory");
    assert_eq!(execution["host_device_transfers"], 0);
    assert!(execution["worker_threads"].as_u64().unwrap() > 0);
    assert!(execution["elapsed_us"].as_u64().is_some());
    assert!(execution["global_guidance_confidence"].as_f64().unwrap() >= 0.0);
    assert!(execution["global_guidance_confidence"].as_f64().unwrap() <= 1.0);
    if execution["cpu_vector_backend"] != "cpu_scalar" {
        assert!(execution["cpu_vector_calls"].as_u64().unwrap() > 0);
        assert!(execution["cpu_vector_samples"].as_u64().unwrap() > 0);
        assert!(execution["vector_bytes_processed"].as_u64().unwrap() > 0);
        assert_eq!(execution["fallback_used"], false);
    } else {
        assert_eq!(execution["fallback_used"], true);
        assert!(execution["fallback_reason"]
            .as_str()
            .unwrap()
            .contains("CPU"));
    }
    assert!(result["revealed_pixels"].as_u64().unwrap() >= 16 * 48);
    verify_movie(&src, &dst);
    let old = fs::read(&dst).unwrap();
    work.failed(json!({"source":src,"output":dst,"width":88}));
    assert_eq!(fs::read(&dst).unwrap(), old);
    let redone = work.run(json!({
        "source":src, "output":dst, "width":80, "workers":1, "search_radius":10, "overwrite":true
    }));
    assert_eq!(redone["workers"], 1);
    assert_eq!(fs::read(&dst).unwrap(), old);
    assert!(!work.staging());
}

#[test]
fn odd_canvas_preserves_luma_and_chroma_at_an_unaligned_origin() {
    let work = Work::new("unaligned");
    let src = work.0.join("pan.mp4");
    let out = work.0.join("odd.mov");
    movie(&src);
    let result = work.run(json!({"source":src,"output":out,"width":69,"height":51,
        "horizontal":"left","vertical":"top","temporal_radius":0,"workers":2}));
    assert_eq!(
        (result["left"].as_u64(), result["top"].as_u64()),
        (Some(5), Some(3))
    );
    let tracks = mp4::read_tracks(&out).unwrap();
    let video = tracks.iter().find(|v| v.is_video()).unwrap();
    let packet = mp4::read_sample(&mut File::open(&out).unwrap(), video, 0).unwrap();
    let (w, h, pics) = decode_hvcc_precision(&video.avcc_record, &[packet]).unwrap();
    assert_eq!((w, h), (69, 51));
    let picture = &pics[0];
    for y in 0..H {
        for x in 0..W {
            let i = (y + 3) * w + x + 5;
            assert_eq!(picture.y[i], u16::from(luma(x, y)));
            assert_eq!(picture.cb[i], 80 + x as u16 / 2);
            assert_eq!(picture.cr[i], 172 - y as u16 / 2);
        }
    }
}

#[test]
fn hdr_movie_keeps_ten_bit_samples_and_colour_description() {
    let work = Work::new("hdr");
    let src = work.0.join("hdr.mp4");
    let dst = work.0.join("wide.mp4");
    let mut writer = Mp4Writer::create(&src, 32, 24, 25, &MediaTags::default(), &[]).unwrap();
    let color = ColorMetadata::bt2020_pq();
    let chroma = ChromaSubsampling::Yuv422;
    let enc = HevcPrecisionIntraEncoder::new(32, 24, (25, 1), 10, chroma, color).unwrap();
    writer.set_video_codec(*b"hvc1", *b"hvcC", enc.hvcc());
    writer.set_color_info(
        color.primaries,
        color.transfer_characteristics,
        color.matrix_coefficients,
        color.full_range,
    );
    let mut pictures = Vec::new();
    for i in 0..3 {
        let picture = YuvPicture::new(
            32,
            24,
            10,
            chroma,
            color,
            (0..32 * 24).map(|n| 65 + (n * 19 + i * 13) % 875).collect(),
            vec![401 + i; 16 * 24],
            vec![607 - i; 16 * 24],
            None,
        )
        .unwrap();
        writer
            .write_video_sample(&enc.encode_idr_hvcc(&picture).unwrap(), true)
            .unwrap();
        pictures.push(picture);
    }
    writer.finish().unwrap();
    let report = work.run(json!({"source":src,"output":dst,"width":44,"workers":2}));
    assert_eq!(report["bit_depth"], 10);
    let original = mp4::read_tracks(&src).unwrap();
    let extended = mp4::read_tracks(&dst).unwrap();
    let video = &extended[0];
    assert!(video.color_description.is_some());
    assert_eq!(video.color_description, original[0].color_description);
    let mut file = File::open(dst).unwrap();
    let packets = (0..3)
        .map(|i| mp4::read_sample(&mut file, video, i).unwrap())
        .collect::<Vec<_>>();
    let (w, h, decoded) = decode_hvcc_precision(&video.avcc_record, &packets).unwrap();
    assert_eq!((w, h, decoded.len()), (44, 24, 3));
    for (picture, frame) in pictures.iter().zip(decoded) {
        assert_eq!(
            (frame.bit_depth, frame.chroma, frame.color),
            (10, chroma, color)
        );
        for row in 0..24 {
            let y = row * 44 + 6;
            let uv = row * 22 + 3;
            assert_eq!(&frame.y[y..y + 32], &picture.y()[row * 32..row * 32 + 32]);
            assert_eq!(
                &frame.cb[uv..uv + 16],
                &picture.cb()[row * 16..row * 16 + 16]
            );
            assert_eq!(
                &frame.cr[uv..uv + 16],
                &picture.cr()[row * 16..row * 16 + 16]
            );
        }
    }
}

#[test]
fn elementary_stream_uses_the_complete_decoded_sequence() {
    let work = Work::new("elementary");
    let src = work.0.join("clip.m2v");
    let dst = work.0.join("wide.mov");
    let mut bytes = Vec::new();
    for level in [45, 130, 208] {
        bytes.extend(generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 3,
            telecined: false,
            letterboxed: false,
            luma_level: level,
        }));
    }
    let expected = decode_mpeg2(&bytes).unwrap();
    assert_eq!(expected.len(), 9);
    fs::write(&src, bytes).unwrap();
    let report = work.run(json!({"source":src,"output":dst,"width":80,"workers":2}));
    assert_eq!(report["frames"], 9);
    let tracks = mp4::read_tracks(&dst).unwrap();
    let video = &tracks[0];
    assert_eq!((video.width, video.height, video.sizes.len()), (80, 48, 9));
    assert_eq!(video.codec, "b64a");
    assert_eq!(report["fps"], json!([video.timescale, video.sample_delta]));
    let mut file = File::open(dst).unwrap();
    for (i, original) in expected.iter().enumerate() {
        let sample = mp4::read_sample(&mut file, video, i).unwrap();
        let rgb = yuv420p_to_rgb24(&original.y, &original.cb, &original.cr, 64, 48).unwrap();
        for (n, pixel) in rgb.chunks_exact(3).enumerate() {
            let at = (n / 64 * 80 + n % 64 + 8) * 8;
            let [r, g, b] = [pixel[0], pixel[1], pixel[2]];
            assert_eq!(
                &sample[at..at + 8],
                &[255, 255, r, r, g, g, b, b],
                "frame {i}, pixel {n}"
            );
        }
    }
}

#[test]
fn transparent_movie_retains_each_sixteen_bit_channel_and_its_clock() {
    let work = Work::new("alpha");
    let src = work.0.join("alpha.mov");
    let dst = work.0.join("taller.mov");
    let mut writer = Mp4Writer::create(&src, 24, 16, 24, &MediaTags::default(), &[]).unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_picture_rate(24000, 1001).unwrap();
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    writer.set_video_sample_depth(64);
    let mut packets = Vec::new();
    for i in 0..3u16 {
        let mut sample = Vec::new();
        for p in 0..24 * 16u16 {
            for v in [p * 113 + i, p * 59, p * 67 + i, 65535 - p * 83] {
                sample.extend_from_slice(&v.to_be_bytes());
            }
        }
        writer.write_video_sample(&sample, true).unwrap();
        packets.push(sample);
    }
    writer.finish().unwrap();
    let report =
        work.run(json!({"source":src,"output":dst,"height":23,"vertical":"top","workers":2}));
    assert_eq!(report["alpha"], true);
    let tracks = mp4::read_tracks(&dst).unwrap();
    let video = &tracks[0];
    assert_eq!(video.codec, "b64a");
    assert_eq!(
        (video.width, video.height, video.timescale),
        (24, 23, 24000)
    );
    assert_eq!(video.sample_durations, [1001; 3]);
    let mut output = File::open(dst).unwrap();
    for (i, original) in packets.iter().enumerate() {
        let extended = mp4::read_sample(&mut output, video, i).unwrap();
        assert_eq!(&extended[7 * 24 * 8..], original);
    }
}

fn still(path: &Path) -> Vec<u8> {
    let mut data = b"P6\n24 16\n65535\n".to_vec();
    for y in 0..16 {
        for x in 0..24 {
            for v in [x * 1979 + y * 983, y * 3077 + 42, x * 431 + y * 1291] {
                data.extend_from_slice(&(v as u16).to_be_bytes());
            }
        }
    }
    fs::write(path, &data).unwrap();
    data
}

#[test]
fn image_round_trip_keeps_low_bits_and_resolves_saved_geometry_and_workers() {
    let work = Work::new("photo");
    let src = work.0.join("source.ppm");
    let input = still(&src);
    let png = work.0.join("extended.png");
    let out = work.0.join("canvas.ppm");
    let defaults = json!({"aspect_ratio":"2:1","horizontal":"right","workers":3,"blend":0.25});
    let save = work
        .command()
        .args(["--settings-set", &format!("video_outpainting={defaults}")])
        .output()
        .unwrap();
    assert!(
        save.status.success(),
        "{}",
        String::from_utf8_lossy(&save.stderr)
    );
    let first = work.run(json!({"source":src,"output":png}));
    assert_eq!(first["workers"], 3);
    assert_eq!(first["width"], 32);
    assert_eq!(first["left"], 0);
    assert_eq!(fs::read(&png).unwrap()[24], 16);
    let request = json!({"source":png,"output":out,"height":21,"vertical":"top","workers":39});
    let second = success(
        work.command()
            .args(["--yolo", "--video-outpainting", &request.to_string()])
            .output()
            .unwrap(),
    );
    assert_eq!(second["resource_mode"], "yolo");
    assert_eq!(second["workers"], 39);
    assert_eq!(second["width"], 32);
    assert_eq!(second["top"], 5);
    let output = fs::read(&out).unwrap();
    let rgb = output.strip_prefix(b"P6\n32 21\n65535\n").unwrap();
    let original = input.strip_prefix(b"P6\n24 16\n65535\n").unwrap();
    for row in 0..16 {
        let start = (row + 5) * 32 * 6;
        assert_eq!(
            &rgb[start..start + 24 * 6],
            &original[row * 24 * 6..(row + 1) * 24 * 6]
        );
    }
    assert!(rgb[..5 * 32 * 6].chunks_exact(6).any(|p| p != &rgb[..6]));
    assert_eq!(fs::read(&src).unwrap(), input);
    for bad in [
        r#"{"output":"other.ppm"}"#,
        r#"{"overwrite":true}"#,
        r#"{"aspect_ratio":"1:0"}"#,
        r#"{"blend":1.5}"#,
        r#"{"unknown":2}"#,
    ] {
        let out = work
            .command()
            .args(["--settings-set", &format!("video_outpainting={bad}")])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{bad}");
    }
}

#[test]
fn invalid_inputs_do_not_replace_existing_files_and_defaults_use_all_cores() {
    let work = Work::new("failures");
    let src = work.0.join("source.ppm");
    let input = still(&src);
    let dst = work.0.join("saved.ppm");
    let alias = work.0.join("alias.ppm");
    fs::hard_link(&src, &alias).unwrap();
    fs::write(&dst, b"original").unwrap();
    work.failed(json!({"source":src,"output":alias,"width":60,"overwrite":true}));
    work.failed(json!({"source":src,"output":src,"width":60,"overwrite":true}));
    work.failed(json!({"source":"missing.ppm","output":dst,"width":60,"overwrite":true}));
    fs::write(work.0.join("short.ppm"), b"P6\n24 16\n255\n012").unwrap();
    work.failed(json!({"source":"short.ppm","output":dst,"width":60,"overwrite":true}));
    for mut req in [
        json!({"width":12}),
        json!({"width":30,"aspect_ratio":"16:9"}),
        json!({"width":30,"wrong_field":true}),
        json!({"width":30,"workers":-1}),
        json!({"height":19,"protect_source":"yes"}),
        json!({"height":19,"scene_cut_threshold":1.1}),
        json!({"height":19,"candidates":0}),
        json!({"width":4294967295u64,"height":4294967295u64}),
    ] {
        req["source"] = json!(src);
        req["output"] = json!(dst);
        req["overwrite"] = json!(true);
        work.failed(req);
        assert_eq!(fs::read(&dst).unwrap(), b"original");
        assert!(!work.staging());
    }
    assert_eq!(fs::read(&src).unwrap(), input);
    for flags in [vec![], vec!["--yolo"]] {
        let request = json!({
            "source":src,"output":dst,"aspect_ratio":"1:1","vertical":"bottom","overwrite":true
        });
        let output = work
            .command()
            .args(&flags)
            .args(["--video-outpainting", &request.to_string()])
            .output()
            .unwrap();
        let report = success(output);
        assert_eq!(
            report["workers"],
            std::thread::available_parallelism().unwrap().get()
        );
        assert_eq!(report["height"], 24);
        assert_eq!(report["bottom"], 8);
    }
}

fn cancel(port: u16, key: &str) {
    let body = json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}})
        .to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 202"), "{response}");
}

#[test]
fn served_rpc_cancellation_and_missing_file_are_local_and_next_call_is_playable() {
    let work = Work::new("served");
    let src = work.0.join("pan.mp4");
    let dst = work.0.join("movie.mp4");
    movie(&src);
    fs::write(&dst, b"earlier movie").unwrap();
    movie_rpc::enable_mcp_settings(&work.0);
    let (_server, port, key) = movie_rpc::start_serve(&work.0);
    let unrelated =
        || movie_rpc::tool_call(port, &key, "settings_get", json!({"key":"render.workers"}));
    let before = unrelated();
    assert!(before["value"].is_number());
    let tools = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let schema = &tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == "video_outpainting")
        .unwrap()["inputSchema"];
    for field in [
        "width",
        "height",
        "aspect_ratio",
        "horizontal",
        "vertical",
        "blend",
        "feather",
        "protect_source",
        "workers",
        "patch_size",
        "candidates",
        "temporal_radius",
        "temporal_strength",
        "search_radius",
        "scene_cut_threshold",
        "overwrite",
    ] {
        assert!(schema["properties"][field].is_object(), "{field}");
    }
    assert!(schema["properties"]["workers"].get("maximum").is_none());
    let call = |args: Value| {
        movie_rpc::rpc_call(
            port,
            &key,
            "tools/call",
            json!({"name":"video_outpainting","arguments":args}),
        )
    };
    let missing =
        call(json!({"source":work.0.join("missing.mp4"),"output":dst,"width":80,"overwrite":true}));
    assert_eq!(missing["isError"], true, "{missing}");
    assert!(missing.to_string().contains("source"));
    assert_eq!(fs::read(&dst).unwrap(), b"earlier movie");
    assert_eq!(unrelated(), before);
    std::thread::scope(|s| {
        let task = s.spawn(|| {
            call(
                json!({"source":src,"output":dst,"width":1024,"height":720,"workers":1,
            "candidates":500,"overwrite":true}),
            )
        });
        let start = Instant::now();
        while !work.staging() {
            assert!(
                !task.is_finished() && start.elapsed() < Duration::from_secs(30),
                "no stage created"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        cancel(port, &key);
        let result = task.join().unwrap();
        assert_eq!(result["isError"], true, "{result}");
        assert!(result.to_string().contains("cancelled"), "{result}");
    });
    assert!(!work.staging());
    assert_eq!(fs::read(&dst).unwrap(), b"earlier movie");
    assert_eq!(unrelated(), before);
    let result = movie_rpc::tool_call(
        port,
        &key,
        "video_outpainting",
        json!({"input":{
            "source":src,"output":dst,"overwrite":true,"workers":2,"width":80,"search_radius":10
        }}),
    );
    assert_eq!(result["frames"], 5);
    assert!(result["execution"]["worker_threads"].as_u64().unwrap() > 0);
    verify_movie(&src, &dst);
    let next = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    assert_eq!(
        next["tools"].as_array().unwrap().len(),
        tools["tools"].as_array().unwrap().len()
    );
}
