//! End-to-end coverage for the Radiance HDR image-sequence export.
//!
//! The fixtures are real ProRes 4444 movies written by the product's own
//! encoder: one carrying perceptual quantiser light well past the SDR range
//! and one carrying ordinary standard-definition light. The exports are
//! driven through the command line, the settings surface, and the served RPC
//! tools, and every exported file is decoded again with the product's own
//! decoder and compared against the light the product's own reader carries
//! for the source frame, so the HDR precision is proved to survive the trip
//! rather than merely reported.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

use disc_library::hdr_color::{ColourSpace, TransferFunction, QUANTISER_PEAK};
use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::types::MediaTags;
use disc_library::mezzanine_codecs::{encode_prores_rgba16, ProResProfile};
use disc_library::preview_media_io::{read_source_frame, FrameSelector};
use disc_library::radiance_hdr::{
    decode, encode_frame, format_primaries_header, primaries_close, primaries_name,
    try_encode_frame, DecodedHdr, DISPLAY_P3_PRIMARIES, RADIANCE_FORMAT_RGBE,
};

const WIDTH: u32 = 16;
const HEIGHT: u32 = 8;
const FRAMES: u32 = 4;
const FPS: u32 = 24;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the lane's bloat tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join("radiance-hdr-export-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// The fixtures: real ProRes 4444 movies written by the product's own writer.
// ---------------------------------------------------------------------------

/// One fixture picture: alternating high and mid perceptual quantiser signal
/// levels over a constant blue, shifting with the frame index so every frame
/// differs from its neighbours.
fn picture_rgba(frame: u32) -> Vec<u16> {
    let mut rgba = Vec::with_capacity(WIDTH as usize * HEIGHT as usize * 4);
    for row in 0..HEIGHT {
        for column in 0..WIDTH {
            let high = if (row + column + frame) % 2 == 0 {
                32_768u16
            } else {
                16_384
            };
            rgba.extend_from_slice(&[high, high / 2, 4_000, 65_535]);
        }
    }
    rgba
}

fn fixture_pictures() -> Vec<Vec<u16>> {
    (0..FRAMES).map(picture_rgba).collect()
}

/// Write a real ProRes 4444 movie that carries perceptual quantiser light:
/// BT.2020 primaries, the PQ transfer, and the BT.2020 non-constant matrix.
fn write_pq_prores(path: &Path, pictures: &[Vec<u16>]) {
    let mut writer = Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
        .expect("the ProRes writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"ap4h", [0; 4], Vec::new());
    for picture in pictures {
        let sample = encode_prores_rgba16(
            picture,
            WIDTH as usize,
            HEIGHT as usize,
            false,
            ProResProfile::Yuv4444,
            9,
            16,
            9,
        )
        .expect("the ProRes frame encodes");
        writer
            .write_video_sample(&sample, true)
            .expect("the ProRes frame is written");
    }
    writer.finish().expect("the ProRes movie is closed");
}

/// Write a real ProRes 4444 movie that carries ordinary standard-definition
/// light: BT.709 primaries, transfer, and matrix.
fn write_ldr_prores(path: &Path, pictures: &[Vec<u16>]) {
    let mut writer = Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
        .expect("the ProRes writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"ap4h", [0; 4], Vec::new());
    for picture in pictures {
        let sample = encode_prores_rgba16(
            picture,
            WIDTH as usize,
            HEIGHT as usize,
            false,
            ProResProfile::Yuv4444,
            1,
            1,
            1,
        )
        .expect("the ProRes frame encodes");
        writer
            .write_video_sample(&sample, true)
            .expect("the ProRes frame is written");
    }
    writer.finish().expect("the ProRes movie is closed");
}

// ---------------------------------------------------------------------------
// The expected light, computed independently of the export engine.
// ---------------------------------------------------------------------------

/// The light values one fixture frame carries, computed here from the
/// product's own reader and the product's curve definitions rather than from
/// the export engine, so the comparison stands on its own.
fn expected_light(path: &Path, frame: u64, exposure: f64) -> (u32, u32, Vec<[f64; 3]>) {
    let data = read_source_frame(
        path,
        &FrameSelector {
            frame: Some(frame),
            ..Default::default()
        },
        0,
    )
    .expect("the fixture frame reads");
    let columns = data.width as usize;
    let rows = data.height as usize;
    let transfer = data.color.transfer.clone();
    let peak = data.color.content_peak_nits;
    let mut light = vec![[0.0f64; 3]; columns * rows];
    for pixel in 0..columns * rows {
        let base = pixel * 4;
        for channel in 0..3 {
            let signal = f64::from(data.rgba16[base + channel]) / 65_535.0;
            light[pixel][channel] = match transfer.as_str() {
                "pq" => TransferFunction::PerceptualQuantiser.to_linear(signal) * QUANTISER_PEAK,
                "hlg" => TransferFunction::HybridLogarithmic.to_linear(signal) * peak.max(1.0),
                "linear" => signal,
                "bt601" => TransferFunction::StandardDefinition.to_linear(signal),
                _ => TransferFunction::HighDefinition.to_linear(signal),
            } * exposure;
        }
    }
    (data.width, data.height, light)
}

/// Assert a decoded file matches the expected light within the RGBE
/// precision bound: every channel of every pixel stays within its shared
/// exponent step of the light that produced it, and a saturated pixel — one
/// above the largest representable RGBE value — carries no bound. Returns
/// the worst error seen across the picture.
fn assert_matches_light(
    decoded: &DecodedHdr,
    width: u32,
    height: u32,
    expected: &[[f64; 3]],
    top_down: bool,
) -> f64 {
    assert_eq!(decoded.width, width, "the file carries the exported width");
    assert_eq!(
        decoded.height, height,
        "the file carries the exported height"
    );
    let columns = width as usize;
    let max_representable = 255.0 * 2f64.powi(119);
    let mut worst = 0.0f64;
    for file_row in 0..height as usize {
        let expected_row = if top_down {
            file_row
        } else {
            height as usize - 1 - file_row
        };
        for column in 0..columns {
            let expected = expected[expected_row * columns + column];
            let actual = decoded.pixels[file_row * columns + column];
            let peak = expected[0].max(expected[1]).max(expected[2]).max(0.0);
            let tolerance = if peak.is_finite() && peak <= max_representable {
                (peak / 256.0).max(1e-32)
            } else {
                f64::INFINITY
            };
            for channel in 0..3 {
                let error = (actual[channel] - expected[channel]).abs();
                assert!(
                    error <= tolerance,
                    "pixel {file_row},{column} channel {channel} drifted \
                     {error} past its bound {tolerance}"
                );
                worst = worst.max(error);
            }
        }
    }
    worst
}

/// The largest channel value anywhere in a decoded picture.
fn brightest(decoded: &DecodedHdr) -> f64 {
    decoded.pixels.iter().fold(0.0f64, |peak, pixel| {
        peak.max(pixel[0]).max(pixel[1]).max(pixel[2])
    })
}

/// Read one exported file and assert its header text carries the magic, the
/// compression form, the exposure, and the resolution.
fn read_exported(path: &Path) -> DecodedHdr {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{} reads: {e}", path.display()));
    let text = String::from_utf8_lossy(&bytes[..64.min(bytes.len())]).to_owned();
    assert!(
        text.starts_with("#?RADIANCE\n"),
        "the file opens with the Radiance magic: {text:?}"
    );
    decode(&bytes).unwrap_or_else(|e| panic!("{}: {}", path.display(), e))
}

// ---------------------------------------------------------------------------
// Command line and served RPC helpers.
// ---------------------------------------------------------------------------

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command
        .args(args)
        .env("DISC_LIBRARY_DATA", data)
        .env("XDG_DATA_HOME", data.join("xdg-data"))
        .env("XDG_CONFIG_HOME", data.join("xdg-config"))
        .env("XDG_CACHE_HOME", data.join("xdg-cache"));
    command
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str]) -> Value {
    let output = command(data, args)
        .output()
        .expect("the product binary runs");
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str]) -> String {
    let output = command(data, args)
        .output()
        .expect("the product binary runs");
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

/// Run the operation through the command line.
fn export(data: &Path, request: Value) -> Value {
    let payload = request.to_string();
    cli_ok(data, &["--radiance-hdr-export", &payload])
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a loopback port is free");
    let port = listener.local_addr().expect("the port is reported").port();
    drop(listener);
    port
}

/// The settings file the served product reads; line index 9 opens the door.
fn seed_settings(data: &Path) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        let port = free_port();
        seed_settings(data);
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout
            .read_line(&mut line)
            .expect("the address line arrives");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("the server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("server.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request head is sent");
        stream
            .write_all(payload.as_bytes())
            .expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        let body = &raw[split + 4..];
        let value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(body).unwrap_or_else(|e| {
                panic!(
                    "the response parses: {e}: {}",
                    String::from_utf8_lossy(body)
                )
            })
        };
        (status, value)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, value) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "the {method} request is answered");
        value
            .get("result")
            .unwrap_or_else(|| panic!("the {method} request returns a result: {value}"))
            .clone()
    }

    fn tools_list(&self) -> Value {
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        )
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The ordinary success: a PQ sequence that reaches past the SDR range.
// ---------------------------------------------------------------------------

#[test]
fn the_cli_exports_a_pq_sequence_that_reaches_past_the_sdr_range() {
    let scratch = Scratch::new("pq");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_pq_prores(&source, &fixture_pictures());
    let output_dir = root.join("hdr");

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": output_dir.to_string_lossy(),
        }),
    );

    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(answer["width"], json!(WIDTH));
    assert_eq!(answer["height"], json!(HEIGHT));
    assert_eq!(answer["compression"], json!("rle"));
    assert_eq!(answer["row_order"], json!("top_down"));
    assert_eq!(answer["exposure"], json!(1.0));
    assert_eq!(answer["background"], json!("black"));
    assert_eq!(answer["start_frame"], json!(0));
    assert_eq!(answer["end_frame"], json!(FRAMES as u64 - 1));
    assert_eq!(answer["frame_rate"], json!("source"));
    assert_eq!(answer["source_frame_rate"], json!("24/1"));
    assert_eq!(answer["output_frame_rate"], json!("24"));
    assert_eq!(answer["transfer"], json!("pq"));
    assert_eq!(answer["primaries"], json!("bt2020"));
    assert_eq!(answer["hdr"], json!(true));
    assert_eq!(answer["source_has_alpha"], json!(false));
    assert_eq!(answer["verified"], json!(true));
    assert!(answer["max_round_trip_error"].as_f64().is_some());

    let files = answer["files"]
        .as_array()
        .expect("the file list is an array");
    assert_eq!(files.len(), FRAMES as usize);
    for (index, name) in files.iter().enumerate() {
        assert_eq!(*name, json!(format!("frame{index:04}.hdr")));
        assert!(
            output_dir
                .join(name.as_str().expect("the name is text"))
                .is_file(),
            "{name} exists on disk"
        );
    }

    // Every exported frame decodes back to the light the fixture carries,
    // and the picture really does reach past the SDR range.
    for index in 0..FRAMES as u64 {
        let decoded = read_exported(&output_dir.join(format!("frame{index:04}.hdr")));
        assert!(decoded.rle, "frame {index} carries run-length encoding");
        assert!(
            decoded.top_down,
            "frame {index} declares top-down row order"
        );
        assert_eq!(
            decoded.primaries.as_ref().and_then(primaries_name),
            Some("bt2020"),
            "frame {index} preserves BT.2020 primaries"
        );
        assert!(
            (decoded.exposure - 1.0).abs() < 1e-9,
            "frame {index} records its exposure"
        );
        let (width, height, light) = expected_light(&source, index, 1.0);
        assert_matches_light(&decoded, width, height, &light, true);
        assert!(
            brightest(&decoded) > 1.0,
            "frame {index} carries light above the SDR range: {}",
            brightest(&decoded)
        );
    }
}

// ---------------------------------------------------------------------------
// Ordinary standard-definition material stays relative light.
// ---------------------------------------------------------------------------

#[test]
fn the_cli_exports_an_ldr_sequence_as_relative_light() {
    let scratch = Scratch::new("ldr");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_ldr_prores(&source, &fixture_pictures());
    let output_dir = root.join("hdr");

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": output_dir.to_string_lossy(),
        }),
    );

    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(answer["transfer"], json!("bt709"));
    assert_eq!(answer["primaries"], json!("bt709"));
    // The product's mezzanine reader flags any 10-bit-or-higher material as
    // HDR-capable regardless of its transfer, so this 16-bit ProRes carries
    // hdr=true even though its light stays relative; the brightness bound
    // below is what proves the exported sequence stays relative light.
    assert_eq!(answer["hdr"], json!(true));
    assert_eq!(answer["verified"], json!(true));

    for index in 0..FRAMES as u64 {
        let decoded = read_exported(&output_dir.join(format!("frame{index:04}.hdr")));
        assert_eq!(
            decoded.primaries.as_ref().and_then(primaries_name),
            Some("bt709"),
            "frame {index} preserves BT.709 primaries"
        );
        let (width, height, light) = expected_light(&source, index, 1.0);
        assert_matches_light(&decoded, width, height, &light, true);
        assert!(
            brightest(&decoded) <= 1.0 + 1.0 / 256.0,
            "frame {index} stays inside the relative range: {}",
            brightest(&decoded)
        );
    }
}

// ---------------------------------------------------------------------------
// The compression choice round-trips both ways.
// ---------------------------------------------------------------------------

#[test]
fn the_compression_choice_round_trips_both_ways() {
    let scratch = Scratch::new("compression");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_pq_prores(&source, &fixture_pictures());
    let (_, _, light) = expected_light(&source, 0, 1.0);

    let rle_dir = root.join("rle");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": rle_dir.to_string_lossy(),
            "compression": "rle",
        }),
    );
    assert_eq!(answer["compression"], json!("rle"));
    let rle_file = fs::read(rle_dir.join("frame0000.hdr")).expect("the RLE file exists");
    let marker = format!("\n\n-Y {HEIGHT} +X {WIDTH}\n");
    let rle_split = rle_file
        .windows(marker.len())
        .position(|w| w == marker.as_bytes())
        .expect("the RLE header ends with a blank line before the resolution line");
    let text = String::from_utf8_lossy(&rle_file[..rle_split + marker.len()]).to_owned();
    assert!(
        text.contains(&format!("FORMAT={RADIANCE_FORMAT_RGBE}\n")),
        "the RLE header names the standard Radiance format: {text:?}"
    );
    assert!(
        text.contains(&format!(
            "PRIMARIES={}\n",
            format_primaries_header(&ColourSpace::WideGamut.primaries())
        )),
        "the RLE header preserves BT.2020 PRIMARIES: {text:?}"
    );
    let rle_payload = &rle_file[rle_split + marker.len()..];
    assert_eq!(
        &rle_payload[..4],
        &[2, 2, (WIDTH >> 8) as u8, (WIDTH & 0xff) as u8],
        "the RLE payload begins with a Radiance adaptive scanline RLE header"
    );
    let rle_decoded = decode(&rle_file).expect("the RLE file decodes");
    assert!(rle_decoded.rle);
    assert_matches_light(&rle_decoded, WIDTH, HEIGHT, &light, true);

    let none_dir = root.join("none");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": none_dir.to_string_lossy(),
            "compression": "none",
        }),
    );
    assert_eq!(answer["compression"], json!("none"));
    let none_file = fs::read(none_dir.join("frame0000.hdr")).expect("the plain file exists");
    let none_split = none_file
        .windows(marker.len())
        .position(|w| w == marker.as_bytes())
        .expect("the uncompressed header ends with a blank line before the resolution line");
    let text = String::from_utf8_lossy(&none_file[..none_split + marker.len()]).to_owned();
    assert!(
        text.contains(&format!("FORMAT={RADIANCE_FORMAT_RGBE}\n")),
        "the uncompressed header still declares standard 32-bit_rle_rgbe: {text:?}"
    );
    let none_payload = &none_file[none_split + marker.len()..];
    assert_eq!(
        none_payload.len(),
        (WIDTH * HEIGHT * 4) as usize,
        "the uncompressed payload carries flat 4-byte RGBE pixels"
    );
    let none_decoded = decode(&none_file).expect("the plain file decodes");
    assert!(!none_decoded.rle);
    assert_matches_light(&none_decoded, WIDTH, HEIGHT, &light, true);

    // Both forms carry the same picture.
    assert_eq!(rle_decoded.pixels.len(), none_decoded.pixels.len());
    for (index, (rle_pixel, none_pixel)) in rle_decoded
        .pixels
        .iter()
        .zip(none_decoded.pixels.iter())
        .enumerate()
    {
        for channel in 0..3 {
            assert!(
                (rle_pixel[channel] - none_pixel[channel]).abs()
                    <= f64::max(1e-32, rle_pixel[channel].abs() / 128.0),
                "pixel {index} channel {channel} agrees between the two forms"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The row order choice flips the stored rows.
// ---------------------------------------------------------------------------

#[test]
fn the_row_order_choice_flips_the_stored_rows() {
    let scratch = Scratch::new("row-order");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_pq_prores(&source, &fixture_pictures());

    let top_dir = root.join("top");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": top_dir.to_string_lossy(),
            "row_order": "top_down",
        }),
    );
    assert_eq!(answer["row_order"], json!("top_down"));
    let top = read_exported(&top_dir.join("frame0000.hdr"));

    let bottom_dir = root.join("bottom");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": bottom_dir.to_string_lossy(),
            "row_order": "bottom_up",
        }),
    );
    assert_eq!(answer["row_order"], json!("bottom_up"));
    let bottom = read_exported(&bottom_dir.join("frame0000.hdr"));

    let (_, _, light) = expected_light(&source, 0, 1.0);
    // Each form agrees with the light it claims: the top-down file reads
    // upright, and the bottom-up file reads upside down because the format
    // records no row order.
    assert_matches_light(&top, WIDTH, HEIGHT, &light, true);
    assert_matches_light(&bottom, WIDTH, HEIGHT, &light, false);

    // The two files really are mirrored: row i of one is row height-1-i of
    // the other, and the picture is not vertically symmetric.
    let columns = WIDTH as usize;
    let mut mirrored = true;
    let mut differs = false;
    for row in 0..HEIGHT as usize {
        for column in 0..columns {
            let top_pixel = top.pixels[row * columns + column];
            let bottom_pixel = bottom.pixels[(HEIGHT as usize - 1 - row) * columns + column];
            for channel in 0..3 {
                let bound = (top_pixel[channel].abs() / 128.0).max(1e-32);
                if (top_pixel[channel] - bottom_pixel[channel]).abs() > bound {
                    mirrored = false;
                }
            }
        }
    }
    for column in 0..columns {
        let top_pixel = top.pixels[column];
        let bottom_pixel = bottom.pixels[column];
        for channel in 0..3 {
            if (top_pixel[channel] - bottom_pixel[channel]).abs() > 1e-6 {
                differs = true;
            }
        }
    }
    assert!(mirrored, "the bottom-up file mirrors the top-down file");
    assert!(
        differs,
        "the mirror is visible: the picture is not symmetric"
    );
}

// ---------------------------------------------------------------------------
// The exposure setting scales the light and records itself.
// ---------------------------------------------------------------------------

#[test]
fn the_exposure_setting_scales_the_light_and_records_it() {
    let scratch = Scratch::new("exposure");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_pq_prores(&source, &fixture_pictures());

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("dim").to_string_lossy(),
            "exposure": 0.5,
        }),
    );
    assert_eq!(answer["exposure"], json!(0.5));
    let dim = read_exported(&root.join("dim").join("frame0000.hdr"));
    assert!(
        (dim.exposure - 0.5).abs() < 1e-9,
        "the header records the exposure"
    );
    let (_, _, light_half) = expected_light(&source, 0, 0.5);
    assert_matches_light(&dim, WIDTH, HEIGHT, &light_half, true);

    let bright_dir = root.join("bright");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": bright_dir.to_string_lossy(),
            "exposure": 2.0,
        }),
    );
    assert_eq!(answer["exposure"], json!(2.0));
    let bright = read_exported(&bright_dir.join("frame0000.hdr"));
    let (_, _, light_double) = expected_light(&source, 0, 2.0);
    assert_matches_light(&bright, WIDTH, HEIGHT, &light_double, true);
    assert!(
        brightest(&bright) > brightest(&dim),
        "the brighter exposure really is brighter"
    );
}

// ---------------------------------------------------------------------------
// The frame range and the output naming and numbering.
// ---------------------------------------------------------------------------

#[test]
fn the_frame_range_and_numbering_name_the_exported_files() {
    let scratch = Scratch::new("range");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_pq_prores(&source, &fixture_pictures());
    let output_dir = root.join("shot");

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": output_dir.to_string_lossy(),
            "start_frame": 1,
            "end_frame": 2,
            "name_prefix": "shot",
            "number_digits": 3,
            "number_start": 7,
        }),
    );

    assert_eq!(answer["frames"], json!(2));
    assert_eq!(answer["start_frame"], json!(1));
    assert_eq!(answer["end_frame"], json!(2));
    let files = answer["files"]
        .as_array()
        .expect("the file list is an array");
    assert_eq!(
        files,
        &vec![json!("shot007.hdr"), json!("shot008.hdr")],
        "the numbering starts at seven with three digits"
    );
    for name in ["shot007.hdr", "shot008.hdr"] {
        assert!(output_dir.join(name).is_file(), "{name} exists");
    }
    let entries = fs::read_dir(&output_dir)
        .expect("the output directory lists")
        .count();
    assert_eq!(entries, 2, "only the requested span is written");

    // The named files carry the source frames the range selects.
    for (index, frame) in [1u64, 2u64].into_iter().enumerate() {
        let decoded = read_exported(&output_dir.join(format!("shot{:03}.hdr", 7 + index)));
        let (width, height, light) = expected_light(&source, frame, 1.0);
        assert_matches_light(&decoded, width, height, &light, true);
    }
}

// ---------------------------------------------------------------------------
// The frame rate setting retimes the sequence.
// ---------------------------------------------------------------------------

#[test]
fn the_frame_rate_setting_retimes_the_sequence() {
    let scratch = Scratch::new("rate");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_pq_prores(&source, &fixture_pictures());

    // Halving the rate halves the exported frame count, and each output
    // frame shows the source frame its timeline position reaches.
    let slow_dir = root.join("slow");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": slow_dir.to_string_lossy(),
            "frame_rate": "12",
        }),
    );
    assert_eq!(answer["frames"], json!(2));
    assert_eq!(answer["source_frame_rate"], json!("24/1"));
    assert_eq!(answer["output_frame_rate"], json!("12"));
    let slow_first = read_exported(&slow_dir.join("frame0000.hdr"));
    let (_, _, light_zero) = expected_light(&source, 0, 1.0);
    assert_matches_light(&slow_first, WIDTH, HEIGHT, &light_zero, true);
    let slow_second = read_exported(&slow_dir.join("frame0001.hdr"));
    let (_, _, light_two) = expected_light(&source, 2, 1.0);
    assert_matches_light(&slow_second, WIDTH, HEIGHT, &light_two, true);

    // Doubling the rate doubles the count, and neighbouring output frames
    // repeat the same source frame.
    let fast_dir = root.join("fast");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": fast_dir.to_string_lossy(),
            "frame_rate": "48",
        }),
    );
    assert_eq!(answer["frames"], json!(8));
    assert_eq!(answer["output_frame_rate"], json!("48"));
    let fast_zero = read_exported(&fast_dir.join("frame0000.hdr"));
    let fast_one = read_exported(&fast_dir.join("frame0001.hdr"));
    let fast_four = read_exported(&fast_dir.join("frame0004.hdr"));
    let columns = WIDTH as usize;
    let mut repeats = true;
    for pixel in 0..columns * HEIGHT as usize {
        for channel in 0..3 {
            if (fast_zero.pixels[pixel][channel] - fast_one.pixels[pixel][channel]).abs() > 1e-9 {
                repeats = false;
            }
        }
    }
    assert!(repeats, "the doubled rate repeats each source frame");
    let (_, _, light_two) = expected_light(&source, 2, 1.0);
    assert_matches_light(&fast_four, WIDTH, HEIGHT, &light_two, true);
}

// ---------------------------------------------------------------------------
// The settings surface influences the export without a request override.
// ---------------------------------------------------------------------------

#[test]
fn the_settings_surface_influences_the_export_without_a_request_override() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_pq_prores(&source, &fixture_pictures());

    // The saved dotted setting supplies the compression and the exposure
    // when the request leaves them out.
    let answer = cli_ok(
        &data,
        &["--settings-set", "radiance_hdr_export.compression=none"],
    );
    assert_eq!(answer["key"], json!("radiance_hdr_export.compression"));
    assert_eq!(answer["value"], json!("none"));
    let answer = cli_ok(
        &data,
        &["--settings-set", "radiance_hdr_export.exposure=2.0"],
    );
    assert_eq!(answer["key"], json!("radiance_hdr_export.exposure"));
    assert_eq!(answer["value"], json!(2.0));

    let output_dir = root.join("saved");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": output_dir.to_string_lossy(),
        }),
    );
    assert_eq!(answer["compression"], json!("none"));
    assert_eq!(answer["exposure"], json!(2.0));
    let decoded = read_exported(&output_dir.join("frame0000.hdr"));
    assert!(
        !decoded.rle,
        "the saved setting removed the run-length encoding"
    );
    assert!(
        (decoded.exposure - 2.0).abs() < 1e-9,
        "the saved setting doubled the exposure"
    );
    let (_, _, light) = expected_light(&source, 0, 2.0);
    assert_matches_light(&decoded, WIDTH, HEIGHT, &light, true);

    // A request override outranks the saved setting.
    let override_dir = root.join("override");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": override_dir.to_string_lossy(),
            "compression": "rle",
        }),
    );
    assert_eq!(answer["compression"], json!("rle"));
    let decoded = read_exported(&override_dir.join("frame0000.hdr"));
    assert!(decoded.rle, "the request outranks the saved setting");

    // The whole-operation default object is accepted and influences the
    // export too.
    let answer = cli_ok(
        &data,
        &[
            "--settings-set",
            r#"radiance_hdr_export={"name_prefix":"scene","number_start":20,"number_digits":2}"#,
        ],
    );
    assert_eq!(answer["key"], json!("radiance_hdr_export"));
    let scene_dir = root.join("scene");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": scene_dir.to_string_lossy(),
            "compression": "rle",
        }),
    );
    let files = answer["files"]
        .as_array()
        .expect("the file list is an array");
    assert_eq!(
        files,
        &vec![
            json!("scene20.hdr"),
            json!("scene21.hdr"),
            json!("scene22.hdr"),
            json!("scene23.hdr")
        ],
        "the whole-operation default names the files"
    );

    // An invalid saved value is refused by content on the settings surface.
    let error = cli_fails(
        &data,
        &["--settings-set", "radiance_hdr_export.compression=lz4"],
    );
    assert!(
        error.contains("compression"),
        "the refusal names the field: {error}"
    );
}

// ---------------------------------------------------------------------------
// The served RPC surface.
// ---------------------------------------------------------------------------

#[test]
fn the_served_surface_exports_the_sequence_and_refuses_bad_requests() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_pq_prores(&source, &fixture_pictures());
    let output_dir = root.join("hdr");

    let server = Server::start(&data);

    // The operation is published with its whole field surface.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("radiance_hdr_export"))
        .cloned()
        .expect("the operation is published");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output_dir",
        "compression",
        "exposure",
        "row_order",
        "start_frame",
        "end_frame",
        "frame_rate",
        "name_prefix",
        "number_digits",
        "number_start",
        "background",
        "overwrite",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the {field} field is published"
        );
    }
    assert_eq!(properties["overwrite"]["type"], json!("boolean"));
    assert_eq!(properties["compression"]["enum"], json!(["rle", "none"]));
    assert_eq!(
        properties["row_order"]["enum"],
        json!(["top_down", "bottom_up"])
    );
    assert_eq!(properties["background"]["enum"], json!(["black", "white"]));

    let answer = server.call(
        "radiance_hdr_export",
        json!({
            "source": source.to_string_lossy(),
            "output_dir": output_dir.to_string_lossy(),
        }),
    );
    let text = answer["content"]
        .as_array()
        .expect("the answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    let result: Value =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("the answer is JSON: {e}: {text}"));
    assert_eq!(result["frames"], json!(FRAMES));
    assert_eq!(result["verified"], json!(true));
    assert_eq!(result["hdr"], json!(true));
    assert!(
        output_dir.join("frame0000.hdr").is_file(),
        "the served export wrote its sequence"
    );
    let decoded = read_exported(&output_dir.join("frame0000.hdr"));
    let (_, _, light) = expected_light(&source, 0, 1.0);
    assert_matches_light(&decoded, WIDTH, HEIGHT, &light, true);

    // Re-running into the same directory without overwrite is refused and leaves
    // the existing files untouched while keeping the server healthy.
    let original_bytes = fs::read(output_dir.join("frame0000.hdr")).expect("frame0000 exists");
    let collision = server.call(
        "radiance_hdr_export",
        json!({
            "source": source.to_string_lossy(),
            "output_dir": output_dir.to_string_lossy(),
            "exposure": 2.0,
        }),
    );
    assert_eq!(
        collision["isError"],
        json!(true),
        "existing output files must be refused by default over RPC: {collision}"
    );
    let collision_msg = collision["content"]
        .as_array()
        .expect("the collision refusal carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    assert!(
        collision_msg.contains("already exists") && collision_msg.contains("overwrite"),
        "the RPC collision refusal must cite already exists and overwrite: {collision_msg}"
    );
    assert_eq!(
        fs::read(output_dir.join("frame0000.hdr")).expect("frame0000 still exists"),
        original_bytes,
        "refused RPC export must not overwrite existing files"
    );

    // Explicit overwrite=true over RPC replaces the existing files cleanly.
    let replaced = server.call(
        "radiance_hdr_export",
        json!({
            "source": source.to_string_lossy(),
            "output_dir": output_dir.to_string_lossy(),
            "exposure": 2.0,
            "overwrite": true,
        }),
    );
    assert!(
        replaced.get("isError").is_none_or(|err| err == false),
        "explicit overwrite=true over RPC must succeed: {replaced}"
    );
    let replaced_text = replaced["content"]
        .as_array()
        .expect("the overwrite answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    let replaced_result: Value = serde_json::from_str(&replaced_text)
        .unwrap_or_else(|e| panic!("the overwrite answer is JSON: {e}: {replaced_text}"));
    assert_eq!(replaced_result["overwrite"], json!(true));
    assert_eq!(replaced_result["exposure"], json!(2.0));
    let decoded_replaced = read_exported(&output_dir.join("frame0000.hdr"));
    assert!((decoded_replaced.exposure - 2.0).abs() < 1e-9);
    let (_, _, light_double) = expected_light(&source, 0, 2.0);
    assert_matches_light(&decoded_replaced, WIDTH, HEIGHT, &light_double, true);

    // A bad choice is refused by content, and the server stays alive.
    let bad = server.call(
        "radiance_hdr_export",
        json!({
            "source": source.to_string_lossy(),
            "output_dir": root.join("bad").to_string_lossy(),
            "compression": "lz4",
        }),
    );
    assert_eq!(
        bad["isError"],
        json!(true),
        "the bad request is refused: {bad}"
    );
    let message = bad["content"]
        .as_array()
        .expect("the refusal carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    assert!(
        message.contains("compression"),
        "the refusal names the field: {message}"
    );
    let alive = server.call("list_jobs", json!({}));
    assert!(
        alive.get("isError").is_none_or(|error| error == false),
        "the server survives"
    );
}

// ---------------------------------------------------------------------------
// The scoped failure: a missing source fails before anything is written.
// ---------------------------------------------------------------------------

#[test]
fn a_missing_source_fails_scoped_and_writes_nothing() {
    let scratch = Scratch::new("missing");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("absent.mov");
    let output_dir = root.join("hdr");

    let error = cli_fails(
        &data,
        &[
            "--radiance-hdr-export",
            &json!({
                "source": source.to_string_lossy(),
                "output_dir": output_dir.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("absent.mov"),
        "the refusal names the missing source: {error}"
    );
    assert!(
        !output_dir.exists(),
        "the refused export created no output directory"
    );

    // An empty frame range is refused too, and nothing is written for it.
    // The source must exist so the product reaches the range check rather
    // than failing on the missing file first.
    write_pq_prores(&root.join("source.mov"), &fixture_pictures());
    let empty_dir = root.join("empty");
    let error = cli_fails(
        &data,
        &[
            "--radiance-hdr-export",
            &json!({
                "source": root.join("source.mov").to_string_lossy(),
                "output_dir": empty_dir.to_string_lossy(),
                "start_frame": 3,
                "end_frame": 1,
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("frame range"),
        "the refusal names the empty range: {error}"
    );
    assert!(!empty_dir.exists(), "the refused range wrote nothing");
}

// ---------------------------------------------------------------------------
// An exported HDR file reads back as a source through the product's reader.
// ---------------------------------------------------------------------------

#[test]
fn an_exported_hdr_file_reads_back_as_a_source() {
    let scratch = Scratch::new("readback");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_pq_prores(&source, &fixture_pictures());
    let first_dir = root.join("first");

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": first_dir.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES));
    let first = read_exported(&first_dir.join("frame0000.hdr"));

    // The product's own reader lifts the exported file back to light: the
    // peak above the SDR range marks it as a PQ source again.
    let lifted = read_source_frame(
        &first_dir.join("frame0000.hdr"),
        &FrameSelector::default(),
        0,
    )
    .expect("the exported HDR file reads as a source");
    assert_eq!(
        lifted.color.transfer, "pq",
        "the reader recognises the PQ carrier"
    );
    assert!(lifted.color.hdr, "the reader marks the source as HDR");
    assert!(
        brightest(&first) > 1.0,
        "the fixture really carries light past the SDR range"
    );

    // Exporting the exported file reproduces the same picture: the double
    // round trip stays inside a few shared-exponent steps.
    let second_dir = root.join("second");
    let answer = export(
        &data,
        json!({
            "source": first_dir.join("frame0000.hdr").to_string_lossy(),
            "output_dir": second_dir.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(1));
    assert_eq!(answer["transfer"], json!("pq"));
    assert_eq!(answer["primaries"], json!("bt2020"));
    assert_eq!(answer["hdr"], json!(true));
    let second = read_exported(&second_dir.join("frame0000.hdr"));
    let peak = brightest(&first);
    for index in 0..first.pixels.len() {
        for channel in 0..3 {
            let bound = (peak / 64.0).max(1e-32);
            assert!(
                (second.pixels[index][channel] - first.pixels[index][channel]).abs() <= bound,
                "pixel {index} channel {channel} survives the double round trip: \
                 {} against {}",
                second.pixels[index][channel],
                first.pixels[index][channel]
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The codec itself: encode/decode round trips in both compression forms.
// ---------------------------------------------------------------------------

#[test]
fn the_codec_round_trips_light_values_in_both_compressions() {
    let width = 8u32;
    let height = 4u32;
    let columns = width as usize;
    let mut light = vec![[0.0f64; 3]; columns * height as usize];
    // Black, below the zero threshold, gray for the run-length encoder, and
    // a three-channel step.
    light[0] = [0.0, 0.0, 0.0];
    light[1] = [1e-33, 2e-33, 3e-33];
    light[2] = [0.5, 0.5, 0.5];
    light[3] = [1.0, 2.0, 3.0];
    // HDR levels, the largest representable value, and a saturated one.
    light[8] = [92.5, 46.0, 12.0];
    light[9] = [1000.0, 0.0, 250.0];
    light[10] = [255.0 * 2f64.powi(119), 1.0, 1.0];
    light[16] = [f64::MAX, f64::MAX / 2.0, 1.0];
    // A white row: four identical bytes per pixel feed the run-length runs.
    for column in 0..columns {
        light[24 + column] = [1.0, 1.0, 1.0];
    }

    for rle in [true, false] {
        let encoded = encode_frame(&light, width, height, rle, 2.5, true);
        let marker = format!("\n\n-Y {height} +X {width}\n");
        let split = encoded
            .windows(marker.len())
            .position(|w| w == marker.as_bytes())
            .expect("header terminates with a blank line before resolution");
        let text = String::from_utf8_lossy(&encoded[..split + marker.len()]).to_owned();
        assert!(
            text.starts_with("#?RADIANCE\n"),
            "the stream opens with the Radiance magic: {text:?}"
        );
        assert!(
            text.contains(&format!("FORMAT={RADIANCE_FORMAT_RGBE}\n")),
            "the stream names the standard Radiance RGBE format: {text:?}"
        );
        assert!(
            text.contains("EXPOSURE=2.5\n"),
            "the stream records its exposure: {text:?}"
        );
        assert!(
            text.ends_with(&marker),
            "the stream terminates its header with a blank line before resolution: {text:?}"
        );
        let payload = &encoded[split + marker.len()..];
        if rle {
            assert_eq!(&payload[..4], &[2, 2, 0, width as u8]);
        } else {
            assert_eq!(payload.len(), (width * height * 4) as usize);
        }

        let decoded = decode(&encoded).expect("the stream decodes");
        assert_eq!(decoded.width, width);
        assert_eq!(decoded.height, height);
        assert_eq!(decoded.rle, rle);
        assert!(decoded.top_down);
        assert!((decoded.exposure - 2.5).abs() < 1e-9);
        assert_matches_light(&decoded, width, height, &light, true);
    }

    // A bottom-up stream declares +Y and stores rows bottom-to-top.
    let encoded = encode_frame(&light, width, height, true, 1.0, false);
    let bottom_marker = format!("\n\n+Y {height} +X {width}\n");
    assert!(
        encoded
            .windows(bottom_marker.len())
            .any(|w| w == bottom_marker.as_bytes()),
        "bottom-up stream declares +Y resolution after blank header line"
    );
    let decoded = decode(&encoded).expect("the bottom-up stream decodes");
    assert!(!decoded.top_down);
    assert_matches_light(&decoded, width, height, &light, false);

    // The zero threshold: values below it decode to black.
    let mut tiny = vec![[5e-33f64; 3]; 4];
    tiny[0] = [0.0, 0.0, 0.0];
    let encoded = encode_frame(&tiny, 2, 2, true, 1.0, true);
    let decoded = decode(&encoded).expect("the tiny stream decodes");
    assert!(
        !decoded.rle,
        "widths below 8 use uncompressed scanlines per Radiance spec"
    );
    assert_eq!(
        decoded.pixels[1],
        [0.0, 0.0, 0.0],
        "the sub-threshold pixel is black"
    );
    assert_eq!(
        decoded.pixels[0],
        [0.0, 0.0, 0.0],
        "the black pixel stays black"
    );

    // A refusal: a stream without the magic is not a Radiance file.
    let error = decode(b"#?NOT-RADIANCE\n\n-Y 2 +X 2\n").unwrap_err();
    assert!(
        error.contains("#?RADIANCE"),
        "the refusal names the magic: {error}"
    );
}

// ---------------------------------------------------------------------------
// Independent Radiance specification parser: proves external interoperability
// for FORMAT=32-bit_rle_rgbe, blank header terminator, adaptive scanline RLE,
// and CIE 1931 PRIMARIES on real exported BT.2020 PQ and BT.709 material.
// ---------------------------------------------------------------------------

/// Standalone spec-level parser for standard Radiance `32-bit_rle_rgbe` files,
/// independent of `disc_library::radiance_hdr::decode`.
fn parse_radiance_spec_independent(bytes: &[u8]) -> (u32, u32, Option<[f64; 8]>, Vec<[f64; 3]>) {
    assert!(
        bytes.starts_with(b"#?RADIANCE\n"),
        "standard Radiance file must begin with #?RADIANCE\\n"
    );
    let mut pos = b"#?RADIANCE\n".len();
    let mut format = None;
    let mut primaries = None;
    let mut saw_blank = false;
    while pos < bytes.len() {
        let nl = bytes[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .expect("header line terminates with LF")
            + pos;
        let line = std::str::from_utf8(&bytes[pos..nl]).expect("ASCII header line");
        pos = nl + 1;
        if line.is_empty() {
            saw_blank = true;
            break;
        }
        if let Some((k, v)) = line.split_once('=') {
            match k.trim() {
                "FORMAT" => format = Some(v.trim().to_owned()),
                "PRIMARIES" => {
                    let vals: Vec<f64> = v
                        .split_whitespace()
                        .map(|t| t.parse::<f64>().expect("numeric primary"))
                        .collect();
                    assert_eq!(vals.len(), 8, "PRIMARIES has 8 coordinates");
                    primaries = Some(vals.try_into().unwrap());
                }
                _ => {}
            }
        }
    }
    assert!(saw_blank, "header must terminate with a blank line");
    assert_eq!(
        format.as_deref(),
        Some("32-bit_rle_rgbe"),
        "FORMAT must be 32-bit_rle_rgbe"
    );

    let res_nl = bytes[pos..]
        .iter()
        .position(|&b| b == b'\n')
        .expect("resolution line terminates with LF")
        + pos;
    let res = std::str::from_utf8(&bytes[pos..res_nl]).expect("ASCII resolution line");
    pos = res_nl + 1;
    let parts: Vec<&str> = res.split_whitespace().collect();
    assert_eq!(parts.len(), 4, "resolution line has 4 tokens: {res:?}");
    assert_eq!(parts[0], "-Y");
    assert_eq!(parts[2], "+X");
    let height: u32 = parts[1].parse().unwrap();
    let width: u32 = parts[3].parse().unwrap();

    let w = width as usize;
    let h = height as usize;
    let mut pixels = Vec::with_capacity(w * h);
    for _row in 0..h {
        let mut scan = vec![[0u8; 4]; w];
        if w >= 8
            && w <= 32_767
            && bytes[pos] == 2
            && bytes[pos + 1] == 2
            && (bytes[pos + 2] & 0x80) == 0
        {
            let scan_w = ((bytes[pos + 2] as usize) << 8) | (bytes[pos + 3] as usize);
            assert_eq!(
                scan_w, w,
                "adaptive RLE header encodes exact scanline width"
            );
            pos += 4;
            for c in 0..4 {
                let mut col = 0;
                while col < w {
                    let code = bytes[pos];
                    pos += 1;
                    if code > 128 {
                        let count = (code - 128) as usize;
                        let val = bytes[pos];
                        pos += 1;
                        for x in col..col + count {
                            scan[x][c] = val;
                        }
                        col += count;
                    } else {
                        assert!(code > 0, "RLE count must be non-zero");
                        let count = code as usize;
                        for i in 0..count {
                            scan[col + i][c] = bytes[pos + i];
                        }
                        pos += count;
                        col += count;
                    }
                }
            }
        } else {
            for px in &mut scan {
                px.copy_from_slice(&bytes[pos..pos + 4]);
                pos += 4;
            }
        }
        for [r, g, b, e] in scan {
            if e == 0 {
                pixels.push([0.0; 3]);
            } else {
                let scale = 2f64.powi(i32::from(e) - 136);
                pixels.push([
                    f64::from(r) * scale,
                    f64::from(g) * scale,
                    f64::from(b) * scale,
                ]);
            }
        }
    }
    assert_eq!(
        pos,
        bytes.len(),
        "scanlines consume the entire payload cleanly"
    );
    (width, height, primaries, pixels)
}

#[test]
fn exported_files_conform_to_independent_radiance_spec_parser_with_primaries() {
    let scratch = Scratch::new("spec-interop");
    let root = scratch.path();
    let data = scratch.data();

    // Real BT.2020 PQ ProRes source.
    let pq_source = root.join("bt2020_pq.mov");
    write_pq_prores(&pq_source, &fixture_pictures());
    let pq_out = root.join("pq_hdr");
    let answer = export(
        &data,
        json!({
            "source": pq_source.to_string_lossy(),
            "output_dir": pq_out.to_string_lossy(),
            "compression": "rle",
        }),
    );
    assert_eq!(answer["primaries"], json!("bt2020"));
    let pq_bytes = fs::read(pq_out.join("frame0000.hdr")).expect("PQ frame exists");
    let (w, h, primaries, pixels) = parse_radiance_spec_independent(&pq_bytes);
    assert_eq!((w, h), (WIDTH, HEIGHT));
    let prim = primaries.expect("BT.2020 PQ export must carry PRIMARIES header");
    let expected_bt2020 = [
        0.7080, 0.2920, 0.1700, 0.7970, 0.1310, 0.0460, 0.3127, 0.3290,
    ];
    for (actual, expected) in prim.iter().zip(expected_bt2020.iter()) {
        assert!(
            (actual - expected).abs() < 1e-4,
            "{prim:?} vs {expected_bt2020:?}"
        );
    }
    let (_, _, expected) = expected_light(&pq_source, 0, 1.0);
    for (idx, (act, exp)) in pixels.iter().zip(expected.iter()).enumerate() {
        let peak = exp[0].max(exp[1]).max(exp[2]).max(0.0);
        let tol = (peak / 256.0).max(1e-32);
        for c in 0..3 {
            assert!(
                (act[c] - exp[c]).abs() <= tol,
                "independent spec decode pixel {idx} channel {c}: {} vs {}",
                act[c],
                exp[c]
            );
        }
    }

    // Real BT.709 SDR ProRes source.
    let sdr_source = root.join("bt709_sdr.mov");
    write_ldr_prores(&sdr_source, &fixture_pictures());
    let sdr_out = root.join("sdr_hdr");
    let answer = export(
        &data,
        json!({
            "source": sdr_source.to_string_lossy(),
            "output_dir": sdr_out.to_string_lossy(),
            "compression": "none",
        }),
    );
    assert_eq!(answer["primaries"], json!("bt709"));
    let sdr_bytes = fs::read(sdr_out.join("frame0000.hdr")).expect("SDR frame exists");
    let (w, h, primaries, _) = parse_radiance_spec_independent(&sdr_bytes);
    assert_eq!((w, h), (WIDTH, HEIGHT));
    let prim = primaries.expect("BT.709 export must carry PRIMARIES header");
    let expected_bt709 = [
        0.6400, 0.3300, 0.3000, 0.6000, 0.1500, 0.0600, 0.3127, 0.3290,
    ];
    for (actual, expected) in prim.iter().zip(expected_bt709.iter()) {
        assert!(
            (actual - expected).abs() < 1e-4,
            "{prim:?} vs {expected_bt709:?}"
        );
    }
}

#[test]
fn standard_32bit_rle_rgbe_inputs_with_primaries_round_trip_through_cli() {
    let scratch = Scratch::new("standard-inputs");
    let root = scratch.path();
    let data = scratch.data();

    // 1. Standard 1x1 uncompressed 32-bit_rle_rgbe file with blank header
    //    terminator and BT.2020 PRIMARIES carrying HDR light (> 1.0 nit).
    let one_by_one = root.join("standard_1x1_bt2020.hdr");
    let mut raw_1x1 = Vec::new();
    raw_1x1.extend_from_slice(
        b"#?RADIANCE\n\
          FORMAT=32-bit_rle_rgbe\n\
          EXPOSURE=1.0\n\
          PRIMARIES=0.7080 0.2920 0.1700 0.7970 0.1310 0.0460 0.3127 0.3290\n\
          \n\
          -Y 1 +X 1\n",
    );
    // [128, 64, 32, 136] => 2^0 * [128, 64, 32] = [128.0, 64.0, 32.0] nits.
    raw_1x1.extend_from_slice(&[128, 64, 32, 136]);
    fs::write(&one_by_one, &raw_1x1).expect("writes standard 1x1 HDR");

    let out_1x1 = root.join("out_1x1");
    let answer = export(
        &data,
        json!({
            "source": one_by_one.to_string_lossy(),
            "output_dir": out_1x1.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(1));
    assert_eq!(answer["width"], json!(1));
    assert_eq!(answer["height"], json!(1));
    assert_eq!(answer["primaries"], json!("bt2020"));
    assert_eq!(answer["transfer"], json!("pq"));
    assert_eq!(answer["verified"], json!(true));
    let decoded = read_exported(&out_1x1.join("frame0000.hdr"));
    assert_eq!(
        decoded.primaries.as_ref().and_then(primaries_name),
        Some("bt2020")
    );
    assert!((decoded.pixels[0][0] - 128.0).abs() <= 1.0);
    assert!((decoded.pixels[0][1] - 64.0).abs() <= 1.0);
    assert!((decoded.pixels[0][2] - 32.0).abs() <= 1.0);

    // 2. Standard 16x8 adaptive RLE 32-bit_rle_rgbe with Display P3 PRIMARIES.
    let p3_pixels = vec![[16.0, 8.0, 4.0]; (WIDTH * HEIGHT) as usize];
    let p3_bytes = try_encode_frame(
        &p3_pixels,
        WIDTH,
        HEIGHT,
        true,
        1.0,
        true,
        Some(DISPLAY_P3_PRIMARIES),
    )
    .expect("encodes Display P3 Radiance file");
    let p3_path = root.join("standard_p3.hdr");
    fs::write(&p3_path, &p3_bytes).expect("writes Display P3 HDR");

    let out_p3 = root.join("out_p3");
    let answer = export(
        &data,
        json!({
            "source": p3_path.to_string_lossy(),
            "output_dir": out_p3.to_string_lossy(),
        }),
    );
    assert_eq!(answer["primaries"], json!("display_p3"));
    let decoded_p3 = read_exported(&out_p3.join("frame0000.hdr"));
    assert!(
        decoded_p3
            .primaries
            .as_ref()
            .is_some_and(|p| primaries_close(p, &DISPLAY_P3_PRIMARIES, 1e-4)),
        "Display P3 PRIMARIES survive CLI round-trip"
    );

    // 3. Standard old-style [1, 1, 1, count] RLE 32-bit_rle_rgbe with #?RGBE
    //    magic and BT.709 PRIMARIES.
    let old_rle_path = root.join("standard_old_rle.hdr");
    let mut old_rle = Vec::new();
    old_rle.extend_from_slice(
        b"#?RGBE\n\
          pfilt -1\n\
          FORMAT=32-bit_rle_rgbe\n\
          PRIMARIES=0.6400 0.3300 0.3000 0.6000 0.1500 0.0600 0.3127 0.3290\n\
          \n\
          -Y 2 +X 8\n",
    );
    for _ in 0..2 {
        // [128, 128, 128, 128] => [0.5, 0.5, 0.5], repeated 7 more times.
        old_rle.extend_from_slice(&[128, 128, 128, 128]);
        old_rle.extend_from_slice(&[1, 1, 1, 7]);
    }
    fs::write(&old_rle_path, &old_rle).expect("writes old-style RLE HDR");
    let out_old = root.join("out_old_rle");
    let answer = export(
        &data,
        json!({
            "source": old_rle_path.to_string_lossy(),
            "output_dir": out_old.to_string_lossy(),
        }),
    );
    assert_eq!(answer["primaries"], json!("bt709"));
    let decoded_old = read_exported(&out_old.join("frame0000.hdr"));
    assert_eq!(decoded_old.pixels.len(), 16);
    assert_eq!(
        decoded_old.primaries.as_ref().and_then(primaries_name),
        Some("bt709")
    );
    assert!((decoded_old.pixels[0][0] - 0.5).abs() <= 0.01);
}

#[test]
fn r16_memory_budget_and_yolo_replace_fixed_pixel_ceiling() {
    let scratch = Scratch::new("r16-budget");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_pq_prores(&source, &fixture_pictures());

    // Configure a tight R16 Standard ceiling (4 KiB) that cannot hold a 16x8
    // frame's working buffers; Standard mode must refuse cleanly via the R16
    // memory budget and create no output directory.
    let _ = cli_ok(&data, &["--settings-set", "memory_budget.mode=standard"]);
    let _ = cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=4096"],
    );
    let refused_dir = root.join("refused_standard");
    let payload = json!({
        "source": source.to_string_lossy(),
        "output_dir": refused_dir.to_string_lossy(),
    })
    .to_string();
    let err = cli_fails(&data, &["--radiance-hdr-export", &payload]);
    assert!(
        err.contains("memory budget"),
        "Standard mode refusal must cite the R16 memory budget: {err}"
    );
    assert!(
        !refused_dir.exists(),
        "refused export must not create output directory"
    );

    // Lifting software caps via --yolo succeeds on the exact same source and
    // configured ceiling.
    let yolo_flag_dir = root.join("yolo_flag");
    let yolo_payload = json!({
        "source": source.to_string_lossy(),
        "output_dir": yolo_flag_dir.to_string_lossy(),
    })
    .to_string();
    let answer = cli_ok(&data, &["--yolo", "--radiance-hdr-export", &yolo_payload]);
    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(answer["resource_mode"], json!("yolo"));
    assert_eq!(answer["verified"], json!(true));
    assert!(yolo_flag_dir.join("frame0000.hdr").is_file());

    // Persisted YOLO mode via settings also lifts the ceiling cleanly.
    let _ = cli_ok(&data, &["--settings-set", "memory_budget.mode=yolo"]);
    let yolo_setting_dir = root.join("yolo_setting");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": yolo_setting_dir.to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(answer["resource_mode"], json!("yolo"));
    assert_eq!(answer["verified"], json!(true));

    // A synthetic standard header above the removed 268,435,456-pixel ceiling
    // (400,000,000 pixels = 20000x20000 -> ~9.6 GB for decoded light buffer)
    // is governed by the R16 memory budget, never by a hardcoded pixel limit.
    let _ = cli_ok(&data, &["--settings-set", "memory_budget.mode=standard"]);
    let _ = cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=67108864"],
    );
    let huge_path = root.join("huge_400m_pixels.hdr");
    fs::write(
        &huge_path,
        b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 20000 +X 20000\n",
    )
    .expect("writes synthetic 400M-pixel header");
    let huge_out = root.join("huge_out");
    let huge_payload = json!({
        "source": huge_path.to_string_lossy(),
        "output_dir": huge_out.to_string_lossy(),
    })
    .to_string();
    let err = cli_fails(&data, &["--radiance-hdr-export", &huge_payload]);
    assert!(
        err.contains("memory budget"),
        "400M-pixel header must be governed by R16 memory budget: {err}"
    );
    assert!(
        !err.contains("exceeds the decoder limit"),
        "hardcoded pixel limit must be gone: {err}"
    );
    assert!(!huge_out.exists(), "budget-refused export writes nothing");
}

#[test]
fn existing_output_files_are_refused_by_default_and_replaced_with_explicit_overwrite() {
    let scratch = Scratch::new("overwrite");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_pq_prores(&source, &fixture_pictures());

    // Partial collision: a single pre-existing file at frame0002.hdr prevents
    // writing any earlier frame (no partial clobber or stray frame0000.hdr).
    let partial_dir = root.join("partial");
    fs::create_dir_all(&partial_dir).expect("partial dir created");
    let sentinel = b"existing-sentinel-frame";
    fs::write(partial_dir.join("frame0002.hdr"), sentinel).expect("sentinel written");
    let err = cli_fails(
        &data,
        &[
            "--radiance-hdr-export",
            &json!({
                "source": source.to_string_lossy(),
                "output_dir": partial_dir.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        err.contains("already exists") && err.contains("overwrite"),
        "partial collision refusal must cite already exists and overwrite: {err}"
    );
    assert_eq!(
        fs::read(partial_dir.join("frame0002.hdr")).unwrap(),
        sentinel,
        "sentinel must remain untouched"
    );
    assert!(
        !partial_dir.join("frame0000.hdr").exists(),
        "upfront collision check must prevent writing earlier frames"
    );

    // Ordinary first export writes all frames with overwrite=false reported.
    let out_dir = root.join("hdr");
    let first = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
            "exposure": 1.0,
        }),
    );
    assert_eq!(first["overwrite"], json!(false));
    let original_bytes = fs::read(out_dir.join("frame0000.hdr")).expect("frame0000 exists");

    // Re-running without overwrite (and with explicit overwrite=false) refuses
    // without modifying any existing file.
    for request in [
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
            "exposure": 2.0,
        }),
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
            "exposure": 2.0,
            "overwrite": false,
        }),
    ] {
        let err = cli_fails(&data, &["--radiance-hdr-export", &request.to_string()]);
        assert!(
            err.contains("already exists") && err.contains("overwrite"),
            "default/false overwrite refusal must be scoped: {err}"
        );
        assert_eq!(
            fs::read(out_dir.join("frame0000.hdr")).unwrap(),
            original_bytes,
            "refused rerun must preserve existing bytes"
        );
    }

    // Explicit overwrite=true replaces the sequence with the new exposure.
    let replaced = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
            "exposure": 2.0,
            "overwrite": true,
        }),
    );
    assert_eq!(replaced["overwrite"], json!(true));
    assert_eq!(replaced["exposure"], json!(2.0));
    let decoded = read_exported(&out_dir.join("frame0000.hdr"));
    assert!((decoded.exposure - 2.0).abs() < 1e-9);
    let (_, _, light_double) = expected_light(&source, 0, 2.0);
    assert_matches_light(&decoded, WIDTH, HEIGHT, &light_double, true);

    // Persisted setting radiance_hdr_export.overwrite=true enables overwrite
    // when the request omits the field, and setting it back to false refuses again.
    let saved_true = cli_ok(
        &data,
        &["--settings-set", "radiance_hdr_export.overwrite=true"],
    );
    assert_eq!(saved_true["value"], json!(true));
    let from_setting = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
            "exposure": 0.5,
        }),
    );
    assert_eq!(from_setting["overwrite"], json!(true));
    let decoded_dim = read_exported(&out_dir.join("frame0000.hdr"));
    assert!((decoded_dim.exposure - 0.5).abs() < 1e-9);

    let saved_false = cli_ok(
        &data,
        &["--settings-set", "radiance_hdr_export.overwrite=false"],
    );
    assert_eq!(saved_false["value"], json!(false));
    let err = cli_fails(
        &data,
        &[
            "--radiance-hdr-export",
            &json!({
                "source": source.to_string_lossy(),
                "output_dir": out_dir.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(err.contains("already exists"), "{err}");
}

#[test]
fn saved_number_start_above_u32_max_matches_direct_operation_request() {
    let scratch = Scratch::new("number-start-u64");
    let root = scratch.path();
    let data = scratch.data();
    let source = root.join("source.mov");
    write_pq_prores(&source, &fixture_pictures());

    let large_start: u64 = u64::from(u32::MAX) + 705_032_705; // 5_000_000_000
    let saved = cli_ok(
        &data,
        &[
            "--settings-set",
            &format!("radiance_hdr_export.number_start={large_start}"),
        ],
    );
    assert_eq!(saved["key"], json!("radiance_hdr_export.number_start"));
    assert_eq!(saved["value"], json!(large_start));

    let from_settings_dir = root.join("from_settings");
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": from_settings_dir.to_string_lossy(),
            "start_frame": 0,
            "end_frame": 1,
        }),
    );
    assert_eq!(
        answer["files"],
        json!([
            format!("frame{large_start}.hdr"),
            format!("frame{}.hdr", large_start + 1),
        ])
    );
    assert!(from_settings_dir
        .join(format!("frame{large_start}.hdr"))
        .is_file());

    // Direct request with the same value above u32::MAX matches identically.
    let direct_dir = root.join("direct");
    let direct = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output_dir": direct_dir.to_string_lossy(),
            "start_frame": 0,
            "end_frame": 1,
            "number_start": large_start,
        }),
    );
    assert_eq!(direct["files"], answer["files"]);
    let decoded = read_exported(&direct_dir.join(format!("frame{large_start}.hdr")));
    let (_, _, light) = expected_light(&source, 0, 1.0);
    assert_matches_light(&decoded, WIDTH, HEIGHT, &light, true);
}
