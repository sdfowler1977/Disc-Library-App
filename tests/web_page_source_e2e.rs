//! End-to-end tests for the web-page scene source.
//!
//! Everything here runs offline against local fixtures — an HTML document,
//! a bitmap and a sound written into a scratch directory — and drives the
//! product through the three doors a user has: the library, the command
//! line, and the served JSON-RPC surface. The tests prove the three agree,
//! that invalid input is refused with a real error, and that the settings
//! registry and the widget declaration carry the source's controls.

use std::io::{BufRead, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use disc_library::settings_registry::{SettingValue, SettingsRegistry};
use disc_library::web_page::{
    self, WebPageRequest, DEFAULT_FPS, DEFAULT_HEIGHT, DEFAULT_WIDTH, DOCUMENT_FORMAT,
    OPERATION, SOURCE_KIND,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------
// Local fixtures
// ---------------------------------------------------------------------------

fn scratch_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "dl-web-page-source-{tag}-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::SeqCst)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch directory is created");
    dir
}

/// A document with a red canvas and a green 48x48 box in the flow. The box
/// sits at the body's content origin, so a pixel well inside it is green and
/// a pixel well outside it is the red canvas.
fn write_page(dir: &Path) -> PathBuf {
    let path = dir.join("page.html");
    std::fs::write(
        &path,
        concat!(
            "<!DOCTYPE html><html><head><title>Studio fixture</title>",
            "<style>",
            "html, body { margin: 0; padding: 0; background: #ff0000; }",
            "#panel { width: 48px; height: 48px; background: #00ff00; }",
            "</style></head>",
            "<body><div id=\"panel\"></div></body></html>"
        ),
    )
    .expect("the fixture page is written");
    path
}

/// A document that paints nothing at all: no canvas background, no text. A
/// transparent layer of it leaves every pixel empty.
fn write_bare_page(dir: &Path) -> PathBuf {
    let path = dir.join("bare.html");
    std::fs::write(
        &path,
        "<!DOCTYPE html><html><head><title>Bare</title></head><body><div></div></body></html>",
    )
    .expect("the bare fixture page is written");
    path
}

/// A two-by-two uncompressed bitmap: red top-left, green top-right, blue
/// bottom-left, white bottom-right.
fn write_bmp(dir: &Path) -> PathBuf {
    let path = dir.join("pixel.bmp");
    std::fs::write(&path, bmp_bytes()).expect("the fixture bitmap is written");
    path
}

fn bmp_bytes() -> Vec<u8> {
    let mut out = Vec::new();
    // The file header: "BM", the file size, two reserved words, and the
    // offset of the pixel data.
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&70u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    // The device-independent header: a 40-byte core header for a two-by-two
    // 24-bit bitmap.
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&2i32.to_le_bytes());
    out.extend_from_slice(&2i32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    // The pixel data runs bottom-up in blue, green, red order, each row
    // padded to a four-byte boundary.
    // The bottom row: blue, then white.
    out.extend_from_slice(&[255, 0, 0, 255, 255, 255, 0, 0]);
    // The top row: red, then green.
    out.extend_from_slice(&[0, 0, 255, 0, 255, 0, 0, 0]);
    out
}

/// A short mono sound: 8000 Hz, 16-bit, four samples.
fn write_wav(dir: &Path) -> PathBuf {
    let path = dir.join("tone.wav");
    std::fs::write(&path, wav_bytes()).expect("the fixture sound is written");
    path
}

fn wav_bytes() -> Vec<u8> {
    let samples: [i16; 4] = [0, 8000, -8000, 0];
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + samples.len() * 2) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&8000u32.to_le_bytes());
    out.extend_from_slice(&16000u32.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(samples.len() as u32 * 2).to_le_bytes());
    for sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// The library draws the page
// ---------------------------------------------------------------------------

#[test]
fn the_status_action_reports_the_source_surface() {
    let status = web_page::operation(&json!({"action": "status"})).expect("the status is read");
    assert_eq!(status["format"], DOCUMENT_FORMAT);
    assert_eq!(status["operation"], OPERATION);
    assert_eq!(status["source_kind"], SOURCE_KIND);
    assert_eq!(status["defaults"]["width"], DEFAULT_WIDTH);
    assert_eq!(status["defaults"]["height"], DEFAULT_HEIGHT);
    assert_eq!(status["defaults"]["fps"], DEFAULT_FPS);
    assert_eq!(status["defaults"]["transparent"], true);
    assert_eq!(status["defaults"]["javascript"], true);
    assert_eq!(status["defaults"]["max_js_ops"], 0);
    assert_eq!(status["defaults"]["js_timeout_ms"], 0);
    assert_eq!(status["defaults"]["js_time_advance_ms"], 0);
    assert_eq!(status["defaults"]["max_js_string_bytes"], 0);
    assert_eq!(status["defaults"]["max_js_iterable_items"], 0);
    let supported = status["supported"].as_array().expect("a supported list");
    assert!(supported.len() >= 8, "the source names what it carries");
    assert!(
        supported.iter().any(|entry| entry
            .as_str()
            .is_some_and(|text| text.contains("javascript"))),
        "the report names in-house javascript execution as supported"
    );
    let capabilities = status["contract"]["capabilities"].as_array().unwrap();
    for name in [
        "object_embed",
        "webgl",
        "webgpu",
        "webrtc",
        "service_workers",
        "indexeddb",
        "webgl_cpu_clear_readback",
        "webgl_cpu_solid_triangles",
        "webgpu_cpu_pass_clear",
        "webgpu_cpu_literal_solid_triangles",
        "in_document_ordered_data_channels",
        "single_service_worker_per_render",
        "indexeddb_json_object_stores",
        "woff",
        "woff2",
    ] {
        assert!(capabilities.contains(&json!(name)), "{name}");
        assert!(!status["unsupported"].to_string().to_lowercase().contains(name));
    }
    let details = &status["contract"]["capability_details"];
    assert_eq!(details["webgl"]["versions"], json!(["webgl", "webgl2"]));
    assert_eq!(details["webgpu"]["pipelines"], json!(["render", "compute"]));
    assert_eq!(details["webrtc"]["transport"], "stun_ice_udp");
    let storage = &details["indexeddb"];
    assert_eq!(
        storage["keys"],
        json!(["number", "date", "string", "binary", "array"])
    );
    assert_eq!(storage["values"], "structured_clone");
    let worker = &details["service_workers"];
    assert_eq!(worker["multi_scope"], true);
    assert_eq!(worker["persistent_registrations"], true);
    assert_eq!(worker["cache_storage"], true);
    assert_eq!(
        worker["events"],
        json!(["install", "activate", "fetch", "message"])
    );

    // A request that names no action reads the same report.
    let silent = web_page::operation(&json!({})).expect("the silent status is read");
    assert_eq!(silent["format"], DOCUMENT_FORMAT);

    // An action this source does not carry is refused by name.
    let error = web_page::operation(&json!({"action": "nonsense"}))
        .expect_err("an unknown action is refused");
    assert!(error.contains("nonsense"), "{error}");
}

#[test]
fn a_local_document_renders_its_colours() {
    let dir = scratch_dir("colours");
    let page = write_page(&dir);
    let request = WebPageRequest {
        url: page.to_str().expect("the path is text").to_string(),
        width: 64,
        height: 64,
        transparent: false,
        ..WebPageRequest::default()
    };
    let rendered = web_page::render(&request).expect("the page renders");
    assert_eq!(rendered.width, 64);
    assert_eq!(rendered.height, 64);
    assert_eq!(rendered.document.kind, "html");
    assert_eq!(rendered.document.title, "Studio fixture");
    // The pixels are held blue, green, red, alpha.
    // The green box covers the top-left corner region of the surface.
    assert_eq!(rendered.pixel(24, 24), [0, 255, 0, 255]);
    // The red canvas stands behind the box and fills the rest.
    assert_eq!(rendered.pixel(60, 60), [0, 0, 255, 255]);
    // The layout produced the body box and the panel box.
    assert!(rendered.document.boxes >= 2, "the layout produced real boxes");

    // The operation reports the same page with its counts.
    let report = web_page::operation(&json!({
        "action": "render",
        "url": page.to_str().expect("the path is text"),
        "width": 64,
        "height": 64,
        "transparent": false
    }))
    .expect("the operation renders");
    assert_eq!(report["action"], "render");
    assert_eq!(report["width"], 64);
    assert_eq!(report["height"], 64);
    assert_eq!(report["kind"], "html");
    assert_eq!(report["pixels"], 64 * 64 * 4);
    assert_eq!(report["opaque_pixels"], 64 * 64);
    let output = dir.join("out.ppm");
    let written = web_page::operation(&json!({
        "action": "render",
        "url": page.to_str().expect("the path is text"),
        "width": 64,
        "height": 64,
        "transparent": false,
        "output": output.to_str().expect("the path is text")
    }))
    .expect("the operation writes its pixmap");
    assert_eq!(written["written"], output.to_str().expect("the path is text"));
    let pixmap = std::fs::read(&output).expect("the pixmap is written");
    let header = String::from_utf8(pixmap[..13].to_vec()).expect("the header is text");
    assert!(header.starts_with("P6\n64 64\n"), "{header}");
}

#[test]
fn the_document_honours_transparency() {
    let dir = scratch_dir("transparent");
    let bare = write_bare_page(&dir);
    let url = bare.to_str().expect("the path is text");

    // A transparent layer of a document that paints nothing leaves every
    // pixel empty.
    let clear = web_page::operation(&json!({
        "action": "render", "url": url, "width": 32, "height": 32, "transparent": true
    }))
    .expect("the transparent render");
    assert_eq!(clear["opaque_pixels"], 0);
    assert_eq!(clear["transparent"], true);

    // The same document drawn opaque starts from black.
    let opaque = web_page::operation(&json!({
        "action": "render", "url": url, "width": 32, "height": 32, "transparent": false
    }))
    .expect("the opaque render");
    assert_eq!(opaque["opaque_pixels"], 32 * 32);
    assert_eq!(opaque["transparent"], false);

    // The library agrees with the report: an opaque pixel is pure black.
    let request = WebPageRequest {
        url: url.to_string(),
        width: 32,
        height: 32,
        transparent: false,
        ..WebPageRequest::default()
    };
    let rendered = web_page::render(&request).expect("the page renders");
    assert_eq!(rendered.pixel(16, 16), [0, 0, 0, 255]);
}

#[test]
fn custom_css_overrides_the_page() {
    let dir = scratch_dir("css");
    let page = write_page(&dir);
    let url = page.to_str().expect("the path is text");
    let report = web_page::operation(&json!({
        "action": "render",
        "url": url,
        "width": 64,
        "height": 64,
        "transparent": false,
        "css": "#panel { background: #0000ff; }"
    }))
    .expect("the styled render");
    assert_eq!(report["action"], "render");
    assert_eq!(report["opaque_pixels"], 64 * 64);

    // The custom stylesheet outranks the document's own: the box turns blue
    // and the canvas keeps its red.
    let output = dir.join("styled.ppm");
    let written = web_page::operation(&json!({
        "action": "render",
        "url": url,
        "width": 64,
        "height": 64,
        "transparent": false,
        "css": "#panel { background: #0000ff; }",
        "output": output.to_str().expect("the path is text")
    }))
    .expect("the styled render writes");
    assert_eq!(written["written"], output.to_str().expect("the path is text"));
    let pixmap = std::fs::read(&output).expect("the pixmap is written");
    // The pixmap is red, green, blue per pixel after its header.
    let pixels = &pixmap[13..];
    // Pixel (24, 24) sits inside the box: the custom blue, 0, 0, 255.
    let offset = (24 * 64 + 24) * 3;
    assert_eq!(&pixels[offset..offset + 3], &[0, 0, 255]);
    // Pixel (60, 60) sits on the canvas: the document's red, 255, 0, 0.
    let offset = (60 * 64 + 60) * 3;
    assert_eq!(&pixels[offset..offset + 3], &[255, 0, 0]);
}

#[test]
fn an_image_url_renders_as_a_picture() {
    let dir = scratch_dir("picture");
    let bmp = write_bmp(&dir);
    let url = bmp.to_str().expect("the path is text");

    // A bare bitmap source is carried as a picture and stretched across the
    // layer, nearest pixel for nearest pixel.
    let report = web_page::operation(&json!({
        "action": "render", "url": url, "width": 64, "height": 64, "transparent": false
    }))
    .expect("the picture renders");
    assert_eq!(report["kind"], "picture");
    let pictures = report["pictures"].as_array().expect("a picture report");
    assert_eq!(pictures.len(), 1);
    assert_eq!(pictures[0]["decoded"], true);
    assert_eq!(pictures[0]["width"], 2);
    assert_eq!(pictures[0]["height"], 2);

    let output = dir.join("picture.ppm");
    let written = web_page::operation(&json!({
        "action": "render",
        "url": url,
        "width": 64,
        "height": 64,
        "transparent": false,
        "output": output.to_str().expect("the path is text")
    }))
    .expect("the picture render writes");
    assert_eq!(written["written"], output.to_str().expect("the path is text"));
    let pixmap = std::fs::read(&output).expect("the pixmap is written");
    let pixels = &pixmap[13..];
    let pixel = |x: u32, y: u32| [pixels[(y * 64 + x) as usize * 3],
        pixels[(y * 64 + x) as usize * 3 + 1],
        pixels[(y * 64 + x) as usize * 3 + 2]];
    // The top-left quadrant of the surface holds the red source pixel, the
    // bottom-right quadrant the white one.
    assert_eq!(pixel(16, 16), [255, 0, 0]);
    assert_eq!(pixel(48, 16), [0, 255, 0]);
    assert_eq!(pixel(16, 48), [0, 0, 255]);
    assert_eq!(pixel(48, 48), [255, 255, 255]);

    // A picture reached by an img element is decoded and carried too.
    let page = dir.join("holding.html");
    std::fs::write(
        &page,
        "<!DOCTYPE html><html><body><img src=\"pixel.bmp\"></body></html>",
    )
    .expect("the holding page is written");
    let holding = web_page::operation(&json!({
        "action": "inspect",
        "url": page.to_str().expect("the path is text")
    }))
    .expect("the holding page is inspected");
    assert_eq!(holding["kind"], "html");
    let pictures = holding["pictures"].as_array().expect("a picture report");
    assert_eq!(pictures.len(), 1);
    assert_eq!(pictures[0]["decoded"], true, "{pictures:?}");
    assert_eq!(pictures[0]["width"], 2);
}

#[test]
fn the_page_carries_its_sound_to_the_mixer() {
    let dir = scratch_dir("sound");
    write_wav(&dir);
    let page = dir.join("sounding.html");
    std::fs::write(
        &page,
        "<!DOCTYPE html><html><body><audio src=\"tone.wav\"></audio></body></html>",
    )
    .expect("the sounding page is written");
    let report = web_page::operation(&json!({
        "action": "render",
        "url": page.to_str().expect("the path is text"),
        "width": 32,
        "height": 32
    }))
    .expect("the sounding render");
    let audio = report["audio"].as_object().expect("the page carries sound");
    assert_eq!(audio["sample_rate"], 8000);
    assert_eq!(audio["channels"], 1);
    let seconds = audio["seconds"].as_f64().expect("a length");
    assert!(seconds > 0.0 && seconds < 0.01, "{seconds}");
    let media = report["media"].as_array().expect("a media report");
    assert_eq!(media.len(), 1);
    assert_eq!(media[0]["decoded"], true, "{media:?}");
    assert_eq!(media[0]["element"], "audio");
}

#[test]
fn the_refresh_re_reads_the_document() {
    let dir = scratch_dir("refresh");
    let page = write_page(&dir);
    let url = page.to_str().expect("the path is text");

    // One render reads the document once.
    let first = web_page::operation(&json!({
        "action": "render", "url": url, "width": 32, "height": 32
    }))
    .expect("the first render");
    assert_eq!(first["refreshes"], 1);
    assert_eq!(first["document_changes"], 0);
    assert_eq!(first["kind"], "html");

    // A refresh count reads the document that many times.
    let refreshed = web_page::operation(&json!({
        "action": "render", "url": url, "width": 32, "height": 32, "refreshes": 3
    }))
    .expect("the refreshed render");
    assert_eq!(refreshed["refreshes"], 3);
    assert_eq!(refreshed["document_changes"], 0);

    // A second render re-reads the document from disk: rewriting it changes
    // the pixels the next render draws.
    std::fs::write(
        &page,
        "<!DOCTYPE html><html><head><style>html, body { margin: 0; background: #0000ff; }</style>\
         </head><body></body></html>",
    )
    .expect("the fixture page is rewritten");
    let second = web_page::operation(&json!({
        "action": "render", "url": url, "width": 32, "height": 32
    }))
    .expect("the second render");
    assert_eq!(second["refreshes"], 1);
    let output = dir.join("second.ppm");
    let written = web_page::operation(&json!({
        "action": "render",
        "url": url,
        "width": 32,
        "height": 32,
        "transparent": false,
        "output": output.to_str().expect("the path is text")
    }))
    .expect("the second render writes");
    assert_eq!(written["written"], output.to_str().expect("the path is text"));
    let pixmap = std::fs::read(&output).expect("the pixmap is written");
    let pixels = &pixmap[13..];
    // The canvas is now blue: 0, 0, 255 in red, green, blue order.
    assert_eq!(&pixels[0..3], &[0, 0, 255]);
}

#[test]
fn a_scene_layer_builds_its_request_from_settings() {
    let dir = scratch_dir("scene");
    let page = write_page(&dir);
    let url = page.to_str().expect("the path is text");

    // A plain path names the document; the saved settings fill the geometry.
    let registry = SettingsRegistry::new();
    let request = web_page::scene_source_request(url, 64, 64, Some(&registry))
        .expect("the scene request is built");
    assert_eq!(request.url, url);
    assert_eq!(request.width, DEFAULT_WIDTH as u32);
    assert_eq!(request.height, DEFAULT_HEIGHT as u32);
    assert_eq!(request.fps, DEFAULT_FPS);
    assert!(request.transparent);

    // A saved setting outranks the scene's own size.
    let mut registry = SettingsRegistry::new();
    registry
        .set_user("web_page.width", SettingValue::Int(1920))
        .expect("the width is saved");
    registry
        .set_user("web_page.transparent", SettingValue::Bool(false))
        .expect("the switch is saved");
    let request = web_page::scene_source_request(url, 64, 64, Some(&registry))
        .expect("the scene request is built");
    assert_eq!(request.width, 1920);
    assert!(!request.transparent);

    // A field the layer's description names itself outranks the settings.
    let described = json!({
        "id": "web-page-layer",
        "source_kind": "web-page",
        "url": url,
        "width": 320,
        "height": 240,
        "fps": 60
    });
    let request = web_page::scene_source_request(
        &described.to_string(),
        64,
        64,
        Some(&registry),
    )
    .expect("the described request is built");
    assert_eq!(request.width, 320);
    assert_eq!(request.height, 240);
    assert_eq!(request.fps, 60);

    // A scene description that names no document is refused.
    let error = web_page::scene_source_request("", 64, 64, Some(&registry))
        .expect_err("a nameless source is refused");
    assert!(error.contains("document"), "{error}");
    let error = web_page::scene_source_request("{not json", 64, 64, None)
        .expect_err("a broken description is refused");
    assert!(error.contains("JSON"), "{error}");
}

#[test]
fn invalid_requests_are_refused() {
    // No document at all.
    let error = web_page::operation(&json!({"action": "render"}))
        .expect_err("a request without a url is refused");
    assert!(error.contains("url"), "{error}");

    // An empty document.
    let error = web_page::operation(&json!({"action": "render", "url": "  "}))
        .expect_err("an empty url is refused");
    assert!(error.contains("url"), "{error}");

    // A document that is not there.
    let error = web_page::operation(&json!({
        "action": "render",
        "url": "/nowhere/at/all.html",
        "width": 32,
        "height": 32
    }))
    .expect_err("a missing document is refused");
    assert!(error.contains("nowhere"), "{error}");

    // Geometry and rate outside their range.
    for (field, value) in [
        ("width", json!(0)),
        ("width", json!(u64::MAX)),
        ("height", json!(0)),
        ("fps", json!(0)),
        ("fps", json!(-1)),
        ("refresh_ms", json!(-1)),
    ] {
        let error = web_page::operation(&json!({
            "action": "render",
            "url": "data:text/html,<body></body>",
            field: value
        }))
        .expect_err(&format!("a {field} of {value} is refused"));
        assert!(error.contains(field), "{error}");
    }

    // A refresh count outside its range.
    let error = web_page::operation(&json!({
        "action": "render", "url": "data:text/html,<body></body>", "refreshes": 0
    }))
    .expect_err("a zero refresh count is refused");
    assert!(error.contains("refresh"), "{error}");

    // A request that is not an object at all.
    let error = web_page::operation(&json!("a bare string"))
        .expect_err("a non-object request is refused");
    assert!(error.contains("JSON object"), "{error}");

    // An action that is not text.
    let error = web_page::operation(&json!({"action": 7}))
        .expect_err("a numeric action is refused");
    assert!(error.contains("text"), "{error}");
}

// ---------------------------------------------------------------------------
// The settings registry carries the source's controls
// ---------------------------------------------------------------------------

#[test]
fn the_settings_registry_holds_validated_web_page_settings() {
    let registry = SettingsRegistry::new();

    // The operation is declared in the catalog.
    assert!(
        disc_library::settings_registry::OPERATIONS
            .iter()
            .any(|operation| operation.0 == "web_page"),
        "the operation catalog carries the web page source"
    );

    // Every control the source names is a real setting with a built-in
    // default and a reader.
    for (key, expected) in [
        ("web_page.width", SettingValue::Int(i128::from(DEFAULT_WIDTH as i64))),
        ("web_page.height", SettingValue::Int(i128::from(DEFAULT_HEIGHT as i64))),
        ("web_page.fps", SettingValue::Int(i128::from(DEFAULT_FPS as i64))),
        ("web_page.refresh_ms", SettingValue::Int(0)),
        ("web_page.transparent", SettingValue::Bool(true)),
    ] {
        let descriptor = registry
            .descriptor(key)
            .unwrap_or_else(|| panic!("{key} is a shipped setting"));
        assert!(descriptor.reader_count > 0, "{key} is read by somebody");
        let (value, origin) = registry
            .get_with_origin(key)
            .unwrap_or_else(|error| panic!("{key}: {error}"));
        assert_eq!(value, expected, "{key}");
        assert_eq!(origin, disc_library::settings_registry::Origin::BuiltInDefault);
    }
    assert!(registry.descriptor("web_page.url").is_some());
    assert!(registry.descriptor("web_page.css").is_some());

    // The text settings carry no invented ceiling.
    for key in ["web_page.url", "web_page.css"] {
        let descriptor = registry.descriptor(key).expect("the setting is shipped");
        assert!(
            !matches!(
                descriptor.upper_bound,
                disc_library::settings_registry::UpperBound::Artificial { .. }
            ),
            "{key} carries no invented ceiling"
        );
    }

    // A saved value is validated and reads back at its own origin.
    let mut registry = registry;
    registry
        .set_user("web_page.width", SettingValue::Int(1920))
        .expect("a valid width is saved");
    let (value, origin) = registry
        .get_with_origin("web_page.width")
        .expect("the saved width is read");
    assert_eq!(value, SettingValue::Int(1920));
    assert_eq!(origin, disc_library::settings_registry::Origin::UserOverride);

    // An invalid value is refused by the registry, not by the operation.
    let error = registry
        .set_user("web_page.width", SettingValue::Int(0))
        .expect_err("a zero width is refused");
    assert!(format!("{error}").contains("width"), "{error}");
    let error = registry
        .set_user("web_page.fps", SettingValue::Int(0))
        .expect_err("a zero frame rate is refused");
    assert!(format!("{error}").contains("fps"), "{error}");

    // The audit stays clean with the source's settings shipped.
    assert!(
        registry.audit().is_empty(),
        "the shipped inventory stays clean: {:?}",
        registry.audit()
    );
}

// ---------------------------------------------------------------------------
// The widget declaration carries the source's control
// ---------------------------------------------------------------------------

#[test]
fn the_widget_declaration_carries_the_web_page_control() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let text = std::fs::read_to_string(&path).expect("the widget declaration is read");
    let mut document: Value = serde_json::from_str(&text).expect("the declaration is JSON");

    let control = document["controls"]["web_page"]
        .as_object()
        .expect("the operations widget carries a web page control");
    assert_eq!(control["label"], "Web page source");
    let actions: Vec<&str> = control["actions"]
        .as_array()
        .expect("an action list")
        .iter()
        .map(|value| value.as_str().expect("an action name"))
        .collect();
    assert_eq!(actions, ["status", "negotiate", "migrate", "inspect", "render"]);
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .expect("a field list")
        .iter()
        .map(|value| value.as_str().expect("a field name"))
        .collect();
    for required in [
        "schema:text",
        "source_descriptor:text",
        "url:text",
        "width:uint",
        "height:uint",
        "fps:uint",
        "css:text",
        "refresh_ms:uint",
        "transparent:bool",
        "refreshes:uint",
        "output:path",
    ] {
        assert!(fields.contains(&required), "the control carries {required}");
    }

    // The digest covers the whole document with the digest key removed.
    let declared = document["content_digest"]
        .as_str()
        .expect("a declared digest")
        .to_string();
    let map = document.as_object_mut().expect("the document is an object");
    map.remove("content_digest");
    let compact = serde_json::to_string(&document).expect("the document is compacted");
    let digest = format!("sha256:{:x}", Sha256::digest(compact.as_bytes()));
    assert_eq!(declared, digest, "the declared digest covers the shipped document");
}

// ---------------------------------------------------------------------------
// The command line and the served surface draw the same page
// ---------------------------------------------------------------------------

fn binary() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_disc-library"))
}

fn run_cli(home: &Path, arguments: &[&str]) -> std::process::Output {
    Command::new(binary())
        .env("DISC_LIBRARY_DATA", home)
        .args(arguments)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("the command runs")
}

fn pick_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a port is chosen");
    let port = listener.local_addr().expect("the port is read").port();
    drop(listener);
    port
}

/// The running server: it prints its address once it is listening, and the
/// banner is the signal that the pairing key and the port are both ready.
struct Server {
    child: Child,
    port: u16,
    key: String,
}

impl Server {
    fn start(home: &Path, port: u16) -> Self {
        let mut child = Command::new(binary())
            .env("DISC_LIBRARY_DATA", home)
            .args(["--serve", &port.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("the server starts");
        let mut line = String::new();
        std::io::BufReader::new(child.stdout.take().expect("the banner pipe"))
            .read_line(&mut line)
            .expect("the server banner is read");
        assert!(line.contains("/mcp"), "unexpected serve banner: {line:?}");
        let key = std::fs::read_to_string(home.join("server.key"))
            .expect("the serve key is written")
            .trim()
            .to_owned();
        Self { child, port, key }
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
            .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))
            .expect("the server accepts a connection");
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .expect("the read timeout is set");
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len(),
            port = self.port,
            key = self.key,
        )
        .expect("the request is written");
        let mut response = String::new();
        stream.read_to_string(&mut response).expect("the response is read");
        let (_, json_body) = response
            .split_once("\r\n\r\n")
            .unwrap_or_else(|| panic!("the server sent no HTTP separator: {response}"));
        serde_json::from_str(json_body)
            .unwrap_or_else(|error| panic!("bad JSON-RPC reply {response}: {error}"))
    }

    fn tool_call(&self, tool: &str, input: Value) -> Value {
        let result = self
            .rpc("tools/call", json!({"name": tool, "arguments": {"input": input}}))
            .get("result")
            .cloned()
            .expect("a tool result");
        result
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_cli_draws_the_page_and_writes_its_pixmap() {
    let dir = scratch_dir("cli");
    let page = write_page(&dir);
    let home = dir.join("home");
    std::fs::create_dir_all(&home).expect("the home is created");
    let url = page.to_str().expect("the path is text");

    // The library draws the page first, so the command line has something to
    // agree with.
    let library_output = dir.join("library.ppm");
    let request = json!({
        "action": "render",
        "url": url,
        "width": 64,
        "height": 64,
        "transparent": false,
        "output": library_output.to_str().expect("the path is text")
    });
    let library = web_page::operation(&request).expect("the library renders");

    // The command line carries the same request through the same operation.
    let cli_output = dir.join("cli.ppm");
    let mut cli_request = request.clone();
    cli_request["output"] = json!(cli_output.to_str().expect("the path is text"));
    let run = run_cli(&home, &["--web-page", &cli_request.to_string()]);
    assert!(
        run.status.success(),
        "the command line renders: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let cli: Value =
        serde_json::from_slice(&run.stdout).expect("the command line answers with JSON");
    assert_eq!(cli["action"], "render");
    assert_eq!(cli["width"], 64);
    assert_eq!(cli["height"], 64);
    assert_eq!(cli["pixels"], 64 * 64 * 4);
    assert_eq!(cli["opaque_pixels"], 64 * 64);

    // The two reports agree on everything but the file each wrote.
    let mut compared = library.clone();
    compared["written"] = cli["written"].clone();
    assert_eq!(compared, cli, "the library and the command line agree");

    // The two pixmaps are the same picture, byte for byte.
    let library_pixmap = std::fs::read(&library_output).expect("the library pixmap");
    let cli_pixmap = std::fs::read(&cli_output).expect("the command line pixmap");
    assert_eq!(library_pixmap, cli_pixmap, "the two pixmaps agree");
    assert!(cli_pixmap.starts_with(b"P6\n64 64\n255\n"));

    // The action-and-body form carries the same request.
    let action_output = dir.join("action.ppm");
    let action_request = json!({
        "url": url,
        "width": 64,
        "height": 64,
        "transparent": false,
        "output": action_output.to_str().expect("the path is text")
    });
    let run = run_cli(
        &home,
        &[
            "--web-page",
            "render",
            &action_request.to_string(),
        ],
    );
    assert!(
        run.status.success(),
        "the action form renders: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let action: Value =
        serde_json::from_slice(&run.stdout).expect("the action form answers with JSON");
    assert_eq!(action["action"], "render");
    assert_eq!(action["width"], 64);
    let action_pixmap = std::fs::read(&action_output).expect("the action pixmap");
    assert_eq!(action_pixmap, cli_pixmap, "the action form draws the same page");

    // The status action needs no document.
    let run = run_cli(&home, &["--web-page", "{\"action\":\"status\"}"]);
    assert!(run.status.success());
    let status: Value =
        serde_json::from_slice(&run.stdout).expect("the status answers with JSON");
    assert_eq!(status["format"], DOCUMENT_FORMAT);
}

#[test]
fn the_cli_refuses_invalid_input_with_a_nonzero_exit() {
    let dir = scratch_dir("cli-invalid");
    let home = dir.join("home");
    std::fs::create_dir_all(&home).expect("the home is created");

    // A request without a document.
    let run = run_cli(&home, &["--web-page", "{\"action\":\"render\"}"]);
    assert_eq!(run.status.code(), Some(1), "a url-less request fails");
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(stderr.contains("url"), "{stderr}");

    // A field the operation does not carry.
    let run = run_cli(
        &home,
        &["--web-page", "{\"action\":\"render\",\"url\":\"x\",\"nonsense\":1}"],
    );
    assert_eq!(run.status.code(), Some(1), "an unknown field fails");
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(stderr.contains("nonsense"), "{stderr}");

    // An action the operation does not carry.
    let run = run_cli(
        &home,
        &["--web-page", "{\"action\":\"explode\",\"url\":\"x\"}"],
    );
    assert_eq!(run.status.code(), Some(1), "an unknown action fails");
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(stderr.contains("explode"), "{stderr}");

    // A document that is not there.
    let run = run_cli(
        &home,
        &["--web-page", "{\"action\":\"render\",\"url\":\"/nowhere/x.html\"}"],
    );
    assert_eq!(run.status.code(), Some(1), "a missing document fails");
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(stderr.contains("nowhere"), "{stderr}");
}

#[test]
fn the_served_surface_draws_the_same_page_as_the_cli() {
    let dir = scratch_dir("serve");
    let page = write_page(&dir);
    let home = dir.join("home");
    std::fs::create_dir_all(&home).expect("the home is created");
    // The settings file carries the MCP switch on its tenth line, exactly as
    // the saved settings of a running studio do.
    std::fs::write(
        home.join("settings"),
        "\n\n\n\n\n\n\n\n\ntrue\n",
    )
    .expect("the settings file is written");
    let url = page.to_str().expect("the path is text");

    let port = pick_port();
    let server = Server::start(&home, port);

    // The served surface lists the source as a tool.
    let listed = server.rpc("tools/list", json!({}));
    let tools = listed["result"]["tools"].as_array().expect("a tool list");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == "web_page")
        .expect("the web page source is a served tool");
    assert!(
        tool["description"]
            .as_str()
            .is_some_and(|text| !text.is_empty()),
        "the tool carries a description"
    );

    // The served surface draws the page and writes its pixmap.
    let rpc_output = dir.join("rpc.ppm");
    let request = json!({
        "action": "render",
        "url": url,
        "width": 64,
        "height": 64,
        "transparent": false,
        "output": rpc_output.to_str().expect("the path is text")
    });
    let result = server.tool_call("web_page", request.clone());
    assert_eq!(result["isError"], false, "{result}");
    let served = result["structuredContent"]
        .as_object()
        .expect("the tool answers with structured content");
    assert_eq!(served["action"], "render");
    assert_eq!(served["width"], 64);
    assert_eq!(served["height"], 64);
    assert_eq!(served["pixels"], 64 * 64 * 4);
    assert_eq!(served["opaque_pixels"], 64 * 64);

    // The status action is served the same way.
    let status = server.tool_call("web_page", json!({"action": "status"}));
    assert_eq!(status["isError"], false, "{status}");
    assert_eq!(status["structuredContent"]["format"], DOCUMENT_FORMAT);

    // An invalid request is refused over the wire, not faked.
    let broken = server.tool_call("web_page", json!({"action": "render"}));
    assert_eq!(broken["isError"], true, "{broken}");
    let text = broken["content"][0]["text"]
        .as_str()
        .expect("an error message");
    assert!(text.contains("url"), "{text}");

    // The served pixmap is the picture the command line drew.
    let cli_home = dir.join("cli-home");
    std::fs::create_dir_all(&cli_home).expect("the command line home is created");
    let cli_output = dir.join("cli.ppm");
    let mut cli_request = request.clone();
    cli_request["output"] = json!(cli_output.to_str().expect("the path is text"));
    let run = run_cli(&cli_home, &["--web-page", &cli_request.to_string()]);
    assert!(
        run.status.success(),
        "the command line renders: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let cli: Value =
        serde_json::from_slice(&run.stdout).expect("the command line answers with JSON");
    let mut served_compared = Value::Object(served.clone());
    served_compared["written"] = cli["written"].clone();
    assert_eq!(served_compared, cli, "the served and command line reports agree");
    let rpc_pixmap = std::fs::read(&rpc_output).expect("the served pixmap");
    let cli_pixmap = std::fs::read(&cli_output).expect("the command line pixmap");
    assert_eq!(rpc_pixmap, cli_pixmap, "the served and command line pixmaps agree");

    drop(server);
}
#[test]
fn exclusive_output_and_resource_isolation() {
    let dir = scratch_dir("publication");
    let page = write_page(&dir);
    let export = |path: &Path| web_page::operation(&json!({
        "action":"render","url":page,"width":8,"height":8,"output":path
    }));
    let target = dir.join("existing");
    std::fs::write(&target, b"original").unwrap();
    assert!(export(&target).is_err());
    std::fs::create_dir(dir.join("child")).unwrap();
    assert!(export(&dir.join("child/../new")).is_err());
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        symlink(&target, dir.join("link")).unwrap();
        symlink(&dir, dir.join("alias")).unwrap();
        assert!(export(&dir.join("link")).is_err());
        assert!(export(&dir.join("alias/child/new")).is_err());
    }
    assert_eq!(std::fs::read(target).unwrap(), b"original");
    let bmp = write_bmp(&dir);
    let url = format!("data:text/html,<body><img src='file://{}'></body>", bmp.display());
    let report = web_page::operation(&json!({"action":"inspect","url":url,"width":8,"height":8})).unwrap();
    assert_eq!(report["pictures"][0]["decoded"], false);
    export(&dir.join("safe.ppm")).unwrap();
}

#[test]
fn saved_large_page_settings_build_a_scene() {
    let mut registry = SettingsRegistry::new();
    for (name,n) in [("width",99999),("height",4321),("fps",999),("refresh_ms",86400001)] {
        registry.set_user(&format!("web_page.{name}"), SettingValue::Int(n)).unwrap();
    }
    let r = web_page::scene_source_request("page.html",1,1,Some(&registry)).unwrap();
    assert_eq!((r.width,r.height,r.fps,r.refresh_ms),(99999,4321,999,86400001));
}

#[test]
fn compressed_png_pixel_and_oversized_header() {
    let mut request = WebPageRequest {
        url: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==".into(),
        width: 1, height: 1, ..Default::default()
    };
    assert_eq!(web_page::render(&request).unwrap().bgra, [0, 0, 255, 255]);
    request.url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUn////9/////CAYAAAAUyQtmAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==".into();
    assert!(web_page::render(&request).is_err());
}

#[cfg(target_os = "linux")]
#[test]
fn tray_ioctl_rejects_a_regular_file_without_altering_it() {
    let path = write_page(&scratch_dir("tray"));
    let original = std::fs::read(&path).unwrap();
    assert!(disc_os_ffi::fs::eject_tray(&path).is_err());
    assert_eq!(std::fs::read(path).unwrap(), original);
}

#[test]
fn local_document_resources_are_isolated_to_document_directory() {
    let root = scratch_dir("local-doc-isolation");
    let doc_dir = root.join("site");
    let sub_dir = doc_dir.join("img");
    let outside_dir = root.join("outside");
    std::fs::create_dir_all(&sub_dir).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();

    let inside_bmp = write_bmp(&sub_dir);
    let outside_bmp = write_bmp(&outside_dir);
    std::fs::write(outside_dir.join("secret.css"), "html, body { background: #0000ff; }").unwrap();

    // 1. Subdirectory resource inside document directory decodes cleanly.
    let ok_page = doc_dir.join("ok.html");
    std::fs::write(
        &ok_page,
        "<!DOCTYPE html><html><body><img src=\"img/pixel.bmp\"></body></html>",
    )
    .unwrap();
    let ok_report = web_page::operation(&json!({
        "action": "inspect",
        "url": ok_page.to_str().unwrap(),
        "width": 32,
        "height": 32
    }))
    .unwrap();
    assert_eq!(ok_report["pictures"][0]["decoded"], true, "{ok_report}");

    // 2. Parent traversal, absolute path outside doc_dir, and file:// URL outside doc_dir are rejected.
    let escape_html = format!(
        concat!(
            "<!DOCTYPE html><html><head>",
            "<link rel=\"stylesheet\" href=\"../outside/secret.css\">",
            "</head><body>",
            "<img src=\"../outside/pixel.bmp\">",
            "<img src=\"{abs}\">",
            "<img src=\"file://{abs}\">",
            "<img src=\"file://{inside}\">",
            "</body></html>"
        ),
        abs = outside_bmp.display(),
        inside = inside_bmp.display(),
    );
    let escape_page = doc_dir.join("escape.html");
    std::fs::write(&escape_page, escape_html).unwrap();
    let report = web_page::operation(&json!({
        "action": "inspect",
        "url": escape_page.to_str().unwrap(),
        "width": 32,
        "height": 32
    }))
    .unwrap();
    let pictures = report["pictures"].as_array().unwrap();
    assert_eq!(pictures.len(), 4, "{pictures:?}");
    assert_eq!(pictures[0]["decoded"], false, "parent traversal must be blocked: {pictures:?}");
    assert_eq!(pictures[1]["decoded"], false, "absolute path outside doc dir must be blocked: {pictures:?}");
    assert_eq!(pictures[2]["decoded"], false, "file:// URL outside doc dir must be blocked: {pictures:?}");
    assert_eq!(pictures[3]["decoded"], true, "file:// URL inside doc dir must succeed: {pictures:?}");
    let warnings = report["warnings"].as_array().unwrap();
    assert!(
        warnings.iter().any(|w| w.as_str().is_some_and(|s| s.contains("secret.css") && s.contains("Blocked"))),
        "parent traversal stylesheet must be blocked: {warnings:?}"
    );

    // 3. Symlink escapes (both file symlink and directory symlink) are rejected.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        symlink(&outside_bmp, doc_dir.join("escape-file.bmp")).unwrap();
        symlink(&outside_dir, doc_dir.join("escape-dir")).unwrap();
        let sym_page = doc_dir.join("symlink.html");
        std::fs::write(
            &sym_page,
            "<!DOCTYPE html><html><body><img src=\"escape-file.bmp\"><img src=\"escape-dir/pixel.bmp\"></body></html>",
        )
        .unwrap();
        let sym_report = web_page::operation(&json!({
            "action": "inspect",
            "url": sym_page.to_str().unwrap(),
            "width": 32,
            "height": 32
        }))
        .unwrap();
        let sym_pics = sym_report["pictures"].as_array().unwrap();
        assert_eq!(sym_pics.len(), 2);
        assert_eq!(sym_pics[0]["decoded"], false, "file symlink escape must be blocked: {sym_pics:?}");
        assert_eq!(sym_pics[1]["decoded"], false, "dir symlink escape must be blocked: {sym_pics:?}");
    }
}

#[test]
fn resource_limits_are_configurable_across_settings_cli_rpc_and_yolo_uncapped() {
    let dir = scratch_dir("resource-limits");
    let page = write_page(&dir);
    let url = page.to_str().unwrap();

    // 1. Settings registry registers all four operational resource settings with no fixed upper caps.
    let mut registry = SettingsRegistry::new();
    for key in [
        "web_page.max_http_bytes",
        "web_page.fetch_timeout_ms",
        "web_page.max_input_bytes",
        "web_page.max_refreshes",
    ] {
        let desc = registry
            .descriptor(key)
            .unwrap_or_else(|| panic!("missing setting {key}"));
        assert!(desc.reader_count > 0, "{key} must be read");
        assert!(
            !matches!(
                desc.upper_bound,
                disc_library::settings_registry::UpperBound::Artificial { .. }
            ),
            "{key} must have no artificial cap"
        );
        registry
            .set_user(key, SettingValue::Int(10_000_000))
            .unwrap_or_else(|e| panic!("setting {key} to large value failed: {e}"));
    }
    assert!(registry.audit().is_empty(), "{:?}", registry.audit());

    // 2. Operations .dzv3 exposes all four resource limit controls.
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops_doc: Value =
        serde_json::from_str(&std::fs::read_to_string(&ops_path).unwrap()).unwrap();
    let fields: Vec<&str> = ops_doc["controls"]["web_page"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    for field in [
        "max_http_bytes:uint",
        "fetch_timeout_ms:uint",
        "max_input_bytes:uint",
        "max_refreshes:uint",
    ] {
        assert!(fields.contains(&field), "operations.dzv3 missing {field}");
    }

    // 3. Local input byte limit, data URL byte limit, and refresh work bound enforce in Standard mode.
    let home = dir.join("home");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(home.join("settings"), "\n\n\n\n\n\n\n\n\ntrue\n").unwrap();

    // Local file exceeding max_input_bytes is refused; raising max_input_bytes succeeds.
    let small_input_fail = run_cli(
        &home,
        &[
            "--web-page",
            &json!({
                "action": "render",
                "url": url,
                "width": 16,
                "height": 16,
                "max_input_bytes": 16
            })
            .to_string(),
        ],
    );
    assert_eq!(small_input_fail.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&small_input_fail.stderr).contains("input byte limit"),
        "{}",
        String::from_utf8_lossy(&small_input_fail.stderr)
    );

    // Base64 data URL exceeding max_input_bytes is refused before decoding unbounded data.
    let data_fail = run_cli(
        &home,
        &[
            "--web-page",
            &json!({
                "action": "render",
                "url": "data:text/html;base64,PGJvZHk+MTIzNDU2Nzg5MDEyMzQ1Njc4OTAxMjM0NTY3ODkwPC9ib2R5Pg==",
                "width": 16,
                "height": 16,
                "max_input_bytes": 8
            })
            .to_string(),
        ],
    );
    assert_eq!(data_fail.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&data_fail.stderr).contains("input byte limit"),
        "{}",
        String::from_utf8_lossy(&data_fail.stderr)
    );

    // Refresh count exceeding Standard default (16) is refused; raising max_refreshes succeeds.
    let refresh_fail = run_cli(
        &home,
        &[
            "--web-page",
            &json!({
                "action": "render",
                "url": url,
                "width": 8,
                "height": 8,
                "refreshes": 17
            })
            .to_string(),
        ],
    );
    assert_eq!(refresh_fail.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&refresh_fail.stderr).contains("refresh count"),
        "{}",
        String::from_utf8_lossy(&refresh_fail.stderr)
    );

    let refresh_raised = run_cli(
        &home,
        &[
            "--web-page",
            &json!({
                "action": "render",
                "url": url,
                "width": 8,
                "height": 8,
                "refreshes": 17,
                "max_refreshes": 20
            })
            .to_string(),
        ],
    );
    assert!(
        refresh_raised.status.success(),
        "{}",
        String::from_utf8_lossy(&refresh_raised.stderr)
    );

    // 4. Persisted studio.json settings + YOLO mode over --serve RPC/MCP lift all limits to uncapped.
    let port = pick_port();
    let server = Server::start(&home, port);

    let set_http = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "web_page.max_http_bytes", "value": "1048576"}}),
    );
    assert_eq!(set_http["result"]["isError"], false, "{set_http}");
    let set_timeout = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "web_page.fetch_timeout_ms", "value": "25000"}}),
    );
    assert_eq!(set_timeout["result"]["isError"], false, "{set_timeout}");
    let set_input = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "web_page.max_input_bytes", "value": "16"}}),
    );
    assert_eq!(set_input["result"]["isError"], false, "{set_input}");
    let set_refreshes = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "web_page.max_refreshes", "value": "2"}}),
    );
    assert_eq!(set_refreshes["result"]["isError"], false, "{set_refreshes}");

    // Standard mode reflects the persisted studio.json limits and enforces them.
    let std_status = server.tool_call("web_page", json!({"action": "status"}));
    assert_eq!(std_status["isError"], false, "{std_status}");
    assert_eq!(std_status["structuredContent"]["resource_mode"], "standard");
    assert_eq!(std_status["structuredContent"]["effective_limits"]["max_http_bytes"], 1048576);
    assert_eq!(std_status["structuredContent"]["effective_limits"]["fetch_timeout_ms"], 25000);
    assert_eq!(std_status["structuredContent"]["effective_limits"]["max_input_bytes"], 16);
    assert_eq!(std_status["structuredContent"]["effective_limits"]["max_refreshes"], 2);

    let blocked_in_std = server.tool_call(
        "web_page",
        json!({"action": "render", "url": url, "width": 8, "height": 8, "refreshes": 3}),
    );
    assert_eq!(blocked_in_std["isError"], true, "{blocked_in_std}");

    // Switch to YOLO mode: all four effective limits become null (uncapped) and the previously refused render succeeds!
    let yolo = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "memory_budget.mode", "value": "yolo"}}),
    );
    assert_eq!(yolo["result"]["isError"], false, "{yolo}");

    let yolo_status = server.tool_call("web_page", json!({"action": "status"}));
    assert_eq!(yolo_status["isError"], false, "{yolo_status}");
    assert_eq!(yolo_status["structuredContent"]["resource_mode"], "yolo");
    assert!(yolo_status["structuredContent"]["effective_limits"]["max_http_bytes"].is_null());
    assert!(yolo_status["structuredContent"]["effective_limits"]["fetch_timeout_ms"].is_null());
    assert!(yolo_status["structuredContent"]["effective_limits"]["max_input_bytes"].is_null());
    assert!(yolo_status["structuredContent"]["effective_limits"]["max_refreshes"].is_null());

    let allowed_in_yolo = server.tool_call(
        "web_page",
        json!({"action": "render", "url": url, "width": 8, "height": 8, "refreshes": 20}),
    );
    assert_eq!(allowed_in_yolo["isError"], false, "{allowed_in_yolo}");
    assert_eq!(allowed_in_yolo["structuredContent"]["refreshes"], 20);

    drop(server);
}

/// The shader, texture, and peer handshake limits must be reachable the same
/// way the other operational limits are: the settings registry, the command
/// line, the operations widget, and the status surface — and YOLO must lift
/// every one of them.
#[test]
fn shader_texture_and_peer_limits_are_configurable_across_settings_cli_rpc_and_yolo_uncapped() {
    let dir = scratch_dir("source-limits");
    let page = write_page(&dir);
    let url = page.to_str().unwrap();

    // 1. Settings registry registers every new operational limit with no fixed upper cap.
    let mut registry = SettingsRegistry::new();
    for key in [
        "web_page.max_shader_steps",
        "web_page.max_shader_parse_depth",
        "web_page.max_texture_dimension",
        "web_page.ice_probe_timeout_ms",
        "web_page.dtls_probe_timeout_ms",
    ] {
        let desc = registry
            .descriptor(key)
            .unwrap_or_else(|| panic!("missing setting {key}"));
        assert!(desc.reader_count > 0, "{key} must be read");
        assert!(
            !matches!(
                desc.upper_bound,
                disc_library::settings_registry::UpperBound::Artificial { .. }
            ),
            "{key} must have no artificial cap"
        );
        registry
            .set_user(key, SettingValue::Int(4_000_000))
            .unwrap_or_else(|e| panic!("setting {key} to large value failed: {e}"));
    }
    assert!(registry.audit().is_empty(), "{:?}", registry.audit());

    // 2. Operations .dzv3 exposes every new limit control.
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops_doc: Value =
        serde_json::from_str(&std::fs::read_to_string(&ops_path).unwrap()).unwrap();
    let fields: Vec<&str> = ops_doc["controls"]["web_page"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    for field in [
        "max_shader_steps:uint",
        "max_shader_parse_depth:uint",
        "max_texture_dimension:uint",
        "ice_probe_timeout_ms:uint",
        "dtls_probe_timeout_ms:uint",
    ] {
        assert!(fields.contains(&field), "operations.dzv3 missing {field}");
    }

    // 3. The command line accepts every new limit and enforces it.
    let home = dir.join("home");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(home.join("settings"), "\n\n\n\n\n\n\n\n\ntrue\n").unwrap();

    let capped = run_cli(
        &home,
        &[
            "--web-page",
            &json!({
                "action": "render",
                "url": url,
                "width": 16,
                "height": 16,
                "max_shader_parse_depth": 2
            })
            .to_string(),
        ],
    );
    assert!(
        capped.status.success(),
        "{}",
        String::from_utf8_lossy(&capped.stderr)
    );

    let raised = run_cli(
        &home,
        &[
            "--web-page",
            &json!({
                "action": "render",
                "url": url,
                "width": 16,
                "height": 16,
                "max_shader_steps": 200000,
                "max_shader_parse_depth": 256,
                "max_texture_dimension": 8192,
                "ice_probe_timeout_ms": 1500,
                "dtls_probe_timeout_ms": 9000
            })
            .to_string(),
        ],
    );
    assert!(
        raised.status.success(),
        "{}",
        String::from_utf8_lossy(&raised.stderr)
    );

    // 4. Persisted settings reach the status surface, and YOLO lifts them all.
    let port = pick_port();
    let server = Server::start(&home, port);

    for (key, value) in [
        ("web_page.max_shader_steps", 250000),
        ("web_page.max_shader_parse_depth", 128),
        ("web_page.max_texture_dimension", 2048),
        ("web_page.ice_probe_timeout_ms", 1200),
        ("web_page.dtls_probe_timeout_ms", 7500),
    ] {
        let set = server.rpc(
            "tools/call",
            json!({"name": "settings_set", "arguments": {"key": key, "value": value.to_string()}}),
        );
        assert_eq!(set["result"]["isError"], false, "{key}: {set}");
    }

    let std_status = server.tool_call("web_page", json!({"action": "status"}));
    assert_eq!(std_status["isError"], false, "{std_status}");
    assert_eq!(std_status["structuredContent"]["resource_mode"], "standard");
    let limits = &std_status["structuredContent"]["effective_limits"];
    assert_eq!(limits["max_shader_steps"], 250000);
    assert_eq!(limits["max_shader_parse_depth"], 128);
    assert_eq!(limits["max_texture_dimension"], 2048);
    assert_eq!(limits["ice_probe_timeout_ms"], 1200);
    assert_eq!(limits["dtls_probe_timeout_ms"], 7500);

    let yolo = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "memory_budget.mode", "value": "yolo"}}),
    );
    assert_eq!(yolo["result"]["isError"], false, "{yolo}");

    let yolo_status = server.tool_call("web_page", json!({"action": "status"}));
    assert_eq!(yolo_status["isError"], false, "{yolo_status}");
    assert_eq!(yolo_status["structuredContent"]["resource_mode"], "yolo");
    let yolo_limits = &yolo_status["structuredContent"]["effective_limits"];
    assert!(yolo_limits["max_shader_steps"].is_null());
    assert!(yolo_limits["max_shader_parse_depth"].is_null());
    assert!(yolo_limits["max_texture_dimension"].is_null());
    assert!(yolo_limits["ice_probe_timeout_ms"].is_null());
    assert!(yolo_limits["dtls_probe_timeout_ms"].is_null());

    drop(server);
}

// ---------------------------------------------------------------------------
// Real binary fixtures for JPEG, GIF, WebP (VP8L & VP8), SVG, and MP4 video
// ---------------------------------------------------------------------------

/// Build a valid baseline 8x8 solid-color YCbCr JPEG (SOI, DQT, SOF0, DHT, SOS, EOI).
fn baseline_jpeg_8x8(r: u8, g: u8, b: u8) -> Vec<u8> {
    let rf = f64::from(r);
    let gf = f64::from(g);
    let bf = f64::from(b);
    let y = (0.299 * rf + 0.587 * gf + 0.114 * bf - 128.0).clamp(-128.0, 127.0);
    let cb = (-0.168736 * rf - 0.331264 * gf + 0.5 * bf).clamp(-128.0, 127.0);
    let cr = (0.5 * rf - 0.418688 * gf - 0.081312 * bf).clamp(-128.0, 127.0);
    // Flat 8x8 block DCT DC coefficient = 8 * value; with Q[0] = 8 -> quantized DC = round(value).
    let dc_vals = [y.round() as i32, cb.round() as i32, cr.round() as i32];

    let mut out = vec![0xff, 0xd8]; // SOI
    // DQT table 0: all 8s
    out.extend_from_slice(&[0xff, 0xdb, 0x00, 0x43, 0x00]);
    out.extend_from_slice(&[8u8; 64]);
    // SOF0: 8-bit, 8x8, 3 components (4:4:4)
    out.extend_from_slice(&[
        0xff, 0xc0, 0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x08, 0x03,
        0x01, 0x11, 0x00,
        0x02, 0x11, 0x00,
        0x03, 0x11, 0x00,
    ]);
    // DHT DC table 0: symbols 0..=8 with fixed 4-bit codes
    out.extend_from_slice(&[0xff, 0xc4, 0x00, 0x1c, 0x00]);
    let mut dc_counts = [0u8; 16];
    dc_counts[3] = 9; // 9 symbols of length 4
    out.extend_from_slice(&dc_counts);
    out.extend_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8]);
    // DHT AC table 0: symbol 0 (EOB) with 1-bit code `0`
    out.extend_from_slice(&[0xff, 0xc4, 0x00, 0x14, 0x10]);
    let mut ac_counts = [0u8; 16];
    ac_counts[0] = 1;
    out.extend_from_slice(&ac_counts);
    out.push(0x00);
    // SOS
    out.extend_from_slice(&[
        0xff, 0xda, 0x00, 0x0c, 0x03,
        0x01, 0x00, 0x02, 0x00, 0x03, 0x00,
        0x00, 0x3f, 0x00,
    ]);
    // Bit-pack the 3 DC values + AC EOB
    let mut bit_buf = 0u32;
    let mut bit_len = 0u8;
    let mut push_bits = |val: u32, len: u8, dst: &mut Vec<u8>| {
        for shift in (0..len).rev() {
            bit_buf = (bit_buf << 1) | ((val >> shift) & 1);
            bit_len += 1;
            if bit_len == 8 {
                let byte = bit_buf as u8;
                dst.push(byte);
                if byte == 0xff {
                    dst.push(0x00);
                }
                bit_buf = 0;
                bit_len = 0;
            }
        }
    };
    for &dc in &dc_vals {
        let abs = dc.unsigned_abs();
        let cat = if abs == 0 { 0u8 } else { (32 - abs.leading_zeros()) as u8 };
        push_bits(u32::from(cat), 4, &mut out);
        if cat > 0 {
            let enc = if dc > 0 {
                dc as u32
            } else {
                (dc + (1 << cat) - 1) as u32
            };
            push_bits(enc, cat, &mut out);
        }
        // AC EOB = 1-bit `0`
        push_bits(0, 1, &mut out);
    }
    if bit_len > 0 {
        let pad = 8 - bit_len;
        let byte = ((bit_buf << pad) | ((1u32 << pad) - 1)) as u8;
        out.push(byte);
        if byte == 0xff {
            out.push(0x00);
        }
    }
    out.extend_from_slice(&[0xff, 0xd9]); // EOI
    out
}

/// Build a valid 2x2 GIF89a with transparency:
/// (0,0)=red, (1,0)=transparent, (0,1)=green, (1,1)=blue.
fn gif89a_2x2_transparent() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GIF89a");
    out.extend_from_slice(&2u16.to_le_bytes()); // width
    out.extend_from_slice(&2u16.to_le_bytes()); // height
    out.push(0x91); // GCT flag=1, color res=1, size=2^(1+1)=4 entries
    out.push(0); // bg
    out.push(0); // aspect
    // Global color table (4 entries): 0=red, 1=green, 2=blue, 3=transparent key
    out.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0]);
    // Graphic Control Extension: transparent index = 3
    out.extend_from_slice(&[0x21, 0xf9, 0x04, 0x01, 0x00, 0x00, 0x03, 0x00]);
    // Image Descriptor (0,0, 2x2)
    out.push(0x2c);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.push(0x00);
    // LZW min code size = 2 (clear=4, eoi=5, next_code starts at 6).
    // Codes 4, 0, 3, 1 are 3-bit; after emitting code 1, dictionary reaches 8 -> 4-bit codes for 2, 5.
    out.push(2);
    let codes: [(u32, u32); 6] = [(4, 3), (0, 3), (3, 3), (1, 3), (2, 4), (5, 4)];
    let mut acc = 0u32;
    let mut bits = 0u32;
    let mut lzw = Vec::new();
    for (c, width) in codes {
        acc |= c << bits;
        bits += width;
        while bits >= 8 {
            lzw.push((acc & 0xff) as u8);
            acc >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        lzw.push((acc & 0xff) as u8);
    }
    out.push(lzw.len() as u8);
    out.extend_from_slice(&lzw);
    out.push(0x00); // sub-block terminator
    out.push(0x3b); // trailer
    out
}

/// Build a valid RIFF WEBP VP8L lossless 2x2 image of a single RGBA color.
fn webp_vp8l_2x2_solid(r: u8, g: u8, b: u8, a: u8) -> Vec<u8> {
    let mut payload = vec![0x2fu8]; // VP8L signature
    let mut bits_val = 0u128;
    let mut bit_count = 0u32;
    let mut push = |v: u32, n: u32| {
        bits_val |= u128::from(v) << bit_count;
        bit_count += n;
    };
    push(1, 14); // width - 1 = 1 -> 2
    push(1, 14); // height - 1 = 1 -> 2
    push(u32::from(a < 255), 1); // alpha_is_used
    push(0, 3); // version = 0
    push(0, 1); // no transforms
    push(0, 1); // no color cache
    push(0, 1); // no meta prefix
    // 5 simple 1-symbol Huffman trees: green, red, blue, alpha, dist
    for sym in [u32::from(g), u32::from(r), u32::from(b), u32::from(a), 0u32] {
        push(1, 1); // simple
        push(0, 1); // 1 symbol
        push(1, 1); // 8-bit symbol
        push(sym, 8);
    }
    while bit_count > 0 {
        payload.push((bits_val & 0xff) as u8);
        bits_val >>= 8;
        bit_count = bit_count.saturating_sub(8);
    }
    let chunk_size = payload.len() as u32;
    let pad = payload.len() & 1;
    let riff_size = 4 + 8 + payload.len() + pad;
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(riff_size as u32).to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(b"VP8L");
    out.extend_from_slice(&chunk_size.to_le_bytes());
    out.extend_from_slice(&payload);
    if pad == 1 {
        out.push(0);
    }
    out
}

/// Build a valid RIFF WEBP VP8 lossy 16x16 image encoded live by the product's own VP8 encoder.
fn webp_vp8_16x16_solid_blue() -> Vec<u8> {
    let mut enc = disc_library::media_pipeline::vp8::Vp8Encoder::new(16, 16, 8, 4000);
    // BT.601 studio blue: Y=41, U=240, V=110
    let y = vec![41u8; 16 * 16];
    let u = vec![240u8; 8 * 8];
    let v = vec![110u8; 8 * 8];
    let vp8_frame = enc.encode_keyframe(&y, &u, &v);
    let pad = vp8_frame.len() & 1;
    let riff_size = 4 + 8 + vp8_frame.len() + pad;
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(riff_size as u32).to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(b"VP8 ");
    out.extend_from_slice(&(vp8_frame.len() as u32).to_le_bytes());
    out.extend_from_slice(&vp8_frame);
    if pad == 1 {
        out.push(0);
    }
    out
}

/// Build a real 32x32 green H.264 MP4 clip encoded live with our pure-Rust encoder & muxer.
fn write_green_h264_mp4(path: &Path) {
    use disc_library::media_pipeline::compute::ComputeTopology;
    use disc_library::media_pipeline::h264::RealH264Encoder;
    use disc_library::media_pipeline::mp4::Mp4Writer;
    use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};
    let width = 32usize;
    let height = 32usize;
    let mut enc = RealH264Encoder::new(width, height, 30, 4000);
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    // BT.709/601 bright green in YUV420: Y=173, U=42, V=26
    let y = vec![173u8; width * height];
    let u = vec![42u8; (width / 2) * (height / 2)];
    let v = vec![26u8; (width / 2) * (height / 2)];
    let (frame, _receipt) = enc.encode_yuv420p(&topo, &y, &u, &v, 0, true);
    let avcc = enc.avcc_record();
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        30,
        &MediaTags::default(),
        &[],
    )
    .expect("MP4 writer opens");
    writer.set_video_config(avcc);
    writer.write_video_sample(&frame.avcc_sample, true).expect("write video sample");
    writer.finish().expect("finish MP4");
}

#[test]
fn decodes_and_renders_jpeg_gif_webp_and_svg_pictures() {
    let dir = scratch_dir("image-formats");

    // 1. JPEG (baseline YCbCr orange-red)
    let jpg_path = dir.join("orange.jpg");
    std::fs::write(&jpg_path, baseline_jpeg_8x8(220, 60, 20)).unwrap();
    let jpg_page = web_page::render(&WebPageRequest {
        url: jpg_path.to_str().unwrap().into(),
        width: 16,
        height: 16,
        transparent: false,
        ..Default::default()
    })
    .expect("JPEG bare picture renders");
    assert_eq!(jpg_page.document.kind, "picture");
    let px = jpg_page.pixel(8, 8); // BGRA
    assert!(px[2] > 180 && px[1] < 100 && px[0] < 60 && px[3] == 255, "JPEG pixel={px:?}");

    // 2. GIF89a with transparency
    let gif_path = dir.join("badge.gif");
    std::fs::write(&gif_path, gif89a_2x2_transparent()).unwrap();
    let gif_page = web_page::render(&WebPageRequest {
        url: gif_path.to_str().unwrap().into(),
        width: 16,
        height: 16,
        transparent: true,
        ..Default::default()
    })
    .expect("GIF bare picture renders");
    assert_eq!(gif_page.pixel(2, 2), [0, 0, 255, 255]); // top-left red (BGRA)
    assert_eq!(gif_page.pixel(12, 2), [0, 0, 0, 0]); // top-right transparent
    assert_eq!(gif_page.pixel(2, 12), [0, 255, 0, 255]); // bottom-left green
    assert_eq!(gif_page.pixel(12, 12), [255, 0, 0, 255]); // bottom-right blue

    // 3. WebP VP8L lossless (semi-transparent purple)
    let webp_lossless = dir.join("lossless.webp");
    std::fs::write(&webp_lossless, webp_vp8l_2x2_solid(180, 40, 220, 255)).unwrap();
    let vp8l_page = web_page::render(&WebPageRequest {
        url: webp_lossless.to_str().unwrap().into(),
        width: 16,
        height: 16,
        transparent: false,
        ..Default::default()
    })
    .expect("WebP VP8L renders");
    assert_eq!(vp8l_page.pixel(8, 8), [220, 40, 180, 255]);

    // 4. WebP VP8 lossy (encoded live by our VP8 encoder!)
    let webp_lossy = dir.join("lossy.webp");
    std::fs::write(&webp_lossy, webp_vp8_16x16_solid_blue()).unwrap();
    let vp8_page = web_page::render(&WebPageRequest {
        url: webp_lossy.to_str().unwrap().into(),
        width: 16,
        height: 16,
        transparent: false,
        ..Default::default()
    })
    .expect("WebP VP8 renders");
    let vp8_px = vp8_page.pixel(8, 8);
    assert!(vp8_px[0] > 180 && vp8_px[2] < 80 && vp8_px[3] == 255, "VP8 blue pixel={vp8_px:?}");

    // 5. Standalone SVG picture + inline <svg> element inside HTML
    let svg_path = dir.join("vector.svg");
    std::fs::write(
        &svg_path,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">
            <rect x="0" y="0" width="32" height="32" fill="#0000ff"/>
            <circle cx="16" cy="16" r="10" fill="#ffff00"/>
        </svg>"##,
    )
    .unwrap();
    let svg_page = web_page::render(&WebPageRequest {
        url: svg_path.to_str().unwrap().into(),
        width: 32,
        height: 32,
        transparent: false,
        ..Default::default()
    })
    .expect("SVG bare picture renders");
    assert_eq!(svg_page.document.kind, "picture");
    assert_eq!(svg_page.pixel(2, 2), [255, 0, 0, 255]); // blue corner
    assert_eq!(svg_page.pixel(16, 16), [0, 255, 255, 255]); // yellow center circle

    // Combine all 5 formats + inline SVG in a single HTML page (fetched in parallel via shared scheduler!)
    let gallery = dir.join("gallery.html");
    std::fs::write(
        &gallery,
        r##"<!DOCTYPE html><html><body style="margin:0;background:#101010;display:flex;gap:0">
            <img src="orange.jpg" width="16" height="16">
            <img src="badge.gif" width="16" height="16">
            <img src="lossless.webp" width="16" height="16">
            <img src="lossy.webp" width="16" height="16">
            <img src="vector.svg" width="16" height="16">
            <svg width="16" height="16" viewBox="0 0 16 16"><rect x="0" y="0" width="16" height="16" fill="#00ff00"/></svg>
        </body></html>"##,
    )
    .unwrap();
    let rendered = web_page::render(&WebPageRequest {
        url: gallery.to_str().unwrap().into(),
        width: 96,
        height: 16,
        transparent: false,
        ..Default::default()
    })
    .expect("gallery HTML renders all image formats");
    assert_eq!(rendered.document.pictures.len(), 6);
    assert!(rendered.document.pictures.iter().all(|p| p.decoded));
    assert!(rendered.pixel(8, 8)[2] > 180); // orange JPEG at x=0..16
    assert_eq!(rendered.pixel(20, 4), [0, 0, 255, 255]); // red pixel in GIF at x=16..32
    assert_eq!(rendered.pixel(40, 8), [220, 40, 180, 255]); // purple VP8L at x=32..48
    assert!(rendered.pixel(56, 8)[0] > 180); // blue VP8 at x=48..64
    assert_eq!(rendered.pixel(72, 8), [0, 255, 255, 255]); // yellow circle in external SVG at x=64..80
    assert_eq!(rendered.pixel(88, 8), [0, 255, 0, 255]); // green inline SVG at x=80..96
}

#[test]
fn renders_table_flexbox_grid_positioned_and_float_layouts() {
    // 1. HTML Table with colspan + rowspan
    let table_html = concat!(
        "data:text/html,",
        "<html><body style='margin:0;background:#000000'>",
        "<table style='width:120px;border-collapse:collapse'>",
        "<tr><td colspan='2' style='height:30px;background:#ff0000'></td></tr>",
        "<tr><td style='width:60px;height:30px;background:#00ff00'></td>",
        "<td style='width:60px;height:30px;background:#0000ff'></td></tr>",
        "</table></body></html>"
    );
    let table_page = web_page::render(&WebPageRequest {
        url: table_html.into(),
        width: 120,
        height: 60,
        transparent: false,
        ..Default::default()
    })
    .expect("table renders");
    assert_eq!(table_page.pixel(60, 15), [0, 0, 255, 255]); // red spanning header
    assert_eq!(table_page.pixel(30, 45), [0, 255, 0, 255]); // green left cell
    assert_eq!(table_page.pixel(90, 45), [255, 0, 0, 255]); // blue right cell

    // 2. Flexbox with flex-grow 1 vs 2 and order
    let flex_html = concat!(
        "data:text/html,",
        "<html><body style='margin:0;background:#000000'>",
        "<div style='display:flex;width:120px;height:40px'>",
        "<div style='flex:2;order:2;background:#0000ff'></div>",
        "<div style='flex:1;order:1;background:#00ff00'></div>",
        "</div></body></html>"
    );
    let flex_page = web_page::render(&WebPageRequest {
        url: flex_html.into(),
        width: 120,
        height: 40,
        transparent: false,
        ..Default::default()
    })
    .expect("flexbox renders");
    // order:1 (green, flex:1) gets x=0..40; order:2 (blue, flex:2) gets x=40..120
    assert_eq!(flex_page.pixel(20, 20), [0, 255, 0, 255]);
    assert_eq!(flex_page.pixel(80, 20), [255, 0, 0, 255]);

    // 3. CSS Grid with fixed + fr tracks + gap + column span
    let grid_html = concat!(
        "data:text/html,",
        "<html><body style='margin:0;background:#000000'>",
        "<div style='display:grid;width:120px;grid-template-columns:40px 1fr;grid-template-rows:30px 30px;gap:0'>",
        "<div style='background:#ff0000'></div>",
        "<div style='background:#00ff00'></div>",
        "<div style='grid-column:1 / span 2;background:#0000ff'></div>",
        "</div></body></html>"
    );
    let grid_page = web_page::render(&WebPageRequest {
        url: grid_html.into(),
        width: 120,
        height: 60,
        transparent: false,
        ..Default::default()
    })
    .expect("grid renders");
    assert_eq!(grid_page.pixel(20, 15), [0, 0, 255, 255]); // red (0..40, 0..30)
    assert_eq!(grid_page.pixel(80, 15), [0, 255, 0, 255]); // green (40..120, 0..30)
    assert_eq!(grid_page.pixel(20, 45), [255, 0, 0, 255]); // blue span (0..120, 30..60)
    assert_eq!(grid_page.pixel(100, 45), [255, 0, 0, 255]);

    // 4. Positioned layout (absolute + fixed + z-index stacking)
    let pos_html = concat!(
        "data:text/html,",
        "<html><body style='margin:0;background:#000000;position:relative;width:100px;height:100px'>",
        "<div style='position:absolute;top:10px;left:10px;width:40px;height:40px;z-index:10;background:#00ff00'></div>",
        "<div style='position:absolute;top:10px;left:10px;width:40px;height:40px;z-index:1;background:#ff0000'></div>",
        "<div style='position:fixed;bottom:0;right:0;width:30px;height:30px;background:#0000ff'></div>",
        "</body></html>"
    );
    let pos_page = web_page::render(&WebPageRequest {
        url: pos_html.into(),
        width: 100,
        height: 100,
        transparent: false,
        ..Default::default()
    })
    .expect("positioned layout renders");
    // z-index:10 green box stays above later z-index:1 red box
    assert_eq!(pos_page.pixel(25, 25), [0, 255, 0, 255]);
    // fixed bottom-right blue box sits at (70..100, 70..100)
    assert_eq!(pos_page.pixel(85, 85), [255, 0, 0, 255]);

    // 5. Floats & Clear
    let float_html = concat!(
        "data:text/html,",
        "<html><body style='margin:0;background:#000000'>",
        "<div style='float:left;width:30px;height:30px;background:#ff0000'></div>",
        "<div style='float:right;width:30px;height:30px;background:#00ff00'></div>",
        "<div style='clear:both;width:100px;height:20px;background:#0000ff'></div>",
        "</body></html>"
    );
    let float_page = web_page::render(&WebPageRequest {
        url: float_html.into(),
        width: 100,
        height: 60,
        transparent: false,
        ..Default::default()
    })
    .expect("float + clear renders");
    assert_eq!(float_page.pixel(15, 15), [0, 0, 255, 255]); // red left float
    assert_eq!(float_page.pixel(85, 15), [0, 255, 0, 255]); // green right float
    assert_eq!(float_page.pixel(50, 40), [255, 0, 0, 255]); // blue cleared block below y=30
}

#[test]
fn renders_video_frames_audio_waveforms_and_modern_css_features() {
    let dir = scratch_dir("media-and-css");
    let mp4_path = dir.join("green.mp4");
    write_green_h264_mp4(&mp4_path);
    write_wav(&dir);
    write_bmp(&dir);
    std::fs::write(
        dir.join("imported.css"),
        ":root { --accent: #ff00ff; } .imported-box { background: var(--accent); }",
    )
    .unwrap();

    let page = dir.join("showcase.html");
    std::fs::write(
        &page,
        r##"<!DOCTYPE html><html><head><style>
            @import "imported.css";
            @font-face { font-family: "StudioSans"; src: local("sans-serif"); }
            @keyframes reveal { from { background: #111111; } to { background: #00ffff; } }
            html, body { margin: 0; background: #000000; }
            @supports (display: grid) {
                .supports-ok { background: #ffff00; }
            }
            @supports (nonexistent-feature: 1) {
                .supports-ok { background: #ff0000; }
            }
            .anim-box { width: 32px; height: 32px; animation: reveal 1s forwards; }
            .bg-box { width: 32px; height: 32px; background-image: url("pixel.bmp"); }
        </style></head>
        <body style="display:flex;flex-wrap:wrap">
            <video src="green.mp4" width="32" height="32"></video>
            <audio src="tone.wav" controls width="32" height="32"></audio>
            <div class="imported-box" style="width:32px;height:32px"></div>
            <div class="supports-ok" style="width:32px;height:32px"></div>
            <div class="anim-box"></div>
            <div class="bg-box"></div>
            <canvas width="32" height="32" style="background:#804020"></canvas>
            <iframe width="32" height="32" srcdoc="<html><body style='margin:0;background:#22aa44'></body></html>"></iframe>
        </body></html>"##,
    )
    .unwrap();

    let rendered = web_page::render(&WebPageRequest {
        url: page.to_str().unwrap().into(),
        width: 256,
        height: 32,
        transparent: false,
        ..Default::default()
    })
    .expect("showcase page renders");

    // 1. Real decoded H.264 MP4 green video frame at x=0..32
    let vid_px = rendered.pixel(16, 16);
    assert!(vid_px[1] > 180 && vid_px[2] < 80 && vid_px[0] < 80 && vid_px[3] == 255, "video frame px={vid_px:?}");
    // 2. Real audio waveform rendered at x=32..64 AND real audio carried to mixer
    let aud_px = rendered.pixel(48, 16);
    assert_ne!(aud_px, [0, 0, 0, 255], "audio controls must render waveform frame");
    assert!(rendered.audio.is_some(), "audio stream must still carry to studio mixer");
    // 3. @import + CSS custom property var(--accent) magenta at x=64..96
    assert_eq!(rendered.pixel(80, 16), [255, 0, 255, 255]);
    // 4. @supports (display: grid) yellow (not overridden by unsupported rule) at x=96..128
    assert_eq!(rendered.pixel(112, 16), [0, 255, 255, 255]);
    // 5. @keyframes + animation: forwards cyan at x=128..160
    assert_eq!(rendered.pixel(144, 16), [255, 255, 0, 255]);
    // 6. CSS background-image: url("pixel.bmp") at x=160..192 (top-left pixel is red)
    assert_eq!(
        rendered.pixel(164, 4),
        [0, 0, 255, 255],
        "pictures={:?} warnings={:?}",
        rendered.document.pictures,
        rendered.warnings
    );
    // 7. <canvas> styled box at x=192..224
    assert_eq!(rendered.pixel(208, 16), [0x20, 0x40, 0x80, 255]);
    // 8. <iframe srcdoc> embedded HTML subdocument at x=224..256
    assert_eq!(rendered.pixel(240, 16), [0x44, 0xaa, 0x22, 255]);
}

#[test]
fn shared_scheduler_max_workers_is_configurable_across_settings_cli_and_rpc() {
    let dir = scratch_dir("scheduler-settings");
    let page = write_page(&dir);
    let url = page.to_str().unwrap();

    // 1. SettingsRegistry exposes web_page.max_workers without artificial upper cap.
    let mut registry = SettingsRegistry::new();
    let desc = registry
        .descriptor("web_page.max_workers")
        .expect("web_page.max_workers registered");
    assert!(desc.reader_count > 0);
    assert!(!matches!(
        desc.upper_bound,
        disc_library::settings_registry::UpperBound::Artificial { .. }
    ));
    registry
        .set_user("web_page.max_workers", SettingValue::Int(24))
        .unwrap();
    assert!(registry.audit().is_empty());

    // 2. operations.dzv3 includes max_workers:uint.
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops_doc: Value =
        serde_json::from_str(&std::fs::read_to_string(&ops_path).unwrap()).unwrap();
    let fields: Vec<&str> = ops_doc["controls"]["web_page"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(fields.contains(&"max_workers:uint"));

    // 3. --serve RPC/MCP reports effective max_workers in Standard, Performance, and null (uncapped) in YOLO.
    let home = dir.join("home");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(home.join("settings"), "\n\n\n\n\n\n\n\n\ntrue\n").unwrap();
    let port = pick_port();
    let server = Server::start(&home, port);

    let set_w = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "web_page.max_workers", "value": "3"}}),
    );
    assert_eq!(set_w["result"]["isError"], false, "{set_w}");
    let std_status = server.tool_call("web_page", json!({"action": "status"}));
    assert_eq!(std_status["structuredContent"]["effective_limits"]["max_workers"], 3);
    assert!(std_status["structuredContent"]["scheduler"]["completed_jobs"].is_u64());

    let perf = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "memory_budget.mode", "value": "performance"}}),
    );
    assert_eq!(perf["result"]["isError"], false, "{perf}");
    let perf_render = server.tool_call(
        "web_page",
        json!({"action": "render", "url": url, "width": 16, "height": 16, "refreshes": 4}),
    );
    assert_eq!(perf_render["isError"], false, "{perf_render}");
    assert_eq!(perf_render["structuredContent"]["refreshes"], 4);

    let yolo = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "memory_budget.mode", "value": "yolo"}}),
    );
    assert_eq!(yolo["result"]["isError"], false, "{yolo}");
    let yolo_status = server.tool_call("web_page", json!({"action": "status"}));
    assert_eq!(
        yolo_status["structuredContent"]["effective_limits"]["max_workers"], 3,
        "an explicit worker count must stay in effect in YOLO mode: {yolo_status}"
    );
    let clear_w = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "web_page.max_workers", "value": "0"}}),
    );
    assert_eq!(clear_w["result"]["isError"], false, "{clear_w}");
    let yolo_auto = server.tool_call("web_page", json!({"action": "status"}));
    assert!(
        yolo_auto["structuredContent"]["effective_limits"]["max_workers"].is_null(),
        "YOLO mode without an explicit worker count must lift the max_workers cap: {yolo_auto}"
    );
    assert!(
        yolo_status["structuredContent"]["scheduler"]["completed_jobs"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "shared scheduler must record completed jobs: {yolo_status}"
    );

    drop(server);
}

#[test]
fn mcp_source_switch_web_page_requires_url_and_isolates_failure() {
    let dir = scratch_dir("mcp-source-switch-web-page");
    let page = write_page(&dir);
    let url = page.to_str().unwrap();

    let home = dir.join("home");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(home.join("settings"), "\n\n\n\n\n\n\n\n\ntrue\n").unwrap();
    let port = pick_port();
    let server = Server::start(&home, port);

    let switch = |args: Value| -> Value {
        server
            .rpc("tools/call", json!({"name": "source_switch", "arguments": args}))
            .get("result")
            .cloned()
            .expect("source_switch result")
    };

    // Seed a valid scene layer so we can verify scoped failure isolation.
    let seeded = switch(json!({"kind": "color", "id": "backdrop", "layer": "Backdrop"}));
    assert_eq!(seeded["isError"], false, "{seeded}");
    let baseline_layers = seeded["structuredContent"]["layers"]
        .as_array()
        .expect("layers array")
        .clone();
    assert_eq!(baseline_layers.len(), 1);

    // 1. Missing URL (no id, blank id, or bare "web_page" placeholder) with no
    //    saved web_page.url setting must return a scoped error.
    for bad_args in [
        json!({"kind": "web_page"}),
        json!({"kind": "web_page", "id": "   "}),
        json!({"kind": "web_page", "id": "web_page"}),
    ] {
        let failed = switch(bad_args.clone());
        assert_eq!(
            failed["isError"], true,
            "source_switch with {bad_args} must fail when no URL exists: {failed}"
        );
        let msg = failed["content"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .to_ascii_lowercase();
        assert!(
            msg.contains("url") || msg.contains("document") || msg.contains("path"),
            "expected URL/path error for {bad_args}, got: {failed}"
        );
    }
    let empty_id = switch(json!({"kind": "web_page", "id": ""}));
    assert_eq!(
        empty_id["isError"], true,
        "source_switch with empty id must fail: {empty_id}"
    );

    // 2. Unrelated operations and existing scene state remain unaffected.
    let status = server.tool_call("web_page", json!({"action": "status"}));
    assert_eq!(status["isError"], false, "{status}");

    // 3. Providing a valid URL succeeds and preserves the earlier layer.
    let added = switch(json!({"kind": "web_page", "id": url, "layer": "Overlay"}));
    assert_eq!(added["isError"], false, "{added}");
    let layers = added["structuredContent"]["layers"]
        .as_array()
        .expect("layers array");
    assert_eq!(layers.len(), 2, "{added}");
    assert_eq!(layers[0]["name"], "Backdrop");
    assert_eq!(layers[1]["name"], "Overlay");
    assert_eq!(layers[1]["kind"], "web_page");
    assert_eq!(layers[1]["source"], url);

    // 4. When web_page.url is configured in settings, omitting id uses that saved URL.
    let set_url = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "web_page.url", "value": url}}),
    );
    assert_eq!(set_url["result"]["isError"], false, "{set_url}");
    let fallback = switch(json!({"kind": "web_page", "layer": "DefaultOverlay"}));
    assert_eq!(fallback["isError"], false, "{fallback}");
    let layers_after = fallback["structuredContent"]["layers"]
        .as_array()
        .expect("layers array");
    assert_eq!(layers_after.len(), 3, "{fallback}");
    assert_eq!(layers_after[2]["name"], "DefaultOverlay");
    assert_eq!(layers_after[2]["kind"], "web_page");
    assert_eq!(layers_after[2]["source"], url);

    drop(server);
}

#[test]
fn javascript_updates_dom_styles_classes_and_renders_deterministically() {
    let dir = scratch_dir("js-dom-updates");
    let page = dir.join("script_driven.html");
    std::fs::write(
        &page,
        r##"<!DOCTYPE html><html><head><title>Placeholder Title</title><style>
            html, body { margin: 0; padding: 0; background: #ff0000; }
            .box { width: 32px; height: 32px; background: #ff0000; }
            .ready { background: #00ff00; }
            .banner { width: 32px; height: 32px; }
        </style></head>
        <body>
            <div id="status" class="box"></div>
            <div id="mount"></div>
            <noscript><div style="width:64px;height:64px;background:#ffffff"></div></noscript>
            <script>
                document.title = "Live Scoreboard";
                const status = document.getElementById("status");
                status.classList.add("ready");

                // Dynamically create a styled element and inject a <style> rule
                const styleTag = document.createElement("style");
                styleTag.textContent = ".injected-blue { background: #0000ff; }";
                document.head.appendChild(styleTag);

                const mount = document.querySelector("#mount");
                const card = document.createElement("div");
                card.className = "banner injected-blue";
                card.dataset.team = "home";
                mount.appendChild(card);

                // Deterministic Math.random + Date.now + JSON round-trip
                const r1 = Math.random();
                const payload = JSON.parse('{"accent":"#ffff00"}');
                const badge = document.createElement("div");
                badge.style.width = "32px";
                badge.style.height = "32px";
                badge.style.backgroundColor = payload.accent;
                badge.setAttribute("data-rand", r1.toFixed(6));
                document.body.appendChild(badge);
                console.log("rendered", card.dataset.team, r1.toFixed(6));
            </script>
        </body></html>"##,
    )
    .unwrap();
    let url = page.to_str().unwrap();

    // 1. Default render executes JavaScript and draws the script-mutated DOM.
    let req = WebPageRequest {
        url: url.into(),
        width: 64,
        height: 96,
        transparent: false,
        ..Default::default()
    };
    let rendered = web_page::render(&req).expect("script-driven page renders");
    assert_eq!(rendered.document.title, "Live Scoreboard");
    assert_eq!(rendered.document.scripts, 1);
    assert_eq!(rendered.document.scripts_executed, 1);
    assert!(
        rendered.document.script_errors.is_empty(),
        "unexpected script errors: {:?}",
        rendered.document.script_errors
    );
    assert_eq!(rendered.document.console_logs.len(), 1);
    // y=0..32: #status gained .ready -> green (BGRA: 0, 255, 0, 255)
    assert_eq!(rendered.pixel(16, 16), [0, 255, 0, 255]);
    // y=32..64: dynamically created card styled by dynamically injected <style> -> blue (255, 0, 0, 255)
    assert_eq!(rendered.pixel(16, 48), [255, 0, 0, 255]);
    // y=64..96: dynamically created badge styled via element.style.backgroundColor -> yellow (0, 255, 255, 255)
    assert_eq!(rendered.pixel(16, 80), [0, 255, 255, 255]);
    // x=48: untouched body canvas stays red (0, 0, 255, 255) (proving <noscript> did not render!)
    assert_eq!(rendered.pixel(48, 16), [0, 0, 255, 255]);

    // 2. Deterministic output: repeated render produces byte-for-byte identical pixels & logs.
    let rendered_again = web_page::render(&req).expect("second render succeeds");
    assert_eq!(rendered.bgra, rendered_again.bgra);
    assert_eq!(rendered.document.console_logs, rendered_again.document.console_logs);

    // 3. Disabling javascript preserves static rendering cleanly.
    let static_req = WebPageRequest {
        javascript: false,
        ..req
    };
    let static_page = web_page::render(&static_req).expect("static-only render succeeds");
    assert_eq!(static_page.document.title, "Placeholder Title");
    assert_eq!(static_page.document.scripts, 1);
    assert_eq!(static_page.document.scripts_executed, 0);
    // #status stayed red without JS
    assert_eq!(static_page.pixel(16, 16), [0, 0, 255, 255]);
    assert!(
        static_page
            .warnings
            .iter()
            .any(|w| w.contains("javascript execution is disabled")),
        "{:?}",
        static_page.warnings
    );
}

#[test]
fn javascript_external_scripts_fetch_and_local_directory_isolation() {
    let root = scratch_dir("js-external-isolation");
    let site = root.join("site");
    let outside = root.join("outside");
    std::fs::create_dir_all(&site).unwrap();
    std::fs::create_dir_all(&outside).unwrap();

    std::fs::write(
        site.join("config.json"),
        r##"{"bg":"#00cc88","label":"ON AIR"}"##,
    )
    .unwrap();
    std::fs::write(
        site.join("app.js"),
        r##"
        document.addEventListener("DOMContentLoaded", () => {
            fetch("config.json")
                .then(r => r.json())
                .then(cfg => {
                    const el = document.getElementById("panel");
                    el.style.backgroundColor = cfg.bg;
                    el.textContent = cfg.label;
                });
        });
        "##,
    )
    .unwrap();
    std::fs::write(
        outside.join("escape.js"),
        "document.body.style.backgroundColor = '#ff00ff';",
    )
    .unwrap();
    std::fs::write(outside.join("secret.json"), r#"{"secret":true}"#).unwrap();

    let page = site.join("overlay.html");
    std::fs::write(
        &page,
        r##"<!DOCTYPE html><html><head>
            <style>html, body { margin: 0; background: #101010; } #panel { width: 48px; height: 48px; background: #ff0000; }</style>
            <script src="app.js" defer></script>
            <script src="../outside/escape.js"></script>
        </head><body>
            <div id="panel"></div>
            <script>
                fetch("../outside/secret.json").catch(() => {});
            </script>
        </body></html>"##,
    )
    .unwrap();

    let rendered = web_page::render(&WebPageRequest {
        url: page.to_str().unwrap().into(),
        width: 64,
        height: 64,
        transparent: false,
        ..Default::default()
    })
    .expect("external script + fetch page renders");

    // In-directory app.js + config.json ran and turned #panel to #00cc88 (BGRA: 0x88, 0xcc, 0x00, 0xff)
    assert_eq!(rendered.pixel(24, 24), [0x88, 0xcc, 0x00, 0xff]);
    // Outside escape.js was blocked so body stayed #101010 (not #ff00ff)
    assert_eq!(rendered.pixel(58, 58), [0x10, 0x10, 0x10, 0xff]);
    assert!(
        rendered
            .document
            .script_errors
            .iter()
            .any(|e| e.contains("escape.js") && e.contains("Blocked")),
        "outside script must be blocked: {:?}",
        rendered.document.script_errors
    );
    assert!(
        rendered
            .warnings
            .iter()
            .any(|w| w.contains("secret.json") && w.contains("Blocked")),
        "outside fetch must be blocked: {:?}",
        rendered.warnings
    );
}

#[test]
fn javascript_canvas_2d_and_deterministic_timers_render_dynamic_graphics() {
    let dir = scratch_dir("js-canvas-timers");
    let page = dir.join("animated.html");
    std::fs::write(
        &page,
        r##"<!DOCTYPE html><html><body style="margin:0;background:#000000">
            <canvas id="c" width="64" height="64"></canvas>
            <div id="phase" style="width:64px;height:32px;background:#ff0000"></div>
            <script>
                const canvas = document.getElementById("c");
                const ctx = canvas.getContext("2d");
                ctx.fillStyle = "#0000ff";
                ctx.fillRect(0, 0, 64, 64);
                ctx.fillStyle = "#00ff00";
                ctx.fillRect(16, 16, 32, 32);

                const phase = document.getElementById("phase");
                setTimeout(() => {
                    phase.style.backgroundColor = "#ffff00";
                }, 0);
                setTimeout(() => {
                    phase.style.backgroundColor = "#00ffff";
                    ctx.fillStyle = "#ff00ff";
                    ctx.fillRect(0, 0, 16, 16);
                }, 250);
            </script>
        </body></html>"##,
    )
    .unwrap();
    let url = page.to_str().unwrap();

    // At js_time_advance_ms = 0: canvas has blue background + green inner square; 0ms timeout turned #phase yellow.
    let t0 = web_page::render(&WebPageRequest {
        url: url.into(),
        width: 64,
        height: 96,
        transparent: false,
        js_time_advance_ms: 0,
        ..Default::default()
    })
    .expect("t=0 render succeeds");
    assert_eq!(t0.pixel(4, 4), [255, 0, 0, 255]); // blue canvas corner
    assert_eq!(t0.pixel(32, 32), [0, 255, 0, 255]); // green canvas center
    assert_eq!(t0.pixel(32, 80), [0, 255, 255, 255]); // yellow #phase from 0ms timer

    // At js_time_advance_ms = 300: 250ms timeout fires, turning corner magenta and #phase cyan.
    let t300 = web_page::render(&WebPageRequest {
        url: url.into(),
        width: 64,
        height: 96,
        transparent: false,
        js_time_advance_ms: 300,
        ..Default::default()
    })
    .expect("t=300 render succeeds");
    assert_eq!(t300.pixel(4, 4), [255, 0, 255, 255]); // magenta top-left rect painted at 250ms
    assert_eq!(t300.pixel(32, 80), [255, 255, 0, 255]); // cyan #phase at 250ms
}

#[test]
fn javascript_controls_are_wired_across_settings_cli_rpc_and_yolo_uncapped() {
    let dir = scratch_dir("js-e2e-wiring");
    let page = dir.join("dynamic.html");
    std::fs::write(
        &page,
        r##"<!DOCTYPE html><html><body style="margin:0;background:#ff0000">
            <div id="tile" style="width:32px;height:32px;background:#ff0000"></div>
            <script>
                document.getElementById("tile").style.backgroundColor = "#00ff00";
            </script>
        </body></html>"##,
    )
    .unwrap();
    let loop_page = dir.join("runaway.html");
    std::fs::write(
        &loop_page,
        r##"<!DOCTYPE html><html><body style="margin:0;background:#0000ff">
            <script>let n = 0; while (true) { n++; }</script>
        </body></html>"##,
    )
    .unwrap();
    let url = page.to_str().unwrap();
    let loop_url = loop_page.to_str().unwrap();

    // 1. Settings registry registers all JavaScript controls without artificial caps.
    let mut registry = SettingsRegistry::new();
    let js_desc = registry
        .descriptor("web_page.javascript")
        .expect("web_page.javascript registered");
    assert!(js_desc.reader_count > 0);
    for key in [
        "web_page.max_js_ops",
        "web_page.js_timeout_ms",
        "web_page.js_time_advance_ms",
        "web_page.max_js_string_bytes",
        "web_page.max_js_iterable_items",
    ] {
        let desc = registry
            .descriptor(key)
            .unwrap_or_else(|| panic!("missing setting {key}"));
        assert!(desc.reader_count > 0);
        assert!(!matches!(
            desc.upper_bound,
            disc_library::settings_registry::UpperBound::Artificial { .. }
        ));
        registry
            .set_user(key, SettingValue::Int(5_000_000))
            .unwrap();
    }
    assert!(registry.audit().is_empty(), "{:?}", registry.audit());

    // 2. operations.dzv3 exposes all JavaScript fields.
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops_doc: Value =
        serde_json::from_str(&std::fs::read_to_string(&ops_path).unwrap()).unwrap();
    let fields: Vec<&str> = ops_doc["controls"]["web_page"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    for field in [
        "javascript:bool",
        "max_js_ops:uint",
        "js_timeout_ms:uint",
        "js_time_advance_ms:uint",
        "max_js_string_bytes:uint",
        "max_js_iterable_items:uint",
    ] {
        assert!(fields.contains(&field), "operations.dzv3 missing {field}");
    }

    // 3. CLI and --serve RPC/MCP draw identical PPM pixmaps for the script-driven page,
    //    respect max_js_ops on runaway scripts without crashing, and lift caps in YOLO mode.
    let home = dir.join("home");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(home.join("settings"), "\n\n\n\n\n\n\n\n\ntrue\n").unwrap();

    let cli_ppm = dir.join("cli-js.ppm");
    let cli_run = run_cli(
        &home,
        &[
            "--web-page",
            &json!({
                "action": "render",
                "url": url,
                "width": 32,
                "height": 32,
                "transparent": false,
                "output": cli_ppm.to_str().unwrap()
            })
            .to_string(),
        ],
    );
    assert!(
        cli_run.status.success(),
        "{}",
        String::from_utf8_lossy(&cli_run.stderr)
    );
    let cli_json: Value = serde_json::from_slice(&cli_run.stdout).unwrap();
    assert_eq!(cli_json["scripts"], 1);
    assert_eq!(cli_json["scripts_executed"], 1);
    let cli_bytes = std::fs::read(&cli_ppm).unwrap();
    // Pixel (16, 16) in P6 RGB must be green [0, 255, 0]
    let p6_body = &cli_bytes[13..];
    let off = (16 * 32 + 16) * 3;
    assert_eq!(&p6_body[off..off + 3], &[0, 255, 0]);

    // Runaway script terminates cleanly under small max_js_ops and keeps static blue background.
    let loop_run = run_cli(
        &home,
        &[
            "--web-page",
            &json!({
                "action": "inspect",
                "url": loop_url,
                "width": 16,
                "height": 16,
                "max_js_ops": 500
            })
            .to_string(),
        ],
    );
    assert!(
        loop_run.status.success(),
        "{}",
        String::from_utf8_lossy(&loop_run.stderr)
    );
    let loop_json: Value = serde_json::from_slice(&loop_run.stdout).unwrap();
    assert!(
        loop_json["script_errors"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|e| e.as_str().is_some_and(|s| s.contains("operation limit")))),
        "expected operation limit error: {loop_json}"
    );

    // Served RPC/MCP agrees byte-for-byte with CLI and lifts JS limits in YOLO mode.
    let port = pick_port();
    let server = Server::start(&home, port);
    let rpc_ppm = dir.join("rpc-js.ppm");
    let rpc_res = server.tool_call(
        "web_page",
        json!({
            "action": "render",
            "url": url,
            "width": 32,
            "height": 32,
            "transparent": false,
            "output": rpc_ppm.to_str().unwrap()
        }),
    );
    assert_eq!(rpc_res["isError"], false, "{rpc_res}");
    assert_eq!(rpc_res["structuredContent"]["scripts_executed"], 1);
    assert_eq!(std::fs::read(&rpc_ppm).unwrap(), cli_bytes);

    let set_ops = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "web_page.max_js_ops", "value": "12345"}}),
    );
    assert_eq!(set_ops["result"]["isError"], false, "{set_ops}");
    let std_status = server.tool_call("web_page", json!({"action": "status"}));
    assert_eq!(std_status["structuredContent"]["effective_limits"]["max_js_ops"], 12345);

    let yolo = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "memory_budget.mode", "value": "yolo"}}),
    );
    assert_eq!(yolo["result"]["isError"], false, "{yolo}");
    let yolo_status = server.tool_call("web_page", json!({"action": "status"}));
    assert!(yolo_status["structuredContent"]["effective_limits"]["max_js_ops"].is_null());
    assert!(yolo_status["structuredContent"]["effective_limits"]["js_timeout_ms"].is_null());
    assert!(yolo_status["structuredContent"]["effective_limits"]["max_js_string_bytes"].is_null());
    assert!(yolo_status["structuredContent"]["effective_limits"]["max_js_iterable_items"].is_null());

    drop(server);
}

#[test]
fn js_string_repeat_and_iterable_limits_are_configurable_uncapped_in_yolo_and_never_silently_truncate()
{
    let dir = scratch_dir("js-string-iterable-limits");
    let home = dir.join("home");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(home.join("settings"), "\n\n\n\n\n\n\n\n\ntrue\n").unwrap();

    let repeat_page = dir.join("repeat_100001.html");
    std::fs::write(
        &repeat_page,
        r#"<!DOCTYPE html><html><head><title>init</title></head><body><script>document.title = "x".repeat(100001).length.toString();</script></body></html>"#,
    )
    .unwrap();
    let iterable_page = dir.join("iterable_100001.html");
    std::fs::write(
        &iterable_page,
        r#"<!DOCTYPE html><html><head><title>init</title></head><body><script>document.title = Array.from({ length: 100001 }).length.toString();</script></body></html>"#,
    )
    .unwrap();
    let catch_page = dir.join("catch_range_error.html");
    std::fs::write(
        &catch_page,
        r#"<!DOCTYPE html><html><head><title>init</title></head><body><script>try { "x".repeat(100001); document.title = "ok"; } catch (e) { document.title = e.name + ":" + e.message; }</script></body></html>"#,
    )
    .unwrap();
    let yolo_large_page = dir.join("yolo_large.html");
    std::fs::write(
        &yolo_large_page,
        r#"<!DOCTYPE html><html><head><title>init</title></head><body><script>document.title = "x".repeat(200000).length + "," + Array.from({ length: 200000 }).length;</script></body></html>"#,
    )
    .unwrap();
    let huge_repeat_page = dir.join("huge_repeat.html");
    std::fs::write(
        &huge_repeat_page,
        r#"<!DOCTYPE html><html><head><title>init</title></head><body><script>document.title = "x".repeat(1e15).length.toString();</script></body></html>"#,
    )
    .unwrap();
    let huge_iterable_page = dir.join("huge_iterable.html");
    std::fs::write(
        &huge_iterable_page,
        r#"<!DOCTYPE html><html><head><title>init</title></head><body><script>document.title = Array.from({ length: 1e15 }).length.toString();</script></body></html>"#,
    )
    .unwrap();

    // 1. Standard defaults allow 100,001 without silent truncation to 100,000.
    for page in [&repeat_page, &iterable_page] {
        let out = run_cli(
            &home,
            &[
                "--web-page",
                &json!({
                    "action": "inspect",
                    "url": page.to_str().unwrap(),
                })
                .to_string(),
            ],
        );
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let body: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(body["title"], "100001", "unexpected output for {page:?}: {body}");
        assert_eq!(body["script_errors"], json!([]), "{body}");
    }

    // 2. Runtime-configured CLI limits return a scoped RangeError instead of silently truncating.
    let capped_repeat = run_cli(
        &home,
        &[
            "--web-page",
            &json!({
                "action": "inspect",
                "url": repeat_page.to_str().unwrap(),
                "max_js_string_bytes": 100_000,
            })
            .to_string(),
        ],
    );
    assert!(
        capped_repeat.status.success(),
        "{}",
        String::from_utf8_lossy(&capped_repeat.stderr)
    );
    let capped_repeat_json: Value = serde_json::from_slice(&capped_repeat.stdout).unwrap();
    assert_eq!(
        capped_repeat_json["title"], "init",
        "must not silently truncate repeat output: {capped_repeat_json}"
    );
    assert!(
        capped_repeat_json["script_errors"].as_array().is_some_and(|arr| {
            arr.iter().any(|e| {
                e.as_str()
                    .is_some_and(|s| s.contains("RangeError") && s.contains("max_js_string_bytes"))
            })
        }),
        "expected scoped RangeError for repeat: {capped_repeat_json}"
    );

    let capped_iterable = run_cli(
        &home,
        &[
            "--web-page",
            &json!({
                "action": "inspect",
                "url": iterable_page.to_str().unwrap(),
                "max_js_iterable_items": 100_000,
            })
            .to_string(),
        ],
    );
    assert!(
        capped_iterable.status.success(),
        "{}",
        String::from_utf8_lossy(&capped_iterable.stderr)
    );
    let capped_iterable_json: Value = serde_json::from_slice(&capped_iterable.stdout).unwrap();
    assert_eq!(
        capped_iterable_json["title"], "init",
        "must not silently truncate iterable output: {capped_iterable_json}"
    );
    assert!(
        capped_iterable_json["script_errors"].as_array().is_some_and(|arr| {
            arr.iter().any(|e| {
                e.as_str()
                    .is_some_and(|s| s.contains("RangeError") && s.contains("max_js_iterable_items"))
            })
        }),
        "expected scoped RangeError for iterable: {capped_iterable_json}"
    );

    // 3. Script try/catch observes a real RangeError when capped.
    let caught = run_cli(
        &home,
        &[
            "--web-page",
            &json!({
                "action": "inspect",
                "url": catch_page.to_str().unwrap(),
                "max_js_string_bytes": 100_000,
            })
            .to_string(),
        ],
    );
    assert!(caught.status.success(), "{}", String::from_utf8_lossy(&caught.stderr));
    let caught_json: Value = serde_json::from_slice(&caught.stdout).unwrap();
    assert!(
        caught_json["title"]
            .as_str()
            .is_some_and(|t| t.starts_with("RangeError:") && t.contains("max_js_string_bytes")),
        "expected caught RangeError title: {caught_json}"
    );
    assert_eq!(caught_json["script_errors"], json!([]));

    // 4. RPC/MCP settings configure both limits in Standard mode, lift them in YOLO mode,
    //    and return scoped memory errors without crashing or poisoning subsequent calls.
    let port = pick_port();
    let server = Server::start(&home, port);

    for (key, val) in [
        ("web_page.max_js_string_bytes", "50000"),
        ("web_page.max_js_iterable_items", "50000"),
    ] {
        let res = server.rpc(
            "tools/call",
            json!({"name": "settings_set", "arguments": {"key": key, "value": val}}),
        );
        assert_eq!(res["result"]["isError"], false, "{res}");
    }

    let std_status = server.tool_call("web_page", json!({"action": "status"}));
    assert_eq!(
        std_status["structuredContent"]["effective_limits"]["max_js_string_bytes"],
        50_000
    );
    assert_eq!(
        std_status["structuredContent"]["effective_limits"]["max_js_iterable_items"],
        50_000
    );

    let std_repeat = server.tool_call(
        "web_page",
        json!({"action": "inspect", "url": repeat_page.to_str().unwrap()}),
    );
    assert_eq!(std_repeat["isError"], false, "{std_repeat}");
    assert_eq!(std_repeat["structuredContent"]["title"], "init");
    assert!(
        std_repeat["structuredContent"]["script_errors"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|e| {
                e.as_str()
                    .is_some_and(|s| s.contains("RangeError") && s.contains("max_js_string_bytes"))
            })),
        "{std_repeat}"
    );

    let std_iter = server.tool_call(
        "web_page",
        json!({"action": "inspect", "url": iterable_page.to_str().unwrap()}),
    );
    assert_eq!(std_iter["isError"], false, "{std_iter}");
    assert_eq!(std_iter["structuredContent"]["title"], "init");
    assert!(
        std_iter["structuredContent"]["script_errors"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|e| {
                e.as_str()
                    .is_some_and(|s| s.contains("RangeError") && s.contains("max_js_iterable_items"))
            })),
        "{std_iter}"
    );

    // Switch to YOLO mode: both configured caps lift to uncapped (null).
    let yolo = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "memory_budget.mode", "value": "yolo"}}),
    );
    assert_eq!(yolo["result"]["isError"], false, "{yolo}");

    let yolo_status = server.tool_call("web_page", json!({"action": "status"}));
    assert!(yolo_status["structuredContent"]["effective_limits"]["max_js_string_bytes"].is_null());
    assert!(yolo_status["structuredContent"]["effective_limits"]["max_js_iterable_items"].is_null());

    // Outputs exceeding both the old 100,000 clamp and the saved 50,000 Standard settings succeed in YOLO.
    let yolo_ok = server.tool_call(
        "web_page",
        json!({"action": "inspect", "url": yolo_large_page.to_str().unwrap()}),
    );
    assert_eq!(yolo_ok["isError"], false, "{yolo_ok}");
    assert_eq!(yolo_ok["structuredContent"]["title"], "200000,200000");
    assert_eq!(yolo_ok["structuredContent"]["script_errors"], json!([]));

    // Impossibly large requests in YOLO fail with a scoped memory RangeError (never truncating or crashing).
    for huge_page in [&huge_repeat_page, &huge_iterable_page] {
        let huge_res = server.tool_call(
            "web_page",
            json!({"action": "inspect", "url": huge_page.to_str().unwrap()}),
        );
        assert_eq!(huge_res["isError"], false, "{huge_res}");
        assert_eq!(huge_res["structuredContent"]["title"], "init");
        assert!(
            huge_res["structuredContent"]["script_errors"]
                .as_array()
                .is_some_and(|arr| arr.iter().any(|e| {
                    e.as_str().is_some_and(|s| {
                        s.contains("RangeError")
                            && (s.contains("available system memory")
                                || s.contains("addressable memory")
                                || s.contains("could not allocate"))
                    })
                })),
            "expected scoped memory RangeError in YOLO for {huge_page:?}: {huge_res}"
        );
    }

    // Scoped-failure isolation: backend remains healthy after memory refusal.
    let after = server.tool_call(
        "web_page",
        json!({"action": "inspect", "url": repeat_page.to_str().unwrap()}),
    );
    assert_eq!(after["isError"], false, "{after}");
    assert_eq!(after["structuredContent"]["title"], "100001");
    assert_eq!(after["structuredContent"]["script_errors"], json!([]));

    drop(server);
}

fn build_isobmff_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let size = (8 + payload.len()) as u32;
    let mut out = Vec::with_capacity(size as usize);
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    out
}

fn build_real_avif_file(width: usize, height: usize, y_val: u8, u_val: u8, v_val: u8) -> Vec<u8> {
    use disc_library::media_pipeline::av1::RealAv1Encoder;
    let mut enc = RealAv1Encoder::new(width, height, 30, 10, 0);
    let y = vec![y_val; width * height];
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    let u = vec![u_val; cw * ch];
    let v = vec![v_val; cw * ch];
    let frame_obu = enc
        .encode_yuv420p(&y, &u, &v, true, true, 0xff)
        .expect("encode AV1 keyframe for AVIF");
    let mut av1_item = Vec::new();
    av1_item.extend_from_slice(enc.sequence_header_obu());
    av1_item.extend_from_slice(&frame_obu);

    // ftyp box: major=avif, minor=0, compat=avif,mif1
    let mut ftyp_body = Vec::new();
    ftyp_body.extend_from_slice(b"avif");
    ftyp_body.extend_from_slice(&0u32.to_be_bytes());
    ftyp_body.extend_from_slice(b"avif");
    ftyp_body.extend_from_slice(b"mif1");
    let ftyp = build_isobmff_box(b"ftyp", &ftyp_body);

    // pitm box (version 0): primary item_id = 1
    let pitm = build_isobmff_box(b"pitm", &[0, 0, 0, 0, 0, 1]);

    // iloc box (version 0, offset_size=4, length_size=4, base_offset_size=0, item_count=1)
    let make_meta = |mdat_data_offset: u32| -> Vec<u8> {
        let mut iloc_body = Vec::new();
        iloc_body.extend_from_slice(&[0, 0, 0, 0]); // version 0 + flags
        iloc_body.push(0x44); // offset_size=4, length_size=4
        iloc_body.push(0x00); // base_offset_size=0, reserved=0
        iloc_body.extend_from_slice(&1u16.to_be_bytes()); // item_count=1
        iloc_body.extend_from_slice(&1u16.to_be_bytes()); // item_id=1
        iloc_body.extend_from_slice(&0u16.to_be_bytes()); // data_reference_index=0
        iloc_body.extend_from_slice(&1u16.to_be_bytes()); // extent_count=1
        iloc_body.extend_from_slice(&mdat_data_offset.to_be_bytes());
        iloc_body.extend_from_slice(&(av1_item.len() as u32).to_be_bytes());
        let iloc = build_isobmff_box(b"iloc", &iloc_body);

        let mut meta_body = vec![0, 0, 0, 0]; // FullBox header
        meta_body.extend_from_slice(&pitm);
        meta_body.extend_from_slice(&iloc);
        build_isobmff_box(b"meta", &meta_body)
    };

    let meta_size = make_meta(0).len();
    let mdat_payload_offset = (ftyp.len() + meta_size + 8) as u32;
    let meta = make_meta(mdat_payload_offset);
    let mdat = build_isobmff_box(b"mdat", &av1_item);

    let mut avif = Vec::with_capacity(ftyp.len() + meta.len() + mdat.len());
    avif.extend_from_slice(&ftyp);
    avif.extend_from_slice(&meta);
    avif.extend_from_slice(&mdat);
    avif
}

fn build_real_solid_square_ttf() -> Vec<u8> {
    // Minimal valid TrueType (.ttf) sfnt font mapping 'A' (U+0041) to glyph 1,
    // where glyph 1 is a solid filled square covering [0..900] x [0..900] in a 1000-upem grid.
    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes()); // magicNumber
    head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm
    head[36..38].copy_from_slice(&0i16.to_be_bytes());
    head[38..40].copy_from_slice(&0i16.to_be_bytes());
    head[40..42].copy_from_slice(&900i16.to_be_bytes());
    head[42..44].copy_from_slice(&900i16.to_be_bytes());
    head[50..52].copy_from_slice(&1i16.to_be_bytes()); // indexToLocFormat = long (u32)

    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    hhea[4..6].copy_from_slice(&900i16.to_be_bytes()); // ascender
    hhea[6..8].copy_from_slice(&(-100i16).to_be_bytes()); // descender
    hhea[34..36].copy_from_slice(&2u16.to_be_bytes()); // numberOfHMetrics = 2

    let mut maxp = vec![0u8; 6];
    maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    maxp[4..6].copy_from_slice(&2u16.to_be_bytes()); // numGlyphs = 2 (.notdef + 'A')

    let mut hmtx = Vec::new();
    hmtx.extend_from_slice(&600u16.to_be_bytes()); // gid 0 advance
    hmtx.extend_from_slice(&0i16.to_be_bytes());
    hmtx.extend_from_slice(&1000u16.to_be_bytes()); // gid 1 ('A') advance
    hmtx.extend_from_slice(&0i16.to_be_bytes());

    // cmap format 4 mapping U+0041 ('A') -> gid 1
    let mut cmap4 = Vec::new();
    cmap4.extend_from_slice(&4u16.to_be_bytes()); // format
    cmap4.extend_from_slice(&32u16.to_be_bytes()); // length
    cmap4.extend_from_slice(&0u16.to_be_bytes()); // language
    cmap4.extend_from_slice(&4u16.to_be_bytes()); // segCountX2 = 2*2
    cmap4.extend_from_slice(&4u16.to_be_bytes()); // searchRange
    cmap4.extend_from_slice(&1u16.to_be_bytes()); // entrySelector
    cmap4.extend_from_slice(&0u16.to_be_bytes()); // rangeShift
    cmap4.extend_from_slice(&0x0041u16.to_be_bytes()); // endCode[0] = 'A'
    cmap4.extend_from_slice(&0xFFFFu16.to_be_bytes()); // endCode[1]
    cmap4.extend_from_slice(&0u16.to_be_bytes()); // reservedPad
    cmap4.extend_from_slice(&0x0041u16.to_be_bytes()); // startCode[0] = 'A'
    cmap4.extend_from_slice(&0xFFFFu16.to_be_bytes()); // startCode[1]
    cmap4.extend_from_slice(&(-0x0040i16).to_be_bytes()); // idDelta[0]: 0x41 - 0x40 = 1
    cmap4.extend_from_slice(&1i16.to_be_bytes()); // idDelta[1]
    cmap4.extend_from_slice(&0u16.to_be_bytes()); // idRangeOffset[0]
    cmap4.extend_from_slice(&0u16.to_be_bytes()); // idRangeOffset[1]

    let mut cmap = Vec::new();
    cmap.extend_from_slice(&0u16.to_be_bytes()); // version
    cmap.extend_from_slice(&1u16.to_be_bytes()); // numTables
    cmap.extend_from_slice(&3u16.to_be_bytes()); // platformID = Windows
    cmap.extend_from_slice(&1u16.to_be_bytes()); // encodingID = Unicode BMP
    cmap.extend_from_slice(&12u32.to_be_bytes()); // offset to subtable
    cmap.extend_from_slice(&cmap4);

    // glyf: gid 0 empty, gid 1 = solid square (0,0)->(900,0)->(900,900)->(0,900)
    let mut glyph1 = Vec::new();
    glyph1.extend_from_slice(&1i16.to_be_bytes()); // numberOfContours = 1
    glyph1.extend_from_slice(&0i16.to_be_bytes()); // xMin
    glyph1.extend_from_slice(&0i16.to_be_bytes()); // yMin
    glyph1.extend_from_slice(&900i16.to_be_bytes()); // xMax
    glyph1.extend_from_slice(&900i16.to_be_bytes()); // yMax
    glyph1.extend_from_slice(&3u16.to_be_bytes()); // endPtsOfContours[0] = 3 (4 points)
    glyph1.extend_from_slice(&0u16.to_be_bytes()); // instructionLength = 0
    // Flags: all 4 points on-curve (0x01), signed 16-bit deltas (no short flags)
    glyph1.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]);
    // x deltas: 0, +900, 0, -900
    for dx in [0i16, 900, 0, -900] {
        glyph1.extend_from_slice(&dx.to_be_bytes());
    }
    // y deltas: 0, 0, +900, 0
    for dy in [0i16, 0, 900, 0] {
        glyph1.extend_from_slice(&dy.to_be_bytes());
    }
    while glyph1.len() % 4 != 0 {
        glyph1.push(0);
    }

    let mut loca = Vec::new();
    loca.extend_from_slice(&0u32.to_be_bytes()); // gid 0 start
    loca.extend_from_slice(&0u32.to_be_bytes()); // gid 1 start (gid 0 empty)
    loca.extend_from_slice(&(glyph1.len() as u32).to_be_bytes()); // end

    let tables: [([u8; 4], Vec<u8>); 7] = [
        (*b"cmap", cmap),
        (*b"glyf", glyph1),
        (*b"head", head),
        (*b"hhea", hhea),
        (*b"hmtx", hmtx),
        (*b"loca", loca),
        (*b"maxp", maxp),
    ];

    let num_tables = tables.len() as u16;
    let mut font = Vec::new();
    font.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    font.extend_from_slice(&num_tables.to_be_bytes());
    font.extend_from_slice(&64u16.to_be_bytes()); // searchRange
    font.extend_from_slice(&2u16.to_be_bytes()); // entrySelector
    font.extend_from_slice(&48u16.to_be_bytes()); // rangeShift

    let mut offset = 12 + tables.len() * 16;
    let mut padded_bodies = Vec::new();
    for (tag, body) in &tables {
        font.extend_from_slice(tag);
        font.extend_from_slice(&0u32.to_be_bytes()); // checksum
        font.extend_from_slice(&(offset as u32).to_be_bytes());
        font.extend_from_slice(&(body.len() as u32).to_be_bytes());
        let mut padded = body.clone();
        while padded.len() % 4 != 0 {
            padded.push(0);
        }
        offset += padded.len();
        padded_bodies.push(padded);
    }
    for body in padded_bodies {
        font.extend_from_slice(&body);
    }
    font
}

fn pixel_rgba(page: &web_page::RenderedPage, x: u32, y: u32) -> [u8; 4] {
    let p = page.pixel(x, y);
    [p[2], p[1], p[0], p[3]]
}

#[test]
fn real_avif_image_decodes_standalone_and_inside_html_document() {
    let dir = scratch_dir("real-avif");
    // Pure bright green in BT.709 limited-range YCbCr: Y≈173, Cb≈42, Cr≈26.
    let avif_bytes = build_real_avif_file(32, 32, 173, 42, 26);
    let avif_path = dir.join("banner.avif");
    std::fs::write(&avif_path, &avif_bytes).unwrap();

    let decoded = web_page::decode_picture(&avif_bytes).expect("decode real AVIF picture");
    assert_eq!(decoded.width, 32);
    assert_eq!(decoded.height, 32);
    let center = decoded.pixels[16 * 32 + 16];
    assert!(
        center.g > 180 && center.g > center.r + 80 && center.g > center.b + 80 && center.a == 255,
        "decoded AVIF pixel should be opaque bright green, got {center:?}"
    );

    let page_path = dir.join("avif.html");
    std::fs::write(
        &page_path,
        r#"<!DOCTYPE html><html><body style="margin:0;background:#000000;"><img src="banner.avif" width="64" height="64"></body></html>"#,
    )
    .unwrap();
    let rendered = web_page::render(&WebPageRequest {
        url: page_path.to_str().unwrap().into(),
        width: 64,
        height: 64,
        transparent: false,
        ..Default::default()
    })
    .expect("render HTML referencing real AVIF image");
    assert_eq!(rendered.document.pictures.len(), 1);
    assert!(
        rendered.document.pictures[0].decoded,
        "AVIF img report must be decoded: {:?}",
        rendered.document.pictures[0]
    );
    assert_eq!(rendered.document.pictures[0].width, 32);
    assert_eq!(rendered.document.pictures[0].height, 32);
    let px = pixel_rgba(&rendered, 32, 32);
    assert!(
        px[1] > 180 && px[1] > px[0] + 80 && px[1] > px[2] + 80 && px[3] == 255,
        "rendered AVIF img pixel must be bright green, got {px:?}"
    );

    // Bare AVIF file path also renders directly.
    let standalone = web_page::render(&WebPageRequest {
        url: avif_path.to_str().unwrap().into(),
        width: 32,
        height: 32,
        transparent: false,
        ..Default::default()
    })
    .expect("render standalone AVIF file");
    let spx = pixel_rgba(&standalone, 16, 16);
    assert!(spx[1] > 180 && spx[1] > spx[0] + 80 && spx[1] > spx[2] + 80);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn font_face_truetype_binary_loads_and_renders_distinct_glyph_geometry() {
    let dir = scratch_dir("font-face-ttf");
    let ttf_bytes = build_real_solid_square_ttf();
    std::fs::write(dir.join("solid.ttf"), &ttf_bytes).unwrap();

    let web_font_page = dir.join("webfont.html");
    std::fs::write(
        &web_font_page,
        r#"<!DOCTYPE html><html><head><style>
@font-face { font-family: 'SolidBlock'; src: url('solid.ttf'); }
body { margin: 0; background: #000000; }
#glyph { font-family: 'SolidBlock'; font-size: 56px; color: #ffffff; line-height: 64px; }
</style></head><body><div id="glyph">A</div></body></html>"#,
    )
    .unwrap();
    let default_font_page = dir.join("defaultfont.html");
    std::fs::write(
        &default_font_page,
        r#"<!DOCTYPE html><html><head><style>
body { margin: 0; background: #000000; }
#glyph { font-size: 56px; color: #ffffff; line-height: 64px; }
</style></head><body><div id="glyph">A</div></body></html>"#,
    )
    .unwrap();

    let with_ttf = web_page::render(&WebPageRequest {
        url: web_font_page.to_str().unwrap().into(),
        width: 80,
        height: 80,
        transparent: false,
        ..Default::default()
    })
    .expect("render page with @font-face TrueType binary");
    let with_default = web_page::render(&WebPageRequest {
        url: default_font_page.to_str().unwrap().into(),
        width: 80,
        height: 80,
        transparent: false,
        ..Default::default()
    })
    .expect("render page with default built-in font");

    assert!(
        with_ttf.warnings.iter().all(|w| !w.contains("@font-face")),
        "valid @font-face TrueType font must load cleanly without warnings: {:?}",
        with_ttf.warnings
    );
    let lit_ttf = with_ttf
        .bgra
        .chunks_exact(4)
        .filter(|px| px[0] > 180 && px[1] > 180 && px[2] > 180)
        .count();
    let lit_default = with_default
        .bgra
        .chunks_exact(4)
        .filter(|px| px[0] > 180 && px[1] > 180 && px[2] > 180)
        .count();
    assert!(
        lit_ttf > lit_default + 400,
        "solid square TrueType glyph must fill significantly more white pixels than stroke 'A' (ttf={lit_ttf}, default={lit_default})"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn css_transition_interpolates_opacity_and_color_across_js_time_advance() {
    let dir = scratch_dir("css-transition");
    let page = dir.join("transition.html");
    std::fs::write(
        &page,
        r#"<!DOCTYPE html><html><head><style>
body { margin: 0; background: #000000; }
#panel {
  width: 64px;
  height: 64px;
  background-color: rgb(0, 0, 255);
  transition: background-color 1000ms linear;
}
</style></head><body>
<div id="panel"></div>
<script>
document.getElementById('panel').style.backgroundColor = 'rgb(255, 0, 0)';
</script>
</body></html>"#,
    )
    .unwrap();

    let at_mid = web_page::render(&WebPageRequest {
        url: page.to_str().unwrap().into(),
        width: 64,
        height: 64,
        transparent: false,
        js_time_advance_ms: 500,
        ..Default::default()
    })
    .expect("render transition midpoint");
    let at_end = web_page::render(&WebPageRequest {
        url: page.to_str().unwrap().into(),
        width: 64,
        height: 64,
        transparent: false,
        js_time_advance_ms: 1000,
        ..Default::default()
    })
    .expect("render transition end");

    let mid_px = pixel_rgba(&at_mid, 32, 32);
    let end_px = pixel_rgba(&at_end, 32, 32);
    assert!(
        (110..=145).contains(&mid_px[0]) && (110..=145).contains(&mid_px[2]),
        "at 500ms of 1000ms linear blue->red transition, pixel must be midpoint purple, got {mid_px:?}"
    );
    assert!(
        end_px[0] >= 250 && end_px[2] <= 5,
        "at 1000ms of transition, pixel must reach final red, got {end_px:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn explicit_worker_counts_are_honored_exactly_while_automatic_counts_follow_the_resource_mode() {
    let dir = scratch_dir("worker-explicit-honored");
    let home = dir.join("home");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(home.join("settings"), "\n\n\n\n\n\n\n\n\ntrue\n").unwrap();
    let server = Server::start(&home, pick_port());

    // Automatic (zero) follows the measured resource mode.
    let std_status = server.tool_call("web_page", json!({"action": "status"}));
    assert_eq!(std_status["isError"], false, "{std_status}");
    let sc = &std_status["structuredContent"];
    let cores = sc["host_cpu_cores"].as_u64().expect("host_cpu_cores");
    let std_ceiling = sc["topology_worker_ceiling"]
        .as_u64()
        .expect("Standard topology_worker_ceiling");
    assert!(cores >= 1);
    assert_eq!(
        sc["effective_limits"]["max_workers"].as_u64(),
        Some(std_ceiling),
        "an automatic worker count must follow the Standard topology ceiling: {std_status}"
    );

    // An explicit worker count is honored exactly and is never clamped to the
    // Standard topology ceiling.
    let set_workers = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "web_page.max_workers", "value": "10000"}}),
    );
    assert_eq!(set_workers["result"]["isError"], false, "{set_workers}");
    let std_explicit = server.tool_call("web_page", json!({"action": "status"}));
    assert_eq!(
        std_explicit["structuredContent"]["effective_limits"]["max_workers"].as_u64(),
        Some(10000),
        "an explicit Standard worker count must be honored exactly: {std_explicit}"
    );

    // Performance mode honors the explicit count too.
    let perf = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "memory_budget.mode", "value": "performance"}}),
    );
    assert_eq!(perf["result"]["isError"], false, "{perf}");
    let perf_status = server.tool_call("web_page", json!({"action": "status"}));
    assert_eq!(
        perf_status["structuredContent"]["effective_limits"]["max_workers"].as_u64(),
        Some(10000),
        "an explicit Performance worker count must be honored exactly: {perf_status}"
    );

    // YOLO mode honors the explicit count as well.
    let yolo = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "memory_budget.mode", "value": "yolo"}}),
    );
    assert_eq!(yolo["result"]["isError"], false, "{yolo}");
    let yolo_status = server.tool_call("web_page", json!({"action": "status"}));
    assert_eq!(
        yolo_status["structuredContent"]["effective_limits"]["max_workers"].as_u64(),
        Some(10000),
        "an explicit YOLO worker count must be honored exactly: {yolo_status}"
    );

    // Without an explicit count, YOLO mode lifts the worker cap completely.
    let clear_workers = server.rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "web_page.max_workers", "value": "0"}}),
    );
    assert_eq!(clear_workers["result"]["isError"], false, "{clear_workers}");
    let yolo_auto = server.tool_call("web_page", json!({"action": "status"}));
    assert!(
        yolo_auto["structuredContent"]["effective_limits"]["max_workers"].is_null(),
        "YOLO mode without an explicit count must lift the max_workers cap: {yolo_auto}"
    );
    assert!(yolo_auto["structuredContent"]["topology_worker_ceiling"].is_null());

    drop(server);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn feature_contract_negotiation_and_persisted_source_migration_work_over_mcp_and_scene_loader() {
    let dir = scratch_dir("contract-negotiation-migration");
    let page = dir.join("migrated.html");
    std::fs::write(
        &page,
        r#"<!DOCTYPE html><html><head><title>Migrated Overlay</title></head><body style="margin:0;background:#112233;"></body></html>"#,
    )
    .unwrap();
    let home = dir.join("home");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(home.join("settings"), "\n\n\n\n\n\n\n\n\ntrue\n").unwrap();
    let server = Server::start(&home, pick_port());

    // 1. Negotiate current schema + capabilities over live MCP.
    let neg = server.tool_call(
        "web_page",
        json!({
            "action": "negotiate",
            "accepted_schemas": ["web-page.document.current", "web-page.document"],
            "required_capabilities": [
                "javascript_dom",
                "image_raster_png_bmp_jpeg_gif_webp_avif",
                "web_font_face_truetype",
                "css_transitions",
                "contract_negotiation",
                "source_descriptor_migration"
            ]
        }),
    );
    assert_eq!(neg["isError"], false, "{neg}");
    assert_eq!(
        neg["structuredContent"]["contract"]["schema"],
        "web-page.document.current"
    );

    // 2. Unknown schema / unsupported capability returns a scoped error without harming subsequent calls.
    let bad_schema = server.tool_call(
        "web_page",
        json!({
            "action": "negotiate",
            "accepted_schemas": ["unsupported.schema.token"]
        }),
    );
    assert_eq!(bad_schema["isError"], true, "{bad_schema}");

    let bad_cap = server.tool_call(
        "web_page",
        json!({
            "action": "negotiate",
            "required_capabilities": ["unsupported_capability_xyz"]
        }),
    );
    assert_eq!(bad_cap["isError"], true, "{bad_cap}");

    // 3. Migrate a legacy persisted source descriptor via action="migrate".
    let legacy_descriptor = json!({
        "format": "web-page.document",
        "source": page.to_str().unwrap(),
        "custom_css": "body { background: #22aa44 !important; }",
        "refresh_interval_ms": 250,
        "frame_rate": 24,
        "transparent_background": false,
        "javascript_enabled": true,
        "workers": 2
    });
    let migrated = server.tool_call(
        "web_page",
        json!({
            "action": "migrate",
            "source_descriptor": legacy_descriptor
        }),
    );
    assert_eq!(migrated["isError"], false, "{migrated}");
    let msc = &migrated["structuredContent"];
    assert_eq!(msc["migrated"], true, "{msc}");
    assert_eq!(
        msc["canonical_descriptor"]["schema"],
        "web-page.document.current"
    );
    assert_eq!(
        msc["canonical_descriptor"]["url"],
        page.to_str().unwrap()
    );
    assert_eq!(msc["canonical_descriptor"]["fps"], 24);
    assert_eq!(msc["canonical_descriptor"]["refresh_ms"], 250);
    assert_eq!(msc["canonical_descriptor"]["transparent"], false);
    assert_eq!(msc["canonical_descriptor"]["max_workers"], 2);

    // 4. Persisted scene source loader automatically migrates legacy JSON and renders real pixels.
    let req = web_page::scene_source_request(&legacy_descriptor.to_string(), 64, 64, None)
        .expect("scene_source_request migrates legacy persisted JSON");
    assert_eq!(req.fps, 24);
    assert_eq!(req.refresh_ms, 250);
    assert!(!req.transparent);
    let rendered = web_page::render(&req).expect("render migrated scene source");
    let px = pixel_rgba(&rendered, 32, 32);
    assert_eq!(px, [0x22, 0xaa, 0x44, 0xff]);

    // 5. Scoped-failure isolation: ordinary render over MCP still succeeds after negotiate failures.
    let render_ok = server.tool_call(
        "web_page",
        json!({
            "action": "render",
            "schema": "web-page.document.current",
            "url": page.to_str().unwrap(),
            "width": 32,
            "height": 32,
            "transparent": false
        }),
    );
    assert_eq!(render_ok["isError"], false, "{render_ok}");
    assert_eq!(
        render_ok["structuredContent"]["contract"]["schema"],
        "web-page.document.current"
    );

    drop(server);
    let _ = std::fs::remove_dir_all(&dir);
}

#[path = "web_page/capabilities.rs"]
mod capabilities;
