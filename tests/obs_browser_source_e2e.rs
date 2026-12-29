//! End-to-end tests for the OBS-style browser/web-page source.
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
    self, WebPageRequest, DEFAULT_FPS, DEFAULT_HEIGHT, DEFAULT_WIDTH, DOCUMENT_FORMAT, OPERATION,
    SOURCE_KIND,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------
// Local fixtures
// ---------------------------------------------------------------------------

fn scratch_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "dl-obs-browser-source-{tag}-{}-{}",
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
    let supported = status["supported"].as_array().expect("a supported list");
    assert!(supported.len() >= 8, "the source names what it carries");
    let unsupported = status["unsupported"]
        .as_array()
        .expect("an unsupported list");
    assert!(
        unsupported.iter().any(|entry| entry
            .as_str()
            .is_some_and(|text| text.contains("javascript"))),
        "the report names what the renderer does not carry"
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
    assert!(
        rendered.document.boxes >= 2,
        "the layout produced real boxes"
    );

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
    assert_eq!(
        written["written"],
        output.to_str().expect("the path is text")
    );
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
    assert_eq!(
        written["written"],
        output.to_str().expect("the path is text")
    );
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
    assert_eq!(
        written["written"],
        output.to_str().expect("the path is text")
    );
    let pixmap = std::fs::read(&output).expect("the pixmap is written");
    let pixels = &pixmap[13..];
    let pixel = |x: u32, y: u32| {
        [
            pixels[(y * 64 + x) as usize * 3],
            pixels[(y * 64 + x) as usize * 3 + 1],
            pixels[(y * 64 + x) as usize * 3 + 2],
        ]
    };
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
    assert_eq!(
        written["written"],
        output.to_str().expect("the path is text")
    );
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
    assert_eq!(request.width, DEFAULT_WIDTH as u64);
    assert_eq!(request.height, DEFAULT_HEIGHT as u64);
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
    let request = web_page::scene_source_request(&described.to_string(), 64, 64, Some(&registry))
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

    // Zero is invalid; positive sizes and rates have no arbitrary ceiling.
    for (field, value) in [("width", json!(0)), ("height", json!(0)), ("fps", json!(0))] {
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
    let error =
        web_page::operation(&json!("a bare string")).expect_err("a non-object request is refused");
    assert!(error.contains("JSON object"), "{error}");

    // An action that is not text.
    let error =
        web_page::operation(&json!({"action": 7})).expect_err("a numeric action is refused");
    assert!(error.contains("text"), "{error}");
}

#[test]
fn saved_values_above_former_caps_reach_the_renderer() {
    let dir = scratch_dir("saved-large-values");
    let page = write_bare_page(&dir);
    let url = page.to_str().expect("the page path is text");
    // Each render has only one long dimension, so this checks acceptance
    // without making the test allocate an unnecessarily large frame.
    for (field, value, width, height) in [("width", 7_681, 7_681, 1), ("height", 4_321, 1, 4_321)] {
        let mut settings = SettingsRegistry::new();
        settings
            .set_user("web_page.width", SettingValue::Int(width as i64))
            .unwrap();
        settings
            .set_user("web_page.height", SettingValue::Int(height as i64))
            .unwrap();
        let request = web_page::scene_source_request(url, 1, 1, Some(&settings)).unwrap();
        assert_eq!(request.width, width, "saved {field}={value}");
        assert_eq!(request.height, height, "saved {field}={value}");
        let frame = web_page::render(&request).expect("saved geometry renders");
        assert_eq!((frame.width, frame.height), (width as u32, height as u32));
    }

    let mut settings = SettingsRegistry::new();
    settings
        .set_user("web_page.width", SettingValue::Int(1))
        .unwrap();
    settings
        .set_user("web_page.height", SettingValue::Int(1))
        .unwrap();
    settings
        .set_user("web_page.fps", SettingValue::Int(241))
        .unwrap();
    settings
        .set_user("web_page.refresh_ms", SettingValue::Int(86_400_001))
        .unwrap();
    let request = web_page::scene_source_request(url, 1, 1, Some(&settings)).unwrap();
    assert_eq!(request.fps, 241);
    assert_eq!(request.refresh_ms, 86_400_001);
    web_page::render(&request).expect("saved rate and refresh render");

    // The settings domain is signed 64-bit. Parsing a stored value must
    // preserve that full domain even if a particular frame cannot be
    // materialized within the host's available memory.
    for key in [
        "web_page.width",
        "web_page.height",
        "web_page.fps",
        "web_page.refresh_ms",
    ] {
        let mut settings = SettingsRegistry::new();
        settings.set_user(key, SettingValue::Int(i64::MAX)).unwrap();
        let request = web_page::scene_source_request(url, 1, 1, Some(&settings))
            .expect("the saved value can become a request");
        let actual = match key {
            "web_page.width" => request.width,
            "web_page.height" => request.height,
            "web_page.fps" => request.fps,
            _ => request.refresh_ms,
        };
        assert_eq!(actual, i64::MAX as u64, "{key}");
    }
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
        ("web_page.width", SettingValue::Int(DEFAULT_WIDTH as i64)),
        ("web_page.height", SettingValue::Int(DEFAULT_HEIGHT as i64)),
        ("web_page.fps", SettingValue::Int(DEFAULT_FPS as i64)),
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
        assert_eq!(
            origin,
            disc_library::settings_registry::Origin::BuiltInDefault
        );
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
    assert_eq!(
        origin,
        disc_library::settings_registry::Origin::UserOverride
    );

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
    let controls = document["controls"].as_object().expect("controls map");
    for preserved in [
        "timeline_edl",
        "video_filters",
        "capture_playbooks",
        "multicam_sync",
        "layout_scaling",
        "vhs_calibration",
        "vhs_restore",
        "legacy_intake",
        "restore_presets",
        "captions",
        "streaming_outputs",
        "scene_collections",
        "disc_mastering",
        "live_chapter_markers",
        "whep_studio",
        "recording_pause",
        "color_scopes",
        "memory_budget",
        "library_catalog",
    ] {
        assert!(
            controls.contains_key(preserved),
            "merged widget lost {preserved}"
        );
    }
    let actions: Vec<&str> = control["actions"]
        .as_array()
        .expect("an action list")
        .iter()
        .map(|value| value.as_str().expect("an action name"))
        .collect();
    assert_eq!(actions, ["status", "inspect", "render"]);
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .expect("a field list")
        .iter()
        .map(|value| value.as_str().expect("a field name"))
        .collect();
    for required in [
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
    assert_eq!(
        declared, digest,
        "the declared digest covers the shipped document"
    );
}

#[test]
fn render_output_cannot_replace_files_or_escape_the_output_directory() {
    let dir = scratch_dir("output-safety");
    let page = write_bare_page(&dir);
    let url = page.to_str().unwrap();
    let existing = dir.join("existing.ppm");
    std::fs::write(&existing, b"preserve this").unwrap();
    let request = |path: &Path| {
        json!({
            "action": "render", "url": url, "width": 1, "height": 1,
            "output": path.to_str().unwrap()
        })
    };
    assert!(web_page::operation(&request(&existing)).is_err());
    assert_eq!(std::fs::read(&existing).unwrap(), b"preserve this");

    let parent_target = dir
        .parent()
        .unwrap()
        .join(format!("escape-{}.ppm", std::process::id()));
    let traversed = dir.join("..").join(parent_target.file_name().unwrap());
    assert!(web_page::operation(&request(&traversed)).is_err());
    assert!(!parent_target.exists());

    #[cfg(unix)]
    {
        let link = dir.join("link.ppm");
        std::os::unix::fs::symlink(&existing, &link).unwrap();
        assert!(web_page::operation(&request(&link)).is_err());
        assert_eq!(std::fs::read(&existing).unwrap(), b"preserve this");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn tray_ejection_uses_the_in_process_os_interface() {
    // Drive ejection cannot be exercised safely in a deterministic test.
    // Keep this narrow source-level contract alongside the public render tests.
    let source = include_str!("../src/linux_drives.rs");
    let eject = source
        .split("pub fn eject(")
        .nth(1)
        .expect("eject function");
    let eject = eject.split("\n#[test]").next().unwrap_or(eject);
    assert!(eject.contains("disc_os_ffi::fs::eject_tray("));
    assert!(!eject.contains("Command::new("));
}

#[test]
fn high_precision_yuv_conversion_remains_available() {
    use disc_library::media_pipeline::color::yuv420p_matrix_to_rgb16;
    let y = [64u16, 512, 768, 940];
    let u = [512u16];
    let v = [512u16];
    let (r, g, b) = yuv420p_matrix_to_rgb16(&y, &u, &v, 2, 2, 10, 9, false, Some(16))
        .expect("10-bit BT.2020 with HDR transfer remains supported");
    assert_eq!(r.len(), 4);
    assert_eq!(g.len(), 4);
    assert_eq!(b.len(), 4);
    assert!(r[3] > r[0] && g[3] > g[0] && b[3] > b[0]);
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
        let body =
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server accepts a connection");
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
        stream
            .read_to_string(&mut response)
            .expect("the response is read");
        let (_, json_body) = response
            .split_once("\r\n\r\n")
            .unwrap_or_else(|| panic!("the server sent no HTTP separator: {response}"));
        serde_json::from_str(json_body)
            .unwrap_or_else(|error| panic!("bad JSON-RPC reply {response}: {error}"))
    }

    fn tool_call(&self, tool: &str, input: Value) -> Value {
        let result = self
            .rpc(
                "tools/call",
                json!({"name": tool, "arguments": {"input": input}}),
            )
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
        &["--web-page", "render", &action_request.to_string()],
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
    assert_eq!(
        action_pixmap, cli_pixmap,
        "the action form draws the same page"
    );

    // The status action needs no document.
    let run = run_cli(&home, &["--web-page", "{\"action\":\"status\"}"]);
    assert!(run.status.success());
    let status: Value = serde_json::from_slice(&run.stdout).expect("the status answers with JSON");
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
        &[
            "--web-page",
            "{\"action\":\"render\",\"url\":\"x\",\"nonsense\":1}",
        ],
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
        &[
            "--web-page",
            "{\"action\":\"render\",\"url\":\"/nowhere/x.html\"}",
        ],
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
    std::fs::write(home.join("settings"), "\n\n\n\n\n\n\n\n\ntrue\n")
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
        tools.iter().any(|tool| tool["name"] == "color_scopes"),
        "the existing colour-scopes tool remains served"
    );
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
    assert_eq!(
        served_compared, cli,
        "the served and command line reports agree"
    );
    let rpc_pixmap = std::fs::read(&rpc_output).expect("the served pixmap");
    let cli_pixmap = std::fs::read(&cli_output).expect("the command line pixmap");
    assert_eq!(
        rpc_pixmap, cli_pixmap,
        "the served and command line pixmaps agree"
    );

    drop(server);
}
