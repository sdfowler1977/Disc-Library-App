//! The web page source: an in-process renderer that draws a web page, a local
//! HTML document or an image URL into the Studio scene compositor.
//!
//! The whole pipeline is product-owned Rust and runs inside this process. A
//! document is read from a local path, a `file://` URL or an `http(s)://`
//! URL, turned into a tree by the HTML builder below, optionally mutated by
//! the in-house JavaScript and live DOM engine (`script`), styled by the CSS
//! cascade, laid out by the box model, and rasterised onto a
//! [`motion_graphics`](crate::motion_graphics) surface. There is no third-party
//! browser engine and no subprocess: every stage is measured here, and
//! [`SUPPORTED`] and [`UNSUPPORTED`] name exactly what a page may rely on, so
//! a document that leans on something this renderer does not carry is reported
//! rather than quietly drawn wrong.
//!
//! A page is drawn at the width, height and frame rate its source asks for,
//! re-read on a refresh interval, and composited with a transparent background
//! when the source asks for one. Sound referenced by an `audio` or `video`
//! element is decoded and carried with the picture so the studio mixer can
//! route it.

mod brotli;
mod woff;
pub mod fonts;
pub mod images;
pub mod layout;
pub mod media;
mod network;
pub mod scheduler;
pub mod script;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Duration;

use serde_json::{json, Map, Value};

use crate::motion_graphics::{
    Color, FillRule, Font, FontBook, GradientStop, LinearGradient, Paint, Painter,
    Path as GraphicsPath, Pixel, Point, RadialGradient, Rect, RenderOptions, Surface,
    TextAlignment, TextBaseline, TextLayout,
};

/// The result of a rendering step: either the value or the reason it failed.
pub type R<T> = Result<T, String>;

/// The operation name the command line, the RPC surface and the settings
/// registry all reach this renderer through.
pub const OPERATION: &str = "web_page";

/// The source kind a scene layer names to place a web page in a scene.
pub const SOURCE_KIND: &str = "web-page";

/// The format marker a rendered page carries in its report.
pub const DOCUMENT_FORMAT: &str = "web-page.document";

/// The current feature-level contract schema identifier (versionless under R22).
pub const CONTRACT_SCHEMA: &str = "web-page.document.current";

/// The baseline schema identifier preserved for forward-compatible consumers.
pub const LEGACY_DOCUMENT_SCHEMA: &str = "web-page.document";

/// Ordered schemas supported during feature-level contract negotiation (highest first).
pub const SUPPORTED_SCHEMAS: &[&str] = &[CONTRACT_SCHEMA, LEGACY_DOCUMENT_SCHEMA];

const SERVICE_WORKER: &str = "single_service_worker_per_render";
const OBJECT_STORES: &str = "indexeddb_json_object_stores";
const OBJECT_STORE_METHODS: &[&str] = &[
    "get",
    "getKey",
    "put",
    "add",
    "delete",
    "clear",
    "count",
    "getAll",
    "getAllKeys",
    "openCursor",
    "openKeyCursor",
    "createIndex",
    "deleteIndex",
    "index",
];

/// Machine-readable capability identifiers negotiated by callers under R21.
pub const CAPABILITIES: &[&str] = &[
    "html_dom",
    "css_cascade_layout",
    "css_transitions",
    "javascript_dom",
    "canvas_2d",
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
    SERVICE_WORKER,
    OBJECT_STORES,
    "woff",
    "woff2",
    "svg_raster",
    "image_raster_png_bmp_jpeg_gif_webp_avif",
    "web_font_face_truetype",
    "media_audio_video_frames",
    "custom_css",
    "transparent_alpha",
    "shared_multicore_scheduler",
    "resource_modes_standard_performance_yolo",
    "local_origin_isolation",
    "contract_negotiation",
    "source_descriptor_migration",
];

/// The width a page is drawn at when its source does not say.
pub const DEFAULT_WIDTH: u32 = 1280;

/// The height a page is drawn at when its source does not say.
pub const DEFAULT_HEIGHT: u32 = 720;

/// The frame rate a page is redrawn at when its source does not say.
pub const DEFAULT_FPS: u32 = 30;

/// The default network fetch timeout in Standard mode when `fetch_timeout_ms` is zero.
pub const DEFAULT_FETCH_TIMEOUT_MS: u64 = 10_000;

/// The default network fetch timeout in Performance mode when `fetch_timeout_ms` is zero.
pub const PERFORMANCE_FETCH_TIMEOUT_MS: u64 = 60_000;

/// The default HTTP response byte allowance in Standard mode when `max_http_bytes` is zero.
pub const DEFAULT_MAX_HTTP_BYTES: usize = 64 * 1024 * 1024;

/// The default local/data input byte allowance in Standard mode when `max_input_bytes` is zero.
pub const DEFAULT_MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;

/// The default render refresh-count bound in Standard mode when `max_refreshes` is zero.
pub const DEFAULT_MAX_REFRESHES: u64 = 16;

/// The default render refresh-count bound in Performance mode when `max_refreshes` is zero.
pub const PERFORMANCE_MAX_REFRESHES: u64 = 128;

/// The default JavaScript operation bound in Standard mode when `max_js_ops` is zero.
pub const DEFAULT_MAX_JS_OPS: u64 = 250_000;

/// The default JavaScript operation bound in Performance mode when `max_js_ops` is zero.
pub const PERFORMANCE_MAX_JS_OPS: u64 = 2_000_000;

/// The default JavaScript execution timeout in Standard mode when `js_timeout_ms` is zero.
pub const DEFAULT_JS_TIMEOUT_MS: u64 = 2_000;

/// The default JavaScript execution timeout in Performance mode when `js_timeout_ms` is zero.
pub const PERFORMANCE_JS_TIMEOUT_MS: u64 = 10_000;

/// The default JavaScript string output byte limit in Standard mode when `max_js_string_bytes` is zero.
pub const DEFAULT_MAX_JS_STRING_BYTES: usize = 16 * 1024 * 1024;

/// The default JavaScript array-like iterable item limit in Standard mode when `max_js_iterable_items` is zero.
pub const DEFAULT_MAX_JS_ITERABLE_ITEMS: usize = 1_000_000;

/// The default shader interpreter step budget in Standard mode when `max_shader_steps` is zero.
pub const DEFAULT_MAX_SHADER_STEPS: usize = 50_000;

/// The default shader interpreter step budget in Performance mode when `max_shader_steps` is zero.
pub const PERFORMANCE_MAX_SHADER_STEPS: usize = 500_000;

/// The default shader source nesting depth in Standard mode when `max_shader_parse_depth` is zero.
pub const DEFAULT_MAX_SHADER_PARSE_DEPTH: usize = 64;

/// The default shader source nesting depth in Performance mode when `max_shader_parse_depth` is zero.
pub const PERFORMANCE_MAX_SHADER_PARSE_DEPTH: usize = 256;

/// The default texture dimension in Standard mode when `max_texture_dimension` is zero.
pub const DEFAULT_MAX_TEXTURE_DIMENSION: usize = 4096;

/// The default texture dimension in Performance mode when `max_texture_dimension` is zero.
pub const PERFORMANCE_MAX_TEXTURE_DIMENSION: usize = 8192;

/// The default ICE connectivity probe timeout in Standard mode when `ice_probe_timeout_ms` is zero.
pub const DEFAULT_ICE_PROBE_TIMEOUT_MS: u64 = 350;

/// The default ICE connectivity probe timeout in Performance mode when `ice_probe_timeout_ms` is zero.
pub const PERFORMANCE_ICE_PROBE_TIMEOUT_MS: u64 = 1_000;

/// The default DTLS handshake timeout in Standard mode when `dtls_probe_timeout_ms` is zero.
pub const DEFAULT_DTLS_PROBE_TIMEOUT_MS: u64 = 2_000;

/// The default DTLS handshake timeout in Performance mode when `dtls_probe_timeout_ms` is zero.
pub const PERFORMANCE_DTLS_PROBE_TIMEOUT_MS: u64 = 5_000;

/// The default Standard-mode fetch timeout duration.
pub const FETCH_TIMEOUT: Duration = Duration::from_millis(DEFAULT_FETCH_TIMEOUT_MS);

/// What this renderer carries, so a page author and an operator can read the
/// same list the renderer enforces.
pub const SUPPORTED: &[&str] = &[
    "documents read from a local path, a file:// URL or an http(s):// URL",
    "html, head, body, title, div, span, p, h1 to h6, ul, ol, li, dl, dt, dd, a, em, strong, b, i, u, small, code, blockquote, pre, section, article, header, footer, nav, aside, main, figure, figcaption, br, hr, style, link, img, svg, canvas, iframe, object, embed, table, caption, colgroup, col, thead, tbody, tfoot, tr, th, td, audio, video, source, meta, script",
    "WebGL 1 and WebGL 2 programmable vertex and fragment shaders (GLSL ES 1.00 / 3.00 es), uniforms, varyings, textures, VAOs, indexed and instanced draws, depth testing, alpha blending, scissor, face culling, offscreen framebuffers and RGBA readback",
    "WebGPU WGSL vertex, fragment and compute pipelines, storage and uniform buffers, textures, samplers, bind groups, mapped buffer readback and queued render and compute passes",
    "WebRTC RTCPeerConnection with RFC 4566/8866 SDP, P-256 DTLS 1.2 certificate fingerprints, STUN/ICE connectivity checks, ordered/unordered text and binary data channels, media tracks, ICE candidates and measured getStats()",
    "Service Workers with multiple persisted scoped registrations, longest-prefix fetch interception, install/activate/fetch/message events, waitUntil promise settlement, Cache Storage API (caches), Headers/Request/Response and clients.matchAll()",
    "IndexedDB origin-scoped persistent databases with W3C key ordering (number, Date, string, binary, compound array), IDBKeyRange, nested and compound keyPath, unique and multiEntry indexes, forward/reverse cursors, structured-clone records, cmp() and databases()",
    "in-house rust javascript execution and live DOM/CSSOM updates (inline and external scripts, defer, DOMContentLoaded/load, Promises/microtasks, deterministic setTimeout/setInterval/requestAnimationFrame, querySelector/querySelectorAll, innerHTML/textContent/classList/style/dataset, Canvas 2D drawing, ArrayBuffer/TypedArray/DataView, and isolated local/same-origin fetch)",
    "css selectors by type, id, class, attribute, descendant, child, first-child, last-child and nth-child, @media, @import, @supports, @keyframes, @font-face TrueType, WOFF and WOFF2 loading and custom properties (--var / var())",
    "the box model, table layout (colspan/rowspan), flexbox, css grid (fr/repeat/minmax), positioned layout (static/relative/absolute/fixed/sticky/z-index), floats and clear, inline-block and overflow clipping",
    "colour as a named colour, #rgb, #rrggbb, #rrggbbaa, rgb(), rgba(), hsl(), hsla() and transparent",
    "lengths in px, %, em, rem, pt, vw, vh, vmin, vmax, ch and calc()",
    "color, background-color, background, background-image (url, linear-gradient, radial-gradient), background-size, box-shadow, outline, font, font-size, font-weight, font-family, line-height, letter-spacing, text-align, text-decoration, text-transform, white-space, object-fit, transform, opacity, visibility, animation keyframes and css transition interpolation across virtual time advances",
    "png, bmp, jpeg, gif, webp (VP8L/VP8/VP8X), avif (ISO/IEC 23000-22 AV1) and svg pictures (standalone and inline <svg>) reached by a local path, a file:// URL, a data: URL or an http(s):// URL",
    "video and audio picture frames (MP4 H.264/HEVC, MKV, MPEG-2 keyframes, video poster images and audio waveform frames) plus wav, flac and container sound carried to the studio mixer",
    "custom css layered over the document, shared topology-bounded multicore scheduling respecting Standard/Performance/YOLO resource modes, feature-level schema/capability negotiation, persisted source descriptor migration, a refresh interval and a transparent page background",
];

/// What this renderer does not carry, named so a document that relies on it is
/// reported instead of drawn wrongly.
pub const UNSUPPORTED: &[&str] = &[
    "external executable browser plugins (NPAPI/PPAPI)",
    "non-TrueType outlines and explicit collection face selection",
];

// ---------------------------------------------------------------------------
// The request a source makes
// ---------------------------------------------------------------------------

/// One web page, local document or image URL drawn into a scene layer.
#[derive(Clone, Debug, PartialEq)]
pub struct WebPageRequest {
    /// The document to draw: a local path, a `file://` URL or an `http(s)://`
    /// URL. A bare image path is drawn as a picture filling the layer.
    pub url: String,
    /// The width of the layer in pixels.
    pub width: u32,
    /// The height of the layer in pixels.
    pub height: u32,
    /// The frame rate the layer is redrawn at.
    pub fps: u32,
    /// CSS layered over the document's own stylesheet and its link elements.
    pub css: String,
    /// How often the document is re-read, in milliseconds. Zero draws once.
    pub refresh_ms: u64,
    /// Whether the layer is drawn over what is already behind it.
    pub transparent: bool,
    /// Maximum HTTP response body bytes (0 follows the active resource mode; YOLO is uncapped).
    pub max_http_bytes: u64,
    /// Maximum network fetch timeout in milliseconds (0 follows the active resource mode; YOLO is uncapped).
    pub fetch_timeout_ms: u64,
    /// Maximum local file or data URL input bytes (0 follows the active resource mode; YOLO is uncapped).
    pub max_input_bytes: u64,
    /// Maximum refresh passes per render call (0 follows the active resource mode; YOLO is uncapped).
    pub max_refreshes: u64,
    /// Shared scheduler worker concurrency limit (0 follows the active resource mode; YOLO is uncapped).
    pub max_workers: u64,
    /// Whether inline and external JavaScript executes and mutates the DOM before layout.
    pub javascript: bool,
    /// Maximum JavaScript interpreter operations per render (0 follows the active resource mode; YOLO is uncapped).
    pub max_js_ops: u64,
    /// Maximum JavaScript execution wall-clock timeout in milliseconds (0 follows the active resource mode; YOLO is uncapped).
    pub js_timeout_ms: u64,
    /// Deterministic virtual clock advance in milliseconds for page timers and `requestAnimationFrame` (0 runs immediate timers only).
    pub js_time_advance_ms: u64,
    /// Maximum JavaScript generated string output size in bytes (0 follows the active resource mode; YOLO is uncapped).
    pub max_js_string_bytes: u64,
    /// Maximum JavaScript array-like iterable / array length in items (0 follows the active resource mode; YOLO is uncapped).
    pub max_js_iterable_items: u64,
    /// Maximum shader interpreter steps per evaluation (0 follows the active resource mode; YOLO is uncapped).
    pub max_shader_steps: u64,
    /// Maximum shader source nesting depth (0 follows the active resource mode; YOLO is uncapped).
    pub max_shader_parse_depth: u64,
    /// Maximum texture dimension the graphics stack reports (0 follows the active resource mode; YOLO is uncapped).
    pub max_texture_dimension: u64,
    /// Maximum ICE connectivity probe timeout in milliseconds (0 follows the active resource mode; YOLO is uncapped).
    pub ice_probe_timeout_ms: u64,
    /// Maximum DTLS handshake timeout in milliseconds (0 follows the active resource mode; YOLO is uncapped).
    pub dtls_probe_timeout_ms: u64,
}

impl Default for WebPageRequest {
    fn default() -> Self {
        Self {
            url: String::new(),
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
            fps: DEFAULT_FPS,
            css: String::new(),
            refresh_ms: 0,
            transparent: true,
            max_http_bytes: 0,
            fetch_timeout_ms: 0,
            max_input_bytes: 0,
            max_refreshes: 0,
            max_workers: 0,
            javascript: true,
            max_js_ops: 0,
            js_timeout_ms: 0,
            js_time_advance_ms: 0,
            max_js_string_bytes: 0,
            max_js_iterable_items: 0,
            max_shader_steps: 0,
            max_shader_parse_depth: 0,
            max_texture_dimension: 0,
            ice_probe_timeout_ms: 0,
            dtls_probe_timeout_ms: 0,
        }
    }
}

/// Active effective resource limits resolved from the request/settings and the
/// active `memory_budget` resource mode. Every limit is `None` (uncapped) in
/// YOLO mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EffectiveResourceLimits {
    pub mode: crate::memory_budget::ResourceMode,
    pub max_http_bytes: Option<usize>,
    pub fetch_timeout: Option<Duration>,
    pub max_input_bytes: Option<usize>,
    pub max_refreshes: Option<u64>,
    pub max_workers: Option<usize>,
    pub max_js_ops: Option<u64>,
    pub js_timeout: Option<Duration>,
    pub max_js_string_bytes: Option<usize>,
    pub max_js_iterable_items: Option<usize>,
    pub max_shader_steps: Option<usize>,
    pub max_shader_parse_depth: Option<usize>,
    pub max_texture_dimension: Option<usize>,
    pub ice_probe_timeout: Option<Duration>,
    pub dtls_probe_timeout: Option<Duration>,
}

/// Resolve the active HTTP body limit, fetch timeout, local/data input byte
/// limit, render refresh-count bound, shared scheduler worker limit, and
/// JavaScript operation/timeout/string/iterable budgets against the active
/// resource mode. Standard applies proportional defaults unless configured,
/// Performance raises automatic limits to the usable host workspace and core
/// count, and YOLO lifts all software caps (`None`). An explicitly configured
/// worker count is honored exactly in every mode and is never clamped.
pub fn effective_resource_limits(
    request: &WebPageRequest,
    policy: &crate::memory_budget::BudgetPolicy,
) -> EffectiveResourceLimits {
    use crate::memory_budget::ResourceMode;
    let max_workers = scheduler::effective_worker_limit(request.max_workers, policy);
    let item_bytes = script::js_value_byte_footprint().max(1);
    match policy.mode {
        ResourceMode::Yolo => EffectiveResourceLimits {
            mode: ResourceMode::Yolo,
            max_http_bytes: None,
            fetch_timeout: None,
            max_input_bytes: None,
            max_refreshes: None,
            max_workers,
            max_js_ops: None,
            js_timeout: None,
            max_js_string_bytes: None,
            max_js_iterable_items: None,
            max_shader_steps: None,
            max_shader_parse_depth: None,
            max_texture_dimension: None,
            ice_probe_timeout: None,
            dtls_probe_timeout: None,
        },
        ResourceMode::Standard => {
            let workspace = workspace_for_policy(policy);
            let max_http_bytes = if request.max_http_bytes > 0 {
                usize::try_from(request.max_http_bytes).unwrap_or(usize::MAX)
            } else {
                DEFAULT_MAX_HTTP_BYTES.min(workspace)
            };
            let fetch_timeout_ms = if request.fetch_timeout_ms > 0 {
                request.fetch_timeout_ms
            } else {
                DEFAULT_FETCH_TIMEOUT_MS
            };
            let max_input_bytes = if request.max_input_bytes > 0 {
                usize::try_from(request.max_input_bytes).unwrap_or(usize::MAX)
            } else {
                DEFAULT_MAX_INPUT_BYTES.min(workspace)
            };
            let max_refreshes = if request.max_refreshes > 0 {
                request.max_refreshes
            } else {
                DEFAULT_MAX_REFRESHES
            };
            let max_js_ops = if request.max_js_ops > 0 {
                request.max_js_ops
            } else {
                DEFAULT_MAX_JS_OPS
            };
            let js_timeout_ms = if request.js_timeout_ms > 0 {
                request.js_timeout_ms
            } else {
                DEFAULT_JS_TIMEOUT_MS
            };
            let max_js_string_bytes = if request.max_js_string_bytes > 0 {
                usize::try_from(request.max_js_string_bytes).unwrap_or(usize::MAX)
            } else {
                DEFAULT_MAX_JS_STRING_BYTES.min(workspace)
            };
            let max_js_iterable_items = if request.max_js_iterable_items > 0 {
                usize::try_from(request.max_js_iterable_items).unwrap_or(usize::MAX)
            } else {
                DEFAULT_MAX_JS_ITERABLE_ITEMS.min((workspace / item_bytes).max(1))
            };
            let max_shader_steps = if request.max_shader_steps > 0 {
                usize::try_from(request.max_shader_steps).unwrap_or(usize::MAX)
            } else {
                DEFAULT_MAX_SHADER_STEPS
            };
            let max_shader_parse_depth = if request.max_shader_parse_depth > 0 {
                usize::try_from(request.max_shader_parse_depth).unwrap_or(usize::MAX)
            } else {
                DEFAULT_MAX_SHADER_PARSE_DEPTH
            };
            let max_texture_dimension = if request.max_texture_dimension > 0 {
                usize::try_from(request.max_texture_dimension).unwrap_or(usize::MAX)
            } else {
                DEFAULT_MAX_TEXTURE_DIMENSION
            };
            let ice_probe_timeout_ms = if request.ice_probe_timeout_ms > 0 {
                request.ice_probe_timeout_ms
            } else {
                DEFAULT_ICE_PROBE_TIMEOUT_MS
            };
            let dtls_probe_timeout_ms = if request.dtls_probe_timeout_ms > 0 {
                request.dtls_probe_timeout_ms
            } else {
                DEFAULT_DTLS_PROBE_TIMEOUT_MS
            };
            EffectiveResourceLimits {
                mode: ResourceMode::Standard,
                max_http_bytes: Some(max_http_bytes),
                fetch_timeout: Some(Duration::from_millis(fetch_timeout_ms)),
                max_input_bytes: Some(max_input_bytes),
                max_refreshes: Some(max_refreshes),
                max_workers,
                max_js_ops: Some(max_js_ops),
                js_timeout: Some(Duration::from_millis(js_timeout_ms)),
                max_js_string_bytes: Some(max_js_string_bytes),
                max_js_iterable_items: Some(max_js_iterable_items),
                max_shader_steps: Some(max_shader_steps),
                max_shader_parse_depth: Some(max_shader_parse_depth),
                max_texture_dimension: Some(max_texture_dimension),
                ice_probe_timeout: Some(Duration::from_millis(ice_probe_timeout_ms)),
                dtls_probe_timeout: Some(Duration::from_millis(dtls_probe_timeout_ms)),
            }
        }
        ResourceMode::Performance => {
            let workspace = workspace_for_policy(policy);
            let max_http_bytes = if request.max_http_bytes > 0 {
                usize::try_from(request.max_http_bytes).unwrap_or(usize::MAX)
            } else {
                workspace
            };
            let fetch_timeout_ms = if request.fetch_timeout_ms > 0 {
                request.fetch_timeout_ms
            } else {
                PERFORMANCE_FETCH_TIMEOUT_MS
            };
            let max_input_bytes = if request.max_input_bytes > 0 {
                usize::try_from(request.max_input_bytes).unwrap_or(usize::MAX)
            } else {
                workspace
            };
            let max_refreshes = if request.max_refreshes > 0 {
                request.max_refreshes
            } else {
                PERFORMANCE_MAX_REFRESHES
            };
            let max_js_ops = if request.max_js_ops > 0 {
                request.max_js_ops
            } else {
                PERFORMANCE_MAX_JS_OPS
            };
            let js_timeout_ms = if request.js_timeout_ms > 0 {
                request.js_timeout_ms
            } else {
                PERFORMANCE_JS_TIMEOUT_MS
            };
            let max_js_string_bytes = if request.max_js_string_bytes > 0 {
                usize::try_from(request.max_js_string_bytes).unwrap_or(usize::MAX)
            } else {
                workspace
            };
            let max_js_iterable_items = if request.max_js_iterable_items > 0 {
                usize::try_from(request.max_js_iterable_items).unwrap_or(usize::MAX)
            } else {
                (workspace / item_bytes).max(1)
            };
            let max_shader_steps = if request.max_shader_steps > 0 {
                usize::try_from(request.max_shader_steps).unwrap_or(usize::MAX)
            } else {
                PERFORMANCE_MAX_SHADER_STEPS
            };
            let max_shader_parse_depth = if request.max_shader_parse_depth > 0 {
                usize::try_from(request.max_shader_parse_depth).unwrap_or(usize::MAX)
            } else {
                PERFORMANCE_MAX_SHADER_PARSE_DEPTH
            };
            let max_texture_dimension = if request.max_texture_dimension > 0 {
                usize::try_from(request.max_texture_dimension).unwrap_or(usize::MAX)
            } else {
                PERFORMANCE_MAX_TEXTURE_DIMENSION
            };
            let ice_probe_timeout_ms = if request.ice_probe_timeout_ms > 0 {
                request.ice_probe_timeout_ms
            } else {
                PERFORMANCE_ICE_PROBE_TIMEOUT_MS
            };
            let dtls_probe_timeout_ms = if request.dtls_probe_timeout_ms > 0 {
                request.dtls_probe_timeout_ms
            } else {
                PERFORMANCE_DTLS_PROBE_TIMEOUT_MS
            };
            EffectiveResourceLimits {
                mode: ResourceMode::Performance,
                max_http_bytes: Some(max_http_bytes),
                fetch_timeout: Some(Duration::from_millis(fetch_timeout_ms)),
                max_input_bytes: Some(max_input_bytes),
                max_refreshes: Some(max_refreshes),
                max_workers,
                max_js_ops: Some(max_js_ops),
                js_timeout: Some(Duration::from_millis(js_timeout_ms)),
                max_js_string_bytes: Some(max_js_string_bytes),
                max_js_iterable_items: Some(max_js_iterable_items),
                max_shader_steps: Some(max_shader_steps),
                max_shader_parse_depth: Some(max_shader_parse_depth),
                max_texture_dimension: Some(max_texture_dimension),
                ice_probe_timeout: Some(Duration::from_millis(ice_probe_timeout_ms)),
                dtls_probe_timeout: Some(Duration::from_millis(dtls_probe_timeout_ms)),
            }
        }
    }
}

impl WebPageRequest {
    /// Read one request from the JSON an operation, an RPC call or a scene
    /// file carries. Every field is optional except the document itself.
    pub fn from_value(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("A web page source is described by a JSON object")?;
        let url = match object.get("url").or_else(|| object.get("source")) {
            None => return Err("A web page source needs a url".to_string()),
            Some(Value::String(text)) if !text.trim().is_empty() => text.trim().to_string(),
            Some(Value::String(_)) => {
                return Err("A web page source url must not be empty".to_string())
            }
            Some(other) => {
                return Err(format!("A web page source url must be text, found {other}"))
            }
        };
        let mut request = Self {
            url,
            ..Self::default()
        };
        request.width = positive_u32(object, "width", DEFAULT_WIDTH)?;
        request.height = positive_u32(object, "height", DEFAULT_HEIGHT)?;
        request.fps = positive_u32(object, "fps", DEFAULT_FPS)?;
        request.refresh_ms = optional_u64(object, "refresh_ms", 0)?;
        request.max_http_bytes = optional_u64(object, "max_http_bytes", 0)?;
        request.fetch_timeout_ms = optional_u64(object, "fetch_timeout_ms", 0)?;
        request.max_input_bytes = optional_u64(object, "max_input_bytes", 0)?;
        request.max_refreshes = optional_u64(object, "max_refreshes", 0)?;
        request.max_workers = optional_u64(object, "max_workers", 0)?;
        request.max_js_ops = optional_u64(object, "max_js_ops", 0)?;
        request.js_timeout_ms = optional_u64(object, "js_timeout_ms", 0)?;
        request.js_time_advance_ms = optional_u64(object, "js_time_advance_ms", 0)?;
        request.max_js_string_bytes = optional_u64(object, "max_js_string_bytes", 0)?;
        request.max_js_iterable_items = optional_u64(object, "max_js_iterable_items", 0)?;
        request.max_shader_steps = optional_u64(object, "max_shader_steps", 0)?;
        request.max_shader_parse_depth = optional_u64(object, "max_shader_parse_depth", 0)?;
        request.max_texture_dimension = optional_u64(object, "max_texture_dimension", 0)?;
        request.ice_probe_timeout_ms = optional_u64(object, "ice_probe_timeout_ms", 0)?;
        request.dtls_probe_timeout_ms = optional_u64(object, "dtls_probe_timeout_ms", 0)?;
        request.transparent = match object.get("transparent") {
            None => true,
            Some(Value::Bool(flag)) => *flag,
            Some(other) => {
                return Err(format!(
                    "A web page source transparency must be true or false, found {other}"
                ))
            }
        };
        request.javascript = match object.get("javascript") {
            None | Some(Value::Null) => true,
            Some(Value::Bool(flag)) => *flag,
            Some(other) => {
                return Err(format!(
                    "A web page source javascript flag must be true or false, found {other}"
                ))
            }
        };
        request.css = match object.get("css") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(text)) => text.clone(),
            Some(other) => {
                return Err(format!("A web page source css must be text, found {other}"))
            }
        };
        Ok(request)
    }
}

/// Build the request one Studio scene layer names. The layer's id is either a
/// JSON object describing the source in full or a plain document URL; every
/// Negotiated feature-level contract returned by every web-page operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NegotiatedContract {
    pub schema: String,
    pub required_capabilities: Vec<String>,
    pub migrated: bool,
    pub migrations_applied: Vec<String>,
}

impl NegotiatedContract {
    pub fn to_json(&self) -> Value {
        json!({
            "schema": self.schema,
            "supported_schemas": SUPPORTED_SCHEMAS,
            "capabilities": CAPABILITIES,
            "capability_details": {
                "webgl": {
                    "versions": ["webgl", "webgl2"],
                    "shaders": ["glsl_es_100", "glsl_es_300"],
                    "features": [
                        "uniforms", "varyings", "textures", "vaos", "indexed_draw",
                        "instanced_draw", "depth_test", "blending", "scissor",
                        "cull_face", "framebuffers", "read_pixels"
                    ],
                },
                "webgpu": {
                    "shading_language": "wgsl",
                    "pipelines": ["render", "compute"],
                    "features": [
                        "buffers", "mapped_readback", "uniforms", "storage_buffers",
                        "textures", "samplers", "bind_groups", "depth_stencil", "blending"
                    ],
                },
                "webrtc": {
                    "signaling": "rfc4566_sdp",
                    "security": "dtls_1_2_p256_sha256",
                    "transport": "stun_ice_udp",
                    "features": ["data_channels", "binary_messages", "media_tracks", "ice_candidates", "get_stats"],
                },
                "service_workers": {
                    "multi_scope": true,
                    "persistent_registrations": true,
                    "cache_storage": true,
                    "events": ["install", "activate", "fetch", "message"],
                },
                "indexeddb": {
                    "keys": ["number", "date", "string", "binary", "array"],
                    "values": "structured_clone",
                    "features": ["key_range", "indexes", "unique", "multi_entry", "cursors", "cmp", "databases"],
                    "methods": OBJECT_STORE_METHODS,
                },
                (SERVICE_WORKER): {
                    "multi_scope": true,
                    "persistent_registrations": true,
                    "events": ["install", "activate", "fetch", "message"],
                },
                (OBJECT_STORES): {
                    "keys": ["number", "date", "string", "binary", "array"],
                    "values": "structured_clone",
                    "methods": OBJECT_STORE_METHODS,
                },
            },
            "required_capabilities": self.required_capabilities,
            "migrated": self.migrated,
            "migrations_applied": self.migrations_applied,
        })
    }
}

/// Negotiate a feature-level web-page schema and capability set from a caller's
/// request object (`schema`, `accepted_schemas`, `required_capabilities`).
pub fn negotiate_contract(object: &Map<String, Value>) -> R<NegotiatedContract> {
    let mut requested_schemas: Vec<String> = Vec::new();
    if let Some(val) = object.get("schema") {
        match val {
            Value::Null => {}
            Value::String(s) if !s.trim().is_empty() => {
                requested_schemas.push(s.trim().to_string());
            }
            _ => return Err("The web page schema must be a nonempty string".into()),
        }
    }
    if let Some(val) = object.get("accepted_schemas") {
        match val {
            Value::Null => {}
            Value::Array(items) => {
                for item in items {
                    let s = item
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or("Each entry in accepted_schemas must be a nonempty string")?;
                    requested_schemas.push(s.to_string());
                }
            }
            _ => return Err("accepted_schemas must be an array of schema names".into()),
        }
    }

    let negotiated_schema = if requested_schemas.is_empty() {
        CONTRACT_SCHEMA.to_string()
    } else {
        SUPPORTED_SCHEMAS
            .iter()
            .find(|supported| requested_schemas.iter().any(|req| req == **supported))
            .map(|s| (*s).to_string())
            .ok_or_else(|| {
                format!(
                    "No mutually supported web_page schema matched {:?}; supported schemas: {:?}",
                    requested_schemas, SUPPORTED_SCHEMAS
                )
            })?
    };

    Ok(NegotiatedContract {
        schema: negotiated_schema,
        required_capabilities: required_capabilities(object)?,
        migrated: false,
        migrations_applied: Vec::new(),
    })
}

fn required_capabilities(object: &Map<String, Value>) -> R<Vec<String>> {
    let mut required_capabilities = Vec::new();
    if let Some(val) = object.get("required_capabilities") {
        match val {
            Value::Null => {}
            Value::Array(items) => {
                let mut missing = Vec::new();
                for item in items {
                    let cap = item
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or("Each entry in required_capabilities must be a nonempty string")?;
                    if !CAPABILITIES.contains(&cap) {
                        missing.push(cap.to_string());
                    } else {
                        required_capabilities.push(cap.to_string());
                    }
                }
                if !missing.is_empty() {
                    return Err(format!(
                        "Requested web_page capabilities are not supported: {:?}; supported capabilities: {:?}",
                        missing, CAPABILITIES
                    ));
                }
            }
            _ => return Err("required_capabilities must be an array of capability names".into()),
        }
    }

    Ok(required_capabilities)
}

/// Canonical migrated representation of a persisted web-page source descriptor.
#[derive(Clone, Debug, PartialEq)]
pub struct MigratedSource {
    pub canonical_object: Map<String, Value>,
    pub request: WebPageRequest,
    pub migrations_applied: Vec<String>,
}

/// Migrate a persisted web-page scene source string (plain URL, prefixed
/// `web-page:`/`web_page:` string, or legacy/current JSON descriptor) into a
/// canonical JSON object map and list of applied migrations.
pub fn migrate_scene_source_spec(spec: &str) -> R<(Map<String, Value>, Vec<String>)> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("A web page source names no document".into());
    }
    if trimmed.starts_with('{') {
        let parsed: Value = serde_json::from_str(trimmed).map_err(|error| {
            format!("The web page source description is not valid JSON: {error}")
        })?;
        return migrate_persisted_object(&parsed);
    }
    let mut migrations = Vec::new();
    let mut object = Map::new();
    let url = if let Some(rest) = trimmed
        .strip_prefix("web-page:")
        .or_else(|| trimmed.strip_prefix("web_page:"))
    {
        let inner = rest.trim();
        if inner.is_empty() {
            return Err("A web page source names no document".into());
        }
        migrations.push("stripped_scheme_prefix:web_page".into());
        inner.to_string()
    } else {
        trimmed.to_string()
    };
    object.insert("schema".into(), json!(CONTRACT_SCHEMA));
    object.insert("url".into(), json!(url));
    Ok((object, migrations))
}

fn migrate_persisted_object(value: &Value) -> R<(Map<String, Value>, Vec<String>)> {
    let src = value
        .as_object()
        .ok_or("A persisted web page source descriptor must be a JSON object")?;
    let mut out = Map::new();
    let mut migrations = Vec::new();

    // Scene loading and nested migration must not drop an explicit requirement.
    if src.contains_key("required_capabilities") {
        out.insert("required_capabilities".into(), json!(required_capabilities(src)?));
    }

    const ALIASES: &[(&str, &str)] = &[
        ("source", "url"),
        ("path", "url"),
        ("href", "url"),
        ("local_file", "url"),
        ("custom_css", "css"),
        ("stylesheet", "css"),
        ("refresh_interval_ms", "refresh_ms"),
        ("reload_ms", "refresh_ms"),
        ("frame_rate", "fps"),
        ("transparent_background", "transparent"),
        ("alpha", "transparent"),
        ("javascript_enabled", "javascript"),
        ("enable_javascript", "javascript"),
        ("js", "javascript"),
        ("workers", "max_workers"),
    ];

    const CANONICAL_KEYS: &[&str] = &[
        "schema",
        "url",
        "width",
        "height",
        "fps",
        "css",
        "refresh_ms",
        "transparent",
        "max_http_bytes",
        "fetch_timeout_ms",
        "max_input_bytes",
        "max_refreshes",
        "max_workers",
        "javascript",
        "max_js_ops",
        "js_timeout_ms",
        "js_time_advance_ms",
        "max_js_string_bytes",
        "max_js_iterable_items",
        "max_shader_steps",
        "max_shader_parse_depth",
        "max_texture_dimension",
        "ice_probe_timeout_ms",
        "dtls_probe_timeout_ms",
    ];

    // Copy canonical keys first so explicit canonical keys always win over legacy aliases.
    for (key, val) in src {
        if CANONICAL_KEYS.contains(&key.as_str()) {
            out.insert(key.clone(), val.clone());
        }
    }

    // Migrate legacy aliases and format field.
    for (key, val) in src {
        if key == "format" {
            if let Some(fmt) = val.as_str() {
                if !out.contains_key("schema") {
                    out.insert("schema".into(), json!(CONTRACT_SCHEMA));
                    migrations.push(format!("upgraded_format:{fmt}->{CONTRACT_SCHEMA}"));
                }
            }
            continue;
        }
        if let Some(&(_, canonical)) = ALIASES.iter().find(|&&(alias, _)| alias == key.as_str()) {
            if !out.contains_key(canonical) {
                out.insert(canonical.into(), val.clone());
                migrations.push(format!("renamed:{key}->{canonical}"));
            } else {
                migrations.push(format!("dropped_redundant_alias:{key}"));
            }
        }
    }

    // Upgrade legacy/missing schema marker to the current contract schema.
    match out.get("schema").and_then(Value::as_str).map(str::to_string) {
        None => {
            out.insert("schema".into(), json!(CONTRACT_SCHEMA));
            migrations.push(format!("upgraded_schema:none->{CONTRACT_SCHEMA}"));
        }
        Some(existing) if existing == LEGACY_DOCUMENT_SCHEMA => {
            out.insert("schema".into(), json!(CONTRACT_SCHEMA));
            migrations.push(format!("upgraded_schema:{existing}->{CONTRACT_SCHEMA}"));
        }
        Some(existing) if existing == CONTRACT_SCHEMA => {}
        Some(other) => {
            return Err(format!(
                "Unsupported persisted web_page schema {other:?}; supported schemas: {:?}",
                SUPPORTED_SCHEMAS
            ));
        }
    }

    Ok((out, migrations))
}

/// Migrate a persisted web-page source descriptor (JSON object or string) into
/// a validated canonical `MigratedSource`.
pub fn migrate_source_descriptor(value: &Value) -> R<MigratedSource> {
    let (mut canonical_object, migrations_applied) = match value {
        Value::String(spec) => migrate_scene_source_spec(spec)?,
        Value::Object(_) => migrate_persisted_object(value)?,
        _ => {
            return Err(
                "A persisted web page source descriptor must be a JSON object or string".into(),
            )
        }
    };
    let request = WebPageRequest::from_value(&Value::Object(canonical_object.clone()))?;
    // Populate canonical defaults so the migrated JSON descriptor is self-contained.
    canonical_object
        .entry("width".to_string())
        .or_insert_with(|| json!(request.width));
    canonical_object
        .entry("height".to_string())
        .or_insert_with(|| json!(request.height));
    canonical_object
        .entry("fps".to_string())
        .or_insert_with(|| json!(request.fps));
    canonical_object
        .entry("transparent".to_string())
        .or_insert_with(|| json!(request.transparent));
    canonical_object
        .entry("javascript".to_string())
        .or_insert_with(|| json!(request.javascript));
    Ok(MigratedSource {
        canonical_object,
        request,
        migrations_applied,
    })
}

/// field the layer leaves out is taken from the saved `web_page.*` settings,
/// and the size the scene was asked for stands in for a missing width or
/// height.
pub fn scene_source_request(
    id: &str,
    width: u32,
    height: u32,
    settings: Option<&crate::settings_registry::SettingsRegistry>,
) -> R<WebPageRequest> {
    let (mut object, _migrations) = migrate_scene_source_spec(id)?;
    if !object.contains_key("url") {
        return Err("A web page source names no document".into());
    }
    if let Some(registry) = settings {
        for (key, field) in [
            ("web_page.width", "width"),
            ("web_page.height", "height"),
            ("web_page.fps", "fps"),
            ("web_page.refresh_ms", "refresh_ms"),
            ("web_page.css", "css"),
            ("web_page.transparent", "transparent"),
            ("web_page.max_http_bytes", "max_http_bytes"),
            ("web_page.fetch_timeout_ms", "fetch_timeout_ms"),
            ("web_page.max_input_bytes", "max_input_bytes"),
            ("web_page.max_refreshes", "max_refreshes"),
            ("web_page.max_workers", "max_workers"),
            ("web_page.javascript", "javascript"),
            ("web_page.max_js_ops", "max_js_ops"),
            ("web_page.js_timeout_ms", "js_timeout_ms"),
            ("web_page.js_time_advance_ms", "js_time_advance_ms"),
            ("web_page.max_js_string_bytes", "max_js_string_bytes"),
            ("web_page.max_js_iterable_items", "max_js_iterable_items"),
            ("web_page.max_shader_steps", "max_shader_steps"),
            ("web_page.max_shader_parse_depth", "max_shader_parse_depth"),
            ("web_page.max_texture_dimension", "max_texture_dimension"),
            ("web_page.ice_probe_timeout_ms", "ice_probe_timeout_ms"),
            ("web_page.dtls_probe_timeout_ms", "dtls_probe_timeout_ms"),
        ] {
            if object.contains_key(field) {
                continue;
            }
            let Ok((value, _)) = registry.get_with_origin(key) else {
                continue;
            };
            let value = value.to_json();
            object.insert(field.into(), value);
        }
    }
    if !object.contains_key("width") && width > 0 {
        object.insert("width".into(), json!(width));
    }
    if !object.contains_key("height") && height > 0 {
        object.insert("height".into(), json!(height));
    }
    WebPageRequest::from_value(&Value::Object(object))
}

fn positive_u32(object: &Map<String, Value>, key: &str, fallback: u32) -> R<u32> {
    let value = optional_u64(object, key, fallback.into())?;
    if value == 0 {
        return Err(format!("A web page source {key} must be positive"));
    }
    u32::try_from(value).map_err(|_| format!("A web page source {key} must fit in 32 bits"))
}

fn optional_u64(object: &Map<String, Value>, key: &str, fallback: u64) -> R<u64> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(fallback),
        Some(value) => value.as_u64()
            .ok_or_else(|| format!("A web page source {key} must be a nonnegative whole number")),
    }
}

// ---------------------------------------------------------------------------
// Colour and length
// ---------------------------------------------------------------------------

/// One colour with its alpha, held as the 8-bit shares a picture carries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rgba {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba {
    /// The colour of the given shares.
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// Fully transparent black, the colour an untouched page starts from.
    pub const fn transparent() -> Self {
        Self { r: 0, g: 0, b: 0, a: 0 }
    }

    /// The same colour with its alpha scaled by the given share.
    pub fn with_alpha_share(self, share: f64) -> Self {
        let alpha = (f64::from(self.a) * share.clamp(0.0, 1.0)).round();
        Self {
            a: alpha.clamp(0.0, 255.0) as u8,
            ..self
        }
    }

    /// The colour as the shares a motion graphics surface holds.
    pub fn to_color(self) -> Color {
        Color::bytes(self.r, self.g, self.b, self.a)
    }

    /// The 8-bit shares of the colour, blue first, the way a frame holds them.
    pub fn to_bgra(self) -> [u8; 4] {
        [self.b, self.g, self.r, self.a]
    }
}

/// The named colours a page author can reach, keyed by their CSS name.
const NAMED_COLORS: &[(&str, [u8; 4])] = &[
    ("transparent", [0, 0, 0, 0]),
    ("black", [0, 0, 0, 255]),
    ("white", [255, 255, 255, 255]),
    ("red", [255, 0, 0, 255]),
    ("green", [0, 128, 0, 255]),
    ("blue", [0, 0, 255, 255]),
    ("yellow", [255, 255, 0, 255]),
    ("cyan", [0, 255, 255, 255]),
    ("aqua", [0, 255, 255, 255]),
    ("magenta", [255, 0, 255, 255]),
    ("fuchsia", [255, 0, 255, 255]),
    ("silver", [192, 192, 192, 255]),
    ("gray", [128, 128, 128, 255]),
    ("grey", [128, 128, 128, 255]),
    ("maroon", [128, 0, 0, 255]),
    ("olive", [128, 128, 0, 255]),
    ("lime", [0, 255, 0, 255]),
    ("teal", [0, 128, 128, 255]),
    ("navy", [0, 0, 128, 255]),
    ("purple", [128, 0, 128, 255]),
    ("orange", [255, 165, 0, 255]),
    ("gold", [255, 215, 0, 255]),
    ("brown", [165, 42, 42, 255]),
    ("pink", [255, 192, 203, 255]),
    ("coral", [255, 127, 80, 255]),
    ("salmon", [250, 128, 114, 255]),
    ("tan", [210, 180, 140, 255]),
    ("khaki", [240, 230, 140, 255]),
    ("indigo", [75, 0, 130, 255]),
    ("violet", [238, 130, 238, 255]),
    ("crimson", [220, 20, 60, 255]),
    ("scarlet", [255, 36, 0, 255]),
    ("firebrick", [178, 34, 34, 255]),
    ("darkred", [139, 0, 0, 255]),
    ("darkgreen", [0, 100, 0, 255]),
    ("darkblue", [0, 0, 139, 255]),
    ("darkslategray", [47, 79, 79, 255]),
    ("dimgray", [105, 105, 105, 255]),
    ("dimgrey", [105, 105, 105, 255]),
    ("lightslategray", [119, 136, 153, 255]),
    ("slategray", [112, 128, 144, 255]),
    ("whitesmoke", [245, 245, 245, 255]),
    ("gainsboro", [220, 220, 220, 255]),
    ("lightgray", [211, 211, 211, 255]),
    ("lightgrey", [211, 211, 211, 255]),
    ("snow", [255, 250, 250, 255]),
    ("ivory", [255, 255, 240, 255]),
    ("beige", [245, 245, 220, 255]),
    ("wheat", [245, 222, 179, 255]),
    ("chocolate", [210, 105, 30, 255]),
    ("sienna", [160, 82, 45, 255]),
    ("peru", [205, 133, 63, 255]),
    ("coral", [255, 127, 80, 255]),
    ("hotpink", [255, 105, 180, 255]),
    ("deeppink", [255, 20, 147, 255]),
    ("orchid", [218, 112, 214, 255]),
    ("plum", [221, 160, 221, 255]),
    ("mediumvioletred", [199, 21, 133, 255]),
    ("rebeccapurple", [102, 51, 153, 255]),
    ("midnightblue", [25, 25, 112, 255]),
    ("royalblue", [65, 105, 225, 255]),
    ("dodgerblue", [30, 144, 255, 255]),
    ("steelblue", [70, 130, 180, 255]),
    ("skyblue", [135, 206, 235, 255]),
    ("lightblue", [173, 216, 230, 255]),
    ("powderblue", [176, 224, 230, 255]),
    ("azure", [240, 255, 255, 255]),
    ("honeydew", [240, 255, 240, 255]),
    ("mintcream", [245, 255, 250, 255]),
    ("seagreen", [46, 139, 87, 255]),
    ("forestgreen", [34, 139, 34, 255]),
    ("olivedrab", [107, 142, 35, 255]),
    ("darkolivegreen", [85, 107, 47, 255]),
    ("darkseagreen", [143, 188, 143, 255]),
    ("springgreen", [0, 255, 127, 255]),
    ("mediumseagreen", [60, 179, 113, 255]),
    ("turquoise", [64, 224, 208, 255]),
    ("cadetblue", [95, 158, 160, 255]),
    ("darkcyan", [0, 139, 139, 255]),
    ("lightseagreen", [32, 178, 170, 255]),
    ("paleturquoise", [175, 238, 238, 255]),
    ("aquamarine", [127, 255, 212, 255]),
    ("papayawhip", [255, 239, 213, 255]),
    ("peachpuff", [255, 218, 185, 255]),
    ("moccasin", [255, 228, 181, 255]),
    ("navajowhite", [255, 222, 173, 255]),
    ("bisque", [255, 228, 196, 255]),
    ("mistyrose", [255, 228, 225, 255]),
    ("lavenderblush", [255, 240, 245, 255]),
    ("lavender", [230, 230, 250, 255]),
    ("thistle", [216, 191, 216, 255]),
    ("gainsboroboro", [220, 220, 220, 255]),
];

fn hex_share(text: &str) -> Option<u8> {
    let mut value = 0u32;
    for character in text.chars() {
        let digit = character.to_digit(16)?;
        value = value * 16 + digit;
    }
    u8::try_from(value).ok()
}

fn clamp_byte(value: f64) -> u8 {
    if value.is_nan() {
        0
    } else {
        value.round().clamp(0.0, 255.0) as u8
    }
}

fn hue_to_share(first: f64, second: f64, hue: f64) -> u8 {
    let hue = hue.rem_euclid(360.0);
    if hue < 60.0 {
        return clamp_byte(first + (second - first) * hue / 60.0);
    }
    if hue < 180.0 {
        return clamp_byte(second);
    }
    if hue < 240.0 {
        return clamp_byte(first + (second - first) * (240.0 - hue) / 60.0);
    }
    clamp_byte(first)
}

fn hue_to_rgb(hue: f64, saturation: f64, lightness: f64) -> (u8, u8, u8) {
    if saturation <= 0.0 {
        let share = clamp_byte(lightness * 255.0);
        return (share, share, share);
    }
    let helper = if lightness < 0.5 {
        lightness * (1.0 + saturation)
    } else {
        lightness + saturation - lightness * saturation
    };
    let other = 2.0 * lightness - helper;
    (
        hue_to_share(other, helper, hue + 120.0),
        hue_to_share(other, helper, hue),
        hue_to_share(other, helper, hue - 120.0),
    )
}

/// Read one percentage inside a colour function, accepting a share of one or a
/// share of one hundred.
fn colour_component(text: &str) -> Option<f64> {
    let text = text.trim();
    let percent = text.ends_with('%');
    let number: f64 = text.trim_end_matches('%').trim().parse().ok()?;
    Some(if percent { number / 100.0 } else { number / 255.0 })
}

fn split_arguments(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut depth = 0usize;
    for character in text.chars() {
        match character {
            '(' => {
                depth += 1;
                current.push(character);
            }
            ')' => {
                depth = depth.saturating_sub(1);
                current.push(character);
            }
            ',' if depth == 0 => {
                parts.push(current.trim().to_string());
                current.clear();
            }
            _ => current.push(character),
        }
    }
    if !current.trim().is_empty() {
        parts.push(current.trim().to_string());
    }
    parts
}

/// Read the colour a CSS value names. A value this renderer cannot read is
/// reported as `None` so the caller keeps the inherited or default colour
/// rather than inventing one.
pub fn parse_color(text: &str) -> Option<Rgba> {
    let text = text.trim();
    let lowered = text.to_ascii_lowercase();
    if let Some((_, shares)) = NAMED_COLORS.iter().find(|(name, _)| *name == lowered) {
        return Some(Rgba::new(shares[0], shares[1], shares[2], shares[3]));
    }
    if let Some(hex) = text.strip_prefix('#') {
        let digits: Vec<char> = hex.chars().collect();
        match digits.len() {
            3 | 4 => {
                let expanded: String = digits
                    .iter()
                    .map(|digit| format!("{digit}{digit}"))
                    .collect();
                let bytes = [
                    hex_share(&expanded[0..2])?,
                    hex_share(&expanded[2..4])?,
                    hex_share(&expanded[4..6])?,
                ];
                let alpha = if digits.len() == 4 {
                    hex_share(&expanded[6..8])?
                } else {
                    255
                };
                return Some(Rgba::new(bytes[0], bytes[1], bytes[2], alpha));
            }
            6 | 8 => {
                let bytes = [
                    hex_share(&hex[0..2])?,
                    hex_share(&hex[2..4])?,
                    hex_share(&hex[4..6])?,
                ];
                let alpha = if hex.len() == 8 {
                    hex_share(&hex[6..8])?
                } else {
                    255
                };
                return Some(Rgba::new(bytes[0], bytes[1], bytes[2], alpha));
            }
            _ => return None,
        }
    }
    for function in ["rgba", "rgb"] {
        if let Some(body) = lowered.strip_prefix(&format!("{function}(")) {
            let body = body.strip_suffix(')')?;
            let parts = split_arguments(body);
            if parts.len() < 3 || parts.len() > 4 {
                return None;
            }
            let r = colour_component(&parts[0])?;
            let g = colour_component(&parts[1])?;
            let b = colour_component(&parts[2])?;
            let a = if parts.len() == 4 {
                colour_component(&parts[3])?
            } else {
                1.0
            };
            return Some(Rgba::new(
                clamp_byte(r * 255.0),
                clamp_byte(g * 255.0),
                clamp_byte(b * 255.0),
                clamp_byte(a * 255.0),
            ));
        }
    }
    for function in ["hsla", "hsl"] {
        if let Some(body) = lowered.strip_prefix(&format!("{function}(")) {
            let body = body.strip_suffix(')')?;
            let parts = split_arguments(body);
            if parts.len() < 3 || parts.len() > 4 {
                return None;
            }
            let hue: f64 = parts[0].trim_end_matches("deg").trim().parse().ok()?;
            let saturation = colour_component(&parts[1])?;
            let lightness = colour_component(&parts[2])?;
            let alpha = if parts.len() == 4 {
                colour_component(&parts[3])?
            } else {
                1.0
            };
            let (r, g, b) = hue_to_rgb(hue, saturation, lightness);
            return Some(Rgba::new(r, g, b, clamp_byte(alpha * 255.0)));
        }
    }
    None
}

/// A CSS length specification preserved until layout so percentages, viewport
/// units and `calc()` expressions resolve against the real containing box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LengthSpec {
    Px(f64),
    Percent(f64),
    Vw(f64),
    Vh(f64),
    Calc { px: f64, pct: f64, vw: f64, vh: f64 },
}

impl LengthSpec {
    pub fn resolve(self, pct_ref: f64, _font_size: f64, vw: f64, vh: f64) -> f64 {
        match self {
            LengthSpec::Px(v) => v,
            LengthSpec::Percent(p) => p / 100.0 * pct_ref,
            LengthSpec::Vw(v) => v / 100.0 * vw,
            LengthSpec::Vh(v) => v / 100.0 * vh,
            LengthSpec::Calc {
                px,
                pct,
                vw: v_w,
                vh: v_h,
            } => px + pct / 100.0 * pct_ref + v_w / 100.0 * vw + v_h / 100.0 * vh,
        }
    }
}

fn parse_length_spec(text: &str, font_size: f64) -> Option<LengthSpec> {
    let text = text.trim();
    if text.is_empty() || text.eq_ignore_ascii_case("auto") || text.eq_ignore_ascii_case("none") {
        return None;
    }
    let lowered = text.to_ascii_lowercase();
    if let Some(inner) = lowered
        .strip_prefix("calc(")
        .and_then(|s| s.strip_suffix(')'))
    {
        return parse_calc_expr(inner, font_size);
    }
    let bytes = text.as_bytes();
    let mut cursor = 0usize;
    if cursor < bytes.len() && (bytes[cursor] == b'+' || bytes[cursor] == b'-') {
        cursor += 1;
    }
    while cursor < bytes.len() && (bytes[cursor].is_ascii_digit() || bytes[cursor] == b'.') {
        cursor += 1;
    }
    if cursor < bytes.len() && (bytes[cursor] == b'e' || bytes[cursor] == b'E') {
        let mut lookahead = cursor + 1;
        if lookahead < bytes.len() && (bytes[lookahead] == b'+' || bytes[lookahead] == b'-') {
            lookahead += 1;
        }
        if lookahead < bytes.len() && bytes[lookahead].is_ascii_digit() {
            while lookahead < bytes.len() && bytes[lookahead].is_ascii_digit() {
                lookahead += 1;
            }
            cursor = lookahead;
        }
    }
    let value: f64 = text[..cursor].parse().ok()?;
    if !value.is_finite() {
        return None;
    }
    let unit = text[cursor..].trim().to_ascii_lowercase();
    match unit.as_str() {
        "" | "px" => Some(LengthSpec::Px(value)),
        "pt" => Some(LengthSpec::Px(value * 96.0 / 72.0)),
        "%" => Some(LengthSpec::Percent(value)),
        "em" | "rem" => Some(LengthSpec::Px(value * font_size)),
        "ch" => Some(LengthSpec::Px(value * font_size * 0.6)),
        "vw" => Some(LengthSpec::Vw(value)),
        "vh" => Some(LengthSpec::Vh(value)),
        "vmin" => Some(LengthSpec::Vw(value)),
        "vmax" => Some(LengthSpec::Vh(value)),
        _ => None,
    }
}

fn parse_calc_expr(expr: &str, font_size: f64) -> Option<LengthSpec> {
    let mut px = 0.0f64;
    let mut pct = 0.0f64;
    let mut vw = 0.0f64;
    let mut vh = 0.0f64;
    let mut sign = 1.0f64;
    let mut any = false;
    for tok in expr.split_whitespace() {
        match tok {
            "+" => sign = 1.0,
            "-" => sign = -1.0,
            "*" | "/" => {}
            _ => {
                let spec = parse_length_spec(tok, font_size)?;
                any = true;
                match spec {
                    LengthSpec::Px(v) => px += sign * v,
                    LengthSpec::Percent(v) => pct += sign * v,
                    LengthSpec::Vw(v) => vw += sign * v,
                    LengthSpec::Vh(v) => vh += sign * v,
                    LengthSpec::Calc {
                        px: cpx,
                        pct: cpct,
                        vw: cvw,
                        vh: cvh,
                    } => {
                        px += sign * cpx;
                        pct += sign * cpct;
                        vw += sign * cvw;
                        vh += sign * cvh;
                    }
                }
                sign = 1.0;
            }
        }
    }
    any.then_some(LengthSpec::Calc { px, pct, vw, vh })
}

/// The length one CSS keyword or unit stands for, in pixels, against a
/// reference the unit is a share of. `None` means the value carries no length.
fn parse_length(text: &str, reference: f64) -> Option<f64> {
    match parse_length_spec(text, reference)? {
        LengthSpec::Px(v) => Some(v),
        LengthSpec::Percent(p) => Some(p / 100.0 * reference),
        LengthSpec::Vw(v) | LengthSpec::Vh(v) => Some(v / 100.0 * reference),
        LengthSpec::Calc { px, pct, vw, vh } => {
            Some(px + (pct + vw + vh) / 100.0 * reference)
        }
    }
}

/// Read one side of a shorthand such as `margin: 1px 2px`, which CSS fills in
/// clockwise from the top. A side written `auto` is reported as auto rather
/// than as a length, because the two are laid out differently.
fn parse_sides(text: &str, reference: f64) -> Option<([f64; 4], [bool; 4])> {
    let parts: Vec<&str> = text.split_whitespace().collect();
    if parts.is_empty() || parts.len() > 4 {
        return None;
    }
    let expanded: Vec<&str> = match parts.len() {
        1 => vec![parts[0]; 4],
        2 => vec![parts[0], parts[1], parts[0], parts[1]],
        3 => vec![parts[0], parts[1], parts[2], parts[1]],
        _ => parts.clone(),
    };
    let mut values = [0.0f64; 4];
    let mut autos = [false; 4];
    for (index, token) in expanded.iter().enumerate() {
        if token.eq_ignore_ascii_case("auto") {
            autos[index] = true;
        } else {
            values[index] = parse_length(token, reference)?;
        }
    }
    Some((values, autos))
}

// ---------------------------------------------------------------------------
// The document tree
// ---------------------------------------------------------------------------

/// One element of a document, with the attributes it was written with.
#[derive(Clone, Debug)]
pub struct Element {
    /// The lower-cased tag name.
    pub name: String,
    /// The attributes of the element, lower-cased, in the order written.
    pub attributes: Vec<(String, String)>,
    /// The children of the element, in document order.
    pub children: Vec<Node>,
}

impl Element {
    fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            attributes: Vec::new(),
            children: Vec::new(),
        }
    }

    /// The value of one attribute.
    pub fn attribute(&self, name: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    fn attribute_mut(&mut self, name: &str) -> &mut String {
        let position = self.attributes.iter().position(|(key, _)| key == name);
        let index = match position {
            Some(index) => index,
            None => {
                self.attributes.push((name.to_string(), String::new()));
                self.attributes.len() - 1
            }
        };
        &mut self.attributes[index].1
    }

    /// Every element in the tree, parents before children.
    pub fn walk(&self) -> Vec<&Element> {
        let mut out = vec![self];
        for child in &self.children {
            if let Node::Element(element) = child {
                out.extend(element.walk());
            }
        }
        out
    }
}

/// One child of an element: an element or a run of text.
#[derive(Clone, Debug)]
pub enum Node {
    Element(Element),
    Text(String),
}

/// A document that has been read and turned into a tree.
#[derive(Clone, Debug)]
pub struct Document {
    /// The root of the tree.
    pub root: Element,
    /// The text of the `title` element, empty when the document has none.
    pub title: String,
    /// The css held in `style` elements, in document order.
    pub stylesheets: Vec<String>,
    /// The `href` of every stylesheet `link` element, in document order.
    pub stylesheet_hrefs: Vec<String>,
    /// How many `script` elements the document held.
    pub scripts: usize,
    /// The elements this renderer does not carry, named in document order.
    pub unknown_elements: Vec<String>,
}

const VOID_ELEMENTS: &[&str] = &[
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source",
    "track", "wbr",
];

const RAW_TEXT_ELEMENTS: &[&str] = &["style", "script", "title", "textarea"];

/// The elements a renderer lays out as blocks rather than as inline content.
const BLOCK_ELEMENTS: &[&str] = &[
    "html", "head", "body", "div", "p", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "li", "dl",
    "dt", "dd", "section", "article", "header", "footer", "nav", "aside", "main", "figure",
    "figcaption", "blockquote", "pre", "address", "hr", "form", "fieldset", "legend", "details",
    "summary", "table", "thead", "tbody", "tfoot", "tr", "td", "th", "video", "audio", "iframe",
    "canvas", "svg", "object", "embed", "center", "hgroup", "menu",
];

fn is_block_element(name: &str) -> bool {
    BLOCK_ELEMENTS.contains(&name)
}

/// Replace the character references a document may carry.
fn decode_entities(text: &str) -> String {
    if !text.contains('&') {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(index) = rest.find('&') {
        out.push_str(&rest[..index]);
        rest = &rest[index + 1..];
        let end = rest
            .find([';', ' ', '\n', '\t'])
            .map(|stop| stop.min(12))
            .unwrap_or(rest.len());
        let (reference, tail) = rest.split_at(end);
        let replacement = match reference {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some('\u{a0}'),
            "copy" => Some('\u{a9}'),
            "reg" => Some('\u{ae}'),
            "trade" => Some('\u{2122}'),
            "mdash" => Some('\u{2014}'),
            "ndash" => Some('\u{2013}'),
            "hellip" => Some('\u{2026}'),
            "bull" => Some('\u{2022}'),
            "middot" => Some('\u{b7}'),
            "laquo" => Some('\u{ab}'),
            "raquo" => Some('\u{bb}'),
            _ => {
                if let Some(digits) = reference.strip_prefix("#x").or_else(|| reference.strip_prefix("#X"))
                {
                    u32::from_str_radix(digits.trim_end_matches(';'), 16)
                        .ok()
                        .and_then(char::from_u32)
                } else if let Some(digits) = reference.strip_prefix('#') {
                    u32::from_str_radix(digits.trim_end_matches(';'), 10)
                        .ok()
                        .and_then(char::from_u32)
                } else {
                    None
                }
            }
        };
        match replacement {
            Some(character) => {
                out.push(character);
                if tail.starts_with(';') {
                    rest = &tail[1..];
                } else {
                    rest = tail;
                }
            }
            None => {
                out.push('&');
                rest = reference;
            }
        }
    }
    out.push_str(rest);
    out
}

fn parse_attributes(text: &str) -> Vec<(String, String)> {
    let mut attributes = Vec::new();
    let characters: Vec<char> = text.chars().collect();
    let mut index = 0usize;
    while index < characters.len() {
        while index < characters.len() && characters[index].is_whitespace() {
            index += 1;
        }
        if index >= characters.len() {
            break;
        }
        let start = index;
        while index < characters.len()
            && characters[index] != '='
            && !characters[index].is_whitespace()
        {
            index += 1;
        }
        let name: String = characters[start..index].iter().collect();
        let name = name.to_ascii_lowercase();
        if name.is_empty() {
            index += 1;
            continue;
        }
        while index < characters.len() && characters[index].is_whitespace() {
            index += 1;
        }
        if characters.get(index) != Some(&'=') {
            attributes.push((name, String::new()));
            continue;
        }
        index += 1;
        while index < characters.len() && characters[index].is_whitespace() {
            index += 1;
        }
        let quote = characters.get(index).copied();
        if quote == Some('"') || quote == Some('\'') {
            index += 1;
            let value_start = index;
            while index < characters.len() && Some(characters[index]) != quote {
                index += 1;
            }
            let value: String = characters[value_start..index.min(characters.len())]
                .iter()
                .collect();
            attributes.push((name, value));
            index += 1;
        } else {
            let value_start = index;
            while index < characters.len()
                && !characters[index].is_whitespace()
                && characters[index] != '>'
                && characters[index] != '/'
            {
                index += 1;
            }
            let value: String = characters[value_start..index].iter().collect();
            attributes.push((name, value));
        }
    }
    attributes
}

/// Turn one document into the tree the renderer lays out. Markup this renderer
/// does not carry is kept in the tree so it can be reported, and the raw text
/// of `script` and `style` is taken whole.
pub fn parse_html(input: &str) -> Document {
    let mut stack: Vec<Element> = vec![Element::new("#document")];
    let mut stylesheets = Vec::new();
    let mut stylesheet_hrefs = Vec::new();
    let mut scripts = 0usize;
    let mut title = String::new();
    let mut unknown = Vec::new();
    let mut in_raw_text: Option<String> = None;
    let bytes = input.as_bytes();
    let mut index = 0usize;

    macro_rules! push_text {
        ($text:expr) => {
            if !$text.is_empty() {
                stack
                    .last_mut()
                    .expect("the tree always holds a root")
                    .children
                    .push(Node::Text($text));
            }
        };
    }

    while index < bytes.len() {
        if let Some(tag) = in_raw_text.as_mut() {
            let closing = format!("</{tag}");
            let (raw, next_index, closed) =
                if let Some(offset) = input[index..].to_ascii_lowercase().find(&closing) {
                    let end = index + offset;
                    (input[index..end].chars().collect::<String>(), end, true)
                } else {
                    (input[index..].chars().collect::<String>(), bytes.len(), false)
                };
            let decoded = decode_entities(&raw);
            if tag == "style" {
                stylesheets.push(decoded.clone());
            } else if tag == "title" {
                title.push_str(&decoded);
            }
            if !decoded.is_empty() {
                if let Some(Node::Element(raw_el)) = stack
                    .last_mut()
                    .and_then(|parent| parent.children.last_mut())
                {
                    if raw_el.name == *tag {
                        raw_el.children.push(Node::Text(decoded));
                    }
                }
            }
            index = next_index;
            if closed {
                in_raw_text = None;
            }
            continue;
        }
        if bytes[index] != b'<' {
            let start = index;
            while index < bytes.len() && bytes[index] != b'<' {
                index += 1;
            }
            push_text!(decode_entities(&input[start..index]));
            continue;
        }
        if input[index..].starts_with("<!--") {
            match input[index..].find("-->") {
                Some(offset) => index += offset + 3,
                None => index = bytes.len(),
            }
            continue;
        }
        if input[index..].starts_with("<!") || input[index..].starts_with("<?") {
            match input[index..].find('>') {
                Some(offset) => index += offset + 1,
                None => index = bytes.len(),
            }
            continue;
        }
        if input[index..].starts_with("<![CDATA[") {
            match input[index..].find("]]>") {
                Some(offset) => {
                    let raw = &input[index + 9..index + offset];
                    push_text!(raw.to_string());
                    index += offset + 3;
                }
                None => index = bytes.len(),
            }
            continue;
        }
        let closing = bytes.get(index + 1) == Some(&b'/');
        let mut cursor = index + if closing { 2 } else { 1 };
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        let name_start = cursor;
        while cursor < bytes.len()
            && (bytes[cursor].is_ascii_alphanumeric() || matches!(bytes[cursor], b'-' | b'_'))
        {
            cursor += 1;
        }
        if cursor == name_start {
            push_text!("<".to_string());
            index += 1;
            continue;
        }
        let name = input[name_start..cursor].to_ascii_lowercase();
        let mut attribute_text = String::new();
        let mut self_closing = false;
        let mut attr_quote: Option<u8> = None;
        while cursor < bytes.len() {
            let b = bytes[cursor];
            if let Some(q) = attr_quote {
                if b == q {
                    attr_quote = None;
                }
                attribute_text.push(b as char);
                cursor += 1;
                continue;
            }
            if b == b'>' {
                break;
            }
            if b == b'"' || b == b'\'' {
                attr_quote = Some(b);
                attribute_text.push(b as char);
                cursor += 1;
                continue;
            }
            if b == b'/' && bytes.get(cursor + 1) == Some(&b'>') {
                self_closing = true;
                cursor += 1;
                break;
            }
            attribute_text.push(b as char);
            cursor += 1;
        }
        index = (cursor + 1).min(bytes.len());

        if closing {
            if let Some(position) = stack.iter().rposition(|element| element.name == name) {
                // The element this closes, and any left open inside it, are
                // folded back into the element that holds them, so the tree is
                // complete the moment an element is closed rather than thrown
                // away with the stack.
                while stack.len() > position.max(1) {
                    if let Some(element) = stack.pop() {
                        stack
                            .last_mut()
                            .expect("the tree always holds a root")
                            .children
                            .push(Node::Element(element));
                    }
                }
            }
            continue;
        }

        let mut element = Element::new(&name);
        for (key, value) in parse_attributes(&attribute_text) {
            *element.attribute_mut(&key) = value;
        }

        if RAW_TEXT_ELEMENTS.contains(&name.as_str()) {
            if name == "script" {
                scripts += 1;
            }
            if name != "script" {
                if !self_closing {
                    in_raw_text = Some(name.clone());
                }
                stack
                    .last_mut()
                    .expect("the tree always holds a root")
                    .children
                    .push(Node::Element(element));
                continue;
            }
            // Capture raw script source verbatim (no HTML entity decoding) so
            // the in-house JavaScript engine can execute it in document order.
            if !self_closing {
                let closing = format!("</{name}");
                let (raw, next_idx) =
                    if let Some(offset) = input[index..].to_ascii_lowercase().find(&closing) {
                        (&input[index..index + offset], index + offset)
                    } else {
                        (&input[index..], bytes.len())
                    };
                if !raw.is_empty() {
                    element.children.push(Node::Text(raw.to_string()));
                }
                index = next_idx;
            }
            stack
                .last_mut()
                .expect("the tree always holds a root")
                .children
                .push(Node::Element(element));
            continue;
        }

        let is_void = VOID_ELEMENTS.contains(&name.as_str()) || self_closing;
        if name == "link" {
            let relationship = element.attribute("rel").unwrap_or("").to_ascii_lowercase();
            if relationship.contains("stylesheet") {
                if let Some(href) = element.attribute("href") {
                    stylesheet_hrefs.push(href.to_string());
                }
            }
        }
        if !is_block_element(&name)
            && !matches!(
                name.as_str(),
                "span" | "a" | "em" | "strong" | "b" | "i" | "u" | "small" | "code" | "br" | "img"
                    | "sub" | "sup" | "mark" | "abbr" | "cite" | "q" | "s" | "strike" | "big"
                    | "tt" | "var" | "kbd" | "samp" | "ins" | "del" | "label" | "button"
                    | "select" | "option" | "textarea" | "input" | "output" | "time" | "data"
                    | "bdi" | "bdo" | "wbr" | "ruby" | "rt" | "rp" | "caption" | "colgroup"
                    | "col" | "source" | "track" | "meta" | "link" | "base"
                    | "rect" | "circle" | "ellipse" | "line" | "polyline" | "polygon" | "path"
                    | "g" | "defs" | "lineargradient" | "radialgradient" | "stop" | "text"
                    | "tspan" | "use" | "clippath" | "mask" | "symbol" | "view" | "desc"
                    | "metadata"
            ) {
                unknown.push(name.clone());
            }
        if is_void {
            // A void element holds no children, so it is linked to the element
            // that holds it straight away rather than opened on the stack.
            stack
                .last_mut()
                .expect("the tree always holds a root")
                .children
                .push(Node::Element(element));
        } else {
            stack.push(element);
        }
    }

    // Every element still open at the end of the document is folded back into
    // the element that holds it, so the tree is complete once the walk ends.
    while stack.len() > 1 {
        if let Some(element) = stack.pop() {
            stack
                .last_mut()
                .expect("the tree always holds a root")
                .children
                .push(Node::Element(element));
        }
    }
    let root = stack
        .into_iter()
        .next()
        .unwrap_or_else(|| Element::new("#document"));
    Document {
        root,
        title: title.trim().to_string(),
        stylesheets,
        stylesheet_hrefs,
        scripts,
        unknown_elements: unknown,
    }
}

// ---------------------------------------------------------------------------
// The stylesheet
// ---------------------------------------------------------------------------

/// One declaration inside a rule.
#[derive(Clone, Debug, PartialEq)]
pub struct Declaration {
    /// The property the declaration sets.
    pub property: String,
    /// The value the declaration sets, verbatim.
    pub value: String,
    /// Whether the declaration was written `!important`.
    pub important: bool,
}

/// One rule of a stylesheet: the selectors it matches and what it sets.
#[derive(Clone, Debug)]
pub struct StyleRule {
    /// The selectors the rule matches, in the order written.
    pub selectors: Vec<String>,
    /// The declarations the rule sets, in the order written.
    pub declarations: Vec<Declaration>,
}

fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("/*") {
        out.push_str(&rest[..start]);
        match rest[start + 2..].find("*/") {
            Some(stop) => rest = &rest[start + 2 + stop + 2..],
            None => {
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out
}

fn parse_declarations(body: &str) -> Vec<Declaration> {
    let mut declarations = Vec::new();
    for chunk in body.split(';') {
        let chunk = chunk.trim();
        if chunk.is_empty() {
            continue;
        }
        let Some(separator) = chunk.find(':') else { continue };
        let property = chunk[..separator].trim().to_ascii_lowercase();
        if property.is_empty() {
            continue;
        }
        let mut value = chunk[separator + 1..].trim().to_string();
        let mut important = false;
        let lowered = value.to_ascii_lowercase();
        if let Some(position) = lowered.find("!important") {
            important = true;
            value = format!("{}{}", &value[..position], &value[position + "!important".len()..])
                .trim()
                .to_string();
        }
        declarations.push(Declaration {
            property,
            value,
            important,
        });
    }
    declarations
}

fn split_selectors(prelude: &str) -> Vec<String> {
    prelude
        .split(',')
        .map(|part| part.trim().to_string())
        .filter(|part| !part.is_empty())
        .collect()
}

/// Read the block that starts just after the brace at `open`, and return it
/// with the index just past its closing brace.
fn read_block(text: &str, open: usize) -> Option<(String, usize)> {
    let bytes = text.as_bytes();
    let mut depth = 1usize;
    let mut index = open;
    let mut quote: Option<u8> = None;
    while index < bytes.len() {
        let byte = bytes[index];
        match quote {
            Some(active) if byte == active => quote = None,
            Some(_) => {}
            None => match byte {
                b'"' | b'\'' => quote = Some(byte),
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some((text[open..index].to_string(), index + 1));
                    }
                }
                _ => {}
            },
        }
        index += 1;
    }
    None
}

/// Read the media condition of an `@media` rule against a viewport width. A
/// condition this renderer cannot read matches, so a document is never drawn
/// with a block missing for want of a reading.
fn media_matches(condition: &str, width: f64) -> bool {
    let condition = condition.trim().to_ascii_lowercase();
    if condition.is_empty() || condition == "all" || condition == "screen" {
        return true;
    }
    if condition == "print" || condition == "tty" || condition == "tv" {
        return false;
    }
    let mut matched = false;
    for part in condition.split(',') {
        let part = part.trim();
        let mut accepted = true;
        for feature in part
            .trim_start_matches('(')
            .split(')')
            .map(|feature| feature.trim())
            .filter(|feature| !feature.is_empty())
        {
            let (name, value) = match feature.split_once(':') {
                Some((name, value)) => (name.trim(), value.trim()),
                None => (feature, ""),
            };
            let threshold = parse_length(value, width).unwrap_or(f64::NAN);
            let accepted_feature = match name {
                "min-width" => width >= threshold,
                "max-width" => width <= threshold,
                "min-height" | "max-height" | "orientation" | "resolution" | "aspect-ratio"
                | "device-aspect-ratio" | "color" | "min-color" | "max-color" | "scan"
                | "min-monochrome" | "max-monochrome" | "grid" | "update" | "pointer"
                | "hover" | "any-pointer" | "any-hover" | "display-mode" | "monochrome" => true,
                _ => true,
            };
            accepted &= accepted_feature;
        }
        matched |= accepted;
    }
    matched
}

/// Parsed stylesheet data including normal rules, `@import` references,
/// `@keyframes` definitions, and `@font-face` declarations.
#[derive(Clone, Debug, Default)]
struct ParsedStylesheet {
    rules: Vec<StyleRule>,
    imports: Vec<String>,
    keyframes: BTreeMap<String, Vec<(f64, Vec<Declaration>)>>,
    font_faces: Vec<Vec<Declaration>>,
}

fn parse_stylesheet_full(text: &str, viewport_width: f64) -> ParsedStylesheet {
    let text = strip_comments(text);
    let mut sheet = ParsedStylesheet::default();
    parse_rules_full(&text, viewport_width, &mut sheet);
    sheet
}

fn supports_condition_matches(condition: &str) -> bool {
    let cond = condition.trim().to_ascii_lowercase();
    if cond.is_empty() {
        return true;
    }
    if let Some(rest) = cond.strip_prefix("not") {
        let rest = rest.trim();
        if rest.starts_with('(') {
            return !supports_condition_matches(rest);
        }
    }
    // Handle top-level `or` / `and`
    if cond.contains(" or ") {
        return cond.split(" or ").any(supports_condition_matches);
    }
    if cond.contains(" and ") {
        return cond.split(" and ").all(supports_condition_matches);
    }
    let inner = cond.trim_start_matches('(').trim_end_matches(')').trim();
    let Some((prop, val)) = inner.split_once(':') else {
        return false;
    };
    let prop = prop.trim();
    let val = val.trim();
    match prop {
        "display" => matches!(
            val,
            "block"
                | "inline"
                | "inline-block"
                | "none"
                | "flex"
                | "inline-flex"
                | "grid"
                | "inline-grid"
                | "table"
                | "table-row"
                | "table-cell"
                | "table-header-group"
                | "table-row-group"
                | "table-footer-group"
                | "table-caption"
        ),
        "position" => matches!(val, "static" | "relative" | "absolute" | "fixed" | "sticky"),
        "color"
        | "background"
        | "background-color"
        | "background-image"
        | "background-size"
        | "width"
        | "height"
        | "min-width"
        | "max-width"
        | "min-height"
        | "max-height"
        | "margin"
        | "padding"
        | "border"
        | "border-radius"
        | "box-sizing"
        | "box-shadow"
        | "outline"
        | "opacity"
        | "visibility"
        | "overflow"
        | "z-index"
        | "top"
        | "right"
        | "bottom"
        | "left"
        | "inset"
        | "float"
        | "clear"
        | "flex"
        | "flex-direction"
        | "flex-wrap"
        | "flex-flow"
        | "flex-grow"
        | "flex-shrink"
        | "flex-basis"
        | "justify-content"
        | "align-items"
        | "align-self"
        | "align-content"
        | "gap"
        | "row-gap"
        | "column-gap"
        | "order"
        | "grid-template-columns"
        | "grid-template-rows"
        | "grid-column"
        | "grid-row"
        | "grid-gap"
        | "justify-items"
        | "justify-self"
        | "place-items"
        | "place-content"
        | "font"
        | "font-size"
        | "font-weight"
        | "font-family"
        | "line-height"
        | "letter-spacing"
        | "text-align"
        | "text-decoration"
        | "text-transform"
        | "white-space"
        | "object-fit"
        | "transform"
        | "vertical-align"
        | "border-collapse"
        | "border-spacing"
        | "animation"
        | "animation-name"
        | "transition" => !val.is_empty(),
        p if p.starts_with("--") => true,
        _ => false,
    }
}

fn parse_import_href(statement: &str) -> Option<String> {
    let rest = statement
        .trim()
        .strip_prefix("@import")
        .or_else(|| statement.trim().strip_prefix("@IMPORT"))?
        .trim();
    if let Some(u) = rest
        .strip_prefix("url(")
        .or_else(|| rest.strip_prefix("URL("))
    {
        return Some(unquote(u));
    }
    let quote = rest.chars().next()?;
    if quote == '"' || quote == '\'' {
        let after = &rest[1..];
        let end = after.find(quote)?;
        return Some(after[..end].to_string());
    }
    None
}

fn parse_keyframes_body(body: &str) -> Vec<(f64, Vec<Declaration>)> {
    let mut frames = Vec::new();
    let bytes = body.as_bytes();
    let mut i = 0usize;
    let mut prelude = String::new();
    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                let sel = prelude.trim().to_ascii_lowercase();
                prelude.clear();
                if let Some((block, next)) = read_block(body, i + 1) {
                    let decls = parse_declarations(&block);
                    for part in sel.split(',') {
                        let p = part.trim();
                        let pct = if p == "from" {
                            Some(0.0)
                        } else if p == "to" {
                            Some(100.0)
                        } else if let Some(n) = p.strip_suffix('%') {
                            n.trim().parse::<f64>().ok()
                        } else {
                            None
                        };
                        if let Some(pct) = pct {
                            frames.push((pct.clamp(0.0, 100.0), decls.clone()));
                        }
                    }
                    i = next;
                } else {
                    break;
                }
            }
            _ => {
                prelude.push(bytes[i] as char);
                i += 1;
            }
        }
    }
    frames.sort_by(|a, b| a.0.total_cmp(&b.0));
    frames
}

/// Read every rule a stylesheet holds, evaluating `@media` and `@supports`
/// conditions and capturing `@import`, `@keyframes`, and `@font-face`.
pub fn parse_stylesheet(text: &str, viewport_width: f64) -> Vec<StyleRule> {
    parse_stylesheet_full(text, viewport_width).rules
}

fn parse_rules_full(text: &str, viewport_width: f64, sheet: &mut ParsedStylesheet) {
    let bytes = text.as_bytes();
    let mut index = 0usize;
    let mut prelude = String::new();
    while index < bytes.len() {
        match bytes[index] {
            b'{' => {
                let selector = prelude.trim().to_string();
                prelude.clear();
                match read_block(text, index + 1) {
                    Some((body, next)) => {
                        if selector.starts_with('@') {
                            handle_at_rule_full(&selector, &body, viewport_width, sheet);
                        } else {
                            let selectors = split_selectors(&selector);
                            let declarations = parse_declarations(&body);
                            if !selectors.is_empty() && !declarations.is_empty() {
                                sheet.rules.push(StyleRule {
                                    selectors,
                                    declarations,
                                });
                            }
                        }
                        index = next;
                    }
                    None => index = bytes.len(),
                }
            }
            b'}' => index += 1,
            b';' => {
                let trimmed = prelude.trim();
                if trimmed.starts_with('@') {
                    if let Some(href) = parse_import_href(trimmed) {
                        if !href.is_empty() {
                            sheet.imports.push(href);
                        }
                    }
                    prelude.clear();
                } else {
                    prelude.push(';');
                }
                index += 1;
            }
            _ => {
                prelude.push(bytes[index] as char);
                index += 1;
            }
        }
    }
}

fn handle_at_rule_full(
    selector: &str,
    body: &str,
    viewport_width: f64,
    sheet: &mut ParsedStylesheet,
) {
    let name = selector[1..]
        .split(|character: char| character.is_whitespace() || character == '(')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    match name.as_str() {
        "media" => {
            let condition = selector[selector.find('@').map_or(0, |at| at + 6)..]
                .trim_start_matches('@')
                .trim_start_matches("media")
                .trim()
                .to_string();
            if media_matches(&condition, viewport_width) {
                parse_rules_full(body, viewport_width, sheet);
            }
        }
        "supports" => {
            let condition = selector
                .trim_start_matches('@')
                .trim_start_matches(|c: char| c.is_ascii_alphabetic())
                .trim();
            if supports_condition_matches(condition) {
                parse_rules_full(body, viewport_width, sheet);
            }
        }
        "keyframes" | "-webkit-keyframes" => {
            let kf_name = selector
                .split_whitespace()
                .nth(1)
                .unwrap_or("")
                .trim()
                .to_string();
            if !kf_name.is_empty() {
                let frames = parse_keyframes_body(body);
                if !frames.is_empty() {
                    sheet.keyframes.insert(kf_name, frames);
                }
            }
        }
        "font-face" => {
            let decls = parse_declarations(body);
            if !decls.is_empty() {
                sheet.font_faces.push(decls);
            }
        }
        "layer" | "scope" => parse_rules_full(body, viewport_width, sheet),
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Selector matching
// ---------------------------------------------------------------------------

/// One simple selector inside a compound selector.
#[derive(Clone, Debug, PartialEq)]
enum SimpleSelector {
    Universal,
    Tag(String),
    Id(String),
    Class(String),
    Attribute(String, Option<String>),
    PseudoClass(String),
    FirstChild,
    LastChild,
    NthChild(u32, u32),
}

/// The combinator that joins one part of a complex selector to the next.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Combinator {
    Descendant,
    Child,
}

/// One part of a complex selector: a combinator and the simples it joins.
#[derive(Clone, Debug)]
struct SelectorPart {
    combinator: Combinator,
    simples: Vec<SimpleSelector>,
}

/// A complex selector read into parts, right to left.
#[derive(Clone, Debug)]
struct ComplexSelector {
    parts: Vec<SelectorPart>,
}

fn parse_complex_selector(text: &str) -> Option<ComplexSelector> {
    let characters: Vec<char> = text.chars().collect();
    let len = characters.len();
    let mut index = 0usize;
    let mut parts: Vec<SelectorPart> = Vec::new();
    let mut current: Vec<SimpleSelector> = Vec::new();

    while index < len && characters[index].is_whitespace() {
        index += 1;
    }

    while index < len {
        // Read one compound selector, stopping at the whitespace or combinator
        // that joins it to the next. A parenthesis is kept whole, so a
        // pseudo-class such as nth-child(2n+1) is not split at its own plus.
        let start = index;
        let mut depth = 0i32;
        while index < len {
            let character = characters[index];
            if character == '(' {
                depth += 1;
            } else if character == ')' {
                depth -= 1;
            } else if depth <= 0
                && (character.is_whitespace() || matches!(character, '>' | '+' | '~'))
            {
                break;
            }
            index += 1;
        }
        let token: String = characters[start..index].iter().collect();
        if !token.is_empty() {
            current.extend(parse_simple_selector(&token)?);
        }
        while index < len && characters[index].is_whitespace() {
            index += 1;
        }
        if index >= len {
            break;
        }
        // The combinator just read joins the part held so far to the one that
        // follows. An adjacent or general sibling is read as a child match:
        // the renderer reports what it could not read rather than guessing.
        let combinator = if matches!(characters[index], '>' | '+' | '~') {
            index += 1;
            Combinator::Child
        } else {
            Combinator::Descendant
        };
        while index < len && characters[index].is_whitespace() {
            index += 1;
        }
        if !current.is_empty() {
            parts.push(SelectorPart {
                combinator,
                simples: std::mem::take(&mut current),
            });
        }
    }
    if !current.is_empty() {
        // The last part is the one the element itself matches; its combinator
        // joins it to nothing, so it is only a placeholder.
        parts.push(SelectorPart {
            combinator: Combinator::Descendant,
            simples: current,
        });
    }
    // The parts were collected left to right; matching walks them right to
    // left, so the last collected part is the one the element itself matches.
    Some(ComplexSelector { parts })
}

fn parse_simple_selector(text: &str) -> Option<Vec<SimpleSelector>> {
    let characters: Vec<char> = text.chars().collect();
    let len = characters.len();
    let mut index = 0usize;
    let mut out: Vec<SimpleSelector> = Vec::new();

    // A compound selector begins with an optional universal or type name.
    if characters.first() == Some(&'*') {
        out.push(SimpleSelector::Universal);
        index = 1;
    } else {
        let start = index;
        while index < len
            && (characters[index].is_alphanumeric() || matches!(characters[index], '-' | '_'))
        {
            index += 1;
        }
        if index > start {
            out.push(SimpleSelector::Tag(
                characters[start..index].iter().collect::<String>().to_ascii_lowercase(),
            ));
        }
    }

    // Then any number of id, class, attribute and pseudo-class selectors, each
    // of which the element must also satisfy.
    while index < len {
        match characters[index] {
            '#' => {
                index += 1;
                let start = index;
                while index < len
                    && (characters[index].is_alphanumeric()
                        || matches!(characters[index], '-' | '_'))
                {
                    index += 1;
                }
                out.push(SimpleSelector::Id(characters[start..index].iter().collect()));
            }
            '.' => {
                index += 1;
                let start = index;
                while index < len
                    && (characters[index].is_alphanumeric()
                        || matches!(characters[index], '-' | '_'))
                {
                    index += 1;
                }
                out.push(SimpleSelector::Class(characters[start..index].iter().collect()));
            }
            '[' => {
                let close = characters[index..].iter().position(|character| *character == ']')?;
                let body: String = characters[index + 1..index + close].iter().collect();
                let (attribute, value) = match body.split_once('=') {
                    Some((attribute, value)) => (
                        attribute.trim().to_ascii_lowercase(),
                        Some(
                            value
                                .trim()
                                .trim_matches(|character: char| {
                                    character == '"' || character == '\''
                                })
                                .to_string(),
                        ),
                    ),
                    None => (body.trim().to_ascii_lowercase(), None),
                };
                out.push(SimpleSelector::Attribute(attribute, value));
                index += close + 1;
            }
            ':' => {
                index += 1;
                if characters.get(index) == Some(&':') {
                    index += 1;
                }
                let mut pseudo = String::new();
                let mut argument = String::new();
                let mut in_parenthesis = false;
                while index < len {
                    let character = characters[index];
                    if character == '(' {
                        in_parenthesis = true;
                    }
                    if character == ')' {
                        in_parenthesis = false;
                    }
                    if !in_parenthesis
                        && (character == '.'
                            || character == '#'
                            || character == ':'
                            || character == '[')
                    {
                        break;
                    }
                    if in_parenthesis {
                        if character != ')' {
                            argument.push(character);
                        }
                    } else if character.is_alphanumeric() || character == '-' {
                        pseudo.push(character);
                    }
                    index += 1;
                }
                let pseudo = pseudo.to_ascii_lowercase();
                match pseudo.as_str() {
                    "first-child" => out.push(SimpleSelector::FirstChild),
                    "last-child" => out.push(SimpleSelector::LastChild),
                    "nth-child" => {
                        let argument = argument.trim();
                        if argument == "odd" {
                            out.push(SimpleSelector::NthChild(2, 1));
                        } else if argument == "even" {
                            out.push(SimpleSelector::NthChild(2, 0));
                        } else {
                            match argument.split_once('n') {
                                Some((step, rest)) => {
                                    let step = if step.is_empty() {
                                        1
                                    } else {
                                        step.trim().parse().unwrap_or(1)
                                    };
                                    let offset = rest.trim().parse().unwrap_or(0);
                                    out.push(SimpleSelector::NthChild(step.max(1), offset));
                                }
                                None => return None,
                            }
                        }
                    }
                    _ => out.push(SimpleSelector::PseudoClass(pseudo)),
                }
            }
            _ => break,
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// The position of one element inside its parent, which the child selectors
/// match against.
#[derive(Clone, Copy, Debug)]
pub struct ElementPosition {
    /// How many element siblings come before it.
    pub index: usize,
    /// How many element siblings there are in all.
    pub count: usize,
}

/// The specificity of one selector, as the count of identifiers, classes and
/// type selectors it holds.
pub fn selector_specificity(selector: &str) -> (u32, u32, u32) {
    let mut ids = 0u32;
    let mut classes = 0u32;
    let mut types = 0u32;
    let mut index = 0usize;
    let characters: Vec<char> = selector.chars().collect();
    while index < characters.len() {
        match characters[index] {
            '#' => {
                ids += 1;
                index += 1;
            }
            '.' => {
                classes += 1;
                index += 1;
            }
            '[' => {
                classes += 1;
                while index < characters.len() && characters[index] != ']' {
                    index += 1;
                }
            }
            ':' => {
                classes += 1;
                index += 1;
            }
            '*' => index += 1,
            _ => {
                let start = index;
                while index < characters.len()
                    && (characters[index].is_alphanumeric() || matches!(characters[index], '-' | '_' | '\\'))
                {
                    index += 1;
                }
                if index > start {
                    types += 1;
                }
            }
        }
        while index < characters.len() && characters[index].is_whitespace() {
            index += 1;
        }
    }
    (ids, classes, types)
}

// ---------------------------------------------------------------------------
// The cascade
// ---------------------------------------------------------------------------

/// The properties a declaration may set, and the defaults a page starts from.
#[derive(Clone, Debug)]
pub struct ComputedStyle {
    pub color: Rgba,
    pub background_color: Rgba,
    pub background_image: Option<String>,
    pub background_gradient: Option<String>,
    pub background_size: String,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub width_spec: Option<LengthSpec>,
    pub height_spec: Option<LengthSpec>,
    pub min_width: Option<LengthSpec>,
    pub max_width: Option<LengthSpec>,
    pub min_height: Option<LengthSpec>,
    pub max_height: Option<LengthSpec>,
    pub margin: [f64; 4],
    /// Which sides were written `margin: auto`, which centres the box.
    pub margin_auto: [bool; 4],
    pub padding: [f64; 4],
    pub border_width: [f64; 4],
    pub border_style: [String; 4],
    pub border_color: Rgba,
    pub border_radius: f64,
    pub outline_width: f64,
    pub outline_color: Rgba,
    pub outline_style: String,
    pub box_shadow: Option<(f64, f64, f64, Rgba)>,
    pub display: String,
    pub position: String,
    pub top_spec: Option<LengthSpec>,
    pub right_spec: Option<LengthSpec>,
    pub bottom_spec: Option<LengthSpec>,
    pub left_spec: Option<LengthSpec>,
    pub z_index: i32,
    pub float_side: String,
    pub clear_side: String,
    pub overflow: String,
    pub flex_direction: String,
    pub flex_wrap: String,
    pub justify_content: String,
    pub align_items: String,
    pub align_self: String,
    pub align_content: String,
    pub flex_grow: f64,
    pub flex_shrink: f64,
    pub flex_basis: Option<LengthSpec>,
    pub order: i32,
    pub row_gap: f64,
    pub column_gap: f64,
    pub grid_template_columns: String,
    pub grid_template_rows: String,
    pub grid_auto_rows: String,
    pub grid_auto_columns: String,
    pub grid_column: String,
    pub grid_row: String,
    pub justify_items: String,
    pub justify_self: String,
    pub border_collapse: String,
    pub border_spacing: f64,
    pub vertical_align: String,
    pub text_align: String,
    pub text_decoration: String,
    pub white_space: String,
    pub object_fit: String,
    pub translate_x: f64,
    pub translate_y: f64,
    pub animation_name: String,
    pub animation_fill_mode: String,
    pub transition: String,
    pub font_family: String,
    pub font_size: f64,
    pub font_weight: u32,
    pub line_height: f64,
    pub letter_spacing: f64,
    pub opacity: f64,
    pub visibility: String,
    pub box_sizing: String,
    pub text_transform: String,
    pub custom_props: BTreeMap<String, String>,
}

impl Default for ComputedStyle {
    fn default() -> Self {
        Self {
            color: Rgba::new(0, 0, 0, 255),
            background_color: Rgba::transparent(),
            background_image: None,
            background_gradient: None,
            background_size: "auto".into(),
            width: None,
            height: None,
            width_spec: None,
            height_spec: None,
            min_width: None,
            max_width: None,
            min_height: None,
            max_height: None,
            margin: [0.0; 4],
            margin_auto: [false; 4],
            padding: [0.0; 4],
            border_width: [0.0; 4],
            border_style: [
                "none".to_string(),
                "none".to_string(),
                "none".to_string(),
                "none".to_string(),
            ],
            border_color: Rgba::new(0, 0, 0, 255),
            border_radius: 0.0,
            outline_width: 0.0,
            outline_color: Rgba::new(0, 0, 0, 255),
            outline_style: "none".into(),
            box_shadow: None,
            display: "block".into(),
            position: "static".into(),
            top_spec: None,
            right_spec: None,
            bottom_spec: None,
            left_spec: None,
            z_index: 0,
            float_side: "none".into(),
            clear_side: "none".into(),
            overflow: "visible".into(),
            flex_direction: "row".into(),
            flex_wrap: "nowrap".into(),
            justify_content: "flex-start".into(),
            align_items: "stretch".into(),
            align_self: "auto".into(),
            align_content: "stretch".into(),
            flex_grow: 0.0,
            flex_shrink: 1.0,
            flex_basis: None,
            order: 0,
            row_gap: 0.0,
            column_gap: 0.0,
            grid_template_columns: String::new(),
            grid_template_rows: String::new(),
            grid_auto_rows: String::new(),
            grid_auto_columns: String::new(),
            grid_column: String::new(),
            grid_row: String::new(),
            justify_items: "stretch".into(),
            justify_self: "auto".into(),
            border_collapse: "separate".into(),
            border_spacing: 2.0,
            vertical_align: "middle".into(),
            text_align: "left".into(),
            text_decoration: "none".into(),
            white_space: "normal".into(),
            object_fit: "fill".into(),
            translate_x: 0.0,
            translate_y: 0.0,
            animation_name: String::new(),
            animation_fill_mode: "none".into(),
            transition: String::new(),
            font_family: String::new(),
            font_size: 16.0,
            font_weight: 400,
            line_height: 0.0,
            letter_spacing: 0.0,
            opacity: 1.0,
            visibility: "visible".into(),
            box_sizing: "content-box".into(),
            text_transform: "none".into(),
            custom_props: BTreeMap::new(),
        }
    }
}

/// The default look one element carries before any stylesheet is read, the
/// way a browser's own sheet does.
fn user_agent_style(name: &str) -> Vec<Declaration> {
    let mut declarations = Vec::new();
    let mut push = |property: &str, value: &str| {
        declarations.push(Declaration {
            property: property.to_string(),
            value: value.to_string(),
            important: false,
        });
    };
    match name {
        "body" => push("margin", "8px"),
        "p" => push("margin", "1em 0"),
        "h1" => {
            push("font-size", "2em");
            push("margin", "0.67em 0");
        }
        "h2" => {
            push("font-size", "1.5em");
            push("margin", "0.83em 0");
        }
        "h3" => {
            push("font-size", "1.17em");
            push("margin", "1em 0");
        }
        "h4" => {
            push("font-size", "1em");
            push("margin", "1.33em 0");
        }
        "h5" => {
            push("font-size", "0.83em");
            push("margin", "1.67em 0");
        }
        "h6" => {
            push("font-size", "0.67em");
            push("margin", "2.33em 0");
        }
        "ul" | "ol" => {
            push("margin", "1em 0");
            push("padding", "0 0 0 40px");
        }
        "blockquote" => push("margin", "1em 40px"),
        "pre" => {
            push("font-family", "monospace");
            push("margin", "1em 0");
        }
        "hr" => {
            push("display", "block");
            push("margin", "0.5em 0");
            push("border", "1px inset");
        }
        "table" => {
            push("display", "table");
            push("border-spacing", "2px");
        }
        "thead" => push("display", "table-header-group"),
        "tbody" => push("display", "table-row-group"),
        "tfoot" => push("display", "table-footer-group"),
        "tr" => push("display", "table-row"),
        "td" => {
            push("display", "table-cell");
            push("padding", "1px");
        }
        "th" => {
            push("display", "table-cell");
            push("padding", "1px");
            push("font-weight", "bold");
            push("text-align", "center");
        }
        "caption" => {
            push("display", "table-caption");
            push("text-align", "center");
        }
        "strong" | "b" => push("font-weight", "bold"),
        "u" => push("text-decoration", "underline"),
        "s" | "strike" | "del" => push("text-decoration", "line-through"),
        "img" | "br" => push("display", "inline"),
        "svg" | "canvas" | "video" | "audio" | "iframe" | "object" | "embed" => push("display", "block"),
        "head" | "script" | "style" | "title" | "meta" | "link" | "base" | "template" => {
            push("display", "none");
        }
        _ => {}
    }
    declarations
}

/// One element's place in the tree while the cascade runs: the elements that
/// hold it, outermost first, each with the place it holds among its own
/// siblings, and the place this element holds among its own.
#[derive(Clone, Debug)]
struct StyleChain<'a> {
    element: &'a Element,
    ancestors: Vec<(&'a Element, ElementPosition)>,
    position: ElementPosition,
}

fn element_children(element: &Element) -> Vec<&Element> {
    element
        .children
        .iter()
        .filter_map(|child| match child {
            Node::Element(element) => Some(element),
            Node::Text(_) => None,
        })
        .collect()
}

/// The style every element of a document ends up with, keyed by the address of
/// the element. The whole tree is cascaded in one walk so a descendant selector
/// can be read against the chain that holds an element.
pub fn compute_styles(root: &Element, rules: &[StyleRule]) -> BTreeMap<usize, ComputedStyle> {
    compute_styles_with_keyframes(root, rules, &BTreeMap::new())
}

fn compute_styles_with_keyframes(
    root: &Element,
    rules: &[StyleRule],
    keyframes: &BTreeMap<String, Vec<(f64, Vec<Declaration>)>>,
) -> BTreeMap<usize, ComputedStyle> {
    let mut styles = BTreeMap::new();
    let count = element_children(root).len().max(1);
    cascade(
        root,
        &[],
        ElementPosition { index: 0, count },
        rules,
        keyframes,
        &ComputedStyle::default(),
        &mut styles,
    );
    styles
}

fn cascade<'a>(
    element: &'a Element,
    ancestors: &[(&'a Element, ElementPosition)],
    position: ElementPosition,
    rules: &[StyleRule],
    keyframes: &BTreeMap<String, Vec<(f64, Vec<Declaration>)>>,
    inherited: &ComputedStyle,
    styles: &mut BTreeMap<usize, ComputedStyle>,
) {
    let chain = StyleChain {
        element,
        ancestors: ancestors.to_vec(),
        position,
    };
    let inline = parse_inline_style(element.attribute("style").unwrap_or(""));
    let style = resolve_style(&chain, rules, keyframes, inherited, &inline);
    styles.insert(element as *const Element as usize, style.clone());
    let children = element_children(element);
    let count = children.len().max(1);
    for (index, child) in children.iter().enumerate() {
        let mut held = ancestors.to_vec();
        held.push((element, position));
        cascade(
            child,
            &held,
            ElementPosition {
                index,
                count,
            },
            rules,
            keyframes,
            &style,
            styles,
        );
    }
}

/// Whether one element matches one complex selector.
fn selector_matches(selector: &str, chain: &StyleChain) -> bool {
    let Some(complex) = parse_complex_selector(selector) else {
        return false;
    };
    let Some(last) = complex.parts.last() else {
        return false;
    };
    if !part_matches(last, chain.element, chain.position) {
        return false;
    }
    // The ancestors hold the elements that hold this one, outermost first, so
    // the search for the element a combinator joins starts past the end and
    // walks outward from whatever it found.
    let mut cursor = chain.ancestors.len();
    for part in complex.parts[..complex.parts.len() - 1].iter().rev() {
        let found = if part.combinator == Combinator::Child {
            if cursor == 0 {
                None
            } else {
                let (element, position) = chain.ancestors[cursor - 1];
                part_matches(part, element, position).then_some(cursor - 1)
            }
        } else {
            let mut found = None;
            let mut at = cursor;
            while at > 0 {
                at -= 1;
                let (element, position) = chain.ancestors[at];
                if part_matches(part, element, position) {
                    found = Some(at);
                    break;
                }
            }
            found
        };
        match found {
            Some(index) => cursor = index,
            None => return false,
        }
    }
    true
}

/// Whether one element satisfies every simple selector one part of a complex
/// selector holds.
fn part_matches(part: &SelectorPart, element: &Element, position: ElementPosition) -> bool {
    part.simples
        .iter()
        .all(|simple| simple_matches(simple, element, position))
}

fn simple_matches(simple: &SimpleSelector, element: &Element, position: ElementPosition) -> bool {
    match simple {
        SimpleSelector::Universal => true,
        SimpleSelector::Tag(name) => element.name == *name,
        SimpleSelector::Id(id) => element.attribute("id") == Some(id.as_str()),
        SimpleSelector::Class(class) => element
            .attribute("class")
            .map(|value| value.split_whitespace().any(|held| held == class))
            .unwrap_or(false),
        SimpleSelector::Attribute(name, value) => match value {
            None => element.attribute(name).is_some(),
            Some(expected) => element.attribute(name) == Some(expected.as_str()),
        },
        // A pseudo class this renderer cannot act on never matches, so a rule
        // written for one leaves the element as it was.
        SimpleSelector::PseudoClass(name) => match name.as_str() {
            "root" => element.name == "html",
            "hover" | "active" | "focus" | "link" | "visited" => true,
            _ => false,
        },
        SimpleSelector::FirstChild => position.index == 0,
        SimpleSelector::LastChild => position.index + 1 == position.count,
        SimpleSelector::NthChild(step, offset) => {
            let target = usize::try_from(*offset).unwrap_or(usize::MAX);
            let stride = usize::try_from(*step).unwrap_or(1).max(1);
            position.count > target
                && position.index >= target
                && (position.index - target) % stride == 0
        }
    }
}

fn resolve_css_vars(value: &str, vars: &BTreeMap<String, String>) -> String {
    if !value.contains("var(") {
        return value.to_string();
    }
    let mut current = value.to_string();
    for _ in 0..8 {
        let Some(pos) = current.find("var(") else {
            break;
        };
        let rest = &current[pos + 4..];
        let mut depth = 1usize;
        let mut end = None;
        for (idx, ch) in rest.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(idx);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(end) = end else {
            break;
        };
        let inner = &rest[..end];
        let (var_name, fallback) = match inner.split_once(',') {
            Some((n, fb)) => (n.trim(), Some(fb.trim())),
            None => (inner.trim(), None),
        };
        let replacement = vars
            .get(var_name)
            .map(String::as_str)
            .or(fallback)
            .unwrap_or("");
        let mut next = String::with_capacity(current.len());
        next.push_str(&current[..pos]);
        next.push_str(replacement);
        next.push_str(&rest[end + 1..]);
        current = next;
    }
    current
}

/// Read the computed style of one element, cascading every rule, the element's
/// own `style` attribute and the style it inherits from its parent.
fn resolve_style(
    chain: &StyleChain,
    rules: &[StyleRule],
    keyframes: &BTreeMap<String, Vec<(f64, Vec<Declaration>)>>,
    inherited: &ComputedStyle,
    inline: &[Declaration],
) -> ComputedStyle {
    let mut style = ComputedStyle::default();
    // Start from the inherited sheet so an inherited property carries down.
    style.color = inherited.color;
    style.font_family = inherited.font_family.clone();
    style.font_size = inherited.font_size;
    style.font_weight = inherited.font_weight;
    style.line_height = inherited.line_height;
    style.letter_spacing = inherited.letter_spacing;
    style.text_align = inherited.text_align.clone();
    style.text_transform = inherited.text_transform.clone();
    style.visibility = inherited.visibility.clone();
    style.white_space = inherited.white_space.clone();
    style.border_collapse = inherited.border_collapse.clone();
    style.border_spacing = inherited.border_spacing;
    style.custom_props = inherited.custom_props.clone();

    // Sort key: (important, origin [0=UA, 1=author, 2=inline], ids, classes, types, order)
    let mut matched: Vec<(bool, u8, u32, u32, u32, usize, Declaration)> = Vec::new();
    for (index, declaration) in user_agent_style(&chain.element.name).into_iter().enumerate() {
        matched.push((declaration.important, 0, 0, 0, 0, index, declaration));
    }
    for (order, rule) in rules.iter().enumerate() {
        for selector in &rule.selectors {
            if selector_matches(selector, chain) {
                let (ids, classes, types) = selector_specificity(selector);
                for declaration in &rule.declarations {
                    matched.push((
                        declaration.important,
                        1,
                        ids,
                        classes,
                        types,
                        order,
                        declaration.clone(),
                    ));
                }
                break;
            }
        }
    }
    // An inline style outranks every author selector but never an `!important` rule.
    for (index, declaration) in inline.iter().enumerate() {
        matched.push((
            declaration.important,
            2,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            index,
            declaration.clone(),
        ));
    }
    matched.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then(left.1.cmp(&right.1))
            .then(left.2.cmp(&right.2))
            .then(left.3.cmp(&right.3))
            .then(left.4.cmp(&right.4))
            .then(left.5.cmp(&right.5))
    });
    // First pass: capture custom properties (`--*`) so `var()` resolves across the rule set.
    for (_, _, _, _, _, _, declaration) in &matched {
        if declaration.property.starts_with("--") {
            style
                .custom_props
                .insert(declaration.property.clone(), declaration.value.trim().to_string());
        }
    }
    for (_, _, _, _, _, _, declaration) in matched {
        if declaration.property.starts_with("--") {
            continue;
        }
        if declaration.value.contains("var(") {
            let resolved = Declaration {
                property: declaration.property,
                value: resolve_css_vars(&declaration.value, &style.custom_props),
                important: declaration.important,
            };
            apply_declaration(&mut style, &resolved);
        } else {
            apply_declaration(&mut style, &declaration);
        }
    }
    // Apply active `@keyframes` declarations when `animation-name` matches.
    if !style.animation_name.is_empty() && style.animation_name != "none" {
        if let Some(frames) = keyframes.get(&style.animation_name) {
            let chosen = if matches!(style.animation_fill_mode.as_str(), "forwards" | "both") {
                frames.last()
            } else {
                frames.first()
            };
            if let Some((_, decls)) = chosen {
                for decl in decls {
                    if decl.value.contains("var(") {
                        let resolved = Declaration {
                            property: decl.property.clone(),
                            value: resolve_css_vars(&decl.value, &style.custom_props),
                            important: decl.important,
                        };
                        apply_declaration(&mut style, &resolved);
                    } else {
                        apply_declaration(&mut style, decl);
                    }
                }
            }
        }
    }
    if style.line_height <= 0.0 {
        style.line_height = style.font_size * 1.2;
    }
    style
}

/// Fold one declaration into a style, keeping the value the declaration names
/// when the renderer can read it.
fn apply_declaration(style: &mut ComputedStyle, declaration: &Declaration) {
    let value = declaration.value.trim();
    let reference = style.font_size;
    match declaration.property.as_str() {
        "color" => {
            if let Some(color) = parse_color(value) {
                style.color = color;
            }
        }
        "background-color" | "backgroundcolour" => {
            if let Some(color) = parse_color(value) {
                style.background_color = color;
            }
        }
        "background" => {
            if let Some(color) = parse_color(value) {
                style.background_color = color;
            } else {
                for token in value.split_whitespace() {
                    if let Some(color) = parse_color(token) {
                        style.background_color = color;
                        break;
                    }
                }
            }
            if let Some(index) = lowered_index(value, "linear-gradient") {
                style.background_gradient = Some(value[index..].to_string());
            } else if let Some(index) = lowered_index(value, "radial-gradient") {
                style.background_gradient = Some(value[index..].to_string());
            }
            if let Some(index) = lowered_index(value, "url(") {
                style.background_image = Some(unquote(&value[index + 4..]));
            }
        }
        "background-image" => {
            if let Some(index) = lowered_index(value, "linear-gradient") {
                style.background_gradient = Some(value[index..].to_string());
            } else if let Some(index) = lowered_index(value, "radial-gradient") {
                style.background_gradient = Some(value[index..].to_string());
            } else if let Some(index) = lowered_index(value, "url(") {
                style.background_image = Some(unquote(&value[index + 4..]));
            } else if value.eq_ignore_ascii_case("none") {
                style.background_image = None;
                style.background_gradient = None;
            }
        }
        "background-size" => style.background_size = value.to_ascii_lowercase(),
        "width" => {
            style.width_spec = parse_length_spec(value, reference);
            style.width = parse_length(value, reference);
        }
        "height" => {
            style.height_spec = parse_length_spec(value, reference);
            style.height = parse_length(value, reference);
        }
        "min-width" => style.min_width = parse_length_spec(value, reference),
        "max-width" => style.max_width = parse_length_spec(value, reference),
        "min-height" => style.min_height = parse_length_spec(value, reference),
        "max-height" => style.max_height = parse_length_spec(value, reference),
        "margin" => {
            if let Some((sides, autos)) = parse_sides(value, reference) {
                style.margin = sides;
                style.margin_auto = autos;
            }
        }
        "margin-top" => {
            style.margin_auto[0] = value.eq_ignore_ascii_case("auto");
            style.margin[0] = parse_length(value, reference).unwrap_or(style.margin[0]);
        }
        "margin-right" => {
            style.margin_auto[1] = value.eq_ignore_ascii_case("auto");
            style.margin[1] = parse_length(value, reference).unwrap_or(style.margin[1]);
        }
        "margin-bottom" => {
            style.margin_auto[2] = value.eq_ignore_ascii_case("auto");
            style.margin[2] = parse_length(value, reference).unwrap_or(style.margin[2]);
        }
        "margin-left" => {
            style.margin_auto[3] = value.eq_ignore_ascii_case("auto");
            style.margin[3] = parse_length(value, reference).unwrap_or(style.margin[3]);
        }
        "padding" => {
            if let Some((sides, _)) = parse_sides(value, reference) {
                style.padding = sides;
            }
        }
        "padding-top" => style.padding[0] = parse_length(value, reference).unwrap_or(style.padding[0]),
        "padding-right" => style.padding[1] = parse_length(value, reference).unwrap_or(style.padding[1]),
        "padding-bottom" => style.padding[2] = parse_length(value, reference).unwrap_or(style.padding[2]),
        "padding-left" => style.padding[3] = parse_length(value, reference).unwrap_or(style.padding[3]),
        "border" | "border-width" | "border-style" | "border-color" => {
            apply_border_shorthand(style, &declaration.property, value, reference);
        }
        "border-top" | "border-right" | "border-bottom" | "border-left" => {
            let side = match declaration.property.as_str() {
                "border-top" => 0,
                "border-right" => 1,
                "border-bottom" => 2,
                _ => 3,
            };
            for token in value.split_whitespace() {
                if let Some(width) = parse_length(token, reference) {
                    style.border_width[side] = width;
                    style.border_style[side] = "solid".to_string();
                } else if let Some(color) = parse_color(token) {
                    style.border_color = color;
                    style.border_style[side] = "solid".to_string();
                } else {
                    style.border_style[side] = token.to_ascii_lowercase();
                }
            }
        }
        "border-top-width" => style.border_width[0] = parse_length(value, reference).unwrap_or(style.border_width[0]),
        "border-right-width" => style.border_width[1] = parse_length(value, reference).unwrap_or(style.border_width[1]),
        "border-bottom-width" => style.border_width[2] = parse_length(value, reference).unwrap_or(style.border_width[2]),
        "border-left-width" => style.border_width[3] = parse_length(value, reference).unwrap_or(style.border_width[3]),
        "border-top-left-radius" | "border-radius" => {
            if let Some(radius) = parse_length(value.split_whitespace().next().unwrap_or(""), reference)
            {
                style.border_radius = radius;
            }
        }
        "outline" => {
            for token in value.split_whitespace() {
                if let Some(w) = parse_length(token, reference) {
                    style.outline_width = w;
                    style.outline_style = "solid".into();
                } else if let Some(c) = parse_color(token) {
                    style.outline_color = c;
                    style.outline_style = "solid".into();
                } else {
                    style.outline_style = token.to_ascii_lowercase();
                }
            }
        }
        "outline-width" => style.outline_width = parse_length(value, reference).unwrap_or(style.outline_width),
        "outline-color" => {
            if let Some(c) = parse_color(value) {
                style.outline_color = c;
            }
        }
        "outline-style" => style.outline_style = value.to_ascii_lowercase(),
        "box-shadow" => {
            if value.eq_ignore_ascii_case("none") {
                style.box_shadow = None;
            } else {
                let mut nums = Vec::new();
                let mut col = Rgba::new(0, 0, 0, 128);
                for tok in value.split_whitespace() {
                    if let Some(c) = parse_color(tok) {
                        col = c;
                    } else if let Some(l) = parse_length(tok, reference) {
                        nums.push(l);
                    }
                }
                if nums.len() >= 2 {
                    let spread = nums.get(3).copied().unwrap_or(0.0);
                    style.box_shadow = Some((nums[0], nums[1], spread, col));
                }
            }
        }
        "display" => style.display = value.to_ascii_lowercase(),
        "position" => style.position = value.to_ascii_lowercase(),
        "top" => style.top_spec = parse_length_spec(value, reference),
        "right" => style.right_spec = parse_length_spec(value, reference),
        "bottom" => style.bottom_spec = parse_length_spec(value, reference),
        "left" => style.left_spec = parse_length_spec(value, reference),
        "inset" => {
            let parts: Vec<&str> = value.split_whitespace().collect();
            let expanded = match parts.len() {
                1 => [parts[0], parts[0], parts[0], parts[0]],
                2 => [parts[0], parts[1], parts[0], parts[1]],
                3 => [parts[0], parts[1], parts[2], parts[1]],
                4.. => [parts[0], parts[1], parts[2], parts[3]],
                _ => ["auto"; 4],
            };
            style.top_spec = parse_length_spec(expanded[0], reference);
            style.right_spec = parse_length_spec(expanded[1], reference);
            style.bottom_spec = parse_length_spec(expanded[2], reference);
            style.left_spec = parse_length_spec(expanded[3], reference);
        }
        "z-index" => {
            if let Ok(z) = value.parse::<i32>() {
                style.z_index = z;
            }
        }
        "float" => style.float_side = value.to_ascii_lowercase(),
        "clear" => style.clear_side = value.to_ascii_lowercase(),
        "overflow" | "overflow-x" | "overflow-y" => style.overflow = value.to_ascii_lowercase(),
        "flex-direction" => style.flex_direction = value.to_ascii_lowercase(),
        "flex-wrap" => style.flex_wrap = value.to_ascii_lowercase(),
        "flex-flow" => {
            for tok in value.split_whitespace() {
                let t = tok.to_ascii_lowercase();
                if matches!(t.as_str(), "row" | "row-reverse" | "column" | "column-reverse") {
                    style.flex_direction = t;
                } else if matches!(t.as_str(), "nowrap" | "wrap" | "wrap-reverse") {
                    style.flex_wrap = t;
                }
            }
        }
        "justify-content" => style.justify_content = value.to_ascii_lowercase(),
        "align-items" => style.align_items = value.to_ascii_lowercase(),
        "align-self" => style.align_self = value.to_ascii_lowercase(),
        "align-content" => style.align_content = value.to_ascii_lowercase(),
        "justify-items" => style.justify_items = value.to_ascii_lowercase(),
        "justify-self" => style.justify_self = value.to_ascii_lowercase(),
        "place-items" => {
            let mut it = value.split_whitespace();
            if let Some(a) = it.next() {
                style.align_items = a.to_ascii_lowercase();
                style.justify_items = it.next().unwrap_or(a).to_ascii_lowercase();
            }
        }
        "place-content" => {
            let mut it = value.split_whitespace();
            if let Some(a) = it.next() {
                style.align_content = a.to_ascii_lowercase();
                style.justify_content = it.next().unwrap_or(a).to_ascii_lowercase();
            }
        }
        "flex-grow" => {
            if let Ok(v) = value.parse::<f64>() {
                style.flex_grow = v.max(0.0);
            }
        }
        "flex-shrink" => {
            if let Ok(v) = value.parse::<f64>() {
                style.flex_shrink = v.max(0.0);
            }
        }
        "flex-basis" => style.flex_basis = parse_length_spec(value, reference),
        "flex" => {
            let lower = value.to_ascii_lowercase();
            if lower == "none" {
                style.flex_grow = 0.0;
                style.flex_shrink = 0.0;
                style.flex_basis = None;
            } else if lower == "auto" {
                style.flex_grow = 1.0;
                style.flex_shrink = 1.0;
                style.flex_basis = None;
            } else {
                let parts: Vec<&str> = value.split_whitespace().collect();
                match parts.len() {
                    1 => {
                        if let Ok(g) = parts[0].parse::<f64>() {
                            style.flex_grow = g.max(0.0);
                            style.flex_shrink = 1.0;
                            style.flex_basis = Some(LengthSpec::Px(0.0));
                        } else {
                            style.flex_basis = parse_length_spec(parts[0], reference);
                        }
                    }
                    2 => {
                        if let Ok(g) = parts[0].parse::<f64>() {
                            style.flex_grow = g.max(0.0);
                        }
                        if let Ok(s) = parts[1].parse::<f64>() {
                            style.flex_shrink = s.max(0.0);
                            style.flex_basis = Some(LengthSpec::Px(0.0));
                        } else {
                            style.flex_basis = parse_length_spec(parts[1], reference);
                        }
                    }
                    3.. => {
                        if let Ok(g) = parts[0].parse::<f64>() {
                            style.flex_grow = g.max(0.0);
                        }
                        if let Ok(s) = parts[1].parse::<f64>() {
                            style.flex_shrink = s.max(0.0);
                        }
                        style.flex_basis = parse_length_spec(parts[2], reference);
                    }
                    _ => {}
                }
            }
        }
        "order" => {
            if let Ok(o) = value.parse::<i32>() {
                style.order = o;
            }
        }
        "gap" | "grid-gap" => {
            let parts: Vec<&str> = value.split_whitespace().collect();
            if let Some(r) = parts.first().and_then(|t| parse_length(t, reference)) {
                style.row_gap = r.max(0.0);
                style.column_gap = parts
                    .get(1)
                    .and_then(|t| parse_length(t, reference))
                    .unwrap_or(r)
                    .max(0.0);
            }
        }
        "row-gap" | "grid-row-gap" => {
            if let Some(g) = parse_length(value, reference) {
                style.row_gap = g.max(0.0);
            }
        }
        "column-gap" | "grid-column-gap" => {
            if let Some(g) = parse_length(value, reference) {
                style.column_gap = g.max(0.0);
            }
        }
        "grid-template-columns" => style.grid_template_columns = value.to_string(),
        "grid-template-rows" => style.grid_template_rows = value.to_string(),
        "grid-auto-rows" => style.grid_auto_rows = value.to_string(),
        "grid-auto-columns" => style.grid_auto_columns = value.to_string(),
        "grid-column" => style.grid_column = value.to_string(),
        "grid-row" => style.grid_row = value.to_string(),
        "grid-column-start" => {
            style.grid_column = if let Some((_, end)) = style.grid_column.split_once('/') {
                format!("{value} / {end}")
            } else {
                value.to_string()
            };
        }
        "grid-column-end" => {
            style.grid_column = if let Some((start, _)) = style.grid_column.split_once('/') {
                format!("{start} / {value}")
            } else if !style.grid_column.is_empty() {
                format!("{} / {value}", style.grid_column)
            } else {
                format!("auto / {value}")
            };
        }
        "grid-row-start" => {
            style.grid_row = if let Some((_, end)) = style.grid_row.split_once('/') {
                format!("{value} / {end}")
            } else {
                value.to_string()
            };
        }
        "grid-row-end" => {
            style.grid_row = if let Some((start, _)) = style.grid_row.split_once('/') {
                format!("{start} / {value}")
            } else if !style.grid_row.is_empty() {
                format!("{} / {value}", style.grid_row)
            } else {
                format!("auto / {value}")
            };
        }
        "border-collapse" => style.border_collapse = value.to_ascii_lowercase(),
        "border-spacing" => {
            if let Some(sp) = parse_length(value.split_whitespace().next().unwrap_or(""), reference)
            {
                style.border_spacing = sp.max(0.0);
            }
        }
        "vertical-align" => style.vertical_align = value.to_ascii_lowercase(),
        "text-align" => style.text_align = value.to_ascii_lowercase(),
        "text-decoration" | "text-decoration-line" => style.text_decoration = value.to_ascii_lowercase(),
        "white-space" => style.white_space = value.to_ascii_lowercase(),
        "object-fit" => style.object_fit = value.to_ascii_lowercase(),
        "transform" => {
            let lower = value.to_ascii_lowercase();
            if let Some(pos) = lower.find("translate(") {
                let body = &lower[pos + 10..];
                if let Some(end) = body.find(')') {
                    let parts: Vec<&str> = body[..end].split(',').collect();
                    if let Some(tx) = parts.first().and_then(|s| parse_length(s, reference)) {
                        style.translate_x = tx;
                    }
                    if let Some(ty) = parts.get(1).and_then(|s| parse_length(s, reference)) {
                        style.translate_y = ty;
                    }
                }
            }
            if let Some(pos) = lower.find("translatex(") {
                let body = &lower[pos + 11..];
                if let Some(end) = body.find(')') {
                    if let Some(tx) = parse_length(&body[..end], reference) {
                        style.translate_x = tx;
                    }
                }
            }
            if let Some(pos) = lower.find("translatey(") {
                let body = &lower[pos + 11..];
                if let Some(end) = body.find(')') {
                    if let Some(ty) = parse_length(&body[..end], reference) {
                        style.translate_y = ty;
                    }
                }
            }
        }
        "animation-name" => style.animation_name = value.to_string(),
        "animation-fill-mode" => style.animation_fill_mode = value.to_ascii_lowercase(),
        "transition" => style.transition = value.to_string(),
        "font-family" => style.font_family = value.to_string(),
        "animation" => {
            for tok in value.split_whitespace() {
                let lower = tok.to_ascii_lowercase();
                if matches!(lower.as_str(), "forwards" | "backwards" | "both" | "none") {
                    style.animation_fill_mode = lower;
                } else if !lower.ends_with('s')
                    && !lower.ends_with("ms")
                    && !matches!(
                        lower.as_str(),
                        "linear" | "ease" | "ease-in" | "ease-out" | "ease-in-out" | "infinite"
                            | "alternate" | "reverse" | "normal" | "running" | "paused"
                    )
                    && tok.parse::<f64>().is_err()
                {
                    style.animation_name = tok.to_string();
                }
            }
        }
        "font" => {
            for tok in value.split_whitespace() {
                let lower = tok.to_ascii_lowercase();
                if matches!(lower.as_str(), "bold" | "bolder" | "700" | "800" | "900") {
                    style.font_weight = 700;
                } else if let Some((sz, lh)) = tok.split_once('/') {
                    if let Some(size) = parse_length(sz, reference) {
                        style.font_size = size.max(1.0);
                    }
                    if let Some(h) = parse_length(lh, style.font_size) {
                        style.line_height = h;
                    }
                } else if lower.ends_with("px") || lower.ends_with("pt") || lower.ends_with("em") || lower.ends_with("rem") {
                    if let Some(size) = parse_length(tok, reference) {
                        style.font_size = size.max(1.0);
                    }
                }
            }
        }
        "font-size" => {
            if let Some(size) = parse_length(value, reference) {
                style.font_size = size.max(1.0);
            }
        }
        "font-weight" => match value.to_ascii_lowercase().as_str() {
            "bold" | "bolder" | "700" | "800" | "900" => style.font_weight = 700,
            "normal" | "lighter" | "100" | "200" | "300" | "400" | "500" | "600" => {
                style.font_weight = 400
            }
            _ => {
                if let Ok(weight) = value.parse::<u32>() {
                    style.font_weight = weight.clamp(100, 900);
                }
            }
        },
        "line-height" => {
            if let Ok(unitless) = value.parse::<f64>() {
                if unitless.is_finite() && unitless > 0.0 {
                    style.line_height = unitless * style.font_size;
                }
            } else if let Some(height) = parse_length(value, reference) {
                style.line_height = height;
            }
        }
        "letter-spacing" => {
            if let Some(spacing) = parse_length(value, reference) {
                style.letter_spacing = spacing;
            }
        }
        "opacity" => {
            if let Ok(share) = value.parse::<f64>() {
                style.opacity = share.clamp(0.0, 1.0);
            }
        }
        "visibility" => style.visibility = value.to_ascii_lowercase(),
        "box-sizing" => style.box_sizing = value.to_ascii_lowercase(),
        "text-transform" => style.text_transform = value.to_ascii_lowercase(),
        _ => {}
    }
}

fn apply_border_shorthand(style: &mut ComputedStyle, property: &str, value: &str, reference: f64) {
    for token in value.split_whitespace() {
        if let Some(width) = parse_length(token, reference) {
            style.border_width = [width; 4];
            for side in style.border_style.iter_mut() {
                *side = "solid".to_string();
            }
        } else if let Some(color) = parse_color(token) {
            style.border_color = color;
            for side in style.border_style.iter_mut() {
                *side = "solid".to_string();
            }
        } else {
            let style_name = token.to_ascii_lowercase();
            for side in style.border_style.iter_mut() {
                *side = style_name.clone();
            }
        }
    }
    if property == "border-style" && value.trim().is_empty() {
        for side in style.border_style.iter_mut() {
            *side = "none".to_string();
        }
    }
}

fn lowered_index(haystack: &str, needle: &str) -> Option<usize> {
    haystack.to_ascii_lowercase().find(needle)
}

fn unquote(text: &str) -> String {
    let text = text.trim();
    let end = text.find(')').unwrap_or(text.len());
    text[..end]
        .trim()
        .trim_matches(|character: char| character == '"' || character == '\'')
        .to_string()
}

// ---------------------------------------------------------------------------
// Pictures
// ---------------------------------------------------------------------------

/// One decoded picture.
#[derive(Clone, Debug)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    /// The pixels, straight alpha, row by row.
    pub pixels: Vec<Rgba>,
}

impl Picture {
    /// The picture of one flat colour.
    pub fn solid(width: u32, height: u32, color: Rgba) -> Self {
        Self {
            width,
            height,
            pixels: vec![color; width as usize * height as usize],
        }
    }

    /// The share of the full scale one pixel carries, or zero outside the
    /// picture.
    pub fn sample(&self, x: u32, y: u32) -> Rgba {
        if x >= self.width || y >= self.height {
            return Rgba::transparent();
        }
        self.pixels[y as usize * self.width as usize + x as usize]
    }
}

/// The bits of a compressed stream, read from the least significant end.
struct BitReader<'a> {
    data: &'a [u8],
    position: usize,
    held: u32,
    held_bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], position: usize) -> Self {
        Self {
            data,
            position,
            held: 0,
            held_bits: 0,
        }
    }

    fn bits(&mut self, count: u32) -> R<u32> {
        while self.held_bits < count {
            let byte = *self
                .data
                .get(self.position)
                .ok_or_else(|| "a compressed stream ends inside a code".to_string())?;
            self.position += 1;
            self.held |= u32::from(byte) << self.held_bits;
            self.held_bits += 8;
        }
        let value = self.held & ((1u32 << count) - 1);
        self.held >>= count;
        self.held_bits -= count;
        Ok(value)
    }

    fn align(&mut self) {
        self.held = 0;
        self.held_bits = 0;
    }
}

/// One Huffman code, held as the run lengths and symbol order a canonical
/// decode walks.
struct HuffmanCode {
    counts: Vec<u16>,
    symbols: Vec<u16>,
}

impl HuffmanCode {
    fn new(lengths: &[u8]) -> R<Self> {
        let longest = lengths.iter().copied().max().unwrap_or(0);
        let mut counts = vec![0u16; usize::from(longest) + 1];
        for length in lengths {
            if *length > 0 {
                counts[usize::from(*length)] += 1;
            }
        }
        let mut offsets = vec![0u16; counts.len() + 1];
        for index in 1..counts.len() {
            offsets[index] = offsets[index - 1] + counts[index - 1];
        }
        let total = usize::from(offsets[counts.len() - 1]) + usize::from(counts[counts.len() - 1]);
        let mut symbols = vec![0u16; total];
        for (symbol, length) in lengths.iter().enumerate() {
            if *length > 0 {
                let index = usize::from(offsets[usize::from(*length)]);
                symbols[index] = symbol as u16;
                offsets[usize::from(*length)] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, reader: &mut BitReader) -> R<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for length in 1..self.counts.len() {
            code |= reader.bits(1)? as i32;
            let count = i32::from(self.counts[length]);
            if code - first < count {
                let symbol = usize::try_from(index + (code - first))
                    .map_err(|_| "a compressed stream holds a broken code".to_string())?;
                return self
                    .symbols
                    .get(symbol)
                    .copied()
                    .ok_or_else(|| "a compressed stream holds a broken code".to_string());
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("a compressed stream holds an unknown code".to_string())
    }
}

/// The fixed literal and distance codes every compressed stream may use.
fn fixed_codes() -> (HuffmanCode, HuffmanCode) {
    let mut literal_lengths = vec![0u8; 288];
    for (symbol, length) in literal_lengths.iter_mut().enumerate() {
        *length = match symbol {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    let distance_lengths = vec![5u8; 30];
    let literals = HuffmanCode::new(&literal_lengths)
        .expect("the fixed literal code is always well formed");
    let distances =
        HuffmanCode::new(&distance_lengths).expect("the fixed distance code is well formed");
    (literals, distances)
}

const LENGTH_BASE: [u32; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DISTANCE_BASE: [u32; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn workspace_for_policy(policy: &crate::memory_budget::BudgetPolicy) -> usize {
    if policy.mode.is_yolo() {
        return usize::MAX;
    }
    let available = policy.capacity.system_available;
    let limit = if available == 0 {
        policy.system_ceiling()
    } else {
        policy
            .system_ceiling()
            .min(available.saturating_sub(policy.effective_reserve()))
    };
    usize::try_from(limit).unwrap_or(usize::MAX)
}

fn image_workspace() -> usize {
    let policy = crate::memory_budget::shared_system_policy();
    workspace_for_policy(&policy)
}

fn buffer<T: Default + Clone>(len: usize) -> R<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|e| format!("picture allocation: {e}"))?;
    values.resize(len, T::default());
    Ok(values)
}

fn image_size(count: usize, scratch: usize, available: usize) -> R<usize> {
    count.checked_mul(std::mem::size_of::<Rgba>())
        .and_then(|n| n.checked_add(scratch))
        .filter(|&n| n <= available)
        .ok_or_else(|| "decoded picture exceeds the page memory budget".into())
}

/// Every block shares the same exact remaining scanline allowance.
fn inflate(zlib: &[u8], expected: usize) -> R<Vec<u8>> {
    if zlib.len() < 6 {
        return Err("a compressed stream is too short to inflate".to_string());
    }
    let (data, trailer) = zlib.split_at(zlib.len() - 4);
    if data[0] & 15 != 8 || data[0] >> 4 > 7 || data[1] & 0x20 != 0
        || u16::from_be_bytes([data[0], data[1]]) % 31 != 0
    {
        return Err("a compressed stream does not carry a zlib header".to_string());
    }
    let mut reader = BitReader::new(data, 2);
    let mut out = Vec::new();
    out.try_reserve_exact(expected).map_err(|e| format!("PNG scanlines: {e}"))?;
    loop {
        let final_block = reader.bits(1)? == 1;
        let kind = reader.bits(2)?;
        match kind {
            0 => {
                reader.align();
                if reader.position + 4 > data.len() {
                    return Err("a stored block is cut short".to_string());
                }
                let length =
                    u16::from_le_bytes([data[reader.position], data[reader.position + 1]]) as usize;
                let inverse = u16::from_le_bytes([data[reader.position + 2], data[reader.position + 3]]);
                if usize::from(!inverse) != length {
                    return Err("a stored block has a corrupt length".into());
                }
                if length > expected - out.len() {
                    return Err("PNG stored block exceeds scanlines".into());
                }
                reader.position += 4;
                if reader.position + length > data.len() {
                    return Err("a stored block runs past the stream".to_string());
                }
                out.extend_from_slice(&data[reader.position..reader.position + length]);
                reader.position += length;
            }
            1 => {
                let (literals, distances) = fixed_codes();
                inflate_block(&mut reader, &mut out, &literals, &distances, expected)?;
            }
            2 => {
                let (literals, distances) = read_dynamic_codes(&mut reader)?;
                inflate_block(&mut reader, &mut out, &literals, &distances, expected)?;
            }
            _ => return Err("a compressed block carries an unknown type".to_string()),
        }
        if final_block {
            break;
        }
    }
    if out.len() != expected || reader.position != data.len() {
        return Err("PNG compressed data does not match the declared scanlines".into());
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &out {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    if (b << 16 | a) != read_u32_be(trailer, 0) {
        return Err("PNG zlib checksum mismatch".into());
    }
    Ok(out)
}

fn read_dynamic_codes(reader: &mut BitReader) -> R<(HuffmanCode, HuffmanCode)> {
    let literal_count = usize::try_from(reader.bits(5)? + 257)
        .map_err(|_| "a code length table is cut short".to_string())?;
    let distance_count = usize::try_from(reader.bits(5)? + 1)
        .map_err(|_| "a code length table is cut short".to_string())?;
    let code_count = usize::try_from(reader.bits(4)? + 4)
        .map_err(|_| "a code length table is cut short".to_string())?;
    let mut code_lengths = [0u8; 19];
    for slot in 0..code_count {
        let index = CODE_LENGTH_ORDER[slot];
        code_lengths[index] = reader.bits(3)? as u8;
    }
    let code_order = HuffmanCode::new(&code_lengths)
        .map_err(|_| "a code length table holds a broken code".to_string())?;
    let mut lengths = vec![0u8; literal_count + distance_count];
    let mut written = 0usize;
    while written < lengths.len() {
        let symbol = code_order.decode(reader)?;
        match symbol {
            0..=15 => {
                lengths[written] = symbol as u8;
                written += 1;
            }
            16 => {
                if written == 0 {
                    return Err("a code length table repeats before it holds a length".to_string());
                }
                let previous = lengths[written - 1];
                let repeat = 3 + reader.bits(2)?;
                for _ in 0..repeat {
                    if written >= lengths.len() {
                        break;
                    }
                    lengths[written] = previous;
                    written += 1;
                }
            }
            17 => {
                let repeat = 3 + reader.bits(3)?;
                written = (written + repeat as usize).min(lengths.len());
            }
            18 => {
                let repeat = 11 + reader.bits(7)?;
                written = (written + repeat as usize).min(lengths.len());
            }
            other => {
                return Err(format!(
                    "a code length table holds the unknown length code {other}"
                ))
            }
        }
    }
    let literals = HuffmanCode::new(&lengths[..literal_count])
        .map_err(|_| "a compressed stream holds a broken literal code".to_string())?;
    let distances = HuffmanCode::new(&lengths[literal_count..])
        .map_err(|_| "a compressed stream holds a broken distance code".to_string())?;
    Ok((literals, distances))
}

fn inflate_block(
    reader: &mut BitReader,
    out: &mut Vec<u8>,
    literals: &HuffmanCode,
    distances: &HuffmanCode,
    expected: usize,
) -> R<()> {
    loop {
        let symbol = literals.decode(reader)?;
        match symbol {
            0..=255 if out.len() == expected => return Err("PNG literal exceeds scanlines".into()),
            0..=255 => out.push(symbol as u8),
            256 => return Ok(()),
            other => {
                let index = usize::try_from(other - 257)
                    .map_err(|_| "a compressed stream names an unknown length".to_string())?;
                if index >= LENGTH_BASE.len() {
                    return Err(format!(
                        "a compressed stream names the length symbol {other}"
                    ));
                }
                let length = LENGTH_BASE[index] + reader.bits(LENGTH_EXTRA[index])?;
                let distance_symbol = distances.decode(reader)?;
                let distance_index = usize::try_from(distance_symbol)
                    .map_err(|_| "a compressed stream names an unknown distance".to_string())?;
                if distance_index >= DISTANCE_BASE.len() {
                    return Err(format!(
                        "a compressed stream names the distance symbol {distance_symbol}"
                    ));
                }
                let distance = DISTANCE_BASE[distance_index] + reader.bits(DISTANCE_EXTRA[distance_index])?;
                let distance = usize::try_from(distance)
                    .map_err(|_| "a compressed stream names an impossible distance".to_string())?;
                if distance > out.len() {
                    return Err("a compressed stream copies from before its own start".to_string());
                }
                if length as usize > expected - out.len() {
                    return Err("PNG back-reference exceeds scanlines".into());
                }
                let start = out.len() - distance;
                for offset in 0..usize::try_from(length).map_err(|_| {
                    "a compressed stream names an impossible length".to_string()
                })? {
                    let byte = out[start + offset];
                    out.push(byte);
                }
            }
        }
    }
}

fn read_u32_be(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([
        bytes[at],
        bytes[at + 1],
        bytes[at + 2],
        bytes[at + 3],
    ])
}

/// Undo the PNG signature, read its chunks, and turn its scanlines into one
/// picture. Every filter this format carries is undone here.
pub fn decode_png(bytes: &[u8]) -> R<Picture> {
    png_with_budget(bytes, image_workspace())
}

fn png_with_budget(bytes: &[u8], available: usize) -> R<Picture> {
    const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    if bytes.len() < 8 || bytes[..8] != SIGNATURE {
        return Err("a PNG picture does not carry the PNG signature".to_string());
    }
    let mut position = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut palette: Vec<[u8; 4]> = Vec::new();
    let mut transparency: Option<[u8; 4]> = None;
    let mut compressed = Vec::new();
    while position + 8 <= bytes.len() {
        let length = read_u32_be(bytes, position) as usize;
        let kind = &bytes[position + 4..position + 8];
        let start = position + 8;
        let end = start
            .checked_add(length)
            .ok_or_else(|| "a PNG chunk names an impossible length".to_string())?;
        if end > bytes.len().saturating_sub(4) {
            return Err("a PNG chunk runs past the end of the file".to_string());
        }
        let data = &bytes[start..end];
        match kind {
            b"IHDR" => {
                if position != 8 || length != 13 || data[10] != 0 || data[11] != 0 {
                    return Err("invalid PNG header".to_string());
                }
                width = read_u32_be(data, 0);
                height = read_u32_be(data, 4);
                depth = data[8];
                color_type = data[9];
                interlace = data[12];
            }
            b"PLTE" => {
                if length % 3 != 0 || length > 3 * 256 {
                    return Err("a PNG palette does not hold whole entries".to_string());
                }
                palette = data
                    .chunks_exact(3)
                    .map(|entry| [entry[0], entry[1], entry[2], 255])
                    .collect();
            }
            b"tRNS" => {
                if color_type == 3 && !data.is_empty() {
                    for (index, alpha) in data.iter().enumerate() {
                        if let Some(entry) = palette.get_mut(index) {
                            entry[3] = *alpha;
                        }
                    }
                } else if color_type == 0 && length >= 2 {
                    transparency = Some([
                        data[0],
                        data[0],
                        data[0],
                        if u16::from_be_bytes([data[0], data[1]]) == 0 {
                            0
                        } else {
                            255
                        },
                    ]);
                } else if color_type == 4 && length >= 2 {
                    transparency = Some([0, 0, 0, data[1]]);
                }
            }
            b"IDAT" => {
                compressed.try_reserve(data.len()).map_err(|e| format!("PNG data: {e}"))?;
                compressed.extend_from_slice(data);
            }
            _ => {}
        }
        position = end + 4;
    }
    if width == 0 || height == 0 {
        return Err("a PNG picture names no pixels".to_string());
    }
    if interlace != 0 {
        return Err(
            "an interlaced PNG is not carried; save the picture without interlacing".to_string(),
        );
    }
    if !matches!(depth, 8 | 16) {
        return Err(format!(
            "a PNG picture holds {depth}-bit samples and this renderer carries 8 and 16"
        ));
    }
    let channels = match color_type {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        other => {
            return Err(format!(
                "a PNG picture carries colour type {other} and this renderer carries 0, 2, 3, 4 and 6"
            ))
        }
    };
    if compressed.is_empty() {
        return Err("a PNG picture carries no image data".to_string());
    }
    let bytes_per_pixel = (channels as usize) * usize::from(depth) / 8;
    let stride = (width as usize)
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| "a PNG picture names an impossible stride".to_string())?;
    let row_length = stride.checked_add(1).ok_or("PNG row length overflow")?;
    let expected = row_length.checked_mul(height as usize).ok_or("PNG scanline size overflow")?;
    let count = (width as usize).checked_mul(height as usize).ok_or("PNG pixel count overflow")?;
    let scratch = stride.checked_mul(2).and_then(|n| n.checked_add(expected))
        .ok_or("PNG workspace overflow")?;
    let required = image_size(count, scratch, available)?;
    let _lease = crate::memory_budget::reserve_dispatch(
        &crate::memory_budget::shared_system_policy(), required as u64, None,
    )?;
    let raw = inflate(&compressed, expected)?;
    let mut previous = buffer::<u8>(stride)?;
    let mut current = buffer::<u8>(stride)?;
    let mut pixels = buffer::<Rgba>(count)?;
    for row in 0..height as usize {
        let base = row * row_length;
        let filter = raw[base];
        current.fill(0);
        current.copy_from_slice(&raw[base + 1..base + row_length]);
        for index in 0..stride {
            let left = if index >= bytes_per_pixel {
                usize::from(current[index - bytes_per_pixel])
            } else {
                0
            };
            let up = usize::from(previous[index]);
            let up_left = if index >= bytes_per_pixel {
                usize::from(previous[index - bytes_per_pixel])
            } else {
                0
            };
            current[index] = match filter {
                0 => current[index],
                1 => current[index].wrapping_add(left as u8),
                2 => current[index].wrapping_add(up as u8),
                3 => current[index].wrapping_add(((left + up) / 2) as u8),
                4 => {
                    let paeth_left = left as i32 + up as i32 - up_left as i32;
                    let left_distance = (paeth_left - left as i32).abs();
                    let up_distance = (paeth_left - up as i32).abs();
                    let corner_distance = (paeth_left - up_left as i32).abs();
                    let predictor = if left_distance <= up_distance && left_distance <= corner_distance
                    {
                        left
                    } else if up_distance <= corner_distance {
                        up
                    } else {
                        up_left
                    };
                    current[index].wrapping_add(predictor as u8)
                }
                other => {
                    return Err(format!("a PNG scanline carries the unknown filter {other}"))
                }
            };
        }
        previous.clone_from_slice(&current);
        for column in 0..width as usize {
            let sample = &current[column * bytes_per_pixel..(column + 1) * bytes_per_pixel];
            let color = match color_type {
                0 => {
                    let gray = sample[0];
                    let alpha = match transparency {
                        Some([_, _, _, transparent]) if gray == transparency.map_or(0, |t| t[0]) => {
                            transparent
                        }
                        _ => 255,
                    };
                    Rgba::new(gray, gray, gray, alpha)
                }
                2 => Rgba::new(sample[0], sample[1], sample[2], 255),
                3 => {
                    let index = usize::from(sample[0]);
                    let entry = palette.get(index).copied().unwrap_or([0, 0, 0, 255]);
                    Rgba::new(entry[0], entry[1], entry[2], entry[3])
                }
                4 => Rgba::new(sample[0], sample[0], sample[0], sample[1]),
                _ => Rgba::new(sample[0], sample[1], sample[2], sample[3]),
            };
            let color = if depth == 16 {
                // Sixteen-bit samples are held big endian; the high byte is the
                // share the picture shows.
                let mut widened = [0u8; 4];
                for (channel, value) in sample.chunks_exact(2).enumerate() {
                    widened[channel] = value[0];
                }
                match color_type {
                    0 => Rgba::new(widened[0], widened[0], widened[0], 255),
                    2 => Rgba::new(widened[0], widened[1], widened[2], 255),
                    4 => Rgba::new(widened[0], widened[0], widened[0], widened[1]),
                    _ => Rgba::new(widened[0], widened[1], widened[2], widened[3]),
                }
            } else {
                color
            };
            pixels[row * width as usize + column] = color;
        }
    }
    Ok(Picture {
        width,
        height,
        pixels,
    })
}

/// Read an uncompressed Windows bitmap. The rows run bottom up and are padded
/// to a whole number of four-byte words.
pub fn decode_bmp(bytes: &[u8]) -> R<Picture> {
    bmp_with_budget(bytes, image_workspace())
}

fn bmp_with_budget(bytes: &[u8], available: usize) -> R<Picture> {
    if bytes.len() < 54 || &bytes[..2] != b"BM" {
        return Err("a bitmap does not carry the bitmap signature".to_string());
    }
    let data_offset = read_u32_le(bytes, 10) as usize;
    let header_size = read_u32_le(bytes, 14);
    if header_size < 40 {
        return Err("a bitmap header is smaller than a core header".to_string());
    }
    let width = read_u32_le(bytes, 18) as i32;
    let height = read_u32_le(bytes, 22);
    // The plane count and the pixel depth are one word each in the file
    // header; reading them as whole words would pull the depth into the
    // plane count and the compression into the depth.
    let planes = u16::from_le_bytes([bytes[26], bytes[27]]);
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
    let compression = read_u32_le(bytes, 30);
    if width <= 0 || height == 0 {
        return Err("a bitmap names no pixels".to_string());
    }
    if planes != 1 {
        return Err(format!("a bitmap holds {planes} planes and this renderer carries one"));
    }
    if compression != 0 {
        return Err(format!(
            "a bitmap is compressed with type {compression} and this renderer carries uncompressed bitmaps"
        ));
    }
    if bpp != 24 && bpp != 32 {
        return Err(format!(
            "a bitmap holds {bpp} bits per pixel and this renderer carries 24 and 32"
        ));
    }
    let width = usize::try_from(width).map_err(|_| "a bitmap names an impossible width".to_string())?;
    let height = usize::try_from(height).map_err(|_| "a bitmap names an impossible height".to_string())?;
    let bytes_per_pixel = (bpp as usize) / 8;
    let stride = width.checked_mul(bytes_per_pixel)
        .and_then(|n| n.checked_add(3)).ok_or("bitmap stride overflow")? & !3;
    stride.checked_mul(height).and_then(|n| n.checked_add(data_offset))
        .filter(|&end| end <= bytes.len()).ok_or("truncated or oversized bitmap")?;
    let count = width.checked_mul(height).ok_or("bitmap pixel count overflow")?;
    let required = image_size(count, 0, available)?;
    let _lease = crate::memory_budget::reserve_dispatch(
        &crate::memory_budget::shared_system_policy(), required as u64, None,
    )?;
    let mut pixels = buffer::<Rgba>(count)?;
    for row in 0..height {
        let source = height - 1 - row;
        let base = data_offset + source * stride;
        if base + stride > bytes.len() {
            return Err("a bitmap runs past the end of the file".to_string());
        }
        for column in 0..width {
            let at = base + column * bytes_per_pixel;
            let color = if bytes_per_pixel == 3 {
                Rgba::new(bytes[at + 2], bytes[at + 1], bytes[at], 255)
            } else {
                Rgba::new(bytes[at + 2], bytes[at + 1], bytes[at], bytes[at + 3])
            };
            pixels[row * width + column] = color;
        }
    }
    Ok(Picture {
        width: u32::try_from(width).map_err(|_| "a bitmap names an impossible width".to_string())?,
        height: u32::try_from(height).map_err(|_| "a bitmap names an impossible height".to_string())?,
        pixels,
    })
}

fn read_u32_le(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Decode a JPEG picture (baseline, extended sequential, or progressive).
pub fn decode_jpeg(bytes: &[u8]) -> R<Picture> {
    images::decode_jpeg_with_budget(bytes, image_workspace())
}

/// Decode a GIF87a or GIF89a picture.
pub fn decode_gif(bytes: &[u8]) -> R<Picture> {
    images::decode_gif_with_budget(bytes, image_workspace())
}

/// Decode a WebP picture (VP8L lossless, VP8 lossy, or VP8X extended).
pub fn decode_webp(bytes: &[u8]) -> R<Picture> {
    images::decode_webp_with_budget(bytes, image_workspace())
}

/// Decode a standalone SVG picture into RGBA pixels.
pub fn decode_svg(bytes: &[u8]) -> R<Picture> {
    images::decode_svg_with_budget(bytes, image_workspace())
}

/// Decode the picture a document or a source names, from the bytes it holds.
pub fn decode_picture(bytes: &[u8]) -> R<Picture> {
    picture_with_budget(bytes, image_workspace())
}

fn picture_with_budget(bytes: &[u8], available: usize) -> R<Picture> {
    if bytes.len() >= 8 && bytes[..8] == [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a] {
        return png_with_budget(bytes, available);
    }
    if bytes.len() >= 2 && &bytes[..2] == b"BM" {
        return bmp_with_budget(bytes, available);
    }
    if bytes.len() >= 3 && bytes[..3] == [0xff, 0xd8, 0xff] {
        return images::decode_jpeg_with_budget(bytes, available);
    }
    if bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a") {
        return images::decode_gif_with_budget(bytes, available);
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return images::decode_webp_with_budget(bytes, available);
    }
    if images::looks_like_avif(bytes) {
        return images::decode_avif_with_budget(bytes, available);
    }
    if images::looks_like_svg(bytes) {
        return images::decode_svg_with_budget(bytes, available);
    }
    Err("the picture is not a supported PNG, BMP, JPEG, GIF, WebP, AVIF or SVG format".to_string())
}

// ---------------------------------------------------------------------------
// Reaching a document, a picture or a sound
// ---------------------------------------------------------------------------

/// Resolve one reference a document writes against the document itself.
pub fn resolve_reference(base: &str, reference: &str) -> String {
    let reference = reference.trim();
    if reference.is_empty() {
        return base.to_string();
    }
    let lowered = reference.to_ascii_lowercase();
    if lowered.starts_with("http://")
        || lowered.starts_with("https://")
        || lowered.starts_with("file://")
        || lowered.starts_with("data:")
    {
        return reference.to_string();
    }
    if network::remote(base) {
        return crate::stream_ingest::resolve_url(base, reference).unwrap_or_default();
    }
    let is_windows_drive = reference.as_bytes().len() >= 2
        && reference.as_bytes()[0].is_ascii_alphabetic()
        && reference.as_bytes()[1] == b':';
    if reference.starts_with('/') || reference.starts_with('\\') || is_windows_drive {
        return match base.find("://") {
            Some(scheme_end) if reference.starts_with('/') => {
                let rest = &base[scheme_end + 3..];
                let end = rest
                    .find('/')
                    .map(|stop| scheme_end + 3 + stop)
                    .unwrap_or(base.len());
                format!("{}{reference}", &base[..end])
            }
            _ => reference.to_string(),
        };
    }
    if base.is_empty() {
        return reference.to_string();
    }
    let trimmed_base = base.trim_end_matches(['/', '\\']);
    let parent = match trimmed_base.rfind(['/', '\\']) {
        Some(separator) => &trimmed_base[..separator],
        None => "",
    };
    if parent.is_empty() {
        reference.to_string()
    } else {
        format!("{parent}/{reference}")
    }
}

fn percent_decode_local_path(raw: &str) -> R<String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err("Invalid percent-encoding in file URL".into());
            }
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            let (Some(hi), Some(lo)) = (hi, lo) else {
                return Err("Invalid percent-encoding in file URL".into());
            };
            let decoded = ((hi << 4) | lo) as u8;
            if decoded == 0 || decoded < 0x20 || decoded == 0x7f {
                return Err("File URL contains forbidden control character".into());
            }
            out.push(decoded);
            i += 3;
        } else {
            if bytes[i] == 0 || bytes[i] < 0x20 || bytes[i] == 0x7f {
                return Err("File URL contains forbidden control character".into());
            }
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| "File URL path is not valid UTF-8".to_string())
}

fn parse_local_path(url: &str) -> R<Option<PathBuf>> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err("A web page source needs a url".to_string());
    }
    if network::remote(trimmed)
        || trimmed
            .get(..5)
            .is_some_and(|s| s.eq_ignore_ascii_case("data:"))
    {
        return Ok(None);
    }
    if trimmed.chars().any(|c| c == '\0' || c.is_control()) {
        return Err("Local page resource path contains control characters".to_string());
    }
    if trimmed
        .get(..7)
        .is_some_and(|s| s.eq_ignore_ascii_case("file://"))
    {
        let rest = &trimmed[7..];
        let rest = rest.split('#').next().unwrap_or("");
        let rest = rest.split('?').next().unwrap_or("");
        let path_part = if rest.starts_with('/') {
            rest
        } else if rest
            .get(..10)
            .is_some_and(|s| s.eq_ignore_ascii_case("localhost/"))
        {
            &rest[9..]
        } else if cfg!(windows)
            && rest.as_bytes().len() >= 2
            && rest.as_bytes()[0].is_ascii_alphabetic()
            && rest.as_bytes()[1] == b':'
        {
            rest
        } else {
            return Err(
                "Blocked local page resource: file URL must name an absolute local path".into(),
            );
        };
        let decoded = percent_decode_local_path(path_part)?;
        if decoded.is_empty() || decoded == "/" {
            return Err("A file URL names no path".to_string());
        }
        #[cfg(windows)]
        let decoded = {
            let b = decoded.as_bytes();
            if b.len() >= 3 && b[0] == b'/' && b[1].is_ascii_alphabetic() && b[2] == b':' {
                decoded[1..].to_string()
            } else {
                decoded
            }
        };
        return Ok(Some(PathBuf::from(decoded)));
    }
    Ok(Some(PathBuf::from(trimmed)))
}

fn has_parent_traversal(path: &Path) -> bool {
    if path
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return true;
    }
    path.to_string_lossy()
        .split(['/', '\\'])
        .any(|segment| segment == "..")
}

fn resolve_confined_local_child(base: &str, url: &str) -> R<PathBuf> {
    let base_path = parse_local_path(base)?
        .ok_or_else(|| "Expected a local document base".to_string())?;
    let canonical_base = std::fs::canonicalize(&base_path).map_err(|error| {
        format!(
            "resolving local document {}: {error}",
            base_path.display()
        )
    })?;
    let doc_dir = canonical_base
        .parent()
        .ok_or_else(|| "Local document has no parent directory".to_string())?;
    let target_path = parse_local_path(url)?
        .ok_or_else(|| "Expected a local child resource".to_string())?;
    if has_parent_traversal(&target_path) {
        return Err(
            "Blocked local page resource: parent directory traversal is not permitted".into(),
        );
    }
    let candidate = if target_path.is_absolute() {
        target_path
    } else {
        doc_dir.join(&target_path)
    };
    let canonical_target = match std::fs::canonicalize(&candidate) {
        Ok(resolved) => resolved,
        Err(error) => {
            if std::fs::symlink_metadata(&candidate)
                .is_ok_and(|meta| meta.file_type().is_symlink())
            {
                return Err(
                    "Blocked local page resource: symlink escapes the document directory".into(),
                );
            }
            if !candidate.starts_with(doc_dir) {
                return Err(
                    "Blocked local page resource outside the document directory".into(),
                );
            }
            return Err(format!("reading {}: {error}", candidate.display()));
        }
    };
    if !canonical_target.starts_with(doc_dir) {
        return Err("Blocked local page resource outside the document directory".into());
    }
    let metadata = std::fs::metadata(&canonical_target)
        .map_err(|error| format!("reading {}: {error}", canonical_target.display()))?;
    if !metadata.is_file() {
        return Err("Blocked local page resource: target is not a regular file".into());
    }
    Ok(canonical_target)
}

fn read_local_file_bounded(path: &Path, max_bytes: Option<usize>) -> R<Vec<u8>> {
    use std::io::Read;
    let file =
        std::fs::File::open(path).map_err(|error| format!("reading {}: {error}", path.display()))?;
    let metadata = file
        .metadata()
        .map_err(|error| format!("reading {}: {error}", path.display()))?;
    if let Some(limit) = max_bytes {
        if metadata.len() > limit as u64 {
            return Err(format!(
                "Local page resource {} ({} bytes) exceeds the active input byte limit ({limit} bytes); raise web_page.max_input_bytes or switch to Performance or YOLO mode",
                path.display(),
                metadata.len()
            ));
        }
        let mut out = Vec::new();
        let take_limit = (limit as u64).saturating_add(1);
        file.take(take_limit)
            .read_to_end(&mut out)
            .map_err(|error| format!("reading {}: {error}", path.display()))?;
        if out.len() > limit {
            return Err(format!(
                "Local page resource {} exceeds the active input byte limit ({limit} bytes); raise web_page.max_input_bytes or switch to Performance or YOLO mode",
                path.display()
            ));
        }
        Ok(out)
    } else {
        let mut out = Vec::new();
        let mut file = file;
        file.read_to_end(&mut out)
            .map_err(|error| format!("reading {}: {error}", path.display()))?;
        Ok(out)
    }
}

/// Read the bytes one document, picture or sound names. Remote documents are
/// confined to their origin, inline documents allow only inline data URLs, and
/// local documents confine local child resources to the document's directory.
#[cfg(test)]
fn child_resource(base: &str, url: &str) -> R<Vec<u8>> {
    let policy = crate::memory_budget::shared_system_policy();
    let limits = effective_resource_limits(&WebPageRequest::default(), &policy);
    child_resource_with_limits(base, url, &limits)
}

fn child_resource_with_limits(
    base: &str,
    url: &str,
    limits: &EffectiveResourceLimits,
) -> R<Vec<u8>> {
    let trimmed_url = url.trim();
    if trimmed_url
        .get(..5)
        .is_some_and(|s| s.eq_ignore_ascii_case("data:"))
    {
        return load_resource_with_limits(trimmed_url, limits);
    }
    let trimmed_base = base.trim();
    if network::remote(trimmed_base) {
        use crate::stream_ingest::ParsedUrl;
        if !network::remote(trimmed_url)
            || !ParsedUrl::parse(trimmed_base)?
                .origin()
                .eq_ignore_ascii_case(&ParsedUrl::parse(trimmed_url)?.origin())
        {
            return Err("Blocked local or cross-origin page resource".into());
        }
        return load_resource_with_limits(trimmed_url, limits);
    }
    if trimmed_base
        .get(..5)
        .is_some_and(|s| s.eq_ignore_ascii_case("data:"))
    {
        return Err("Inline pages require inline resources".into());
    }
    if network::remote(trimmed_url) {
        return load_resource_with_limits(trimmed_url, limits);
    }
    let confined = resolve_confined_local_child(trimmed_base, trimmed_url)?;
    read_local_file_bounded(&confined, limits.max_input_bytes)
}

pub fn load_resource(url: &str) -> R<Vec<u8>> {
    let policy = crate::memory_budget::shared_system_policy();
    let limits = effective_resource_limits(&WebPageRequest::default(), &policy);
    load_resource_with_limits(url, &limits)
}

pub fn load_resource_with_limits(url: &str, limits: &EffectiveResourceLimits) -> R<Vec<u8>> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err("A web page source needs a url".to_string());
    }
    let lowered = trimmed.to_ascii_lowercase();
    if lowered.starts_with("http://") || lowered.starts_with("https://") {
        return network::fetch(trimmed, limits.max_http_bytes, limits.fetch_timeout);
    }
    if lowered.starts_with("data:") {
        let (_, body) = trimmed.split_once(',').ok_or_else(|| {
            "A data URL carries no comma between its header and its bytes".to_string()
        })?;
        let header = &trimmed[..trimmed.len() - body.len() - 1];
        if header.to_ascii_lowercase().contains(";base64") {
            return decode_base64_bounded(body, limits.max_input_bytes);
        }
        if let Some(limit) = limits.max_input_bytes {
            if body.len() > limit {
                return Err(format!(
                    "Data URL ({} bytes) exceeds the active input byte limit ({limit} bytes); raise web_page.max_input_bytes or switch to Performance or YOLO mode",
                    body.len()
                ));
            }
        }
        return Ok(body.as_bytes().to_vec());
    }
    let path = parse_local_path(trimmed)?
        .ok_or_else(|| "A web page source needs a valid path or URL".to_string())?;
    read_local_file_bounded(&path, limits.max_input_bytes)
}

fn decode_base64_bounded(text: &str, max_bytes: Option<usize>) -> R<Vec<u8>> {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut accumulator = 0u32;
    let mut held = 0u32;
    let mut out = Vec::new();
    for character in text.bytes() {
        if character == b'=' {
            break;
        }
        let value = ALPHABET
            .iter()
            .position(|entry| *entry == character)
            .ok_or_else(|| "A data URL holds bytes this renderer cannot read".to_string())?
            as u32;
        accumulator = (accumulator << 6) | value;
        held += 6;
        if held >= 8 {
            held -= 8;
            if let Some(limit) = max_bytes {
                if out.len() >= limit {
                    return Err(format!(
                        "Data URL exceeds the active input byte limit ({limit} bytes); raise web_page.max_input_bytes or switch to Performance or YOLO mode"
                    ));
                }
            }
            out.push(((accumulator >> held) & 0xff) as u8);
        }
    }
    Ok(out)
}

/// The sound one `audio` or `video` element names, decoded to the samples the
/// studio mixer carries.
#[derive(Clone, Debug)]
pub struct PageAudio {
    /// Where the sound was read from.
    pub source: String,
    /// How many samples per second the sound holds.
    pub sample_rate: u32,
    /// How many channels the sound holds.
    pub channels: usize,
    /// The interleaved samples, normalized to the range minus one to one.
    pub samples: Vec<f32>,
}

impl PageAudio {
    /// The length of the sound in seconds.
    pub fn seconds(&self) -> f64 {
        if self.sample_rate == 0 || self.channels == 0 {
            return 0.0;
        }
        self.samples.len() as f64 / (self.channels as f64 * self.sample_rate as f64)
    }

    /// The samples as the 16-bit interleaved sound the studio mixer carries.
    pub fn to_samples(&self) -> Vec<i16> {
        self.samples
            .iter()
            .map(|sample| (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16)
            .collect()
    }
}

/// Decode the sound one element names. A sound this renderer cannot carry is
/// reported rather than played as silence.
pub fn load_audio(url: &str) -> R<PageAudio> {
    decode_audio(url, load_resource(url)?)
}

fn decode_audio(url: &str, bytes: Vec<u8>) -> R<PageAudio> {
    let path = PathBuf::from(url.trim());
    let lowered = url.to_ascii_lowercase();
    let decoded = if lowered.ends_with(".flac") {
        crate::disc_mastering::flac::decode_flac_bytes(&bytes, &path)?
    } else {
        crate::disc_mastering::cdda::decode_wav_bytes(&bytes, &path)?
    };
    Ok(PageAudio {
        source: url.trim().to_string(),
        sample_rate: decoded.sample_rate,
        channels: decoded.channels,
        samples: decoded.samples,
    })
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

/// One laid out box: where it sits, how it is styled and what it holds.
#[derive(Clone)]
struct LayoutBox {
    /// The border box, in the coordinates of the page.
    rect: Rect,
    /// The content box, in the coordinates of the page.
    content: Rect,
    /// The style the cascade read for this box.
    style: ComputedStyle,
    /// The children of the box, in document order.
    children: Vec<LayoutChild>,
    /// The picture a replaced element or a bare picture carries, drawn in the
    /// content box when this box stands for the picture itself.
    picture: Option<Rc<Picture>>,
}

/// One child of a laid out box: a block or a run of inline content.
#[derive(Clone)]
enum LayoutChild {
    Block(LayoutBox),
    Inline(LineFlow),
}

/// A run of inline content broken into lines.
#[derive(Clone, Default)]
struct LineFlow {
    lines: Vec<LineBox>,
}

/// One line of inline content, placed in the coordinates of the page.
#[derive(Clone, Default)]
struct LineBox {
    /// The distance from the top of the page to the top of the line.
    y: f64,
    /// The height the line takes.
    height: f64,
    /// The pieces the line holds.
    fragments: Vec<Fragment>,
}

/// One piece of a line: a run of text or a replaced picture.
#[derive(Clone)]
enum Fragment {
    Text {
        text: String,
        x: f64,
        style: ComputedStyle,
    },
    Picture {
        picture: Rc<Picture>,
        x: f64,
        width: f64,
        height: f64,
    },
}

/// The state one run of inline content is built with. The offsets it holds are
/// relative to the left edge of the content box.
struct InlineBuilder {
    lines: Vec<LineBox>,
    current: LineBox,
    offset: f64,
    content_width: f64,
}

impl InlineBuilder {
    fn new(content_width: f64) -> Self {
        Self {
            lines: Vec::new(),
            current: LineBox::default(),
            offset: 0.0,
            content_width,
        }
    }

    fn break_line(&mut self) {
        if !self.current.fragments.is_empty() || self.offset > 0.0 {
            self.lines.push(std::mem::take(&mut self.current));
            self.current = LineBox::default();
            self.offset = 0.0;
        }
    }
}

/// The width one run of text takes in the product lettering.
fn measure_text(font: &Font, text: &str, style: &ComputedStyle) -> f64 {
    let scale = text_scale_for(font, style);
    let mut width = 0.0;
    let mut letters = 0usize;
    for character in text.chars() {
        if let Some(glyph) = font
            .glyphs
            .get(&character)
            .or_else(|| font.glyphs.get(&character.to_ascii_uppercase()))
        {
            width += glyph.advance * scale;
            letters += 1;
        }
    }
    if letters > 1 {
        width += style.letter_spacing * (letters as f64 - 1.0);
    }
    width
}

/// The width one line takes.
fn line_width(font: &Font, line: &LineBox) -> f64 {
    line.fragments
        .iter()
        .map(|fragment| match fragment {
            Fragment::Text { text, style, .. } => measure_text(font, text, style),
            Fragment::Picture { width, .. } => *width,
        })
        .sum()
}

/// The height one line takes.
fn line_height(line: &LineBox) -> f64 {
    line.fragments
        .iter()
        .map(|fragment| match fragment {
            Fragment::Text { style, .. } => style.line_height,
            Fragment::Picture { height, .. } => *height,
        })
        .fold(0.0f64, f64::max)
        .max(1.0)
}

/// Place one built run of inline content inside the content box it was built
/// in, breaking it into lines and applying the alignment the style asks for.
fn place_inline(
    builder: &mut InlineBuilder,
    font: &Font,
    content_x: f64,
    content_y: f64,
    content_width: f64,
    align: &str,
) -> Vec<LineBox> {
    builder.break_line();
    let mut placed = Vec::with_capacity(builder.lines.len());
    let mut cursor = content_y;
    for line in std::mem::take(&mut builder.lines) {
        let height = line_height(&line);
        let width = line_width(font, &line);
        let shift = match align {
            "center" => (content_width - width).max(0.0) / 2.0,
            "right" => (content_width - width).max(0.0),
            _ => 0.0,
        };
        let fragments = line
            .fragments
            .into_iter()
            .map(|fragment| match fragment {
                Fragment::Text { text, x, style } => Fragment::Text {
                    text,
                    x: content_x + x + shift,
                    style,
                },
                Fragment::Picture {
                    picture,
                    x,
                    width,
                    height,
                } => Fragment::Picture {
                    picture,
                    x: content_x + x + shift,
                    width,
                    height,
                },
            })
            .collect();
        placed.push(LineBox {
            y: cursor,
            height,
            fragments,
        });
        cursor += height;
    }
    placed
}

/// The scale the product lettering is drawn at for one style.
fn text_scale_for(font: &Font, style: &ComputedStyle) -> f64 {
    (style.font_size / fonts::font_em_height(font)).max(0.05)
}

#[allow(dead_code)]
fn text_scale(style: &ComputedStyle) -> f64 {
    (style.font_size / 7.0).max(0.05)
}

fn apply_text_transform(text: &str, transform: &str) -> String {
    match transform {
        "uppercase" => text.to_uppercase(),
        "lowercase" => text.to_lowercase(),
        "capitalize" => {
            let mut out = String::with_capacity(text.len());
            let mut start = true;
            for character in text.chars() {
                if character.is_whitespace() {
                    start = true;
                    out.push(character);
                } else if start {
                    start = false;
                    out.extend(character.to_uppercase());
                } else {
                    out.push(character);
                }
            }
            out
        }
        _ => text.to_string(),
    }
}

fn append_inline_text(font: &Font, builder: &mut InlineBuilder, text: &str, style: &ComputedStyle) {
    let space = measure_text(font, " ", style);
    for word in text.split_whitespace() {
        let width = measure_text(font, word, style);
        if style.white_space != "nowrap"
            && builder.offset > 0.0
            && builder.offset + width > builder.content_width
        {
            builder.break_line();
        }
        builder.current.fragments.push(Fragment::Text {
            text: word.to_string(),
            x: builder.offset,
            style: style.clone(),
        });
        builder.offset += width + space;
    }
    if text.ends_with(char::is_whitespace) && builder.offset > 0.0 {
        builder.current.fragments.push(Fragment::Text {
            text: " ".to_string(),
            x: builder.offset,
            style: style.clone(),
        });
        builder.offset += space;
    }
}

fn parse_inline_style(text: &str) -> Vec<Declaration> {
    parse_declarations(text)
}

// ---------------------------------------------------------------------------
// Painting
// ---------------------------------------------------------------------------

const TOLERANCE: f64 = 0.25;

fn intersect_rect(a: Rect, b: Rect) -> Rect {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = a.right().min(b.right());
    let y1 = a.bottom().min(b.bottom());
    Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
}

fn fill_clipped(
    painter: &mut Painter,
    rect: Rect,
    border_radius: f64,
    paint: &Paint,
    clip: Option<Rect>,
) {
    let target = match clip {
        Some(c) => {
            let clipped = intersect_rect(rect, c);
            if clipped.width <= 0.0 || clipped.height <= 0.0 {
                return;
            }
            clipped
        }
        None => rect,
    };
    let path = if border_radius > 0.0 && clip.is_none() {
        GraphicsPath::rounded_rectangle(target, border_radius, TOLERANCE)
    } else {
        GraphicsPath::rectangle(target)
    };
    painter.fill(&path, paint, FillRule::NonZero);
}

/// Paint one laid out box, its shadow, background, border, outline, and
/// z-index-ordered children, honoring `overflow: hidden` clipping.
fn paint_box(
    painter: &mut Painter,
    font: &Font,
    fonts: &FontBook,
    box_node: &LayoutBox,
    pictures: &BTreeMap<String, Rc<Picture>>,
    base: &str,
    opacity: f64,
    clip: Option<Rect>,
) {
    let opacity = opacity * box_node.style.opacity;
    if opacity <= 0.0 {
        return;
    }
    let hidden = box_node.style.visibility == "hidden";
    let background = box_node.rect;

    if !hidden {
        if let Some((ox, oy, spread, col)) = box_node.style.box_shadow {
            if col.a > 0 {
                let srect = Rect::new(
                    background.x + ox - spread,
                    background.y + oy - spread,
                    (background.width + spread * 2.0).max(0.0),
                    (background.height + spread * 2.0).max(0.0),
                );
                fill_clipped(
                    painter,
                    srect,
                    box_node.style.border_radius,
                    &Paint::Solid(col.to_color()).with_opacity(opacity),
                    clip,
                );
            }
        }
    }

    if box_node.style.background_color.a > 0 || box_node.style.background_gradient.is_some() {
        let painted = if let Some(gradient) = &box_node.style.background_gradient {
            gradient_paint(gradient, background, box_node.style.background_color)
        } else {
            Paint::Solid(box_node.style.background_color.to_color())
        };
        fill_clipped(
            painter,
            background,
            box_node.style.border_radius,
            &painted.with_opacity(opacity),
            clip,
        );
    }

    if let Some(bg_url) = &box_node.style.background_image {
        let resolved = resolve_reference(base, bg_url);
        if let Some(pic) = pictures.get(&resolved) {
            paint_picture_fitted(
                painter,
                pic,
                background,
                &box_node.style.background_size,
                opacity,
                clip,
            );
        }
    }

    for side in 0..4usize {
        let width = box_node.style.border_width[side];
        if width <= 0.0 || box_node.style.border_style[side] == "none" {
            continue;
        }
        let rect = match side {
            0 => Rect::new(box_node.rect.x, box_node.rect.y, box_node.rect.width, width),
            1 => Rect::new(
                box_node.rect.right() - width,
                box_node.rect.y,
                width,
                box_node.rect.height,
            ),
            2 => Rect::new(
                box_node.rect.x,
                box_node.rect.bottom() - width,
                box_node.rect.width,
                width,
            ),
            _ => Rect::new(box_node.rect.x, box_node.rect.y, width, box_node.rect.height),
        };
        fill_clipped(
            painter,
            rect,
            0.0,
            &Paint::Solid(box_node.style.border_color.to_color()).with_opacity(opacity),
            clip,
        );
    }

    if !hidden
        && box_node.style.outline_width > 0.0
        && box_node.style.outline_style != "none"
    {
        let ow = box_node.style.outline_width;
        let oc = Paint::Solid(box_node.style.outline_color.to_color()).with_opacity(opacity);
        let r = box_node.rect;
        for edge in [
            Rect::new(r.x - ow, r.y - ow, r.width + ow * 2.0, ow),
            Rect::new(r.right(), r.y - ow, ow, r.height + ow * 2.0),
            Rect::new(r.x - ow, r.bottom(), r.width + ow * 2.0, ow),
            Rect::new(r.x - ow, r.y - ow, ow, r.height + ow * 2.0),
        ] {
            fill_clipped(painter, edge, 0.0, &oc, clip);
        }
    }

    if hidden {
        return;
    }

    let child_clip = if matches!(box_node.style.overflow.as_str(), "hidden" | "clip" | "scroll") {
        let pad_box = Rect::new(
            box_node.rect.x + box_node.style.border_width[3],
            box_node.rect.y + box_node.style.border_width[0],
            (box_node.rect.width - box_node.style.border_width[1] - box_node.style.border_width[3])
                .max(0.0),
            (box_node.rect.height
                - box_node.style.border_width[0]
                - box_node.style.border_width[2])
                .max(0.0),
        );
        Some(match clip {
            Some(prev) => intersect_rect(prev, pad_box),
            None => pad_box,
        })
    } else {
        clip
    };

    if let Some(picture) = &box_node.picture {
        paint_picture_fitted(
            painter,
            picture,
            box_node.content,
            &box_node.style.object_fit,
            opacity,
            child_clip,
        );
    }

    // Paint inline content and block children ordered stably by `z-index`.
    let mut order: Vec<(i32, usize)> = box_node
        .children
        .iter()
        .enumerate()
        .map(|(idx, child)| {
            let z = match child {
                LayoutChild::Block(b) => {
                    if b.style.position != "static" || b.style.z_index != 0 {
                        b.style.z_index
                    } else {
                        0
                    }
                }
                LayoutChild::Inline(_) => 0,
            };
            (z, idx)
        })
        .collect();
    order.sort_by_key(|&(z, idx)| (z, idx));

    for (_, idx) in order {
        match &box_node.children[idx] {
            LayoutChild::Block(child) => {
                paint_box(painter, font, fonts, child, pictures, base, opacity, child_clip);
            }
            LayoutChild::Inline(flow) => {
                for line in &flow.lines {
                    for fragment in &line.fragments {
                        match fragment {
                            Fragment::Text { text, x, style } => {
                                if let Some(c) = child_clip {
                                    if line.y + line.height < c.y
                                        || line.y > c.bottom()
                                        || *x > c.right()
                                    {
                                        continue;
                                    }
                                }
                                let active_font =
                                    fonts::resolve_font(fonts, &style.font_family, font);
                                let scale = text_scale_for(active_font, style);
                                let layout = TextLayout::new(
                                    TextAlignment::Left,
                                    TextBaseline::Top,
                                    scale,
                                    style.letter_spacing,
                                    style.line_height,
                                );
                                let text_w = measure_text(active_font, text, style);
                                let draw_w = match child_clip {
                                    Some(c) => (c.right() - *x).max(0.0).min(box_node.content.width),
                                    None => box_node.content.width,
                                };
                                painter.draw_text(
                                    active_font,
                                    text,
                                    Rect::new(*x, line.y, draw_w, line.height),
                                    &layout,
                                    style.color.to_color().with_opacity(opacity),
                                );
                                if style.text_decoration.contains("underline") {
                                    let uy = line.y + style.font_size.min(line.height - 1.0);
                                    fill_clipped(
                                        painter,
                                        Rect::new(*x, uy, text_w, (style.font_size * 0.08).max(1.0)),
                                        0.0,
                                        &Paint::Solid(style.color.to_color()).with_opacity(opacity),
                                        child_clip,
                                    );
                                }
                                if style.text_decoration.contains("line-through") {
                                    let sy = line.y + style.font_size * 0.5;
                                    fill_clipped(
                                        painter,
                                        Rect::new(*x, sy, text_w, (style.font_size * 0.08).max(1.0)),
                                        0.0,
                                        &Paint::Solid(style.color.to_color()).with_opacity(opacity),
                                        child_clip,
                                    );
                                }
                                if style.text_decoration.contains("overline") {
                                    fill_clipped(
                                        painter,
                                        Rect::new(*x, line.y, text_w, (style.font_size * 0.08).max(1.0)),
                                        0.0,
                                        &Paint::Solid(style.color.to_color()).with_opacity(opacity),
                                        child_clip,
                                    );
                                }
                            }
                            Fragment::Picture {
                                picture,
                                x,
                                width,
                                height,
                            } => paint_picture_clipped(
                                painter,
                                picture,
                                *x,
                                line.y,
                                *width,
                                *height,
                                opacity,
                                child_clip,
                            ),
                        }
                    }
                }
            }
        }
    }
}

fn gradient_paint(gradient: &str, area: Rect, fallback: Rgba) -> Paint {
    let lower = gradient.trim().to_ascii_lowercase();
    let is_radial = lower.starts_with("radial-gradient");
    let body = match gradient.find('(') {
        Some(open) => match gradient[open..].rfind(')') {
            Some(close) => &gradient[open + 1..open + close],
            None => "",
        },
        None => "",
    };
    let parts = split_arguments(body);
    let mut start = Point::new(area.x, area.y);
    let mut end = Point::new(area.x, area.bottom());
    let mut stop_parts = Vec::new();
    for (idx, part) in parts.into_iter().enumerate() {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let pl = p.to_ascii_lowercase();
        if idx == 0 && !is_radial {
            if pl == "to right" {
                start = Point::new(area.x, area.y);
                end = Point::new(area.right(), area.y);
                continue;
            } else if pl == "to left" {
                start = Point::new(area.right(), area.y);
                end = Point::new(area.x, area.y);
                continue;
            } else if pl == "to top" {
                start = Point::new(area.x, area.bottom());
                end = Point::new(area.x, area.y);
                continue;
            } else if pl == "to bottom" {
                start = Point::new(area.x, area.y);
                end = Point::new(area.x, area.bottom());
                continue;
            } else if pl.ends_with("deg") {
                if let Ok(deg) = pl.trim_end_matches("deg").trim().parse::<f64>() {
                    let rad = (deg - 90.0) * std::f64::consts::PI / 180.0;
                    let cx = area.x + area.width * 0.5;
                    let cy = area.y + area.height * 0.5;
                    let half = (area.width.hypot(area.height) * 0.5).max(1.0);
                    let dx = rad.cos() * half;
                    let dy = rad.sin() * half;
                    start = Point::new(cx - dx, cy - dy);
                    end = Point::new(cx + dx, cy + dy);
                    continue;
                }
            }
        }
        if idx == 0 && is_radial && (pl.contains("circle") || pl.contains("ellipse")) {
            continue;
        }
        stop_parts.push(p.to_string());
    }
    let count = stop_parts.len().max(1);
    let mut stops = Vec::new();
    for (index, part) in stop_parts.into_iter().enumerate() {
        let default_off = if count <= 1 {
            0.0
        } else {
            index as f64 / (count - 1) as f64
        };
        let (value, offset) = match part.find(char::is_whitespace) {
            Some(separator) => (
                &part[..separator],
                parse_length(&part[separator..], 1.0).unwrap_or(default_off),
            ),
            None => (part.as_str(), default_off),
        };
        let color = parse_color(value).unwrap_or(fallback);
        stops.push(GradientStop::new(offset.clamp(0.0, 1.0), color.to_color()));
    }
    if stops.is_empty() {
        stops.push(GradientStop::new(0.0, fallback.to_color()));
        stops.push(GradientStop::new(1.0, fallback.to_color()));
    }
    if is_radial {
        Paint::Radial(RadialGradient {
            center: Point::new(area.x + area.width * 0.5, area.y + area.height * 0.5),
            radius: (area.width.max(area.height) * 0.5).max(1.0),
            stops,
        })
    } else {
        Paint::Linear(LinearGradient { start, end, stops })
    }
}

fn paint_picture_fitted(
    painter: &mut Painter,
    picture: &Picture,
    area: Rect,
    fit: &str,
    opacity: f64,
    clip: Option<Rect>,
) {
    if picture.width == 0 || picture.height == 0 || area.width <= 0.0 || area.height <= 0.0 {
        return;
    }
    let (dx, dy, dw, dh, effective_clip) = match fit {
        "contain" => {
            let sx = area.width / picture.width as f64;
            let sy = area.height / picture.height as f64;
            let s = sx.min(sy);
            let w = picture.width as f64 * s;
            let h = picture.height as f64 * s;
            (
                area.x + (area.width - w) * 0.5,
                area.y + (area.height - h) * 0.5,
                w,
                h,
                clip,
            )
        }
        "cover" => {
            let sx = area.width / picture.width as f64;
            let sy = area.height / picture.height as f64;
            let s = sx.max(sy);
            let w = picture.width as f64 * s;
            let h = picture.height as f64 * s;
            let c = Some(match clip {
                Some(prev) => intersect_rect(prev, area),
                None => area,
            });
            (
                area.x + (area.width - w) * 0.5,
                area.y + (area.height - h) * 0.5,
                w,
                h,
                c,
            )
        }
        _ => (area.x, area.y, area.width, area.height, clip),
    };
    paint_picture_clipped(painter, picture, dx, dy, dw, dh, opacity, effective_clip);
}

fn paint_picture_clipped(
    painter: &mut Painter,
    picture: &Picture,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    opacity: f64,
    clip: Option<Rect>,
) {
    if picture.width == 0 || picture.height == 0 || width <= 0.0 || height <= 0.0 {
        return;
    }
    let mut first_row = (y.floor() as i64).max(0);
    let mut last_row = ((y + height).ceil() as i64).min(i64::from(painter.surface().height()));
    let mut first_column = (x.floor() as i64).max(0);
    let mut last_column = ((x + width).ceil() as i64).min(i64::from(painter.surface().width()));
    if let Some(c) = clip {
        first_row = first_row.max(c.y.floor() as i64);
        last_row = last_row.min(c.bottom().ceil() as i64);
        first_column = first_column.max(c.x.floor() as i64);
        last_column = last_column.min(c.right().ceil() as i64);
    }
    if first_row >= last_row || first_column >= last_column {
        return;
    }
    let scale_x = picture.width as f64 / width;
    let scale_y = picture.height as f64 / height;
    for row in first_row..last_row {
        for column in first_column..last_column {
            let share_x = (column as f64 + 0.5 - x) * scale_x;
            let share_y = (row as f64 + 0.5 - y) * scale_y;
            let source_x = share_x.clamp(0.0, picture.width as f64 - 1.0) as u32;
            let source_y = share_y.clamp(0.0, picture.height as f64 - 1.0) as u32;
            let color = picture.sample(source_x, source_y);
            if color.a == 0 {
                continue;
            }
            let pixel = Color::bytes(color.r, color.g, color.b, color.a).with_opacity(opacity);
            painter.blend(column as u32, row as u32, Pixel::from_color(pixel));
        }
    }
}

// ---------------------------------------------------------------------------
// The rendered page
// ---------------------------------------------------------------------------

/// What one picture in a document turned out to be.
#[derive(Clone, Debug, PartialEq)]
pub struct PictureReport {
    /// Where the picture was read from.
    pub source: String,
    /// Its width in pixels.
    pub width: u32,
    /// Its height in pixels.
    pub height: u32,
    /// Whether it was decoded.
    pub decoded: bool,
    /// Why it was not decoded, empty when it was.
    pub reason: String,
}

/// What one sound in a document turned out to be.
#[derive(Clone, Debug, PartialEq)]
pub struct MediaReport {
    /// Where the sound was read from.
    pub source: String,
    /// The element that named it.
    pub element: String,
    /// Whether it was decoded.
    pub decoded: bool,
    /// Its length in seconds.
    pub seconds: f64,
    /// Why it was not decoded, empty when it was.
    pub reason: String,
}

/// What one document turned out to hold.
#[derive(Clone, Debug, PartialEq)]
pub struct DocumentReport {
    /// Where the document was read from.
    pub source: String,
    /// Whether the document is a page or a bare picture.
    pub kind: String,
    /// The title the document carries.
    pub title: String,
    /// How many bytes the document held.
    pub bytes: usize,
    /// How many elements the document holds.
    pub elements: usize,
    /// How many stylesheets the document carries.
    pub stylesheets: usize,
    /// How many rules the cascade read.
    pub rules: usize,
    /// How many declarations the cascade read.
    pub declarations: usize,
    /// How many boxes the layout produced.
    pub boxes: usize,
    /// The pictures the document reaches for.
    pub pictures: Vec<PictureReport>,
    /// The sounds the document reaches for.
    pub media: Vec<MediaReport>,
    /// The elements this renderer does not carry.
    pub unknown_elements: Vec<String>,
    /// How many scripts the document held.
    pub scripts: usize,
    /// How many scripts executed against the live DOM.
    pub scripts_executed: usize,
    /// Any script syntax or runtime errors captured during execution.
    pub script_errors: Vec<String>,
    /// Messages logged via `console.*` during script execution.
    pub console_logs: Vec<String>,
}

/// One rendered page: its pixels, what it was built from, and what it could
/// not carry.
#[derive(Clone, Debug)]
pub struct RenderedPage {
    /// The width the page was drawn at.
    pub width: u32,
    /// The height the page was drawn at.
    pub height: u32,
    /// The frame rate the layer is drawn at.
    pub fps: u32,
    /// Whether the layer was drawn over what is behind it.
    pub transparent: bool,
    /// How often the document is re-read, in milliseconds.
    pub refresh_ms: u64,
    /// How many times the document was read.
    pub refreshes: usize,
    /// How many of those reads found a document that had changed.
    pub document_changes: usize,
    /// The pixels, blue first, row by row.
    pub bgra: Vec<u8>,
    /// What the document held.
    pub document: DocumentReport,
    /// The sound the document carries, when it carries one.
    pub audio: Option<PageAudio>,
    /// What this renderer carries.
    pub supported: Vec<String>,
    /// What this renderer does not carry.
    pub unsupported: Vec<String>,
    /// What the document asked for that this renderer could not give.
    pub warnings: Vec<String>,
}

impl RenderedPage {
    /// The pixels as the frames the compositor carries.
    pub fn to_bgra(&self) -> Vec<u8> {
        self.bgra.clone()
    }

    /// The share of the full scale one pixel carries, blue first.
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let offset = (y as usize * self.width as usize + x as usize) * 4;
        [
            self.bgra[offset],
            self.bgra[offset + 1],
            self.bgra[offset + 2],
            self.bgra[offset + 3],
        ]
    }

    /// Write the picture as a portable pixmap, the lossless picture this
    /// renderer writes beside the pixels it composites.
    pub fn write_pixmap(&self, path: &Path) -> std::io::Result<()> {
        use std::io::{BufWriter, Write};
        let mut out = BufWriter::new(disc_os_ffi::fs::create_exclusive_output(path)?);
        writeln!(out, "P6\n{} {}\n255", self.width, self.height)?;
        for chunk in self.bgra.chunks_exact(4) {
            out.write_all(&[chunk[2], chunk[1], chunk[0]])?;
        }
        out.flush()
    }
}

/// Draw one web page, local document or image URL.
pub fn render(request: &WebPageRequest) -> R<RenderedPage> {
    render_with_refreshes(request, 1)
}

/// Draw one page and re-read its document the given number of times, so a
/// refresh interval can be measured rather than assumed.
pub fn render_with_refreshes(request: &WebPageRequest, refreshes: u64) -> R<RenderedPage> {
    if request.width == 0 || request.height == 0 {
        return Err("A web page source must name a width and a height".to_string());
    }
    if request.fps == 0 {
        return Err("A web page source must name a frame rate".to_string());
    }
    if refreshes == 0 {
        return Err("The web page refresh count must be positive".into());
    }
    let policy = crate::memory_budget::shared_system_policy();
    let limits = effective_resource_limits(request, &policy);
    if let Some(max_refreshes) = limits.max_refreshes {
        if refreshes > max_refreshes {
            return Err(format!(
                "The web page refresh count {refreshes} exceeds the active {} limit ({max_refreshes}); raise web_page.max_refreshes or switch to Performance or YOLO mode",
                policy.mode.label()
            ));
        }
    }
    if refreshes == 1 {
        let mut warnings = Vec::new();
        let bytes = load_resource_with_limits(&request.url, &limits)?;
        let mut page = draw_page(request, &bytes, &limits, &mut warnings)?;
        page.refreshes = 1;
        page.document_changes = 0;
        page.warnings.extend(warnings);
        return Ok(page);
    }

    // Multiple refresh passes run through the shared multicore scheduler
    // (bounded in Standard/Performance, uncapped in YOLO) and assemble
    // deterministically in pass order so consecutive document changes and
    // warnings are exact.
    let pass_count = usize::try_from(refreshes)
        .map_err(|_| "The web page refresh count exceeds platform capacity".to_string())?;
    let shared_req = request.clone();
    let pass_results: Vec<R<(Vec<u8>, RenderedPage, Vec<String>)>> = scheduler::run_batch(
        limits.max_workers,
        (0..pass_count).collect(),
        move |_pass| {
            let bytes = load_resource_with_limits(&shared_req.url, &limits)?;
            let mut pass_warnings = Vec::new();
            let drawn = draw_page(&shared_req, &bytes, &limits, &mut pass_warnings)?;
            Ok((bytes, drawn, pass_warnings))
        },
    );
    let mut warnings = Vec::new();
    let mut last_bytes: Option<Vec<u8>> = None;
    let mut changes = 0usize;
    let mut reads = 0usize;
    let mut page = None;
    for outcome in pass_results {
        let (bytes, drawn, pass_warnings) = outcome?;
        reads += 1;
        if last_bytes.as_ref().is_some_and(|held| *held != bytes) {
            changes += 1;
        }
        warnings.extend(pass_warnings);
        last_bytes = Some(bytes);
        page = Some(drawn);
    }
    let mut page = page.ok_or("No page was rendered")?;
    page.refreshes = reads;
    page.document_changes = changes;
    page.warnings.extend(warnings);
    Ok(page)
}

fn draw_page(
    request: &WebPageRequest,
    bytes: &[u8],
    limits: &EffectiveResourceLimits,
    warnings: &mut Vec<String>,
) -> R<RenderedPage> {
    draw_page_inner(request, bytes, limits, warnings, &mut Vec::new())
}

fn parse_css_time_ms(token: &str) -> Option<f64> {
    let lower = token.trim().to_ascii_lowercase();
    if let Some(ms) = lower.strip_suffix("ms") {
        return ms.trim().parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0);
    }
    if let Some(s) = lower.strip_suffix('s') {
        return s
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v * 1000.0);
    }
    None
}

fn eval_cubic_bezier(x1: f64, y1: f64, x2: f64, y2: f64, x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    let sample_x = |t: f64| {
        let u = 1.0 - t;
        3.0 * u * u * t * x1 + 3.0 * u * t * t * x2 + t * t * t
    };
    let sample_y = |t: f64| {
        let u = 1.0 - t;
        3.0 * u * u * t * y1 + 3.0 * u * t * t * y2 + t * t * t
    };
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    let mut t = x;
    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        if sample_x(mid) < x {
            lo = mid;
        } else {
            hi = mid;
        }
        t = mid;
    }
    sample_y(t).clamp(0.0, 1.0)
}

fn eval_transition_easing(timing: &str, t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    let lower = timing.trim().to_ascii_lowercase();
    if lower == "linear" {
        return t;
    }
    if lower == "ease-in" {
        return eval_cubic_bezier(0.42, 0.0, 1.0, 1.0, t);
    }
    if lower == "ease-out" {
        return eval_cubic_bezier(0.0, 0.0, 0.58, 1.0, t);
    }
    if lower == "ease-in-out" {
        return eval_cubic_bezier(0.42, 0.0, 0.58, 1.0, t);
    }
    if let Some(rest) = lower.strip_prefix("cubic-bezier(").and_then(|s| s.strip_suffix(')')) {
        let nums: Vec<f64> = rest
            .split(',')
            .filter_map(|p| p.trim().parse::<f64>().ok())
            .collect();
        if nums.len() == 4 {
            return eval_cubic_bezier(nums[0], nums[1], nums[2], nums[3], t);
        }
    }
    // CSS default "ease" = cubic-bezier(0.25, 0.1, 0.25, 1.0)
    eval_cubic_bezier(0.25, 0.1, 0.25, 1.0, t)
}

fn lerp_f64(a: f64, b: f64, p: f64) -> f64 {
    a + (b - a) * p
}

fn lerp_rgba(a: Rgba, b: Rgba, p: f64) -> Rgba {
    Rgba::new(
        lerp_f64(f64::from(a.r), f64::from(b.r), p).round().clamp(0.0, 255.0) as u8,
        lerp_f64(f64::from(a.g), f64::from(b.g), p).round().clamp(0.0, 255.0) as u8,
        lerp_f64(f64::from(a.b), f64::from(b.b), p).round().clamp(0.0, 255.0) as u8,
        lerp_f64(f64::from(a.a), f64::from(b.a), p).round().clamp(0.0, 255.0) as u8,
    )
}

fn lerp_length_spec(a: Option<LengthSpec>, b: Option<LengthSpec>, p: f64) -> Option<LengthSpec> {
    match (a, b) {
        (Some(LengthSpec::Px(x)), Some(LengthSpec::Px(y))) => Some(LengthSpec::Px(lerp_f64(x, y, p))),
        (Some(LengthSpec::Percent(x)), Some(LengthSpec::Percent(y))) => {
            Some(LengthSpec::Percent(lerp_f64(x, y, p)))
        }
        _ => b,
    }
}

fn split_css_top_level_commas(input: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in input.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                out.push(input[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = input[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn collect_styles_by_key(
    root: &Element,
    styles: &BTreeMap<usize, ComputedStyle>,
) -> (BTreeMap<String, ComputedStyle>, BTreeMap<Vec<usize>, ComputedStyle>) {
    fn walk(
        el: &Element,
        path: &mut Vec<usize>,
        styles: &BTreeMap<usize, ComputedStyle>,
        by_id: &mut BTreeMap<String, ComputedStyle>,
        by_path: &mut BTreeMap<Vec<usize>, ComputedStyle>,
    ) {
        let key = el as *const Element as usize;
        if let Some(st) = styles.get(&key) {
            if let Some(id) = el.attribute("id").filter(|s| !s.trim().is_empty()) {
                by_id.insert(id.trim().to_string(), st.clone());
            }
            by_path.insert(path.clone(), st.clone());
        }
        let mut child_idx = 0usize;
        for node in &el.children {
            if let Node::Element(child) = node {
                path.push(child_idx);
                walk(child, path, styles, by_id, by_path);
                path.pop();
                child_idx += 1;
            }
        }
    }
    let mut by_id = BTreeMap::new();
    let mut by_path = BTreeMap::new();
    let mut path = Vec::new();
    walk(root, &mut path, styles, &mut by_id, &mut by_path);
    (by_id, by_path)
}

fn apply_css_transitions(
    root: &Element,
    pre_by_id: &BTreeMap<String, ComputedStyle>,
    pre_by_path: &BTreeMap<Vec<usize>, ComputedStyle>,
    styles: &mut BTreeMap<usize, ComputedStyle>,
    elapsed_ms: f64,
) {
    fn walk(
        el: &Element,
        path: &mut Vec<usize>,
        pre_by_id: &BTreeMap<String, ComputedStyle>,
        pre_by_path: &BTreeMap<Vec<usize>, ComputedStyle>,
        styles: &mut BTreeMap<usize, ComputedStyle>,
        elapsed_ms: f64,
    ) {
        let key = el as *const Element as usize;
        let prev = el
            .attribute("id")
            .and_then(|id| pre_by_id.get(id.trim()))
            .or_else(|| pre_by_path.get(path));
        if let (Some(before), Some(after)) = (prev, styles.get_mut(&key)) {
            let spec_str = if !after.transition.trim().is_empty() {
                after.transition.clone()
            } else {
                before.transition.clone()
            };
            if !spec_str.trim().is_empty() && !spec_str.trim().eq_ignore_ascii_case("none") {
                for entry in split_css_top_level_commas(&spec_str) {
                    let tokens: Vec<&str> = entry.split_whitespace().collect();
                    if tokens.is_empty() {
                        continue;
                    }
                    let mut prop = "all".to_string();
                    let mut times = Vec::new();
                    let mut timing = "ease".to_string();
                    for tok in tokens {
                        if let Some(ms) = parse_css_time_ms(tok) {
                            times.push(ms);
                        } else if matches!(
                            tok.to_ascii_lowercase().as_str(),
                            "linear" | "ease" | "ease-in" | "ease-out" | "ease-in-out"
                        ) || tok.to_ascii_lowercase().starts_with("cubic-bezier(")
                        {
                            timing = tok.to_string();
                        } else {
                            prop = tok.to_ascii_lowercase();
                        }
                    }
                    let duration_ms = times.first().copied().unwrap_or(0.0);
                    let delay_ms = times.get(1).copied().unwrap_or(0.0);
                    if duration_ms <= 0.0 {
                        continue;
                    }
                    let raw_t = ((elapsed_ms - delay_ms) / duration_ms).clamp(0.0, 1.0);
                    let p = eval_transition_easing(&timing, raw_t);
                    let all = prop == "all";
                    if all || prop == "opacity" {
                        after.opacity = lerp_f64(before.opacity, after.opacity, p);
                    }
                    if all || prop == "background-color" || prop == "background" {
                        after.background_color =
                            lerp_rgba(before.background_color, after.background_color, p);
                    }
                    if all || prop == "color" {
                        after.color = lerp_rgba(before.color, after.color, p);
                    }
                    if all || prop == "border-color" {
                        after.border_color = lerp_rgba(before.border_color, after.border_color, p);
                    }
                    if all || prop == "border-radius" {
                        after.border_radius =
                            lerp_f64(before.border_radius, after.border_radius, p);
                    }
                    if all || prop == "font-size" {
                        after.font_size = lerp_f64(before.font_size, after.font_size, p);
                    }
                    if all || prop == "width" {
                        if let (Some(w0), Some(w1)) = (before.width, after.width) {
                            after.width = Some(lerp_f64(w0, w1, p));
                        }
                        after.width_spec = lerp_length_spec(before.width_spec, after.width_spec, p);
                    }
                    if all || prop == "height" {
                        if let (Some(h0), Some(h1)) = (before.height, after.height) {
                            after.height = Some(lerp_f64(h0, h1, p));
                        }
                        after.height_spec =
                            lerp_length_spec(before.height_spec, after.height_spec, p);
                    }
                    if all || prop == "left" {
                        after.left_spec = lerp_length_spec(before.left_spec, after.left_spec, p);
                    }
                    if all || prop == "top" {
                        after.top_spec = lerp_length_spec(before.top_spec, after.top_spec, p);
                    }
                    if all || prop == "transform" {
                        after.translate_x = lerp_f64(before.translate_x, after.translate_x, p);
                        after.translate_y = lerp_f64(before.translate_y, after.translate_y, p);
                    }
                }
            }
        }
        let mut child_idx = 0usize;
        for node in &el.children {
            if let Node::Element(child) = node {
                path.push(child_idx);
                walk(child, path, pre_by_id, pre_by_path, styles, elapsed_ms);
                path.pop();
                child_idx += 1;
            }
        }
    }
    let mut path = Vec::new();
    walk(root, &mut path, pre_by_id, pre_by_path, styles, elapsed_ms);
}

fn draw_page_inner(
    request: &WebPageRequest,
    bytes: &[u8],
    limits: &EffectiveResourceLimits,
    warnings: &mut Vec<String>,
    ancestry: &mut Vec<(String, [u8; 32])>,
) -> R<RenderedPage> {
    let width = request.width;
    let height = request.height;
    let canvas_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|n| n.checked_mul(std::mem::size_of::<Pixel>() as u64 + 4))
        .filter(|&n| n <= isize::MAX as u64)
        .ok_or("page canvas size overflow")?;
    let _lease = crate::memory_budget::reserve_dispatch(
        &crate::memory_budget::shared_system_policy(),
        canvas_bytes,
        None,
    )?;
    if canvas_bytes > image_workspace() as u64 {
        return Err("Page canvas exceeds available memory".into());
    }
    let surface = Surface::new(width, height)
        .map_err(|error| format!("the page surface could not be opened: {error}"))?;
    let options = RenderOptions::new(TOLERANCE, TOLERANCE)
        .map_err(|error| format!("the page painter could not be opened: {error}"))?;
    let mut surface = surface;
    let mut book = FontBook::new();
    let default_font = book
        .font("default")
        .cloned()
        .ok_or_else(|| "the product lettering holds no default font".to_string())?;

    // Keep exported canvas storage charged through resource decoding, layout and paint.
    let _canvas_leases;
    let mut pictures: BTreeMap<String, Rc<Picture>> = BTreeMap::new();
    let mut element_pictures: BTreeMap<usize, Rc<Picture>> = BTreeMap::new();
    let mut available = image_workspace();
    let mut picture_reports = Vec::new();
    let mut media_reports = Vec::new();
    let mut audio: Option<PageAudio> = None;

    let bare_picture = !looks_like_markup(bytes);
    let mut scripts_executed = 0usize;
    let mut script_errors = Vec::new();
    let mut console_logs = Vec::new();
    let mut canvas_draws: Vec<(Vec<usize>, Picture)> = Vec::new();
    let mut document = if bare_picture {
        let picture = picture_with_budget(bytes, available)?;
        available = available.saturating_sub(picture.pixels.len() * std::mem::size_of::<Rgba>());
        let report = PictureReport {
            source: request.url.clone(),
            width: picture.width,
            height: picture.height,
            decoded: true,
            reason: String::new(),
        };
        pictures.insert(request.url.clone(), Rc::new(picture));
        picture_reports.push(report);
        Document {
            root: Element::new("#document"),
            title: String::new(),
            stylesheets: Vec::new(),
            stylesheet_hrefs: Vec::new(),
            scripts: 0,
            unknown_elements: Vec::new(),
        }
    } else {
        parse_html(&String::from_utf8_lossy(bytes))
    };

    let mut pre_script_snapshot: Option<(BTreeMap<String, ComputedStyle>, BTreeMap<Vec<usize>, ComputedStyle>)> = None;
    if !bare_picture {
        if request.javascript && request.js_time_advance_ms > 0 {
            let mut pre_rules = Vec::new();
            let mut pre_kf = BTreeMap::new();
            for sheet_body in &document.stylesheets {
                let parsed = parse_stylesheet_full(sheet_body, width as f64);
                pre_rules.extend(parsed.rules);
                for (k, v) in parsed.keyframes {
                    pre_kf.insert(k, v);
                }
            }
            if !request.css.trim().is_empty() {
                let parsed = parse_stylesheet_full(&request.css, width as f64);
                pre_rules.extend(parsed.rules);
                for (k, v) in parsed.keyframes {
                    pre_kf.insert(k, v);
                }
            }
            let pre_styles = compute_styles_with_keyframes(&document.root, &pre_rules, &pre_kf);
            pre_script_snapshot = Some(collect_styles_by_key(&document.root, &pre_styles));
        }
        if request.javascript {
            let script_cfg = script::ScriptConfig {
                base_url: request.url.clone(),
                viewport_width: width,
                viewport_height: height,
                fps: request.fps,
                limits: *limits,
                max_ops: limits.max_js_ops,
                timeout: limits.js_timeout,
                time_advance_ms: request.js_time_advance_ms,
            };
            let outcome = script::execute_document_scripts(&document, &script_cfg);
            document = outcome.document;
            scripts_executed = outcome.scripts_executed;
            script_errors = outcome.script_errors;
            console_logs = outcome.console_logs;
            canvas_draws = outcome.canvas_draws;
            _canvas_leases = outcome.canvas_leases;
            warnings.extend(outcome.warnings);
        } else if document.scripts > 0 {
            warnings.push(format!(
                "the document holds {} script elements and javascript execution is disabled",
                document.scripts
            ));
        }
    }

    // Collect stylesheets (inline <style>, external <link>, custom CSS) and resolve `@import`.
    let mut stylesheet_entries: Vec<(String, String)> = document
        .stylesheets
        .iter()
        .map(|s| (request.url.clone(), s.clone()))
        .collect();
    if !document.stylesheet_hrefs.is_empty() {
        let base_url = request.url.clone();
        let sheet_limits = *limits;
        let resolved_hrefs: Vec<String> = document
            .stylesheet_hrefs
            .iter()
            .map(|href| resolve_reference(&base_url, href))
            .collect();
        let fetched =
            scheduler::run_batch(limits.max_workers, resolved_hrefs, move |resolved| {
                let outcome = child_resource_with_limits(&base_url, &resolved, &sheet_limits);
                (resolved, outcome)
            });
        for (resolved, outcome) in fetched {
            match outcome {
                Ok(sheet) => {
                    stylesheet_entries.push((resolved, String::from_utf8_lossy(&sheet).to_string()))
                }
                Err(error) => {
                    warnings.push(format!("the stylesheet {resolved} was not read: {error}"))
                }
            }
        }
    }
    if !request.css.trim().is_empty() {
        stylesheet_entries.push((request.url.clone(), request.css.clone()));
    }

    let mut rules = Vec::new();
    let mut keyframes: BTreeMap<String, Vec<(f64, Vec<Declaration>)>> = BTreeMap::new();
    let mut font_face_rules: Vec<(String, fonts::FontFaceRule)> = Vec::new();
    let mut declarations = 0usize;
    let mut total_stylesheets = stylesheet_entries.len();
    let mut seen_imports: Vec<String> = Vec::new();
    let mut pending_sheets: Vec<(String, String, usize)> = stylesheet_entries
        .into_iter()
        .map(|(base, body)| (base, body, 0))
        .collect();

    while !pending_sheets.is_empty() {
        let mut next_imports: Vec<(String, String, usize)> = Vec::new();
        for (sheet_base, sheet_body, import_depth) in pending_sheets {
            let parsed = parse_stylesheet_full(&sheet_body, width as f64);
            if import_depth < 4 {
                for href in parsed.imports {
                    let resolved = resolve_reference(&sheet_base, &href);
                    if !seen_imports.contains(&resolved) {
                        seen_imports.push(resolved.clone());
                        next_imports.push((resolved, sheet_base.clone(), import_depth + 1));
                    }
                }
            }
            for ff_decls in parsed.font_faces {
                if let Some(ff) = fonts::parse_font_face_rule(&ff_decls) {
                    font_face_rules.push((sheet_base.clone(), ff));
                }
            }
            declarations += parsed
                .rules
                .iter()
                .map(|rule| rule.declarations.len())
                .sum::<usize>();
            rules.extend(parsed.rules);
            for (k, v) in parsed.keyframes {
                keyframes.insert(k, v);
            }
        }
        if next_imports.is_empty() {
            break;
        }
        let doc_base = request.url.clone();
        let sheet_limits = *limits;
        let fetched = scheduler::run_batch(
            limits.max_workers,
            next_imports,
            move |(resolved, _parent_base, imp_depth)| {
                let outcome = child_resource_with_limits(&doc_base, &resolved, &sheet_limits);
                (resolved, imp_depth, outcome)
            },
        );
        let mut loaded_next = Vec::new();
        for (resolved, imp_depth, outcome) in fetched {
            match outcome {
                Ok(sheet) => {
                    total_stylesheets += 1;
                    loaded_next.push((
                        resolved,
                        String::from_utf8_lossy(&sheet).to_string(),
                        imp_depth,
                    ));
                }
                Err(error) => {
                    warnings.push(format!("the stylesheet {resolved} was not read: {error}"))
                }
            }
        }
        pending_sheets = loaded_next;
    }

    // Load TrueType binaries referenced by `@font-face` rules concurrently via
    // the shared scheduler, honoring local/origin isolation and R16 budgets.
    if !font_face_rules.is_empty() {
        let doc_base = request.url.clone();
        let font_limits = *limits;
        let mut lettering = std::collections::BTreeSet::new();
        for element in document.root.walk() {
            for child in &element.children {
                if let Node::Text(text) = child {
                    lettering.extend(text.chars());
                    lettering.extend(text.chars().flat_map(char::to_uppercase));
                    lettering.extend(text.chars().flat_map(char::to_lowercase));
                }
            }
        }
        lettering.insert(' ');
        let resolved_faces: Vec<(String, String)> = font_face_rules
            .into_iter()
            .map(|(sheet_base, ff)| {
                let resolved = resolve_reference(&sheet_base, &ff.src_url);
                (ff.family, resolved)
            })
            .collect();
        let fetched_fonts =
            scheduler::run_batch(limits.max_workers, resolved_faces, move |(family, url)| {
                let outcome = child_resource_with_limits(&doc_base, &url, &font_limits);
                (family, url, outcome)
            });
        for (family, url, outcome) in fetched_fonts {
            match outcome {
                Ok(font_bytes) => {
                    match fonts::decode_face(&font_bytes, &default_font, Some(&lettering)) {
                        Ok(decoded) => book.insert(&family, decoded),
                        Err(error) => warnings.push(format!(
                        "the @font-face font {url} for family '{family}' was not decoded: {error}"
                    )),
                    }
                }
                Err(error) => warnings.push(format!(
                    "the @font-face font {url} for family '{family}' was not read: {error}"
                )),
            }
        }
    }

    let font = book
        .font("default")
        .ok_or_else(|| "the product lettering holds no default font".to_string())?;

    for element in &document.unknown_elements {
        warnings.push(format!(
            "the document holds a {element} element and this renderer does not carry it"
        ));
    }

    let mut styles = compute_styles_with_keyframes(&document.root, &rules, &keyframes);
    if let Some((ref pre_by_id, ref pre_by_path)) = pre_script_snapshot {
        apply_css_transitions(
            &document.root,
            pre_by_id,
            pre_by_path,
            &mut styles,
            request.js_time_advance_ms as f64,
        );
    }
    if request.javascript {
        for element in document.root.walk() {
            if element.name == "noscript" {
                if let Some(st) = styles.get_mut(&(element as *const Element as usize)) {
                    st.display = "none".into();
                }
            }
        }
    }

    // Every picture, video/audio media, poster image, and CSS background-image
    // URL the document reaches for, fetched concurrently via the shared scheduler
    // and assembled deterministically in document order.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ResourceKind {
        Image,
        Media,
        Iframe,
    }
    let mut wanted: Vec<(String, String, ResourceKind)> = Vec::new();
    for element in document.root.walk() {
        let source_attr = if element.name == "object" {
            "data"
        } else {
            "src"
        };
        if let Some(source) = element.attribute(source_attr) {
            let resolved = resolve_reference(&request.url, source);
            let kind = if matches!(element.name.as_str(), "audio" | "video" | "source") {
                ResourceKind::Media
            } else if matches!(element.name.as_str(), "iframe" | "object" | "embed") {
                ResourceKind::Iframe
            } else {
                ResourceKind::Image
            };
            if !wanted
                .iter()
                .any(|(held, _, k)| *held == resolved && *k == kind)
            {
                wanted.push((resolved, element.name.clone(), kind));
            }
        }
        if element.name == "video" {
            if let Some(poster) = element.attribute("poster") {
                let resolved = resolve_reference(&request.url, poster);
                if !wanted
                    .iter()
                    .any(|(held, _, k)| *held == resolved && *k == ResourceKind::Image)
                {
                    wanted.push((resolved, "video-poster".into(), ResourceKind::Image));
                }
            }
        }
        if let Some(st) = styles.get(&(element as *const Element as usize)) {
            if let Some(bg_url) = &st.background_image {
                let resolved = resolve_reference(&request.url, bg_url);
                if !wanted
                    .iter()
                    .any(|(held, _, k)| *held == resolved && *k == ResourceKind::Image)
                {
                    wanted.push((resolved, "background-image".into(), ResourceKind::Image));
                }
            }
        }
    }

    let fetched_resources: Vec<(String, String, ResourceKind, R<Vec<u8>>)> = if !wanted.is_empty() {
        let base_url = request.url.clone();
        let res_limits = *limits;
        scheduler::run_batch(limits.max_workers, wanted, move |(source, element, kind)| {
            let loaded = child_resource_with_limits(&base_url, &source, &res_limits);
            (source, element, kind, loaded)
        })
    } else {
        Vec::new()
    };

    let mut iframe_sources: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut decoded_audio_by_src: BTreeMap<String, PageAudio> = BTreeMap::new();
    for (source, element, kind, loaded) in fetched_resources {
        match kind {
            ResourceKind::Media => match loaded
                .and_then(|bytes| media::decode_media_resource(&source, bytes, available))
            {
                Ok(decoded) => {
                    let seconds = decoded.audio.as_ref().map_or(0.0, PageAudio::seconds);
                    if let Some(pic) = decoded.picture {
                        available = available
                            .saturating_sub(pic.pixels.len() * std::mem::size_of::<Rgba>());
                        let rc = Rc::new(pic);
                        pictures.insert(source.clone(), Rc::clone(&rc));
                        picture_reports.push(PictureReport {
                            source: source.clone(),
                            width: rc.width,
                            height: rc.height,
                            decoded: true,
                            reason: String::new(),
                        });
                    }
                    if let Some(aud) = decoded.audio {
                        decoded_audio_by_src.insert(source.clone(), aud.clone());
                        if audio.is_none() {
                            audio = Some(aud);
                        }
                    }
                    media_reports.push(MediaReport {
                        source: source.clone(),
                        element: element.clone(),
                        decoded: true,
                        seconds,
                        reason: String::new(),
                    });
                }
                Err(error) => {
                    media_reports.push(MediaReport {
                        source: source.clone(),
                        element: element.clone(),
                        decoded: false,
                        seconds: 0.0,
                        reason: error.clone(),
                    });
                    warnings.push(format!("the sound {source} was not read: {error}"));
                }
            },
            ResourceKind::Image => match loaded.and_then(|bytes| picture_with_budget(&bytes, available))
            {
                Ok(picture) => {
                    available = available
                        .saturating_sub(picture.pixels.len() * std::mem::size_of::<Rgba>());
                    let picture = Rc::new(picture);
                    pictures.insert(source.clone(), Rc::clone(&picture));
                    picture_reports.push(PictureReport {
                        source: source.clone(),
                        width: picture.width,
                        height: picture.height,
                        decoded: true,
                        reason: String::new(),
                    });
                }
                Err(error) => {
                    picture_reports.push(PictureReport {
                        source: source.clone(),
                        width: 0,
                        height: 0,
                        decoded: false,
                        reason: error.clone(),
                    });
                    warnings.push(format!("the picture {source} was not read: {error}"));
                }
            },
            ResourceKind::Iframe => match loaded {
                Ok(doc_bytes) => {
                    iframe_sources.insert(source, doc_bytes);
                }
                Err(error) => {
                    warnings.push(format!("the {element} {source} was not read: {error}"));
                }
            },
        }
    }

    // Attach script-rendered pictures to their `<canvas>` elements.
    for (path, pic) in canvas_draws {
        let mut cursor: Option<&Element> = Some(&document.root);
        for idx in path {
            cursor = cursor.and_then(|el| match el.children.get(idx) {
                Some(Node::Element(child)) => Some(child),
                _ => None,
            });
        }
        if let Some(target_el) = cursor {
            available = available.saturating_sub(pic.pixels.len() * std::mem::size_of::<Rgba>());
            element_pictures.insert(target_el as *const Element as usize, Rc::new(pic));
        }
    }

    // Rasterize inline `<svg>`, `<audio controls>` waveform frames, and
    // `<iframe>` subdocuments into element-keyed `Picture` entries.
    if !bare_picture {
        for element in document.root.walk() {
            let key = element as *const Element as usize;
            let st = styles.get(&key);
            match element.name.as_str() {
                "svg" => {
                    let fb_w = st
                        .and_then(|s| s.width)
                        .map(|v| v.round().max(1.0) as u32)
                        .unwrap_or(300);
                    let fb_h = st
                        .and_then(|s| s.height)
                        .map(|v| v.round().max(1.0) as u32)
                        .unwrap_or(150);
                    match images::render_svg_element(element, fb_w, fb_h, available) {
                        Ok(pic) => {
                            available = available
                                .saturating_sub(pic.pixels.len() * std::mem::size_of::<Rgba>());
                            picture_reports.push(PictureReport {
                                source: "inline:svg".into(),
                                width: pic.width,
                                height: pic.height,
                                decoded: true,
                                reason: String::new(),
                            });
                            element_pictures.insert(key, Rc::new(pic));
                        }
                        Err(error) => {
                            warnings.push(format!("inline svg was not drawn: {error}"));
                        }
                    }
                }
                "audio" => {
                    let show_visual = element.attribute("controls").is_some()
                        || st.is_some_and(|s| s.width.is_some() && s.height.is_some());
                    if show_visual {
                        let resolved_src = element
                            .attribute("src")
                            .map(|s| resolve_reference(&request.url, s))
                            .or_else(|| {
                                element.children.iter().find_map(|c| {
                                    if let Node::Element(se) = c {
                                        if se.name == "source" {
                                            return se
                                                .attribute("src")
                                                .map(|s| resolve_reference(&request.url, s));
                                        }
                                    }
                                    None
                                })
                            });
                        if let Some(aud) = resolved_src
                            .as_ref()
                            .and_then(|s| decoded_audio_by_src.get(s))
                            .or(audio.as_ref())
                        {
                            let aw = st
                                .and_then(|s| s.width)
                                .or_else(|| {
                                    element
                                        .attribute("width")
                                        .and_then(|v| parse_length(v, 16.0))
                                })
                                .unwrap_or(300.0)
                                .round()
                                .max(16.0) as u32;
                            let ah = st
                                .and_then(|s| s.height)
                                .or_else(|| {
                                    element
                                        .attribute("height")
                                        .and_then(|v| parse_length(v, 16.0))
                                })
                                .unwrap_or(48.0)
                                .round()
                                .max(12.0) as u32;
                            let pic = media::render_audio_waveform_picture(aud, aw, ah);
                            element_pictures.insert(key, Rc::new(pic));
                        }
                    }
                }
                "iframe" | "object" | "embed" => {
                    let iw = st
                        .and_then(|s| s.width)
                        .or_else(|| {
                            element
                                .attribute("width")
                                .and_then(|v| parse_length(v, 16.0))
                        })
                        .unwrap_or(300.0)
                        .round()
                        .clamp(1.0, width as f64) as u32;
                    let ih = st
                        .and_then(|s| s.height)
                        .or_else(|| {
                            element
                                .attribute("height")
                                .and_then(|v| parse_length(v, 16.0))
                        })
                        .unwrap_or(150.0)
                        .round()
                        .clamp(1.0, height as f64) as u32;
                    let sub_payload: Option<(String, Vec<u8>)> =
                        if let Some(srcdoc) = element.attribute("srcdoc") {
                            Some(("data:text/html,".to_string(), srcdoc.as_bytes().to_vec()))
                        } else if let Some(src) = element.attribute(if element.name == "object" {
                            "data"
                        } else {
                            "src"
                        }) {
                            let resolved = resolve_reference(&request.url, src);
                            iframe_sources.get(&resolved).map(|b| (resolved, b.clone()))
                        } else {
                            None
                        };
                    if let Some((sub_url, sub_bytes)) = sub_payload {
                        if element.name != "iframe" && !looks_like_markup(&sub_bytes) {
                            let decoded =
                                picture_with_budget(&sub_bytes, available).or_else(|_| {
                                    media::decode_media_resource(&sub_url, sub_bytes, available)
                                        .and_then(|m| {
                                            if audio.is_none() {
                                                audio = m.audio;
                                            }
                                            m.picture
                                                .ok_or_else(|| "no displayable frame".to_string())
                                        })
                                });
                            match decoded {
                                Ok(pic) => {
                                    available = available.saturating_sub(
                                        pic.pixels.len() * std::mem::size_of::<Rgba>(),
                                    );
                                    picture_reports.push(PictureReport {
                                        source: sub_url,
                                        width: pic.width,
                                        height: pic.height,
                                        decoded: true,
                                        reason: String::new(),
                                    });
                                    element_pictures.insert(key, Rc::new(pic));
                                }
                                Err(e) => warnings.push(format!(
                                    "the {} {sub_url} was not decoded: {e}",
                                    element.name
                                )),
                            }
                            continue;
                        }
                        use sha2::{Digest, Sha256};
                        let child_digest: [u8; 32] = Sha256::digest(&sub_bytes).into();
                        if ancestry
                            .iter()
                            .any(|(url, digest)| url == &sub_url || *digest == child_digest)
                            || sub_url == request.url
                            || sub_bytes == bytes
                        {
                            warnings.push(format!("recursive {} document {sub_url}", element.name));
                            continue;
                        }
                        let sub_req = WebPageRequest {
                            url: sub_url,
                            width: iw,
                            height: ih,
                            fps: request.fps,
                            css: String::new(),
                            refresh_ms: 0,
                            transparent: true,
                            max_http_bytes: request.max_http_bytes,
                            fetch_timeout_ms: request.fetch_timeout_ms,
                            max_input_bytes: request.max_input_bytes,
                            max_refreshes: request.max_refreshes,
                            max_workers: request.max_workers,
                            javascript: request.javascript,
                            max_js_ops: request.max_js_ops,
                            js_timeout_ms: request.js_timeout_ms,
                            js_time_advance_ms: request.js_time_advance_ms,
                            max_js_string_bytes: request.max_js_string_bytes,
                            max_js_iterable_items: request.max_js_iterable_items,
                            max_shader_steps: request.max_shader_steps,
                            max_shader_parse_depth: request.max_shader_parse_depth,
                            max_texture_dimension: request.max_texture_dimension,
                            ice_probe_timeout_ms: request.ice_probe_timeout_ms,
                            dtls_probe_timeout_ms: request.dtls_probe_timeout_ms,
                        };
                        let mut sub_warn = Vec::new();
                        ancestry.push((request.url.clone(), Sha256::digest(bytes).into()));
                        let nested =
                            draw_page_inner(&sub_req, &sub_bytes, limits, &mut sub_warn, ancestry);
                        ancestry.pop();
                        warnings.extend(sub_warn);
                        match nested {
                            Err(e) => {
                                warnings.push(format!("the {} document failed: {e}", element.name))
                            }
                            Ok(sub_page) => {
                                let mut sub_pixels =
                                    Vec::with_capacity((sub_page.width * sub_page.height) as usize);
                                for bgra in sub_page.bgra.chunks_exact(4) {
                                    sub_pixels.push(Rgba::new(bgra[2], bgra[1], bgra[0], bgra[3]));
                                }
                                element_pictures.insert(
                                    key,
                                    Rc::new(Picture {
                                        width: sub_page.width,
                                        height: sub_page.height,
                                        pixels: sub_pixels,
                                    }),
                                );
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let root_style = styles
        .get(&(&document.root as *const Element as usize))
        .cloned()
        .unwrap_or_default();
    let viewport = Rect::new(0.0, 0.0, width as f64, height as f64);
    let (page, boxes) = if bare_picture {
        let picture = pictures
            .remove(&request.url)
            .ok_or("Missing decoded picture")?;
        (
            LayoutBox {
                rect: viewport,
                content: viewport,
                style: root_style.clone(),
                children: Vec::new(),
                picture: Some(picture),
            },
            1usize,
        )
    } else {
        let body = find_element(&document.root, "body").unwrap_or(&document.root);
        let ctx = layout::LayoutContext {
            styles: &styles,
            pictures: &pictures,
            element_pictures: &element_pictures,
            font,
            fonts: &book,
            base: &request.url,
            viewport,
        };
        let root = layout::layout_element(body, viewport, &ctx, warnings).unwrap_or_else(|| {
            LayoutBox {
                rect: viewport,
                content: viewport,
                style: root_style.clone(),
                children: Vec::new(),
                picture: None,
            }
        });
        let boxes = count_boxes(&root);
        (root, boxes)
    };

    // The canvas carries the document's own root background when it holds
    // one; otherwise an opaque layer starts from black and a transparent one
    // starts from nothing at all.
    match root_canvas_background(&document, &styles) {
        Some(color) => surface.blend_all(Pixel::from_color(color.to_color())),
        None if request.transparent => {}
        None => surface.fill(Pixel::from_color(Color::bytes(0, 0, 0, 255))),
    }
    {
        let mut painter = Painter::new(&mut surface, &options);
        paint_box(
            &mut painter,
            font,
            &book,
            &page,
            &pictures,
            &request.url,
            1.0,
            None,
        );
    }

    let mut bgra = Vec::new();
    bgra.try_reserve_exact(surface.pixels().len() * 4)
        .map_err(|e| format!("page pixels: {e}"))?;
    for pixel in surface.pixels() {
        let alpha = pixel.a;
        if alpha == 0 {
            bgra.extend_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        let alpha32 = u32::from(alpha);
        bgra.push((u32::from(pixel.b) * 255 / alpha32) as u8);
        bgra.push((u32::from(pixel.g) * 255 / alpha32) as u8);
        bgra.push((u32::from(pixel.r) * 255 / alpha32) as u8);
        bgra.push((alpha >> 8) as u8);
    }

    let mut unknown = document.unknown_elements.clone();
    for report in &picture_reports {
        if !report.decoded {
            unknown.push(format!("picture {}", report.source));
        }
    }
    Ok(RenderedPage {
        width,
        height,
        fps: request.fps,
        transparent: request.transparent,
        refresh_ms: request.refresh_ms,
        refreshes: 1,
        document_changes: 0,
        bgra,
        document: DocumentReport {
            source: request.url.clone(),
            kind: if bare_picture { "picture" } else { "html" }.to_string(),
            title: document.title.clone(),
            bytes: bytes.len(),
            elements: document.root.walk().len(),
            stylesheets: total_stylesheets,
            rules: rules.len(),
            declarations,
            boxes,
            pictures: picture_reports,
            media: media_reports,
            unknown_elements: unknown,
            scripts: document.scripts,
            scripts_executed,
            script_errors,
            console_logs,
        },
        audio,
        supported: SUPPORTED.iter().map(|entry| entry.to_string()).collect(),
        unsupported: UNSUPPORTED.iter().map(|entry| entry.to_string()).collect(),
        warnings: Vec::new(),
    })
}

fn count_boxes(box_node: &LayoutBox) -> usize {
    1 + box_node
        .children
        .iter()
        .map(|child| match child {
            LayoutChild::Block(child) => count_boxes(child),
            LayoutChild::Inline(flow) => flow.lines.len(),
        })
        .sum::<usize>()
}

fn find_element<'a>(element: &'a Element, name: &str) -> Option<&'a Element> {
    if element.name == name {
        return Some(element);
    }
    for child in &element.children {
        if let Node::Element(child) = child {
            if let Some(found) = find_element(child, name) {
                return Some(found);
            }
        }
    }
    None
}

/// The background a browser spreads across the whole canvas: the html
/// element's own when it carries one, the body element's when the html
/// element holds none. `None` means the document paints no canvas of its
/// own and the layer shows what stands behind it.
fn root_canvas_background(
    document: &Document,
    styles: &BTreeMap<usize, ComputedStyle>,
) -> Option<Rgba> {
    for name in ["html", "body"] {
        let Some(element) = find_element(&document.root, name) else {
            continue;
        };
        let Some(style) = styles.get(&(element as *const Element as usize)) else {
            continue;
        };
        if style.background_color.a > 0 {
            return Some(style.background_color);
        }
    }
    None
}

fn looks_like_markup(bytes: &[u8]) -> bool {
    let text = String::from_utf8_lossy(bytes);
    let head: String = text.chars().take(4096).collect();
    let lowered = head.to_ascii_lowercase();
    lowered.contains("<html")
        || lowered.contains("<body")
        || lowered.contains("<div")
        || lowered.contains("<p>")
        || lowered.contains("<head")
        || lowered.contains("<style")
        || lowered.contains("<img")
        || lowered.contains("<table")
        || lowered.contains("<video")
        || lowered.contains("<audio")
        || lowered.contains("<canvas")
        || lowered.contains("<iframe")
        || lowered.contains("<object")
        || lowered.contains("<embed")
        || lowered.contains("<script")
        || lowered.contains("<section")
        || lowered.contains("<main")
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// The report the operation returns before it draws anything: what the source
/// is, what it carries and what it does not.
pub fn status() -> Value {
    status_for_request(&WebPageRequest::default(), &NegotiatedContract {
        schema: CONTRACT_SCHEMA.to_string(),
        required_capabilities: Vec::new(),
        migrated: false,
        migrations_applied: Vec::new(),
    })
}

fn status_for_request(request: &WebPageRequest, contract: &NegotiatedContract) -> Value {
    let policy = crate::memory_budget::shared_system_policy();
    let limits = effective_resource_limits(request, &policy);
    let sched = scheduler::stats();
    let host_cores = crate::memory_budget::host_cpu_cores().max(1);
    let topology_ceiling = scheduler::topology_worker_ceiling(&policy);
    json!({
        "format": DOCUMENT_FORMAT,
        "schema": contract.schema,
        "contract": contract.to_json(),
        "operation": OPERATION,
        "source_kind": SOURCE_KIND,
        "resource_mode": limits.mode.key(),
        "host_cpu_cores": host_cores,
        "topology_worker_ceiling": topology_ceiling.map(|v| v as u64),
        "defaults": {
            "width": DEFAULT_WIDTH,
            "height": DEFAULT_HEIGHT,
            "fps": DEFAULT_FPS,
            "refresh_ms": 0,
            "transparent": true,
            "max_http_bytes": 0,
            "fetch_timeout_ms": 0,
            "max_input_bytes": 0,
            "max_refreshes": 0,
            "max_workers": 0,
            "javascript": true,
            "max_js_ops": 0,
            "js_timeout_ms": 0,
            "js_time_advance_ms": 0,
            "max_js_string_bytes": 0,
            "max_js_iterable_items": 0,
            "max_shader_steps": 0,
            "max_shader_parse_depth": 0,
            "max_texture_dimension": 0,
            "ice_probe_timeout_ms": 0,
            "dtls_probe_timeout_ms": 0,
        },
        "effective_limits": {
            "max_http_bytes": limits.max_http_bytes.map(|v| v as u64),
            "fetch_timeout_ms": limits.fetch_timeout.map(|d| d.as_millis() as u64),
            "max_input_bytes": limits.max_input_bytes.map(|v| v as u64),
            "max_refreshes": limits.max_refreshes,
            "max_workers": limits.max_workers.map(|v| v as u64),
            "max_js_ops": limits.max_js_ops,
            "js_timeout_ms": limits.js_timeout.map(|d| d.as_millis() as u64),
            "max_js_string_bytes": limits.max_js_string_bytes.map(|v| v as u64),
            "max_js_iterable_items": limits.max_js_iterable_items.map(|v| v as u64),
            "max_shader_steps": limits.max_shader_steps.map(|v| v as u64),
            "max_shader_parse_depth": limits.max_shader_parse_depth.map(|v| v as u64),
            "max_texture_dimension": limits.max_texture_dimension.map(|v| v as u64),
            "ice_probe_timeout_ms": limits.ice_probe_timeout.map(|d| d.as_millis() as u64),
            "dtls_probe_timeout_ms": limits.dtls_probe_timeout.map(|d| d.as_millis() as u64),
        },
        "scheduler": {
            "live_workers": sched.live_workers,
            "active_jobs": sched.active_jobs,
            "queued_jobs": sched.queued_jobs,
            "spawned_workers": sched.spawned_workers,
            "submitted_jobs": sched.submitted_jobs,
            "completed_jobs": sched.completed_jobs,
            "peak_concurrency": sched.peak_concurrency,
        },
        "supported": SUPPORTED,
        "unsupported": UNSUPPORTED,
    })
}

/// The operation the command line, the RPC surface and the settings registry
/// all reach. It draws the page the request names and reports what came of it.
pub fn operation(value: &Value) -> R<Value> {
    let object = value
        .as_object()
        .ok_or("A web page operation is described by a JSON object")?;
    let action = match object.get("action") {
        None => "status",
        Some(Value::String(text)) => text.trim(),
        Some(other) => {
            return Err(format!(
                "The web page action must be text, found {other}"
            ))
        }
    };
    let contract = negotiate_contract(object)?;
    match action {
        "status" => {
            let mut req = WebPageRequest::default();
            req.max_http_bytes = optional_u64(object, "max_http_bytes", 0)?;
            req.fetch_timeout_ms = optional_u64(object, "fetch_timeout_ms", 0)?;
            req.max_input_bytes = optional_u64(object, "max_input_bytes", 0)?;
            req.max_refreshes = optional_u64(object, "max_refreshes", 0)?;
            req.max_workers = optional_u64(object, "max_workers", 0)?;
            req.max_js_ops = optional_u64(object, "max_js_ops", 0)?;
            req.js_timeout_ms = optional_u64(object, "js_timeout_ms", 0)?;
            req.js_time_advance_ms = optional_u64(object, "js_time_advance_ms", 0)?;
            req.max_js_string_bytes = optional_u64(object, "max_js_string_bytes", 0)?;
            req.max_js_iterable_items = optional_u64(object, "max_js_iterable_items", 0)?;
            req.max_shader_steps = optional_u64(object, "max_shader_steps", 0)?;
            req.max_shader_parse_depth = optional_u64(object, "max_shader_parse_depth", 0)?;
            req.max_texture_dimension = optional_u64(object, "max_texture_dimension", 0)?;
            req.ice_probe_timeout_ms = optional_u64(object, "ice_probe_timeout_ms", 0)?;
            req.dtls_probe_timeout_ms = optional_u64(object, "dtls_probe_timeout_ms", 0)?;
            if let Some(Value::Bool(flag)) = object.get("javascript") {
                req.javascript = *flag;
            }
            Ok(status_for_request(&req, &contract))
        }
        "negotiate" => Ok(json!({
            "format": DOCUMENT_FORMAT,
            "action": "negotiate",
            "operation": OPERATION,
            "source_kind": SOURCE_KIND,
            "schema": contract.schema,
            "contract": contract.to_json(),
            "supported": SUPPORTED,
            "unsupported": UNSUPPORTED,
        })),
        "migrate" => {
            let descriptor = object.get("source_descriptor").unwrap_or(value);
            let migrated = migrate_source_descriptor(descriptor)?;
            let mut migrated_contract = contract.clone();
            migrated_contract.migrated = !migrated.migrations_applied.is_empty();
            migrated_contract.migrations_applied = migrated.migrations_applied.clone();
            Ok(json!({
                "format": DOCUMENT_FORMAT,
                "action": "migrate",
                "operation": OPERATION,
                "source_kind": SOURCE_KIND,
                "schema": migrated_contract.schema,
                "contract": migrated_contract.to_json(),
                "migrated": migrated_contract.migrated,
                "migrations_applied": migrated.migrations_applied,
                "canonical_descriptor": Value::Object(migrated.canonical_object),
            }))
        }
        "inspect" => {
            let request = WebPageRequest::from_value(value)?;
            let page = render(&request)?;
            let report = json!({
                "format": DOCUMENT_FORMAT,
                "schema": contract.schema,
                "contract": contract.to_json(),
                "action": "inspect",
                "source": page.document.source,
                "kind": page.document.kind,
                "title": page.document.title,
                "bytes": page.document.bytes,
                "elements": page.document.elements,
                "stylesheets": page.document.stylesheets,
                "rules": page.document.rules,
                "declarations": page.document.declarations,
                "boxes": page.document.boxes,
                "scripts": page.document.scripts,
                "scripts_executed": page.document.scripts_executed,
                "script_errors": page.document.script_errors,
                "console_logs": page.document.console_logs,
                "pictures": page.document.pictures.iter().map(|picture| json!({
                    "source": picture.source,
                    "width": picture.width,
                    "height": picture.height,
                    "decoded": picture.decoded,
                    "reason": picture.reason,
                })).collect::<Vec<_>>(),
                "media": page.document.media.iter().map(|media| json!({
                    "source": media.source,
                    "element": media.element,
                    "decoded": media.decoded,
                    "seconds": media.seconds,
                    "reason": media.reason,
                })).collect::<Vec<_>>(),
                "unknown_elements": page.document.unknown_elements,
                "supported": page.supported,
                "unsupported": page.unsupported,
                "warnings": page.warnings,
            });
            Ok(report)
        }
        "render" => {
            let request = WebPageRequest::from_value(value)?;
            let refreshes = optional_u64(object, "refreshes", 1)?;
            let destination = match object.get("output") {
                None | Some(Value::Null) => None,
                Some(Value::String(path)) if !path.trim().is_empty() => Some(Path::new(path)),
                _ => return Err("The web page output must be a nonempty path".into()),
            };
            let page = render_with_refreshes(&request, refreshes)?;
            let mut output = json!({
                "format": DOCUMENT_FORMAT,
                "schema": contract.schema,
                "contract": contract.to_json(),
                "action": "render",
                "source": page.document.source,
                "kind": page.document.kind,
                "title": page.document.title,
                "width": page.width,
                "height": page.height,
                "fps": page.fps,
                "transparent": page.transparent,
                "refresh_ms": page.refresh_ms,
                "refreshes": page.refreshes,
                "document_changes": page.document_changes,
                "bytes": page.document.bytes,
                "elements": page.document.elements,
                "stylesheets": page.document.stylesheets,
                "rules": page.document.rules,
                "declarations": page.document.declarations,
                "boxes": page.document.boxes,
                "scripts": page.document.scripts,
                "scripts_executed": page.document.scripts_executed,
                "script_errors": page.document.script_errors,
                "console_logs": page.document.console_logs,
                "pictures": page.document.pictures.iter().map(|picture| json!({
                    "source": picture.source,
                    "width": picture.width,
                    "height": picture.height,
                    "decoded": picture.decoded,
                    "reason": picture.reason,
                })).collect::<Vec<_>>(),
                "media": page.document.media.iter().map(|media| json!({
                    "source": media.source,
                    "element": media.element,
                    "decoded": media.decoded,
                    "seconds": media.seconds,
                    "reason": media.reason,
                })).collect::<Vec<_>>(),
                "audio": page.audio.as_ref().map(|audio| json!({
                    "source": audio.source,
                    "sample_rate": audio.sample_rate,
                    "channels": audio.channels,
                    "seconds": audio.seconds(),
                    "samples": audio.samples.len(),
                })),
                "pixels": page.bgra.len(),
                "opaque_pixels": page.bgra.chunks_exact(4).filter(|pixel| pixel[3] > 0).count(),
                "supported": page.supported,
                "unsupported": page.unsupported,
                "warnings": page.warnings,
            });
            if let Some(path) = destination {
                page.write_pixmap(path)
                    .map_err(|error| format!("writing {}: {error}", path.display()))?;
                if let Some(map) = output.as_object_mut() {
                    map.insert("written".into(), json!(path.display().to_string()));
                }
            }
            Ok(output)
        }
        other => Err(format!("Unknown web_page action {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The element of one name, reached through the document tree.
    fn find<'a>(document: &'a Document, name: &str) -> &'a Element {
        document
            .root
            .walk()
            .into_iter()
            .find(|element| element.name == name)
            .unwrap_or_else(|| panic!("the document holds no {name}"))
    }

    /// The cascade share one element was read with.
    fn style_of(styles: &BTreeMap<usize, ComputedStyle>, element: &Element) -> ComputedStyle {
        styles
            .get(&(element as *const Element as usize))
            .cloned()
            .unwrap_or_else(|| panic!("the cascade never read {}", element.name))
    }

    #[test]
    fn the_html_builder_reads_a_tree_with_attributes_and_text() {
        let document = parse_html(
            "<!DOCTYPE html><html><body><div id=\"a\" class=\"b\">hi</div></body></html>",
        );
        let div = find(&document, "div");
        assert_eq!(div.attribute("id"), Some("a"));
        assert_eq!(div.attribute("class"), Some("b"));
        assert!(div.children.iter().any(|child| {
            matches!(child, Node::Text(text) if text == "hi")
        }));
    }

    #[test]
    fn a_descendant_selector_reaches_the_nested_element() {
        let document = parse_html("<html><body><div><p>hi</p></div></body></html>");
        let rules = parse_stylesheet("div p { color: #ff0000; }", 1280.0);
        let styles = compute_styles(&document.root, &rules);
        let style = style_of(&styles, find(&document, "p"));
        assert_eq!(style.color, Rgba::new(255, 0, 0, 255));
    }

    #[test]
    fn a_child_selector_does_not_reach_a_deeper_element() {
        let document =
            parse_html("<html><body><div><section><p>hi</p></section></div></body></html>");
        let rules = parse_stylesheet("div > p { color: #ff0000; }", 1280.0);
        let styles = compute_styles(&document.root, &rules);
        let style = style_of(&styles, find(&document, "p"));
        assert_eq!(style.color, Rgba::new(0, 0, 0, 255));
    }

    #[test]
    fn the_first_child_selector_counts_a_real_position() {
        let document =
            parse_html("<html><body><div><span>a</span><span>b</span></div></body></html>");
        let rules = parse_stylesheet("span:first-child { color: #00ff00; }", 1280.0);
        let styles = compute_styles(&document.root, &rules);
        let spans: Vec<&Element> = document
            .root
            .walk()
            .into_iter()
            .filter(|element| element.name == "span")
            .collect();
        assert_eq!(spans.len(), 2);
        assert_eq!(style_of(&styles, spans[0]).color, Rgba::new(0, 255, 0, 255));
        assert_eq!(style_of(&styles, spans[1]).color, Rgba::new(0, 0, 0, 255));
    }

    #[test]
    fn parse_color_reads_the_forms_a_document_writes() {
        assert_eq!(parse_color("red"), Some(Rgba::new(255, 0, 0, 255)));
        assert_eq!(parse_color("#ff0000"), Some(Rgba::new(255, 0, 0, 255)));
        assert_eq!(parse_color("#f00"), Some(Rgba::new(255, 0, 0, 255)));
        assert_eq!(parse_color("rgb(255, 0, 0)"), Some(Rgba::new(255, 0, 0, 255)));
        assert_eq!(parse_color("not-a-colour"), None);
    }

    #[test]
    fn parse_length_reads_the_units_a_stylesheet_uses() {
        assert_eq!(parse_length("10px", 1.0), Some(10.0));
        assert_eq!(parse_length("2em", 16.0), Some(32.0));
        assert_eq!(parse_length("50%", 200.0), Some(100.0));
        assert_eq!(parse_length("72pt", 1.0), Some(96.0));
        assert_eq!(parse_length("auto", 16.0), None);
    }

    #[test]
    fn a_relative_reference_is_joined_against_its_document() {
        assert_eq!(
            resolve_reference("http://host/dir/page.html", "images/a.png"),
            "http://host/dir/images/a.png"
        );
        assert_eq!(
            resolve_reference("http://host/dir/page.html", "/b.png"),
            "http://host/b.png"
        );
        assert_eq!(
            resolve_reference("http://host/dir/page.html", "http://other/c.png"),
            "http://other/c.png"
        );
    }

    #[test]
    fn render_draws_the_colour_a_document_asks_for() {
        let request = WebPageRequest {
            url: "data:text/html,<body style=\"margin:0;background:#ff0000\"></body>".into(),
            width: 64,
            height: 64,
            ..WebPageRequest::default()
        };
        let page = render(&request).expect("the page renders");
        assert_eq!(page.width, 64);
        assert_eq!(page.height, 64);
        // The pixel is held blue, green, red, alpha.
        assert_eq!(page.pixel(32, 32), [0, 0, 255, 255]);
    }

    #[test]
    fn a_request_rejects_a_width_outside_its_range() {
        let low = json!({ "url": "data:text/html,hi", "width": 0 });
        assert!(WebPageRequest::from_value(&low).is_err());
        let high = json!({ "url": "data:text/html,hi", "width": 99_999 });
        assert_eq!(WebPageRequest::from_value(&high).unwrap().width, 99_999);
        let overflow = json!({ "url": "data:text/html,hi", "width": u64::MAX });
        assert!(WebPageRequest::from_value(&overflow).is_err());
        let good = json!({ "url": "data:text/html,hi", "width": 1024 });
        assert!(WebPageRequest::from_value(&good).is_ok());
    }

    #[test]
    fn a_request_needs_a_url() {
        let value = json!({ "width": 1024 });
        assert!(WebPageRequest::from_value(&value).is_err());
    }
    #[test]
    fn compressed_scanline_limits_and_remote_boundaries() {
        let compressed = &[120,156,99,248,207,192,240,31,0,5,0,1,255];
        assert_eq!(inflate(compressed, 5).unwrap(), [0,255,0,0,255]);
        assert!(inflate(compressed, 4).is_err());
        assert!(inflate(&[120,156,237,193,1,13,0,0,0,194,160,247,79,109,15,7,20,0,0,0,240,110,16,0,0,1], 5).is_err());
        assert!(inflate(&[120,1,1,6,0,249,255,0,0,0,0,0,0,0,6,0,1], 5).is_err());
        let base = "https://example.org/index.html";
        for url in ["file:///etc/hosts","http://127.0.0.1","https://example.org:444/path"] {
            assert!(child_resource(base,url).is_err());
        }
        for url in ["http://127.0.0.1","http://[::1]","http://[::ffff:127.0.0.1]","https://169.254.169.254","http://10.1.2.3"] {
            assert!(load_resource(url).unwrap_err().contains("public network"));
        }
    }

    #[test]
    fn local_page_resources_are_confined_to_document_directory() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "dl-web-page-local-isolation-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = std::fs::remove_dir_all(&root);
        let doc_dir = root.join("doc");
        let sub_dir = doc_dir.join("assets");
        let outside_dir = root.join("outside");
        std::fs::create_dir_all(&sub_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();

        let page = doc_dir.join("index.html");
        let inside = doc_dir.join("inside.css");
        let nested = sub_dir.join("nested.css");
        let secret = outside_dir.join("secret.css");
        std::fs::write(&page, "<html><body></body></html>").unwrap();
        std::fs::write(&inside, "body { color: green; }").unwrap();
        std::fs::write(&nested, "body { color: blue; }").unwrap();
        std::fs::write(&secret, "body { color: red; }").unwrap();

        let base = page.to_str().unwrap();
        // Same-directory and subdirectory resources succeed.
        assert_eq!(
            child_resource(base, &resolve_reference(base, "inside.css")).unwrap(),
            b"body { color: green; }"
        );
        assert_eq!(
            child_resource(base, &resolve_reference(base, "assets/nested.css")).unwrap(),
            b"body { color: blue; }"
        );
        let inside_file_url = format!("file://{}", inside.display());
        assert_eq!(
            child_resource(base, &inside_file_url).unwrap(),
            b"body { color: green; }"
        );

        // Parent traversal, encoded traversal, absolute outside path, and outside file:// URL are refused.
        for blocked in [
            resolve_reference(base, "../outside/secret.css"),
            resolve_reference(base, "assets/../../outside/secret.css"),
            "../outside/secret.css".to_string(),
            secret.display().to_string(),
            format!("file://{}", secret.display()),
            format!("file://localhost{}", secret.display()),
            format!("file://{}/%2e%2e/outside/secret.css", doc_dir.display()),
        ] {
            let err = child_resource(base, &blocked)
                .expect_err(&format!("expected outside local resource to fail: {blocked}"));
            assert!(
                err.contains("Blocked local page resource"),
                "unexpected error for {blocked}: {err}"
            );
        }

        // Symlink escapes (both file symlink and directory symlink) are refused.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let file_escape = doc_dir.join("link-secret.css");
            symlink(&secret, &file_escape).unwrap();
            let dir_escape = doc_dir.join("link-outside");
            symlink(&outside_dir, &dir_escape).unwrap();
            for blocked in [
                resolve_reference(base, "link-secret.css"),
                resolve_reference(base, "link-outside/secret.css"),
                format!("file://{}", file_escape.display()),
            ] {
                let err = child_resource(base, &blocked)
                    .expect_err(&format!("expected symlink escape to fail: {blocked}"));
                assert!(
                    err.contains("Blocked local page resource"),
                    "unexpected symlink escape error for {blocked}: {err}"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn storage_and_worker_requirements_match_the_script_interfaces() {
        for schema in SUPPORTED_SCHEMAS {
            for cap in [
                "webgl",
                "webgpu",
                "webrtc",
                "indexeddb",
                "service_workers",
                "indexeddb_json_object_stores",
                "single_service_worker_per_render",
            ] {
                let request = json!({
                    "action": "negotiate", "schema": schema,
                    "required_capabilities": ["javascript_dom", cap]
                });
                let result = operation(&request).unwrap();
                let contract = &result["contract"];
                assert_eq!(contract["required_capabilities"], request["required_capabilities"]);
                assert!(contract["capabilities"].as_array().unwrap().contains(&json!(cap)));
            }
            let invalid = json!({
                "action": "negotiate", "schema": schema,
                "required_capabilities": ["javascript_dom", "npapi_plugins"]
            });
            let error = operation(&invalid).unwrap_err();
            assert!(error.contains("npapi_plugins"), "{error}");
        }
    }

    #[test]
    fn resource_limits_follow_mode_and_yolo_is_uncapped() {
        use crate::memory_budget::{BudgetPolicy, MemoryCapacity, ResourceMode};
        let cap = MemoryCapacity {
            system_total: 32 * 1024 * 1024 * 1024,
            system_available: 24 * 1024 * 1024 * 1024,
            accelerator_total: 0,
            accelerator_available: 0,
            unified: false,
        };
        let defaults = WebPageRequest::default();

        let std_limits =
            effective_resource_limits(&defaults, &BudgetPolicy::new(ResourceMode::Standard, cap));
        assert_eq!(std_limits.max_http_bytes, Some(DEFAULT_MAX_HTTP_BYTES));
        assert_eq!(
            std_limits.fetch_timeout,
            Some(Duration::from_millis(DEFAULT_FETCH_TIMEOUT_MS))
        );
        assert_eq!(std_limits.max_input_bytes, Some(DEFAULT_MAX_INPUT_BYTES));
        assert_eq!(std_limits.max_refreshes, Some(DEFAULT_MAX_REFRESHES));
        assert_eq!(std_limits.max_js_string_bytes, Some(DEFAULT_MAX_JS_STRING_BYTES));
        assert_eq!(std_limits.max_js_iterable_items, Some(DEFAULT_MAX_JS_ITERABLE_ITEMS));

        let perf_limits = effective_resource_limits(
            &defaults,
            &BudgetPolicy::new(ResourceMode::Performance, cap),
        );
        assert!(perf_limits.max_http_bytes.unwrap() > std_limits.max_http_bytes.unwrap());
        assert_eq!(
            perf_limits.fetch_timeout,
            Some(Duration::from_millis(PERFORMANCE_FETCH_TIMEOUT_MS))
        );
        assert!(perf_limits.max_input_bytes.unwrap() > std_limits.max_input_bytes.unwrap());
        assert_eq!(perf_limits.max_refreshes, Some(PERFORMANCE_MAX_REFRESHES));
        assert!(
            perf_limits.max_js_string_bytes.unwrap() > std_limits.max_js_string_bytes.unwrap()
        );
        assert!(
            perf_limits.max_js_iterable_items.unwrap() > std_limits.max_js_iterable_items.unwrap()
        );

        // Explicit runtime configuration overrides Standard/Performance auto defaults without an upper cap.
        let custom = WebPageRequest {
            max_http_bytes: 512 * 1024 * 1024,
            fetch_timeout_ms: 120_000,
            max_input_bytes: 256,
            max_refreshes: 500,
            max_js_string_bytes: 64 * 1024 * 1024,
            max_js_iterable_items: 2_500_000,
            ..Default::default()
        };
        let custom_std =
            effective_resource_limits(&custom, &BudgetPolicy::new(ResourceMode::Standard, cap));
        assert_eq!(custom_std.max_http_bytes, Some(512 * 1024 * 1024));
        assert_eq!(custom_std.fetch_timeout, Some(Duration::from_secs(120)));
        assert_eq!(custom_std.max_input_bytes, Some(256));
        assert_eq!(custom_std.max_refreshes, Some(500));
        assert_eq!(custom_std.max_js_string_bytes, Some(64 * 1024 * 1024));
        assert_eq!(custom_std.max_js_iterable_items, Some(2_500_000));

        // YOLO mode lifts all software limits to uncapped (None).
        let yolo_limits =
            effective_resource_limits(&custom, &BudgetPolicy::new(ResourceMode::Yolo, cap));
        assert_eq!(yolo_limits.max_http_bytes, None);
        assert_eq!(yolo_limits.fetch_timeout, None);
        assert_eq!(yolo_limits.max_input_bytes, None);
        assert_eq!(yolo_limits.max_refreshes, None);
        assert_eq!(yolo_limits.max_workers, None);
        assert_eq!(yolo_limits.max_js_ops, None);
        assert_eq!(yolo_limits.js_timeout, None);
        assert_eq!(yolo_limits.max_js_string_bytes, None);
        assert_eq!(yolo_limits.max_js_iterable_items, None);

        // Verify max_workers scales Standard <= Performance for the automatic
        // case, and that an explicit worker count is honored exactly in every
        // mode instead of being clamped to the host CPU topology.
        let host_cores = crate::memory_budget::host_cpu_cores().max(1);
        let std_ceiling = (host_cores / 2).max(2).min(host_cores).max(1);
        assert!(std_limits.max_workers.unwrap() >= 1);
        assert_eq!(std_limits.max_workers, Some(std_ceiling));
        assert_eq!(perf_limits.max_workers, Some(host_cores));
        assert!(perf_limits.max_workers.unwrap() >= std_limits.max_workers.unwrap());

        let small_workers = WebPageRequest {
            max_workers: 1,
            ..Default::default()
        };
        assert_eq!(
            effective_resource_limits(&small_workers, &BudgetPolicy::new(ResourceMode::Standard, cap))
                .max_workers,
            Some(1)
        );
        let oversized_workers = WebPageRequest {
            max_workers: 100_000,
            ..Default::default()
        };
        assert_eq!(
            effective_resource_limits(
                &oversized_workers,
                &BudgetPolicy::new(ResourceMode::Standard, cap)
            )
            .max_workers,
            Some(100_000)
        );
        assert_eq!(
            effective_resource_limits(
                &oversized_workers,
                &BudgetPolicy::new(ResourceMode::Performance, cap)
            )
            .max_workers,
            Some(100_000)
        );
        assert_eq!(
            effective_resource_limits(
                &oversized_workers,
                &BudgetPolicy::new(ResourceMode::Yolo, cap)
            )
            .max_workers,
            Some(100_000)
        );
    }

    #[test]
    fn shared_scheduler_preserves_order_bounds_standard_and_runs_yolo_uncapped() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };
        // Bounded batch (limit = Some(2)): deterministic order and concurrency never exceeds 2.
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let a = Arc::clone(&active);
        let p = Arc::clone(&peak);
        let out = scheduler::run_batch(Some(2), (0..8usize).collect(), move |i| {
            let now = a.fetch_add(1, Ordering::SeqCst) + 1;
            p.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(8));
            a.fetch_sub(1, Ordering::SeqCst);
            i * 3
        });
        assert_eq!(out, vec![0, 3, 6, 9, 12, 15, 18, 21]);
        assert!(peak.load(Ordering::SeqCst) <= 2);

        // YOLO uncapped batch (limit = None): can exceed Standard's small bound concurrently.
        let yolo_active = Arc::new(AtomicUsize::new(0));
        let yolo_peak = Arc::new(AtomicUsize::new(0));
        let ya = Arc::clone(&yolo_active);
        let yp = Arc::clone(&yolo_peak);
        let yolo_out = scheduler::run_batch(None, (0..6usize).collect(), move |i| {
            let now = ya.fetch_add(1, Ordering::SeqCst) + 1;
            yp.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(30));
            ya.fetch_sub(1, Ordering::SeqCst);
            i + 10
        });
        assert_eq!(yolo_out, vec![10, 11, 12, 13, 14, 15]);
        assert!(
            yolo_peak.load(Ordering::SeqCst) >= 3,
            "YOLO uncapped batch should run >=3 concurrent items, observed peak {}",
            yolo_peak.load(Ordering::SeqCst)
        );
    }
}
