//! Shared value types for the pure-Rust media pipeline.
//!
//! These mirror the small subset of the engine's shared type crate that the
//! codec kernels need: an execution receipt, a rectangle, media tags and the
//! output container format.

// Parts of this module are building blocks of the engine. The paths that
// do not reach them yet are still being moved over, so the unused parts
// stay quiet rather than hiding the ones that matter.
#![allow(dead_code)]

/// Record of one media pipeline operation and the device that performed it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecReceipt {
    pub operation: String,
    pub device_id: String,
    pub engine: String,
    pub threads: usize,
    pub bytes_processed: u64,
    pub host_device_transfers: u64,
    pub fallback_used: bool,
    pub fallback_reason: Option<String>,
    pub elapsed_us: u64,
}

/// A picture rectangle in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl Rect {
    pub fn new(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self { x, y, width, height }
    }

    pub fn even_dimensions(self) -> Self {
        Self {
            x: self.x,
            y: self.y,
            width: (self.width & !1).max(2),
            height: (self.height & !1).max(2),
        }
    }

    pub fn area(self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    pub fn clamp_to(self, bounds: Rect) -> Rect {
        let x0 = self.x.max(bounds.x);
        let y0 = self.y.max(bounds.y);
        let x1 = (self.x + self.width as i32).min(bounds.x + bounds.width as i32);
        let y1 = (self.y + self.height as i32).min(bounds.y + bounds.height as i32);
        Rect {
            x: x0,
            y: y0,
            width: (x1 - x0).max(2) as u32,
            height: (y1 - y0).max(2) as u32,
        }
        .even_dimensions()
    }
}

/// How much host memory the pipeline may hold at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPolicy {
    Standard,
    Performance,
    Yolo,
}

/// The output container the pipeline writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureFormat {
    Mp4,
    Mkv,
    Avi,
    Webm,
    Mov,
    Wmv,
    Mxf,
}

impl CaptureFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mkv => "mkv",
            Self::Avi => "avi",
            Self::Webm => "webm",
            Self::Mov => "mov",
            Self::Wmv => "wmv",
            Self::Mxf => "mxf",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mp4" => Some(Self::Mp4),
            "mkv" | "matroska" => Some(Self::Mkv),
            "avi" => Some(Self::Avi),
            "webm" => Some(Self::Webm),
            "mov" => Some(Self::Mov),
            "wmv" | "asf" => Some(Self::Wmv),
            "mxf" | "op1a" | "mxf_op1a" => Some(Self::Mxf),
            _ => None,
        }
    }
}

/// Playback-only metadata written into the output container.
///
/// Every field is optional or free text on purpose: the pipeline never stores
/// tool, encoder, host or user identity in the media it writes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MediaTags {
    pub title: String,
    pub show: Option<String>,
    pub season: Option<u32>,
    pub episode: Option<u32>,
    pub episode_title: Option<String>,
    pub year: Option<u32>,
    pub genre: Option<String>,
    pub description: Option<String>,
    pub source_service: Option<String>,
}

/// One chapter or other marker placed on the output timeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkerSpan {
    pub start_ms: u64,
    pub end_ms: u64,
    pub kind: MarkerKind,
    pub label: String,
}

/// The kind of a timeline marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkerKind {
    Chapter,
    AdSkip,
    Credits,
}
