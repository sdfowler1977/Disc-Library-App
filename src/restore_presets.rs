//! Restoration and upscale presets for the picture pipeline.
//!
//! The catalog holds one deterministic recipe per material class: DVD video,
//! consumer HD, ultra HD, analog tape, film and animation. Every recipe is a
//! set of plain numbers the in-process clean-up and the resample already
//! understand, so the product restores and enlarges a picture at full
//! capability with the AI switched off.
//!
//! AI assistance is optional and additive. When the user has configured a
//! peer that offers the vision capability, the peer may propose a refinement
//! of a preset; every proposal is clamped to the preset's documented range
//! before it is used, and a peer that is absent, unreachable or unparseable
//! leaves the deterministic recipe exactly as it is. No model, company or
//! peer is hard-coded: the peer comes from the provider registry like every
//! other AI capability.
//!
//! Plans are geometry-validated to the pipeline's limits, so the documented
//! ladder - DVD 480 to HD and 4K, HD 1080 to 4K, and an 8K-ready top - all
//! build, and odd source geometry is made even exactly as the pipeline does.

use crate::ai_providers::{
    Capability, Endpoint, HttpTransport, Registry, Selection, StdioTransport, Task, Transport,
};
use crate::audio_mastering::Soundtrack;
use crate::container_recording::{
    ContainerEncodeOptions, ContainerMediaSink, ExtraAudioTrackConfig, PassthroughSubtitleConfig,
    RecordingContainer, SubtitleCue,
};
use crate::disc::R;
use crate::media_pipeline::cleanup::Cleanup;
use crate::media_pipeline::color::{
    rgb24_to_yuv420p, rgb24_to_yuv420p_bt2020, rgb24_to_yuv420p_bt709, yuv420p_bt2020_to_rgb24,
    yuv420p_bt709_to_rgb24, yuv420p_to_rgb24,
};
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::deinterlace::{Deinterlacer, OutputMode, Parity};
use crate::media_pipeline::mp4;
use crate::media_pipeline::mpeg2::Mpeg2Reader;
use crate::media_pipeline::ps::{EsKind, PsDemuxer};
use crate::media_pipeline::source::{self, SourceKind};
use crate::media_pipeline::types::{MarkerSpan, MemoryPolicy};
use crate::media_pipeline::{prepare, PictureState};
use serde_json::{json, Value};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The smallest side a source may have for a plan to be built.
pub const MIN_DIM: u32 = 16;
/// The largest side a plan may carry, matching the pipeline's picture limit.
pub const MAX_DIM: u32 = 8192;
/// The largest source height the pipeline accepts.
pub const MAX_SOURCE_HEIGHT: u32 = 4320;
/// The largest output height this catalog drives, 8K UHD.
pub const MAX_TARGET_HEIGHT: u32 = 4320;
/// Maximum byte length for `source` and `output` path fields.
pub const MAX_PATH_LEN: usize = 4096;
/// Maximum byte length for the `action` field.
pub const MAX_ACTION_LEN: usize = 32;
/// Maximum byte length for preset identifier fields (`id`, `preset`, `default_preset`).
pub const MAX_PRESET_ID_LEN: usize = 64;
/// Maximum byte length for the `container` field.
pub const MAX_CONTAINER_LEN: usize = 32;
/// Maximum byte length for a serialized JSON string passed in the `input` envelope.
pub const MAX_INPUT_LEN: usize = 16384;

/// Every recipe value an advisor may propose, with the range it is clamped
/// to before the recipe uses it.
pub const RECIPE_BOUNDS: [(&str, f64, f64); 6] = [
    ("block", 0.0, 3.0),
    ("denoise_luma", 0.0, 3.0),
    ("denoise_chroma", 0.0, 3.0),
    ("denoise_temporal", 0.0, 3.0),
    ("deband", 0.0, 0.02),
    ("sharpen", 0.0, 0.5),
];

/// The standing request the product sends a peer for a refinement. It names
/// no model, company or peer.
const ADVICE_GOAL: &str = "Propose restoration tuning for one picture preset as a single JSON \
object. The object may carry any of these keys, each a finite number: block, denoise_luma, \
denoise_chroma, denoise_temporal, deband, sharpen. A key that is missing keeps the current \
value. The proposal only refines the preset; every value is clamped to its documented range \
before it is used.";

/// The material class a preset was tuned for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceClass {
    /// DVD video, up to 480 lines, often interlaced and macroblock-heavy.
    Dvd,
    /// Consumer high definition, 720 or 1080 lines, progressive.
    Hd,
    /// Ultra high definition, beyond 1080 lines.
    Uhd,
    /// Interlaced analog tape capture of the VHS family.
    Tape,
    /// Film scan with real photographic grain.
    Film,
    /// Animation with flat color and hard edges.
    Animation,
}

impl SourceClass {
    /// Every class, in a fixed order, so reports are stable.
    pub const ALL: [SourceClass; 6] = [
        SourceClass::Dvd,
        SourceClass::Hd,
        SourceClass::Uhd,
        SourceClass::Tape,
        SourceClass::Film,
        SourceClass::Animation,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Dvd => "dvd",
            Self::Hd => "hd",
            Self::Uhd => "uhd",
            Self::Tape => "tape",
            Self::Film => "film",
            Self::Animation => "animation",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Dvd => "DVD video",
            Self::Hd => "High definition",
            Self::Uhd => "Ultra high definition",
            Self::Tape => "Analog tape",
            Self::Film => "Film",
            Self::Animation => "Animation",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Some(match text.trim().to_ascii_lowercase().as_str() {
            "dvd" | "dvd-video" | "dvd_video" => Self::Dvd,
            "hd" | "high-definition" | "high_definition" => Self::Hd,
            "uhd" | "ultra-hd" | "ultra_hd" => Self::Uhd,
            "tape" | "vhs" | "analog" => Self::Tape,
            "film" | "movie" => Self::Film,
            "animation" | "anime" | "cartoon" => Self::Animation,
            _ => return None,
        })
    }
}

/// All explicit actions supported by the `restore_presets` operation.
pub const ACTIONS: [&str; 11] = [
    "list",
    "show",
    "plan",
    "apply",
    "status",
    "save",
    "duplicate",
    "delete",
    "import",
    "export",
    "preview",
];

/// Maximum label byte length for user-authored custom presets.
pub const MAX_LABEL_LEN: usize = 128;
/// Maximum description byte length for user-authored custom presets.
pub const MAX_DESCRIPTION_LEN: usize = 1024;
/// Maximum number of tags on a custom preset.
pub const MAX_TAGS: usize = 16;
/// Maximum number of presets accepted in a single import operation.
pub const MAX_IMPORT_PRESETS: usize = 64;

/// How a preset treats the field structure of its source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FieldPolicy {
    /// The pictures are progressive; nothing is done to the fields.
    #[default]
    Progressive,
    /// The fields are rejoined by an adaptive decision over each line pair.
    Adaptive,
    /// The fields are kept woven into one full-height frame without bob stacking.
    Weave,
    /// Each field is reconstructed into its own full-height progressive picture,
    /// doubling the output frame rate (e.g. 25i -> 50p, 29.97i -> 59.94p).
    Bob,
}

impl FieldPolicy {
    pub fn name(self) -> &'static str {
        match self {
            Self::Progressive => "progressive",
            Self::Adaptive => "adaptive",
            Self::Weave => "weave",
            Self::Bob => "bob",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Progressive => "Progressive",
            Self::Adaptive => "Adaptive fields",
            Self::Weave => "Woven fields",
            Self::Bob => "Bob field rate",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Some(match text.trim().to_ascii_lowercase().as_str() {
            "progressive" | "psf" | "off" => Self::Progressive,
            "adaptive" | "auto" => Self::Adaptive,
            "weave" => Self::Weave,
            "bob" | "field-rate" | "field_rate" => Self::Bob,
            _ => return None,
        })
    }
}

/// The resampling policy a preset pairs with its clean-up.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Resampler {
    /// A compact cubic kernel for large, already clean sources.
    #[default]
    Cubic,
    /// A bicubic kernel that keeps edges soft and grain intact.
    Bicubic,
    /// A Lanczos-3 window that reconstructs fine detail sharply.
    Lanczos3,
}

impl Resampler {
    pub fn name(self) -> &'static str {
        match self {
            Self::Cubic => "cubic",
            Self::Bicubic => "bicubic",
            Self::Lanczos3 => "lanczos3",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Cubic => "Compact cubic",
            Self::Bicubic => "Bicubic",
            Self::Lanczos3 => "Lanczos-3 window",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Some(match text.trim().to_ascii_lowercase().as_str() {
            "cubic" => Self::Cubic,
            "bicubic" => Self::Bicubic,
            "lanczos3" | "lanczos-3" | "lanczos" => Self::Lanczos3,
            _ => return None,
        })
    }
}

/// The deterministic clean-up and scaling recipe of one preset. Every field
/// is a plain number the in-process pipeline understands; the documented
/// range of each field is in [`RECIPE_BOUNDS`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Recipe {
    /// The deblock level, from none to strong.
    pub block: usize,
    /// The spatial denoise strength for luma.
    pub denoise_luma: f64,
    /// The spatial denoise strength for chroma.
    pub denoise_chroma: f64,
    /// The temporal denoise strength, which reaches into the previous picture.
    pub denoise_temporal: f64,
    /// The debanding strength.
    pub deband: f64,
    /// The sharpening strength, where zero leaves the picture alone.
    pub sharpen: f64,
    /// True when the material's own grain is kept instead of denoised away.
    pub grain_preserved: bool,
    /// The resampling policy.
    pub resampler: Resampler,
    /// The field policy.
    pub field_policy: FieldPolicy,
}

impl Recipe {
    /// True when every value sits inside its documented range.
    pub fn within_bounds(&self) -> bool {
        let bounded = |name: &str, value: f64| {
            RECIPE_BOUNDS
                .iter()
                .any(|(n, lo, hi)| *n == name && value >= *lo && value <= *hi)
        };
        self.block <= 3
            && bounded("block", self.block as f64)
            && bounded("denoise_luma", self.denoise_luma)
            && bounded("denoise_chroma", self.denoise_chroma)
            && bounded("denoise_temporal", self.denoise_temporal)
            && bounded("deband", self.deband)
            && bounded("sharpen", self.sharpen)
    }

    /// The recipe as the pipeline's own clean-up struct, so a preset drives
    /// the in-process picture clean-up without a second translation.
    pub fn to_cleanup(&self) -> Cleanup {
        Cleanup {
            block: self.block.min(3),
            denoise_luma: self.denoise_luma,
            denoise_chroma: self.denoise_chroma,
            denoise_temporal: self.denoise_temporal,
            deband: self.deband,
            sharpen: self.sharpen,
        }
    }
}

/// One restoration and upscale preset of the catalog.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Preset {
    /// The stable identifier used on the command line and in reports.
    pub id: &'static str,
    /// The neutral user-facing label.
    pub label: &'static str,
    /// What the preset is for.
    pub description: &'static str,
    /// The material class the recipe was tuned for.
    pub class: SourceClass,
    /// The source height the preset expects, or zero for any height.
    pub source_height: u32,
    /// The output height the preset drives when none is requested. Zero
    /// keeps the source height.
    pub default_height: u32,
    /// The largest output height the preset drives.
    pub max_height: u32,
    /// The deterministic recipe.
    pub recipe: Recipe,
}

/// The whole catalog, in a stable order.
pub const CATALOG: [Preset; 7] = [
    Preset {
        id: "dvd-480-to-1080",
        label: "DVD to HD",
        description: "Restores macroblock-heavy DVD video to high definition: strong deblocking, \
moderate denoise, a deband pass and a sharp resample, with the interlaced fields rejoined \
adaptively.",
        class: SourceClass::Dvd,
        source_height: 480,
        default_height: 1080,
        max_height: 1080,
        recipe: Recipe {
            block: 3,
            denoise_luma: 1.4,
            denoise_chroma: 1.2,
            denoise_temporal: 2.0,
            deband: 0.008,
            sharpen: 0.10,
            grain_preserved: false,
            resampler: Resampler::Lanczos3,
            field_policy: FieldPolicy::Adaptive,
        },
    },
    Preset {
        id: "dvd-480-to-2160",
        label: "DVD to 4K",
        description: "Restores DVD video to 4K: the same deblocking and denoise as the HD rung, \
tuned for a much larger enlargement, with a lighter sharpen.",
        class: SourceClass::Dvd,
        source_height: 480,
        default_height: 2160,
        max_height: 2160,
        recipe: Recipe {
            block: 3,
            denoise_luma: 1.8,
            denoise_chroma: 1.5,
            denoise_temporal: 2.4,
            deband: 0.010,
            sharpen: 0.06,
            grain_preserved: false,
            resampler: Resampler::Lanczos3,
            field_policy: FieldPolicy::Adaptive,
        },
    },
    Preset {
        id: "hd-1080-to-2160",
        label: "HD to 4K",
        description: "Enlarges clean high-definition video to 4K with light denoise, a mild \
deband and a sharp resample that keeps edges crisp.",
        class: SourceClass::Hd,
        source_height: 1080,
        default_height: 2160,
        max_height: 2160,
        recipe: Recipe {
            block: 1,
            denoise_luma: 0.8,
            denoise_chroma: 0.7,
            denoise_temporal: 1.2,
            deband: 0.006,
            sharpen: 0.12,
            grain_preserved: false,
            resampler: Resampler::Lanczos3,
            field_policy: FieldPolicy::Progressive,
        },
    },
    Preset {
        id: "uhd-8k-ready",
        label: "Ultra HD to 8K",
        description: "Takes ultra high definition material to any height up to 8K: no deblocking, \
very light denoise and a compact resample that keeps the detail already there.",
        class: SourceClass::Uhd,
        source_height: 2160,
        default_height: 0,
        max_height: 4320,
        recipe: Recipe {
            block: 0,
            denoise_luma: 0.4,
            denoise_chroma: 0.4,
            denoise_temporal: 0.6,
            deband: 0.004,
            sharpen: 0.08,
            grain_preserved: false,
            resampler: Resampler::Cubic,
            field_policy: FieldPolicy::Progressive,
        },
    },
    Preset {
        id: "tape-interlaced",
        label: "Analog tape",
        description: "Restores interlaced analog tape: the fields are rejoined, chroma and \
temporal noise are reduced heavily, and the soft picture is left unsharpened.",
        class: SourceClass::Tape,
        source_height: 480,
        default_height: 1080,
        max_height: 1080,
        recipe: Recipe {
            block: 1,
            denoise_luma: 1.6,
            denoise_chroma: 1.8,
            denoise_temporal: 2.6,
            deband: 0.010,
            sharpen: 0.0,
            grain_preserved: false,
            resampler: Resampler::Cubic,
            field_policy: FieldPolicy::Adaptive,
        },
    },
    Preset {
        id: "film-grain",
        label: "Film grain",
        description: "Keeps the photographic grain of a film scan: denoise stays light, debanding \
is minimal, nothing is sharpened, and the grain is preserved rather than smoothed away.",
        class: SourceClass::Film,
        source_height: 0,
        default_height: 0,
        max_height: 4320,
        recipe: Recipe {
            block: 0,
            denoise_luma: 0.35,
            denoise_chroma: 0.5,
            denoise_temporal: 0.5,
            deband: 0.004,
            sharpen: 0.0,
            grain_preserved: true,
            resampler: Resampler::Bicubic,
            field_policy: FieldPolicy::Progressive,
        },
    },
    Preset {
        id: "animation",
        label: "Animation",
        description: "Restores animation and flat-color material: light denoise, a strong deband \
for gradient banding, a crisp resample and a moderate sharpen for hard edges.",
        class: SourceClass::Animation,
        source_height: 0,
        default_height: 1080,
        max_height: 2160,
        recipe: Recipe {
            block: 0,
            denoise_luma: 0.5,
            denoise_chroma: 0.6,
            denoise_temporal: 0.8,
            deband: 0.014,
            sharpen: 0.18,
            grain_preserved: false,
            resampler: Resampler::Lanczos3,
            field_policy: FieldPolicy::Progressive,
        },
    },
];

/// The preset carrying a stable identifier, or None.
pub fn by_id(id: &str) -> Option<&'static Preset> {
    CATALOG.iter().find(|preset| preset.id == id)
}

/// Choose the preset that matches a material class and a requested output
/// height. The choice is deterministic: the same inputs always give the same
/// preset. The DVD ladder is height-driven: up to 1080 lines selects the HD
/// rung, above it the 4K rung, and above the ladder's top the selection is
/// refused.
pub fn select(class: SourceClass, height: Option<u32>) -> R<&'static Preset> {
    let preset = match class {
        SourceClass::Dvd => {
            if let Some(h) = height {
                if h > 2160 {
                    return Err("The DVD ladder tops out at 2160 lines".into());
                }
                if h > 1080 {
                    by_id("dvd-480-to-2160")
                } else {
                    by_id("dvd-480-to-1080")
                }
            } else {
                by_id("dvd-480-to-1080")
            }
        }
        SourceClass::Hd => by_id("hd-1080-to-2160"),
        SourceClass::Uhd => by_id("uhd-8k-ready"),
        SourceClass::Tape => by_id("tape-interlaced"),
        SourceClass::Film => by_id("film-grain"),
        SourceClass::Animation => by_id("animation"),
    };
    preset.ok_or_else(|| format!("The catalog has no {} preset", class.name()))
}

/// A validated plan: the source geometry and the destination geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The source width.
    pub sw: u32,
    /// The source height.
    pub sh: u32,
    /// The output width.
    pub ow: u32,
    /// The output height.
    pub oh: u32,
}

/// True when a source of this height belongs to the preset's material class.
fn class_fits(preset: &Preset, source_height: u32) -> R<()> {
    let fits = match preset.class {
        SourceClass::Dvd | SourceClass::Tape => source_height <= 576,
        SourceClass::Hd => (577..=1080).contains(&source_height),
        SourceClass::Uhd => source_height > 1080,
        SourceClass::Film | SourceClass::Animation => true,
    };
    if fits {
        Ok(())
    } else {
        Err(format!(
            "The {} preset does not fit a source of {source_height} lines",
            preset.label
        ))
    }
}

/// Build the plan for one preset over a source of the given geometry. The
/// geometry rules are the pipeline's own: the source must sit inside the
/// picture limits, the output keeps the source aspect at an even size, and
/// the requested height must sit inside the preset's documented range. A
/// source wider than 16:9 is fitted inside the requested height's 16:9
/// envelope, exactly as the pipeline's own target size does. A
/// preset that drives an enlargement refuses a height at or below the source;
/// the keep presets keep the source height when no height is requested and
/// may also be asked for a smaller one.
pub fn plan(preset: &Preset, source: (u32, u32), requested_height: Option<u32>) -> R<Plan> {
    let (sw, sh) = source;
    if sw < MIN_DIM || sh < MIN_DIM || sw > MAX_DIM || sh > MAX_SOURCE_HEIGHT {
        return Err("Unsupported picture size".into());
    }
    class_fits(preset, sh)?;
    let height = match requested_height {
        Some(h) => h,
        None => preset.default_height,
    };
    if height != 0 {
        if height < MIN_DIM {
            return Err("The output height is too small".into());
        }
        let top = preset.max_height.min(MAX_TARGET_HEIGHT);
        if height > top {
            return Err(format!(
                "The {} preset tops out at {top} lines",
                preset.label
            ));
        }
        if preset.default_height != 0 && height <= sh {
            return Err(format!(
                "The {} preset drives an enlarged picture; ask for more than {sh} lines or \
drop the height to keep it",
                preset.label
            ));
        }
    }
    let (ow, oh) = if height == 0 {
        (sw & !1, sh & !1)
    } else {
        let aspect = f64::from(sw) / f64::from(sh);
        if !(0.25..=4.0).contains(&aspect) {
            return Err("Invalid aspect ratio".into());
        }
        let even = |x: f64| (x * 0.5).round() as u32 * 2;
        let out_height = f64::from(height).min(f64::from(height) * 16.0 / 9.0 / aspect);
        (even(out_height * aspect), even(out_height))
    };
    if ow > MAX_DIM || oh > MAX_DIM {
        return Err("The output exceeds the pipeline's picture limit".into());
    }
    Ok(Plan { sw, sh, ow, oh })
}

/// A proposal from an advisor. Every field is optional; a proposal only
/// refines the deterministic recipe and is clamped to the documented range
/// before it is used. The preset is fully functional without one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Advice {
    pub block: Option<f64>,
    pub denoise_luma: Option<f64>,
    pub denoise_chroma: Option<f64>,
    pub denoise_temporal: Option<f64>,
    pub deband: Option<f64>,
    pub sharpen: Option<f64>,
}

/// Read a proposal from a peer answer. A peer often wraps the object in prose
/// or a code fence; the first `{` through the last `}` is read as the object.
/// Unknown keys are ignored, a missing or null key keeps the current value,
/// and a key whose value is not a number is refused.
pub fn parse_advice(text: &str) -> R<Advice> {
    let body = extract_json(text).ok_or("The proposal is not a JSON object")?;
    let value: Value = serde_json::from_str(body).map_err(|e| e.to_string())?;
    let object = value
        .as_object()
        .ok_or("The proposal is not a JSON object")?;
    let number = |key: &str| -> R<Option<f64>> {
        match object.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Number(n)) => n
                .as_f64()
                .map(Some)
                .ok_or_else(|| format!("The {key} proposal is not a finite number")),
            Some(_) => Err(format!("The {key} proposal is not a number")),
        }
    };
    Ok(Advice {
        block: number("block")?,
        denoise_luma: number("denoise_luma")?,
        denoise_chroma: number("denoise_chroma")?,
        denoise_temporal: number("denoise_temporal")?,
        deband: number("deband")?,
        sharpen: number("sharpen")?,
    })
}

/// The object inside a peer answer, when there is one.
fn extract_json(text: &str) -> Option<&str> {
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    if end <= start {
        None
    } else {
        Some(&text[start..=end])
    }
}

/// An advisor proposes a refinement of one preset. It never executes anything
/// and it never decides alone: [`apply_advice`] clamps every proposal before
/// the recipe uses it, and [`refine`] falls back to the deterministic recipe
/// when a proposal is refused.
pub trait RestorationAdvisor {
    /// Propose a refinement of the preset. `Ok(None)` means no peer is
    /// available, which is the normal state with the AI switched off; `Err`
    /// means a peer answered but the proposal is unusable.
    fn advise(&self, preset: &Preset) -> R<Option<Advice>>;
}

/// An advisor backed by the configured peers. It asks the peer selected for
/// the vision capability and reads its answer as a proposal. Any peer that
/// answers with the documented shape can be used, so the product names no
/// model, company or peer.
pub struct PeerAdvisor<'a> {
    registry: &'a Registry,
}

impl<'a> PeerAdvisor<'a> {
    pub fn new(registry: &'a Registry) -> Self {
        Self { registry }
    }

    fn advise_owned(&self, preset: &OwnedPreset) -> R<Option<Advice>> {
        let selection = self.registry.select(Capability::Vision);
        let plan = match selection {
            Selection::Ready(plan) => plan,
            Selection::Unavailable { .. } => return Ok(None),
        };
        let task = Task::new(ADVICE_GOAL).with_context(&advice_context_owned(preset));
        let transport: Box<dyn Transport> = match &plan.primary.endpoint {
            Endpoint::Http { .. } => Box::new(HttpTransport),
            Endpoint::Stdio { .. } => Box::new(StdioTransport::new()),
        };
        let reply = plan.primary.call(&task, transport.as_ref())?;
        Ok(Some(parse_advice(&reply.text)?))
    }
}

impl RestorationAdvisor for PeerAdvisor<'_> {
    fn advise(&self, preset: &Preset) -> R<Option<Advice>> {
        let selection = self.registry.select(Capability::Vision);
        let plan = match selection {
            Selection::Ready(plan) => plan,
            Selection::Unavailable { .. } => return Ok(None),
        };
        let task = Task::new(ADVICE_GOAL).with_context(&advice_context(preset));
        let transport: Box<dyn Transport> = match &plan.primary.endpoint {
            Endpoint::Http { .. } => Box::new(HttpTransport),
            Endpoint::Stdio { .. } => Box::new(StdioTransport::new()),
        };
        let reply = plan.primary.call(&task, transport.as_ref())?;
        Ok(Some(parse_advice(&reply.text)?))
    }
}

/// The context describing one preset to a peer. Everything in it is built
/// from the catalog's own data.
fn advice_context(preset: &Preset) -> String {
    advice_context_owned(&OwnedPreset::from_builtin(preset))
}

fn advice_context_owned(preset: &OwnedPreset) -> String {
    let mut ranges = String::new();
    for (name, lo, hi) in RECIPE_BOUNDS {
        if !ranges.is_empty() {
            ranges.push_str(", ");
        }
        ranges.push_str(&format!("{name} {lo}..{hi}"));
    }
    format!(
        "Preset: {} ({}).\nMaterial class: {}.\nSource height: {} lines.\n\
Current recipe: block {}, denoise_luma {}, denoise_chroma {}, denoise_temporal {}, \
deband {}, sharpen {}, grain_preserved {}, resampler {}, field_policy {}.\n\
Documented ranges: {}.",
        preset.id,
        preset.label,
        preset.class.name(),
        preset.source_height,
        preset.recipe.block,
        preset.recipe.denoise_luma,
        preset.recipe.denoise_chroma,
        preset.recipe.denoise_temporal,
        preset.recipe.deband,
        preset.recipe.sharpen,
        preset.recipe.grain_preserved,
        preset.recipe.resampler.name(),
        preset.recipe.field_policy.name(),
        ranges,
    )
}

/// Apply a proposal to a recipe. Every value is clamped to its documented
/// range before the recipe takes it, and the returned list names every value
/// the recipe took. A non-finite value is refused outright.
pub fn apply_advice(recipe: &mut Recipe, advice: &Advice) -> R<Vec<(String, f64)>> {
    let mut applied: Vec<(String, f64)> = Vec::new();
    let bounded = |name: &str, raw: f64| -> R<f64> {
        if !raw.is_finite() {
            return Err(format!("The {name} proposal is not a finite number"));
        }
        let (_, lo, hi) = *RECIPE_BOUNDS
            .iter()
            .find(|(n, _, _)| *n == name)
            .ok_or_else(|| format!("The {name} proposal has no documented range"))?;
        Ok(raw.clamp(lo, hi))
    };
    if let Some(raw) = advice.block {
        let taken = bounded("block", raw)?;
        recipe.block = (taken.round() as usize).clamp(0, 3);
        applied.push(("block".to_owned(), recipe.block as f64));
    }
    if let Some(raw) = advice.denoise_luma {
        let taken = bounded("denoise_luma", raw)?;
        recipe.denoise_luma = taken;
        applied.push(("denoise_luma".to_owned(), taken));
    }
    if let Some(raw) = advice.denoise_chroma {
        let taken = bounded("denoise_chroma", raw)?;
        recipe.denoise_chroma = taken;
        applied.push(("denoise_chroma".to_owned(), taken));
    }
    if let Some(raw) = advice.denoise_temporal {
        let taken = bounded("denoise_temporal", raw)?;
        recipe.denoise_temporal = taken;
        applied.push(("denoise_temporal".to_owned(), taken));
    }
    if let Some(raw) = advice.deband {
        let taken = bounded("deband", raw)?;
        recipe.deband = taken;
        applied.push(("deband".to_owned(), taken));
    }
    if let Some(raw) = advice.sharpen {
        let taken = bounded("sharpen", raw)?;
        recipe.sharpen = taken;
        applied.push(("sharpen".to_owned(), taken));
    }
    Ok(applied)
}

/// The outcome of refining one preset with an optional advisor.
#[derive(Clone, Debug)]
pub struct Refinement {
    /// The recipe the work will use: the preset's own recipe, plus any
    /// clamped proposal the advisor contributed.
    pub recipe: Recipe,
    /// Every value the advisor changed, at the value the recipe took.
    pub applied: Vec<(String, f64)>,
    /// True when the advisor contributed to this recipe.
    pub advised: bool,
    /// Why a contribution was refused, when it was.
    pub refused: Option<String>,
}

/// Refine one preset with an optional advisor. Without an advisor - the AI
/// switched off - the deterministic recipe is returned untouched and the
/// refinement is complete. With an advisor, a proposal is clamped and applied
/// when it is usable; a peer that is silent, unreachable or malformed leaves
/// the deterministic recipe exactly as it is, and the refusal is reported.
pub fn refine(preset: &Preset, advisor: Option<&dyn RestorationAdvisor>) -> Refinement {
    let mut recipe = preset.recipe;
    let mut applied: Vec<(String, f64)> = Vec::new();
    let mut advised = false;
    let mut refused = None;
    if let Some(advisor) = advisor {
        match advisor.advise(preset) {
            Ok(Some(proposal)) => match apply_advice(&mut recipe, &proposal) {
                Ok(taken) => {
                    applied = taken;
                    advised = true;
                }
                Err(error) => refused = Some(error),
            },
            Ok(None) => {}
            Err(error) => refused = Some(error),
        }
    }
    if advised && !recipe.within_bounds() {
        recipe = preset.recipe;
        applied.clear();
        advised = false;
        refused = Some("the proposal left the recipe out of its documented range".into());
    }
    Refinement {
        recipe,
        applied,
        advised,
        refused,
    }
}

/// The recipe of one preset as a report object.
fn describe_recipe(recipe: &Recipe) -> Value {
    json!({
        "block": recipe.block,
        "denoise_luma": recipe.denoise_luma,
        "denoise_chroma": recipe.denoise_chroma,
        "denoise_temporal": recipe.denoise_temporal,
        "deband": recipe.deband,
        "sharpen": recipe.sharpen,
        "grain_preserved": recipe.grain_preserved,
        "resampler": recipe.resampler.name(),
        "field_policy": recipe.field_policy.name(),
    })
}

/// The documented range of every recipe value as a report object.
fn describe_bounds() -> Value {
    let mut map = serde_json::Map::new();
    for (name, lo, hi) in RECIPE_BOUNDS {
        map.insert((*name).to_owned(), json!([lo, hi]));
    }
    Value::Object(map)
}

/// One preset as a report object.
fn describe_preset(preset: &Preset) -> Value {
    json!({
        "id": preset.id,
        "label": preset.label,
        "description": preset.description,
        "class": preset.class.name(),
        "source_height": preset.source_height,
        "default_height": preset.default_height,
        "max_height": preset.max_height,
        "recipe": describe_recipe(&preset.recipe),
        "bounds": describe_bounds(),
    })
}

/// The AI availability of the registry as a report object. No credential and
/// no peer name appears unless the user configured one.
fn ai_block(registry: &Registry) -> Value {
    let selection = registry.select(Capability::Vision);
    json!({
        "enabled": registry.enabled,
        "configured": registry.providers.len(),
        "vision_ready": selection.is_ready(),
        "provider": selection.provider_id(),
        "note": registry.status().note,
    })
}

/// The pipeline clean-up of one recipe as a report object.
fn describe_cleanup(cleanup: &Cleanup) -> Value {
    json!({
        "block": cleanup.block,
        "denoise_luma": cleanup.denoise_luma,
        "denoise_chroma": cleanup.denoise_chroma,
        "denoise_temporal": cleanup.denoise_temporal,
        "deband": cleanup.deband,
        "sharpen": cleanup.sharpen,
    })
}

/// The catalog as a report document.
pub fn report(registry: &Registry) -> Value {
    json!({
        "count": CATALOG.len(),
        "presets": CATALOG.iter().map(describe_preset).collect::<Vec<_>>(),
        "classes": SourceClass::ALL
            .iter()
            .map(|c| json!({"name": c.name(), "label": c.label()}))
            .collect::<Vec<_>>(),
        "ai": ai_block(registry),
    })
}

/// One preset as a report document, with the AI availability beside it.
fn preset_report(preset: &Preset, registry: &Registry) -> Value {
    json!({
        "preset": describe_preset(preset),
        "labels": {
            "class": preset.class.label(),
            "resampler": preset.recipe.resampler.label(),
            "field_policy": preset.recipe.field_policy.label(),
        },
        "ai": ai_block(registry),
    })
}

/// The plan and recipe of one preset over one source, as a report object.
fn plan_value(
    preset: &'static Preset,
    sw: u32,
    sh: u32,
    requested: Option<u32>,
    ask: bool,
    registry: &Registry,
) -> Value {
    let built = match plan(preset, (sw, sh), requested) {
        Ok(built) => built,
        Err(error) => return json!({"error": error}),
    };
    let refinement = if ask {
        refine(preset, Some(&PeerAdvisor::new(registry)))
    } else {
        refine(preset, None)
    };
    let provider = if ask {
        registry
            .select(Capability::Vision)
            .provider_id()
            .map(str::to_owned)
    } else {
        None
    };
    json!({
        "id": preset.id,
        "label": preset.label,
        "plan": {"sw": built.sw, "sh": built.sh, "ow": built.ow, "oh": built.oh},
        "recipe": describe_recipe(&refinement.recipe),
        "cleanup": describe_cleanup(&refinement.recipe.to_cleanup()),
        "ai": {
            "asked": ask,
            "provider": provider.map(Value::String).unwrap_or(Value::Null),
            "advised": refinement.advised,
            "applied": refinement
                .applied
                .iter()
                .map(|(name, value)| json!({"name": name, "value": value}))
                .collect::<Vec<_>>(),
            "refused": refinement.refused,
        },
    })
}

/// Parse a positive dimension, reporting which one was wrong.
fn parse_dim(text: &str, what: &str) -> Result<u32, Value> {
    text.parse::<u32>()
        .map_err(|_| json!({"error": format!("The {what} is not a number")}))
}

/// The plan for the preset a source geometry selects on its own.
fn auto_plan(
    width: &str,
    height: &str,
    target: Option<&str>,
    class_override: Option<SourceClass>,
    ask: bool,
    registry: &Registry,
) -> Value {
    let sw = match parse_dim(width, "source width") {
        Ok(v) => v,
        Err(error) => return error,
    };
    let sh = match parse_dim(height, "source height") {
        Ok(v) => v,
        Err(error) => return error,
    };
    let class = class_override.unwrap_or(match sh {
        0..=576 => SourceClass::Dvd,
        577..=1080 => SourceClass::Hd,
        _ => SourceClass::Uhd,
    });
    let requested = match target {
        None => None,
        Some(text) => match parse_dim(text, "output height") {
            Ok(v) => Some(v),
            Err(error) => return error,
        },
    };
    let preset = match select(class, requested) {
        Ok(preset) => preset,
        Err(error) => return json!({"error": error}),
    };
    plan_value(preset, sw, sh, requested, ask, registry)
}

/// The command line entry for the catalog. With no further argument it
/// reports the whole catalog and the AI availability; with a preset id it
/// reports that preset; with a preset id and a source geometry it builds the
/// plan. The `--auto` flag replaces the preset id with the preset a source
/// geometry selects on its own, `--class` selects by material class,
/// `--resampler` and `--field-policy` override the reported recipe policies,
/// and `--ask` refines the recipe with a configured peer when one is available.
pub fn cli(a: &[String], config: &Path) -> Option<String> {
    if a.get(1).map(|s| s.as_str()) != Some("--presets") {
        return None;
    }
    let registry = match Registry::read(config) {
        Ok(registry) => registry,
        Err(error) => return Some(json!({"error": error}).to_string()),
    };
    let mut ask = false;
    let mut auto = false;
    let mut class_override: Option<SourceClass> = None;
    let mut resampler_override: Option<Resampler> = None;
    let mut field_policy_override: Option<FieldPolicy> = None;
    let mut positional: Vec<&str> = Vec::new();
    let mut idx = 2usize;
    while idx < a.len() {
        match a[idx].as_str() {
            "--ask" => {
                if ask {
                    return Some(json!({"error": "Duplicate option --ask"}).to_string());
                }
                ask = true;
            }
            "--auto" => {
                if auto {
                    return Some(json!({"error": "Duplicate option --auto"}).to_string());
                }
                auto = true;
            }
            "--class" => {
                if class_override.is_some() {
                    return Some(json!({"error": "Duplicate option --class"}).to_string());
                }
                let Some(raw) = a.get(idx + 1) else {
                    return Some(
                        json!({"error": "Provide a material class after --class"}).to_string(),
                    );
                };
                match SourceClass::parse(raw) {
                    Some(parsed) => class_override = Some(parsed),
                    None => {
                        return Some(
                            json!({"error": format!("Unknown material class {raw}")}).to_string(),
                        )
                    }
                }
                idx += 1;
            }
            "--resampler" => {
                if resampler_override.is_some() {
                    return Some(json!({"error": "Duplicate option --resampler"}).to_string());
                }
                let Some(raw) = a.get(idx + 1) else {
                    return Some(
                        json!({"error": "Provide a resampler after --resampler"}).to_string(),
                    );
                };
                match Resampler::parse(raw) {
                    Some(parsed) => resampler_override = Some(parsed),
                    None => {
                        return Some(
                            json!({"error": format!("Unknown resampler {raw}")}).to_string(),
                        )
                    }
                }
                idx += 1;
            }
            "--field-policy" => {
                if field_policy_override.is_some() {
                    return Some(json!({"error": "Duplicate option --field-policy"}).to_string());
                }
                let Some(raw) = a.get(idx + 1) else {
                    return Some(
                        json!({"error": "Provide a field policy after --field-policy"}).to_string(),
                    );
                };
                match FieldPolicy::parse(raw) {
                    Some(parsed) => field_policy_override = Some(parsed),
                    None => {
                        return Some(
                            json!({"error": format!("Unknown field policy {raw}")}).to_string(),
                        )
                    }
                }
                idx += 1;
            }
            other if other.starts_with("--") => {
                return Some(json!({"error": format!("Unknown option {other}")}).to_string());
            }
            arg => positional.push(arg),
        }
        idx += 1;
    }
    let mut answer = match positional.as_slice() {
        [] => match class_override {
            Some(class) => match select(class, None) {
                Ok(preset) => preset_report(preset, &registry),
                Err(error) => json!({"error": error}),
            },
            None => report(&registry),
        },
        // The auto arms sit ahead of the preset-id arms: they take the same
        // shapes, and a guarded pattern only reaches them here.
        [width, height] if auto || class_override.is_some() => {
            auto_plan(width, height, None, class_override, ask, &registry)
        }
        [width, height, target] if auto || class_override.is_some() => {
            auto_plan(width, height, Some(target), class_override, ask, &registry)
        }
        [id] => match by_id(id) {
            Some(preset) => preset_report(preset, &registry),
            None => json!({"error": format!("The catalog has no preset {id}")}),
        },
        [id, width, height] => {
            let preset = match by_id(id) {
                Some(preset) => preset,
                None => {
                    return Some(
                        json!({"error": format!("The catalog has no preset {id}")}).to_string(),
                    )
                }
            };
            let sw = match parse_dim(width, "source width") {
                Ok(v) => v,
                Err(error) => return Some(error.to_string()),
            };
            let sh = match parse_dim(height, "source height") {
                Ok(v) => v,
                Err(error) => return Some(error.to_string()),
            };
            plan_value(preset, sw, sh, None, ask, &registry)
        }
        [id, width, height, target] => {
            let preset = match by_id(id) {
                Some(preset) => preset,
                None => {
                    return Some(
                        json!({"error": format!("The catalog has no preset {id}")}).to_string(),
                    )
                }
            };
            let sw = match parse_dim(width, "source width") {
                Ok(v) => v,
                Err(error) => return Some(error.to_string()),
            };
            let sh = match parse_dim(height, "source height") {
                Ok(v) => v,
                Err(error) => return Some(error.to_string()),
            };
            let requested = match parse_dim(target, "output height") {
                Ok(v) => Some(v),
                Err(error) => return Some(error.to_string()),
            };
            plan_value(preset, sw, sh, requested, ask, &registry)
        }
        _ => json!({
            "error": "A plan takes a preset id, a source width, a source height \
        and an optional output height"
        }),
    };
    if let Some(recipe) = answer.get_mut("recipe").and_then(Value::as_object_mut) {
        if let Some(resampler) = resampler_override {
            recipe.insert("resampler".to_owned(), json!(resampler.name()));
        }
        if let Some(policy) = field_policy_override {
            recipe.insert("field_policy".to_owned(), json!(policy.name()));
        }
    }
    Some(answer.to_string())
}

// ---------------------------------------------------------------------------
// The operation surface
// ---------------------------------------------------------------------------

/// The containers the apply action writes, each named by the key that
/// carries it. These are exactly the recording containers the product holds,
/// so the list cannot drift from what the writer accepts.
pub fn containers() -> Vec<&'static str> {
    [
        RecordingContainer::Mp4,
        RecordingContainer::HybridMp4,
        RecordingContainer::FragmentedMp4,
        RecordingContainer::Matroska,
        RecordingContainer::WebM,
        RecordingContainer::QuickTime,
        RecordingContainer::MpegTs,
        RecordingContainer::Flv,
    ]
    .iter()
    .map(|container| container.key())
    .collect()
}

/// One preset of the catalog as the operation reports it.
pub fn preset_json(preset: &Preset) -> Value {
    json!({
        "id": preset.id,
        "label": preset.label,
        "description": preset.description,
        "class": preset.class.name(),
        "source_height": preset.source_height,
        "default_height": preset.default_height,
        "max_height": preset.max_height,
    })
}

/// The whole catalog as the operation's list answer.
pub fn catalog_json() -> Value {
    json!({
        "count": CATALOG.len(),
        "presets": CATALOG.iter().map(preset_json).collect::<Vec<_>>(),
    })
}

/// Owned representation unifying built-in catalog presets and user-authored
/// custom presets persisted in `$DISC_LIBRARY_DATA/restore-presets.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedPreset {
    pub id: String,
    pub label: String,
    pub description: String,
    pub class: SourceClass,
    pub source_height: u32,
    pub default_height: u32,
    pub max_height: u32,
    pub recipe: Recipe,
    pub custom: bool,
    pub tags: Vec<String>,
    pub based_on: Option<String>,
}

impl OwnedPreset {
    pub fn from_builtin(preset: &Preset) -> Self {
        Self {
            id: preset.id.to_owned(),
            label: preset.label.to_owned(),
            description: preset.description.to_owned(),
            class: preset.class,
            source_height: preset.source_height,
            default_height: preset.default_height,
            max_height: preset.max_height,
            recipe: preset.recipe,
            custom: false,
            tags: Vec::new(),
            based_on: None,
        }
    }

    fn summary_json(&self) -> Value {
        let mut obj = json!({
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "class": self.class.name(),
            "source_height": self.source_height,
            "default_height": self.default_height,
            "max_height": self.max_height,
        });
        if self.custom {
            obj["custom"] = json!(true);
            if !self.tags.is_empty() {
                obj["tags"] = json!(self.tags);
            }
            if let Some(ref base) = self.based_on {
                obj["based_on"] = json!(base);
            }
        }
        obj
    }

    fn describe_json(&self) -> Value {
        let mut obj = json!({
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "class": self.class.name(),
            "source_height": self.source_height,
            "default_height": self.default_height,
            "max_height": self.max_height,
            "recipe": describe_recipe(&self.recipe),
            "bounds": describe_bounds(),
        });
        if self.custom {
            obj["custom"] = json!(true);
            if !self.tags.is_empty() {
                obj["tags"] = json!(self.tags);
            }
            if let Some(ref base) = self.based_on {
                obj["based_on"] = json!(base);
            }
        }
        obj
    }
}

/// Progress snapshot reported during a streaming `apply` run.
#[derive(Clone, Copy, Debug)]
pub struct ApplyProgress {
    pub frame: u64,
    pub total_frames: Option<u64>,
    pub fraction: f32,
    pub stage: &'static str,
    pub working_set_bytes: u64,
}

impl ApplyProgress {
    pub fn to_json(&self) -> Value {
        json!({
            "frames_processed": self.frame,
            "total_frames": self.total_frames.unwrap_or(self.frame),
            "fraction": self.fraction,
            "stage": self.stage,
            "working_set_bytes": self.working_set_bytes,
            "completed": self.stage == "audit" || self.stage == "done",
            "canceled": false,
        })
    }
}

/// Field-order override accepted by `plan`, `apply`, and `preview`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum FieldOrderOverride {
    #[default]
    Auto,
    Progressive,
    TopFirst,
    BottomFirst,
}

impl FieldOrderOverride {
    fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "progressive" | "frames" | "off" => Ok(Self::Progressive),
            "tff" | "top" | "top_field_first" | "top-field-first" => Ok(Self::TopFirst),
            "bff" | "bottom" | "bottom_field_first" | "bottom-field-first" => Ok(Self::BottomFirst),
            other => Err(format!(
                "Unknown field_order {other:?}; expected auto, progressive, tff, or bff"
            )),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Progressive => "progressive",
            Self::TopFirst => "tff",
            Self::BottomFirst => "bff",
        }
    }
}

/// Resolved source and target colourimetry codes (ISO/IEC 23091-2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ColorimetryPlan {
    src_primaries: u16,
    src_transfer: u16,
    src_matrix: u16,
    src_full_range: bool,
    dst_primaries: u16,
    dst_transfer: u16,
    dst_matrix: u16,
    dst_full_range: bool,
    hdr: bool,
    bit_depth: u8,
    preserve_source_matrix: bool,
}

impl ColorimetryPlan {
    fn resolve(profile: &crate::media_pipeline::profile::Profile, target_height: u32) -> Self {
        let col = &profile.colour;
        let bit_depth = if profile.format.contains("12") {
            12
        } else if profile.format.contains("10") {
            10
        } else {
            8
        };
        let full_range = col.range.as_deref() == Some("pc");
        let is_bt2020 = col.hdr()
            || col.primaries.as_deref() == Some("bt2020")
            || col.space.as_deref() == Some("bt2020nc");
        let is_explicit_bt709 = col.primaries.as_deref() == Some("bt709")
            || col.space.as_deref() == Some("bt709")
            || col.transfer.as_deref() == Some("bt709");

        if is_bt2020 {
            let transfer = match col.transfer.as_deref() {
                Some("smpte2084") => 16,
                Some("arib-std-b67") => 18,
                Some("bt709") => 1,
                _ => 14, // BT.2020 10-bit SDR / standard transfer
            };
            return Self {
                src_primaries: 9,
                src_transfer: transfer,
                src_matrix: 9,
                src_full_range: full_range,
                dst_primaries: 9,
                dst_transfer: transfer,
                dst_matrix: 9,
                dst_full_range: full_range,
                hdr: matches!(transfer, 16 | 18),
                bit_depth,
                preserve_source_matrix: true,
            };
        }

        if is_explicit_bt709 || profile.height >= 720 {
            return Self {
                src_primaries: 1,
                src_transfer: 1,
                src_matrix: 1,
                src_full_range: full_range,
                dst_primaries: 1,
                dst_transfer: 1,
                dst_matrix: 1,
                dst_full_range: full_range,
                hdr: false,
                bit_depth,
                preserve_source_matrix: true,
            };
        }

        // SD BT.601 source: when upscaled to HD/4K/8K (>= 720), `prepare()`
        // performs the BT.601 -> BT.709 matrix transform so output pixels match
        // HD/4K BT.709 signalling cleanly.
        let dst_hd = target_height >= 720;
        let dst_code = if dst_hd { 1 } else { 6 };
        Self {
            src_primaries: 6,
            src_transfer: 6,
            src_matrix: 6,
            src_full_range: full_range,
            dst_primaries: dst_code,
            dst_transfer: dst_code,
            dst_matrix: dst_code,
            dst_full_range: full_range,
            hdr: false,
            bit_depth,
            preserve_source_matrix: false,
        }
    }

    fn matrix_label(code: u16) -> &'static str {
        match code {
            1 => "bt709",
            5 | 6 => "bt601",
            9 => "bt2020nc",
            _ => "unspecified",
        }
    }

    fn primaries_label(code: u16) -> &'static str {
        match code {
            1 => "bt709",
            5 | 6 => "bt601",
            9 => "bt2020",
            _ => "unspecified",
        }
    }

    fn transfer_label(code: u16) -> &'static str {
        match code {
            1 => "bt709",
            5 | 6 => "smpte170m",
            14 => "bt2020-10",
            16 => "smpte2084",
            18 => "arib-std-b67",
            _ => "unspecified",
        }
    }

    fn to_json(&self) -> Value {
        json!({
            "source_primaries": Self::primaries_label(self.src_primaries),
            "source_transfer": Self::transfer_label(self.src_transfer),
            "source_matrix": Self::matrix_label(self.src_matrix),
            "primaries": Self::primaries_label(self.dst_primaries),
            "transfer": Self::transfer_label(self.dst_transfer),
            "matrix": Self::matrix_label(self.dst_matrix),
            "primaries_code": self.dst_primaries,
            "transfer_code": self.dst_transfer,
            "matrix_code": self.dst_matrix,
            "range": if self.dst_full_range { "pc" } else { "tv" },
            "hdr": self.hdr,
            "bit_depth": self.bit_depth,
        })
    }
}

/// Validate a custom preset slug identifier (`^[a-z0-9][a-z0-9_-]{0,63}$`).
pub fn validate_preset_slug(id: &str) -> R<()> {
    if id.is_empty() {
        return Err("Preset id must not be empty".into());
    }
    if id.len() > MAX_PRESET_ID_LEN {
        return Err(format!("Preset id exceeds {MAX_PRESET_ID_LEN} bytes"));
    }
    let bytes = id.as_bytes();
    if !(bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit()) {
        return Err(format!(
            "Preset id {id:?} must start with a lowercase letter or digit"
        ));
    }
    if !bytes
        .iter()
        .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
    {
        return Err(format!(
            "Preset id {id:?} may contain only lowercase letters, digits, '-' and '_'"
        ));
    }
    Ok(())
}

fn custom_presets_path() -> PathBuf {
    crate::queue::home().join("restore-presets.json")
}

/// Load user-authored custom presets from `$DISC_LIBRARY_DATA/restore-presets.json`.
pub fn load_custom_presets() -> R<Vec<OwnedPreset>> {
    let path = custom_presets_path();
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(format!(
                "Cannot read custom presets {}: {e}",
                path.display()
            ))
        }
    };
    let doc: Value = serde_json::from_str(&text)
        .map_err(|e| format!("Invalid custom presets file {}: {e}", path.display()))?;
    let list = doc
        .get("presets")
        .and_then(Value::as_array)
        .or_else(|| doc.as_array())
        .ok_or("Custom presets file must contain a JSON array or {\"presets\": [...]}")?;
    let mut out = Vec::with_capacity(list.len());
    for entry in list {
        out.push(parse_custom_preset_value(
            entry,
            None,
            BaseResolutionMode::StoredOnlyBuiltinFallback,
        )?);
    }
    Ok(out)
}

static CUSTOM_PRESETS_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn save_custom_presets(presets: &[OwnedPreset]) -> R<()> {
    let dir = crate::queue::home();
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("Cannot create data directory {}: {e}", dir.display()))?;
    let path = custom_presets_path();
    let payload = json!({
        "presets": presets.iter().map(OwnedPreset::describe_json).collect::<Vec<_>>(),
    });
    let bytes = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
    let seq = CUSTOM_PRESETS_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(
        "restore-presets.json.tmp-{}-{}-{seq}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(any(
            all(
                target_os = "linux",
                any(
                    target_arch = "x86_64",
                    target_arch = "x86",
                    target_arch = "aarch64",
                    target_arch = "arm"
                )
            ),
            target_os = "macos"
        ))]
        {
            use std::os::unix::fs::OpenOptionsExt;
            #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
            opts.custom_flags(0o400000);
            #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
            opts.custom_flags(0o100000);
            #[cfg(target_os = "macos")]
            opts.custom_flags(0x0100);
        }
        let mut f = opts
            .open(&tmp)
            .map_err(|e| format!("Cannot write {}: {e}", tmp.display()))?;
        f.write_all(bytes.as_bytes())
            .map_err(|e| format!("Cannot write {}: {e}", tmp.display()))?;
        f.sync_data()
            .map_err(|e| format!("Cannot sync {}: {e}", tmp.display()))?;
    }
    if let Err(err) = std::fs::rename(&tmp, &path) {
        #[cfg(windows)]
        {
            if path.exists() {
                let _ = std::fs::remove_file(&path);
                if std::fs::rename(&tmp, &path).is_ok() {
                    return Ok(());
                }
            }
        }
        let _ = std::fs::remove_file(&tmp);
        return Err(format!(
            "Cannot save custom presets {}: {err}",
            path.display()
        ));
    }
    Ok(())
}

/// Resolve any preset by id: checks the built-in catalog first, then user custom presets.
pub fn resolve_any_preset(id: &str) -> R<Option<OwnedPreset>> {
    if let Some(builtin) = by_id(id) {
        return Ok(Some(OwnedPreset::from_builtin(builtin)));
    }
    let customs = load_custom_presets()?;
    Ok(customs.into_iter().find(|p| p.id == id))
}

fn parse_recipe_value(value: &Value, base: Recipe) -> R<Recipe> {
    let obj = value
        .as_object()
        .ok_or("The recipe field must be a JSON object")?;
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "block"
                | "denoise_luma"
                | "denoise_chroma"
                | "denoise_temporal"
                | "deband"
                | "sharpen"
                | "grain_preserved"
                | "resampler"
                | "field_policy"
        ) {
            return Err(format!("Unknown recipe field {key:?}"));
        }
    }
    let mut recipe = base;
    if let Some(v) = obj.get("block") {
        let n = v
            .as_u64()
            .ok_or("recipe.block must be an integer between 0 and 3")?;
        if n > 3 {
            return Err("recipe.block must be between 0 and 3".into());
        }
        recipe.block = n as usize;
    }
    let read_f64 = |key: &str| -> R<Option<f64>> {
        match obj.get(key) {
            None => Ok(None),
            Some(v) => {
                let f = v
                    .as_f64()
                    .filter(|n| n.is_finite())
                    .ok_or_else(|| format!("recipe.{key} must be a finite number"))?;
                let (_, lo, hi) = *RECIPE_BOUNDS
                    .iter()
                    .find(|(n, _, _)| *n == key)
                    .ok_or_else(|| format!("Unknown recipe field {key}"))?;
                if f < lo || f > hi {
                    return Err(format!("recipe.{key} must be between {lo} and {hi}"));
                }
                Ok(Some(f))
            }
        }
    };
    if let Some(v) = read_f64("denoise_luma")? {
        recipe.denoise_luma = v;
    }
    if let Some(v) = read_f64("denoise_chroma")? {
        recipe.denoise_chroma = v;
    }
    if let Some(v) = read_f64("denoise_temporal")? {
        recipe.denoise_temporal = v;
    }
    if let Some(v) = read_f64("deband")? {
        recipe.deband = v;
    }
    if let Some(v) = read_f64("sharpen")? {
        recipe.sharpen = v;
    }
    if let Some(v) = obj.get("grain_preserved") {
        recipe.grain_preserved = v
            .as_bool()
            .ok_or("recipe.grain_preserved must be true or false")?;
    }
    if let Some(v) = obj.get("resampler") {
        let s = v.as_str().ok_or("recipe.resampler must be a string")?;
        recipe.resampler = Resampler::parse(s).ok_or_else(|| {
            format!("Unknown resampler {s:?}; expected cubic, bicubic, or lanczos3")
        })?;
    }
    if let Some(v) = obj.get("field_policy") {
        let s = v.as_str().ok_or("recipe.field_policy must be a string")?;
        recipe.field_policy = FieldPolicy::parse(s).ok_or_else(|| {
            format!("Unknown field_policy {s:?}; expected progressive, adaptive, weave, or bob")
        })?;
    }
    if !recipe.within_bounds() {
        return Err("The recipe sits outside documented restoration bounds".into());
    }
    Ok(recipe)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BaseResolutionMode {
    /// Deserializing already-persisted custom presets (`restore-presets.json`):
    /// avoids recursive reads and treats `based_on` as informational metadata
    /// with built-in fallback only.
    StoredOnlyBuiltinFallback,
    /// Importing external presets: resolves built-in or installed custom parent
    /// presets when available, while still permitting standalone imports whose
    /// informational `based_on` parent is absent on the destination machine.
    BestEffortAny,
    /// Authoring a preset via `save`: `based_on` must resolve to an existing
    /// built-in or custom preset via `resolve_any_preset`, or fail explicitly.
    RequireResolvable,
}

fn parse_custom_preset_value(
    value: &Value,
    fallback_base: Option<&OwnedPreset>,
    base_mode: BaseResolutionMode,
) -> R<OwnedPreset> {
    let obj = value
        .as_object()
        .ok_or("A custom preset must be a JSON object")?;
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .ok_or("Custom preset requires an id")?;
    validate_preset_slug(id)?;
    let based_on = match obj.get("based_on") {
        None | Some(Value::Null) => fallback_base.map(|b| b.id.clone()),
        Some(v) => {
            let s = v
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("based_on must be a preset id")?;
            validate_preset_slug(s)?;
            Some(s.to_owned())
        }
    };
    let resolved_base = if let Some(b) = fallback_base {
        Some(b.clone())
    } else if let Some(ref base_id) = based_on {
        match base_mode {
            BaseResolutionMode::StoredOnlyBuiltinFallback => {
                by_id(base_id).map(OwnedPreset::from_builtin)
            }
            BaseResolutionMode::BestEffortAny => resolve_any_preset(base_id)?,
            BaseResolutionMode::RequireResolvable => {
                let parent = resolve_any_preset(base_id)?
                    .ok_or_else(|| format!("The catalog has no preset {base_id} for based_on"))?;
                Some(parent)
            }
        }
    } else {
        None
    };

    let label = match obj.get("label") {
        Some(v) => {
            let s = v
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Custom preset label must be non-empty text")?;
            if s.len() > MAX_LABEL_LEN {
                return Err(format!("Custom preset label exceeds {MAX_LABEL_LEN} bytes"));
            }
            if s.chars().any(char::is_control) {
                return Err("Custom preset label must not contain control characters".into());
            }
            s.to_owned()
        }
        None => resolved_base
            .as_ref()
            .map(|b| b.label.clone())
            .unwrap_or_else(|| id.to_owned()),
    };
    let description = match obj.get("description") {
        Some(v) => {
            let s = v
                .as_str()
                .map(str::trim)
                .ok_or("Custom preset description must be text")?;
            if s.len() > MAX_DESCRIPTION_LEN {
                return Err(format!(
                    "Custom preset description exceeds {MAX_DESCRIPTION_LEN} bytes"
                ));
            }
            s.to_owned()
        }
        None => resolved_base
            .as_ref()
            .map(|b| b.description.clone())
            .unwrap_or_else(|| format!("Custom restoration preset {label}")),
    };
    let class = match obj.get("class") {
        Some(v) => {
            let s = v.as_str().ok_or("Custom preset class must be text")?;
            SourceClass::parse(s).ok_or_else(|| format!("Unknown material class {s:?}"))?
        }
        None => resolved_base
            .as_ref()
            .map(|b| b.class)
            .unwrap_or(SourceClass::Film),
    };
    let source_height = match obj.get("source_height") {
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or("source_height must be a non-negative integer")?;
            if n > u64::from(MAX_SOURCE_HEIGHT) {
                return Err(format!("source_height exceeds {MAX_SOURCE_HEIGHT}"));
            }
            n as u32
        }
        None => resolved_base.as_ref().map_or(0, |b| b.source_height),
    };
    let max_height = match obj.get("max_height") {
        Some(v) => {
            let n = v.as_u64().ok_or("max_height must be a positive integer")?;
            if n < u64::from(MIN_DIM) || n > u64::from(MAX_TARGET_HEIGHT) {
                return Err(format!(
                    "max_height must be between {MIN_DIM} and {MAX_TARGET_HEIGHT}"
                ));
            }
            n as u32
        }
        None => resolved_base
            .as_ref()
            .map_or(MAX_TARGET_HEIGHT, |b| b.max_height),
    };
    let default_height = match obj.get("default_height") {
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or("default_height must be a non-negative integer")?;
            if n != 0 && (n < u64::from(MIN_DIM) || n > u64::from(max_height)) {
                return Err(format!(
                    "default_height must be 0 or between {MIN_DIM} and {max_height}"
                ));
            }
            n as u32
        }
        None => resolved_base
            .as_ref()
            .map_or(0, |b| b.default_height.min(max_height)),
    };
    let base_recipe = resolved_base
        .as_ref()
        .map_or_else(Recipe::default, |b| b.recipe);
    let recipe = match obj.get("recipe") {
        Some(r) => parse_recipe_value(r, base_recipe)?,
        None => base_recipe,
    };
    let mut tags = Vec::new();
    if let Some(raw_tags) = obj.get("tags") {
        let arr = raw_tags
            .as_array()
            .ok_or("Custom preset tags must be an array of strings")?;
        if arr.len() > MAX_TAGS {
            return Err(format!("Custom preset may carry at most {MAX_TAGS} tags"));
        }
        for t in arr {
            let s = t
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Every tag must be a non-empty string")?;
            if s.len() > 32 {
                return Err("Each preset tag must be at most 32 bytes".into());
            }
            if !tags.iter().any(|existing| existing == s) {
                tags.push(s.to_owned());
            }
        }
    } else if let Some(base) = &resolved_base {
        tags = base.tags.clone();
    }
    Ok(OwnedPreset {
        id: id.to_owned(),
        label,
        description,
        class,
        source_height,
        default_height,
        max_height,
        recipe,
        custom: true,
        tags,
        based_on,
    })
}

fn class_fits_owned(preset: &OwnedPreset, source_height: u32) -> R<()> {
    let fits = match preset.class {
        SourceClass::Dvd | SourceClass::Tape => source_height <= 576,
        SourceClass::Hd => (577..=1080).contains(&source_height),
        SourceClass::Uhd => source_height > 1080,
        SourceClass::Film | SourceClass::Animation => true,
    };
    if fits {
        Ok(())
    } else {
        Err(format!(
            "The {} preset does not fit a source of {source_height} lines",
            preset.label
        ))
    }
}

fn plan_owned(preset: &OwnedPreset, source: (u32, u32), requested_height: Option<u32>) -> R<Plan> {
    let (sw, sh) = source;
    if sw < MIN_DIM || sh < MIN_DIM || sw > MAX_DIM || sh > MAX_SOURCE_HEIGHT {
        return Err("Unsupported picture size".into());
    }
    class_fits_owned(preset, sh)?;
    let height = match requested_height {
        Some(h) => h,
        None => preset.default_height,
    };
    if height != 0 {
        if height < MIN_DIM {
            return Err("The output height is too small".into());
        }
        let top = preset.max_height.min(MAX_TARGET_HEIGHT);
        if height > top {
            return Err(format!(
                "The {} preset tops out at {top} lines",
                preset.label
            ));
        }
        if preset.default_height != 0 && height <= sh {
            return Err(format!(
                "The {} preset drives an enlarged picture; ask for more than {sh} lines or \
drop the height to keep it",
                preset.label
            ));
        }
    }
    let (ow, oh) = if height == 0 {
        (sw & !1, sh & !1)
    } else {
        let aspect = f64::from(sw) / f64::from(sh);
        if !(0.25..=4.0).contains(&aspect) {
            return Err("Invalid aspect ratio".into());
        }
        let even = |x: f64| (x * 0.5).round() as u32 * 2;
        let out_height = f64::from(height).min(f64::from(height) * 16.0 / 9.0 / aspect);
        (even(out_height * aspect), even(out_height))
    };
    if ow > MAX_DIM || oh > MAX_DIM {
        return Err("The output exceeds the pipeline's picture limit".into());
    }
    Ok(Plan { sw, sh, ow, oh })
}

fn refine_owned(preset: &OwnedPreset, ask: bool, registry: &Registry) -> Refinement {
    if !ask {
        return Refinement {
            recipe: preset.recipe,
            applied: Vec::new(),
            advised: false,
            refused: None,
        };
    }
    let advisor = PeerAdvisor::new(registry);
    let mut recipe = preset.recipe;
    let mut applied: Vec<(String, f64)> = Vec::new();
    let mut advised = false;
    let mut refused = None;
    match advisor.advise_owned(preset) {
        Ok(Some(proposal)) => match apply_advice(&mut recipe, &proposal) {
            Ok(taken) => {
                applied = taken;
                advised = true;
            }
            Err(error) => refused = Some(error),
        },
        Ok(None) => {}
        Err(error) => refused = Some(error),
    }
    if advised && !recipe.within_bounds() {
        recipe = preset.recipe;
        applied.clear();
        advised = false;
        refused = Some("the proposal left the recipe out of its documented range".into());
    }
    Refinement {
        recipe,
        applied,
        advised,
        refused,
    }
}

fn plan_value_owned(
    preset: &OwnedPreset,
    sw: u32,
    sh: u32,
    requested: Option<u32>,
    ask: bool,
    registry: &Registry,
) -> Value {
    let built = match plan_owned(preset, (sw, sh), requested) {
        Ok(built) => built,
        Err(error) => return json!({"error": error}),
    };
    let refinement = refine_owned(preset, ask, registry);
    let provider = if ask {
        registry
            .select(Capability::Vision)
            .provider_id()
            .map(str::to_owned)
    } else {
        None
    };
    json!({
        "id": preset.id,
        "label": preset.label,
        "plan": {"sw": built.sw, "sh": built.sh, "ow": built.ow, "oh": built.oh},
        "recipe": describe_recipe(&refinement.recipe),
        "cleanup": describe_cleanup(&refinement.recipe.to_cleanup()),
        "ai": {
            "asked": ask,
            "provider": provider.map(Value::String).unwrap_or(Value::Null),
            "advised": refinement.advised,
            "applied": refinement
                .applied
                .iter()
                .map(|(name, value)| json!({"name": name, "value": value}))
                .collect::<Vec<_>>(),
            "refused": refinement.refused,
        },
    })
}

fn list_operation(registry: &Registry) -> R<Value> {
    let customs = load_custom_presets()?;
    let mut presets: Vec<Value> = CATALOG.iter().map(describe_preset).collect();
    for custom in &customs {
        presets.push(custom.describe_json());
    }
    let mut doc = json!({
        "count": presets.len(),
        "presets": presets,
        "classes": SourceClass::ALL
            .iter()
            .map(|c| json!({"name": c.name(), "label": c.label()}))
            .collect::<Vec<_>>(),
        "ai": ai_block(registry),
    });
    if !customs.is_empty() {
        doc["builtin_count"] = json!(CATALOG.len());
        doc["custom_count"] = json!(customs.len());
    }
    Ok(doc)
}

/// Run one explicit action of the restore presets operation.
///
/// Supports catalog & execution actions (`list`, `show`, `plan`, `apply`,
/// `status`, `preview`) as well as user custom preset management (`save`,
/// `duplicate`, `delete`, `import`, `export`).
pub fn operation_action(action: &str, fields: &Value, config: &Path) -> R<Value> {
    if action.len() > MAX_ACTION_LEN {
        return Err(format!("The action field exceeds {MAX_ACTION_LEN} bytes"));
    }
    match action {
        "list" => list_operation(&Registry::read(config)?),
        "show" => show_operation(fields, &Registry::read(config)?),
        "plan" => {
            if fields.get("source").is_none()
                && (fields.get("width").is_some()
                    || fields.get("height").is_some()
                    || fields.get("target").is_some())
            {
                geometry_plan_operation(fields, &Registry::read(config)?)
            } else {
                plan_operation(fields, &Registry::read(config)?)
            }
        }
        "apply" => apply_operation(fields, &Registry::read(config)?),
        "status" => status_operation(fields, &Registry::read(config)?),
        "save" => save_preset_operation(fields),
        "duplicate" => duplicate_preset_operation(fields),
        "delete" => delete_preset_operation(fields),
        "export" => export_preset_operation(fields),
        "import" => import_preset_operation(fields),
        "preview" => preview_operation(fields, &Registry::read(config)?),
        other => Err(format!(
            "Unknown restore presets action {other:?}; the operation answers \
list, show, plan, apply, status, save, duplicate, delete, import, export and preview"
        )),
    }
}

/// Resolve the AI refinement boolean from `ask` and `ai_refine`, validating both
/// when present and letting an explicit `ask` override a saved `ai_refine`.
fn resolve_ai_flag(fields: &Value) -> R<bool> {
    let ai_refine = bool_field(fields, "ai_refine")?;
    if let Some(ask_val) = fields.get("ask") {
        if ask_val.is_null() {
            return Err("ask must not be null".into());
        }
        let ask = ask_val
            .as_bool()
            .ok_or("The ask option must be true or false")?;
        Ok(ask)
    } else {
        Ok(ai_refine)
    }
}

/// Resolve the requested output height from `target` (positive integer) and
/// `target_height` (0 keeps preset default, or positive height), letting an
/// explicit `target` outrank a saved `target_height`.
fn resolve_requested_height(fields: &Value) -> R<Option<u32>> {
    let target = parse_preset_u32(fields, "target")?;
    let target_height = match optional_u32(fields, "target_height")? {
        Some(0) | None => None,
        Some(h) => Some(h),
    };
    Ok(target.or(target_height))
}

fn parse_field_order_field(fields: &Value) -> R<FieldOrderOverride> {
    match fields.get("field_order") {
        None => Ok(FieldOrderOverride::Auto),
        Some(v) => {
            let s = v
                .as_str()
                .ok_or("The field_order field must be text (auto, progressive, tff, or bff)")?;
            FieldOrderOverride::parse(s)
        }
    }
}

/// Geometry-only plan for `action: "plan"` when `width`/`height` are passed
/// instead of a `source` file path. Honors `id`/`preset`, explicit or saved
/// `default_preset`, `target`, `target_height`, `ask`, and `ai_refine`.
fn geometry_plan_operation(fields: &Value, registry: &Registry) -> R<Value> {
    let sw = parse_preset_u32(fields, "width")?;
    let sh = parse_preset_u32(fields, "height")?;
    let requested = resolve_requested_height(fields)?;
    if sw.is_some() != sh.is_some() {
        return Err("Provide both width and height together".into());
    }
    let (Some(sw), Some(sh)) = (sw, sh) else {
        return Err("target requires width and height".into());
    };
    let ask = resolve_ai_flag(fields)?;
    let default_preset = match fields.get("default_preset") {
        None => None,
        Some(value) => {
            let text = value
                .as_str()
                .ok_or("The default_preset field must be a preset name")?
                .trim();
            if text.len() > MAX_PRESET_ID_LEN {
                return Err(format!(
                    "The default_preset field exceeds {MAX_PRESET_ID_LEN} bytes"
                ));
            }
            if text.is_empty() {
                None
            } else {
                Some(text)
            }
        }
    };
    let answer = if let Some(id) = preset_id_field(fields)? {
        let preset =
            resolve_any_preset(id)?.ok_or_else(|| format!("The catalog has no preset {id}"))?;
        plan_value_owned(&preset, sw, sh, requested, ask, registry)
    } else if let Some(default_id) = default_preset {
        let preset = resolve_any_preset(default_id)?
            .ok_or_else(|| format!("The default preset {default_id} is not in the catalog"))?;
        plan_value_owned(&preset, sw, sh, requested, ask, registry)
    } else {
        auto_plan(
            &sw.to_string(),
            &sh.to_string(),
            requested.map(|t| t.to_string()).as_deref(),
            None,
            ask,
            registry,
        )
    };
    if let Some(err) = answer.get("error").and_then(Value::as_str) {
        return Err(err.to_owned());
    }
    Ok(answer)
}

/// The `show` action: one built-in or custom preset in full, with AI availability.
fn show_operation(fields: &Value, registry: &Registry) -> R<Value> {
    let id = preset_id_field(fields)?.ok_or("Name the preset with id or preset")?;
    let preset =
        resolve_any_preset(id)?.ok_or_else(|| format!("The catalog has no preset {id}"))?;
    let mut answer = preset.describe_json();
    answer["ai"] = ai_block(registry);
    Ok(answer)
}

/// The `status` action: the saved defaults the operation runs under, the
/// containers it writes, the catalog counts, and the AI availability beside them.
fn status_operation(fields: &Value, registry: &Registry) -> R<Value> {
    let default_preset = match fields.get("default_preset") {
        None => String::new(),
        Some(value) => value
            .as_str()
            .ok_or("The default_preset field must be a preset name")?
            .trim()
            .to_owned(),
    };
    let target_height = optional_u32(fields, "target_height")?.unwrap_or(0);
    let customs = load_custom_presets().unwrap_or_default();
    let resolves = !default_preset.is_empty()
        && (by_id(&default_preset).is_some() || customs.iter().any(|p| p.id == default_preset));
    Ok(json!({
        "operation": "restore_presets",
        "actions": ACTIONS,
        "presets": CATALOG.len() + customs.len(),
        "builtin_presets": CATALOG.len(),
        "custom_presets": customs.len(),
        "containers": containers(),
        "defaults": {
            "default_preset": default_preset,
            "default_preset_resolves": resolves,
            "target_height": target_height,
            "ai_refine": bool_field(fields, "ai_refine")?,
        },
        "ai": ai_block(registry),
    }))
}

/// Create or update a user-authored custom preset.
fn save_preset_operation(fields: &Value) -> R<Value> {
    let overwrite = bool_field(fields, "overwrite")?;
    let preset = parse_custom_preset_value(fields, None, BaseResolutionMode::RequireResolvable)?;
    if by_id(&preset.id).is_some() {
        return Err(format!(
            "Built-in preset {} cannot be modified; save under a custom id or duplicate it",
            preset.id
        ));
    }
    let mut customs = load_custom_presets()?;
    let replaced = if let Some(slot) = customs.iter_mut().find(|p| p.id == preset.id) {
        if !overwrite {
            return Err(format!(
                "Custom preset {} already exists; set overwrite to true to update it",
                preset.id
            ));
        }
        *slot = preset.clone();
        true
    } else {
        customs.push(preset.clone());
        false
    };
    save_custom_presets(&customs)?;
    Ok(json!({
        "action": "save",
        "saved": true,
        "updated": replaced,
        "preset": preset.describe_json(),
        "custom_presets": customs.len(),
    }))
}

/// Duplicate any built-in or custom preset into a new custom preset id.
fn duplicate_preset_operation(fields: &Value) -> R<Value> {
    let source_id = preset_id_field(fields)?.ok_or("Name the source preset with id or preset")?;
    let new_id = fields
        .get("new_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .ok_or("Name the new preset with new_id")?;
    validate_preset_slug(new_id)?;
    if by_id(new_id).is_some() {
        return Err(format!(
            "Built-in preset {new_id} cannot be overwritten; choose a custom new_id"
        ));
    }
    let overwrite = bool_field(fields, "overwrite")?;
    let base = resolve_any_preset(source_id)?
        .ok_or_else(|| format!("The catalog has no preset {source_id}"))?;
    let label = match fields.get("label") {
        Some(v) => {
            let s = v
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("label must be non-empty text")?;
            if s.len() > MAX_LABEL_LEN {
                return Err(format!("label exceeds {MAX_LABEL_LEN} bytes"));
            }
            s.to_owned()
        }
        None => format!("{} (Copy)", base.label),
    };
    let mut copy = OwnedPreset {
        id: new_id.to_owned(),
        label,
        based_on: Some(base.id.clone()),
        custom: true,
        ..base
    };
    if let Some(recipe_override) = fields.get("recipe") {
        copy.recipe = parse_recipe_value(recipe_override, copy.recipe)?;
    }
    let mut customs = load_custom_presets()?;
    if let Some(slot) = customs.iter_mut().find(|p| p.id == copy.id) {
        if !overwrite {
            return Err(format!(
                "Custom preset {} already exists; set overwrite to true to replace it",
                copy.id
            ));
        }
        *slot = copy.clone();
    } else {
        customs.push(copy.clone());
    }
    save_custom_presets(&customs)?;
    Ok(json!({
        "action": "duplicate",
        "source_id": source_id,
        "preset": copy.describe_json(),
        "custom_presets": customs.len(),
    }))
}

/// Clear any persisted `studio.json` default restoration preset reference that
/// pointed at a custom preset which was just deleted, so `studio.json` falls
/// back cleanly to the built-in default without leaving a dangling preset id.
fn clear_deleted_default_preset(deleted_id: &str) -> R<bool> {
    use crate::settings_registry::{Origin, SettingValue};
    let studio_path = crate::engine_cli::studio_settings_path();
    if !studio_path.is_file() {
        return Ok(false);
    }
    let mut reg = crate::engine_cli::runtime_settings()?;
    let mut changed = false;
    for origin in [Origin::UserOverride, Origin::Profile, Origin::AiProposal] {
        if reg
            .layer_value(origin, "restore_presets.default_preset")
            .and_then(|v| v.as_text().map(str::to_owned))
            .as_deref()
            == Some(deleted_id)
        {
            reg.clear_layer(origin, "restore_presets.default_preset");
            changed = true;
        }
        if let Some(raw_blob) = reg
            .layer_value(origin, "restore_presets")
            .and_then(|v| v.as_text().map(str::to_owned))
        {
            if let Ok(Value::Object(mut map)) = serde_json::from_str::<Value>(&raw_blob) {
                let mut blob_changed = false;
                for field in ["default_preset", "preset"] {
                    if map.get(field).and_then(Value::as_str).map(str::trim) == Some(deleted_id) {
                        map.remove(field);
                        blob_changed = true;
                    }
                }
                if blob_changed {
                    changed = true;
                    if map.is_empty() {
                        reg.clear_layer(origin, "restore_presets");
                    } else {
                        let updated = Value::Object(map).to_string();
                        match origin {
                            Origin::UserOverride | Origin::Profile => {
                                reg.set("restore_presets", SettingValue::Text(updated), origin)
                                    .map_err(|e| e.to_string())?;
                            }
                            Origin::AiProposal => {
                                reg.clear_layer(origin, "restore_presets");
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    if changed {
        crate::engine_cli::save_runtime_settings(&reg)?;
    }
    Ok(changed)
}

/// Delete a user-authored custom preset (built-in catalog presets are protected).
fn delete_preset_operation(fields: &Value) -> R<Value> {
    let id =
        preset_id_field(fields)?.ok_or("Name the custom preset to delete with id or preset")?;
    if by_id(id).is_some() {
        return Err(format!("Built-in preset {id} cannot be deleted"));
    }
    let mut customs = load_custom_presets()?;
    let before = customs.len();
    customs.retain(|p| p.id != id);
    if customs.len() == before {
        return Err(format!("No custom preset {id} exists"));
    }
    save_custom_presets(&customs)?;
    let default_preset_reset = clear_deleted_default_preset(id)?;
    Ok(json!({
        "action": "delete",
        "deleted": id,
        "default_preset_reset": default_preset_reset,
        "custom_presets": customs.len(),
    }))
}

/// Export one preset (built-in or custom) or all custom presets to a validated
/// new JSON file (when `output` is supplied) or inline JSON document.
fn export_preset_operation(fields: &Value) -> R<Value> {
    let exported: Vec<Value> = if let Some(id) = preset_id_field(fields)? {
        let preset =
            resolve_any_preset(id)?.ok_or_else(|| format!("The catalog has no preset {id}"))?;
        vec![preset.describe_json()]
    } else {
        load_custom_presets()?
            .iter()
            .map(OwnedPreset::describe_json)
            .collect()
    };
    let document = json!({
        "kind": "restore_presets_collection",
        "presets": exported,
    });
    if fields.get("output").is_some() {
        let output = output_path(fields)?;
        let mut file = open_exclusive_new_file(&output)?;
        let bytes = serde_json::to_string_pretty(&document).map_err(|e| e.to_string())?;
        file.write_all(bytes.as_bytes())
            .and_then(|_| file.sync_data())
            .map_err(|e| {
                let _ = std::fs::remove_file(&output);
                format!("Cannot write exported presets {}: {e}", output.display())
            })?;
        return Ok(json!({
            "action": "export",
            "output": output.display().to_string(),
            "count": document["presets"].as_array().map_or(0, Vec::len),
            "bytes": bytes.len(),
        }));
    }
    Ok(json!({
        "action": "export",
        "count": document["presets"].as_array().map_or(0, Vec::len),
        "presets": document["presets"],
    }))
}

/// Import one or more custom presets from a validated JSON file (`source`) or
/// inline `preset_data` object/array.
fn import_preset_operation(fields: &Value) -> R<Value> {
    let overwrite = bool_field(fields, "overwrite")?;
    let payload: Value = if fields.get("source").is_some() {
        let (path, mut file) = open_safe_source_file(fields, "source")?;
        let mut text = String::new();
        file.read_to_string(&mut text)
            .map_err(|e| format!("Cannot read preset file {}: {e}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(|e| format!("Preset file {} is not valid JSON: {e}", path.display()))?
    } else if let Some(inline) = fields.get("preset_data") {
        inline.clone()
    } else {
        return Err("Provide a JSON preset file with source or inline preset_data".into());
    };
    let raw_entries: Vec<&Value> = if let Some(obj) = payload.as_object() {
        if let Some(arr) = obj.get("presets") {
            for key in obj.keys() {
                if !matches!(key.as_str(), "kind" | "presets") {
                    return Err(format!("Unknown preset collection field {key:?}"));
                }
            }
            if let Some(kind) = obj.get("kind") {
                if kind.as_str() != Some("restore_presets_collection") {
                    return Err(
                        "Preset collection kind must be \"restore_presets_collection\"".into(),
                    );
                }
            }
            arr.as_array()
                .ok_or("Preset collection presets field must be a JSON array")?
                .iter()
                .collect()
        } else {
            vec![&payload]
        }
    } else if let Some(arr) = payload.as_array() {
        arr.iter().collect()
    } else {
        return Err("Imported preset data must be a preset object or preset list".into());
    };
    if raw_entries.is_empty() {
        return Err("Imported preset data contains no presets".into());
    }
    if raw_entries.len() > MAX_IMPORT_PRESETS {
        return Err(format!(
            "Imported preset data exceeds the maximum of {MAX_IMPORT_PRESETS} presets"
        ));
    }
    let mut parsed = Vec::with_capacity(raw_entries.len());
    for entry in raw_entries {
        let obj = entry
            .as_object()
            .ok_or("Each imported preset must be a JSON object")?;
        for key in obj.keys() {
            if !matches!(
                key.as_str(),
                "id" | "label"
                    | "description"
                    | "class"
                    | "source_height"
                    | "default_height"
                    | "max_height"
                    | "recipe"
                    | "tags"
                    | "based_on"
                    | "custom"
                    | "bounds"
            ) {
                return Err(format!("Unknown imported preset field {key:?}"));
            }
        }
        let preset = parse_custom_preset_value(entry, None, BaseResolutionMode::BestEffortAny)?;
        if by_id(&preset.id).is_some() {
            return Err(format!(
                "Cannot import preset over built-in id {}; rename it before importing",
                preset.id
            ));
        }
        parsed.push(preset);
    }
    let mut customs = load_custom_presets()?;
    let mut imported_ids = Vec::with_capacity(parsed.len());
    for preset in parsed {
        if let Some(slot) = customs.iter_mut().find(|p| p.id == preset.id) {
            if !overwrite {
                return Err(format!(
                    "Custom preset {} already exists; set overwrite to true to replace it",
                    preset.id
                ));
            }
            *slot = preset.clone();
        } else {
            customs.push(preset.clone());
        }
        imported_ids.push(preset.id);
    }
    save_custom_presets(&customs)?;
    Ok(json!({
        "action": "import",
        "imported": imported_ids,
        "count": imported_ids.len(),
        "custom_presets": customs.len(),
    }))
}

/// The `plan` action: the geometry-validated plan of one preset over the
/// real source file, before anything is written. Honors `id`/`preset`,
/// `default_preset`, `target`, `target_height`, `ask`, `ai_refine`, and `field_order`.
fn plan_operation(fields: &Value, registry: &Registry) -> R<Value> {
    let source = required_path(fields, "source")?;
    let (preset, requested) = resolve_owned_preset_and_target(fields)?;
    let ask = resolve_ai_flag(fields)?;
    let field_order = parse_field_order_field(fields)?;
    let profile = source_profile(&source)?;
    let built = plan_owned(&preset, (profile.width, profile.height), requested)?;
    let color = ColorimetryPlan::resolve(&profile, built.oh);
    let mut answer = plan_value_owned(
        &preset,
        profile.width,
        profile.height,
        requested,
        ask,
        registry,
    );
    answer["source"] = json!({
        "path": source.display().to_string(),
        "width": profile.width,
        "height": profile.height,
        "codec": profile.video,
        "interlaced": profile.interlaced,
    });
    answer["target_height"] = json!(requested.unwrap_or(built.oh));
    answer["color"] = color.to_json();
    answer["field_order"] = json!(field_order.name());
    Ok(answer)
}

/// The source header of one file: the geometry the plan is validated
/// against, read without decoding a single picture.
fn source_profile(source: &Path) -> R<crate::media_pipeline::profile::Profile> {
    let profile = crate::media_pipeline::profile::profile(source)
        .map_err(|e| format!("Cannot read the source {}: {e}", source.display()))?;
    if profile.width == 0 || profile.height == 0 {
        return Err(format!(
            "The source {} carries no picture",
            source.display()
        ));
    }
    Ok(profile)
}

/// Discover active compute topology honoring R4/R20 default accelerator
/// scheduling (enabled by default unless user explicitly chose `"cpu"`) and
/// R16 Standard/Performance/YOLO memory budgets.
fn active_restore_topology() -> ComputeTopology {
    let shared = crate::memory_budget::shared_system_policy();
    let policy = match shared.mode {
        crate::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
        crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
        crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
    };
    let accelerators_enabled = crate::overrides::accelerators_enabled();
    let ceiling_override = if policy == MemoryPolicy::Yolo {
        None
    } else {
        Some(shared.system_ceiling())
    };
    ComputeTopology::discover_with_memory(
        shared.capacity.system_total,
        ceiling_override,
        policy,
        accelerators_enabled,
    )
}

/// Bounded streaming working-set estimate in bytes for one restore pass
/// (covers source frame, deinterlacer 2-frame window, cleanup temporal ref,
/// resampler scratch, and encoder DPB — independent of clip length!).
fn streaming_working_set_bytes(sw: u32, sh: u32, ow: u32, oh: u32) -> u64 {
    let src_yuv = u64::from(sw)
        .saturating_mul(u64::from(sh))
        .saturating_mul(3)
        / 2;
    let dst_yuv = u64::from(ow)
        .saturating_mul(u64::from(oh))
        .saturating_mul(3)
        / 2;
    // 4 source-sized frames (decode + 2 deinterlace + temporal ref) +
    // 4 output-sized frames (rescale + grain + encoder ref DPB) + 1 MiB scratch.
    src_yuv
        .saturating_mul(4)
        .saturating_add(dst_yuv.saturating_mul(4))
        .saturating_add(1 << 20)
}

/// Monotonic sequence counter for per-job R16 residency keys so concurrent
/// `apply`/`preview` calls never overwrite or unload each other's reservation.
static RESIDENCY_JOB_SEQ: AtomicU64 = AtomicU64::new(1);

/// RAII residency guard registering the bounded streaming working set in the
/// R16 memory ledger (`load_shared` -> `unload_shared` on Drop).
struct ResidencyGuard {
    module_name: Option<String>,
}

impl ResidencyGuard {
    fn acquire(name: &'static str, bytes: u64, topology: &ComputeTopology) -> R<Self> {
        if topology.memory.policy == MemoryPolicy::Yolo {
            return Ok(Self { module_name: None });
        }
        if !topology.memory.allows(bytes) {
            return Err(format!(
                "R16 memory budget ceiling ({} bytes in {:?} mode) cannot fit the streaming restoration working set ({bytes} bytes); raise the memory ceiling, switch to Performance or YOLO mode, or lower target_height",
                topology.memory.resident_ceiling_bytes, topology.memory.policy
            ));
        }
        let seq = RESIDENCY_JOB_SEQ.fetch_add(1, Ordering::Relaxed);
        let key = format!("{name}#{seq}");
        match crate::memory_budget::load_shared(&key, bytes, 0) {
            Ok(_) => Ok(Self {
                module_name: Some(key),
            }),
            Err(fail) => Err(format!(
                "R16 memory budget refused loading {name} ({bytes} bytes against {} byte ceiling)",
                fail.ceiling
            )),
        }
    }
}

impl Drop for ResidencyGuard {
    fn drop(&mut self) {
        if let Some(name) = self.module_name.take() {
            let _ = crate::memory_budget::unload_shared(&name);
        }
    }
}

fn build_grain_settings(recipe: &Recipe) -> Option<crate::grain_dither::Settings> {
    if !recipe.grain_preserved {
        return None;
    }
    let mut settings = crate::grain_dither::Settings::default();
    settings.grain.amplitude = 1.25;
    Some(settings)
}

/// One decoded streaming picture frame carrying YUV420p planes and optional
/// per-frame field-order/interlacing metadata from the bitstream.
struct StreamFrame {
    y: Vec<u8>,
    cb: Vec<u8>,
    cr: Vec<u8>,
    width: usize,
    height: usize,
    top_field_first: bool,
    progressive_frame: bool,
}

/// Auxiliary non-video media tracks extracted from the source container so
/// multi-track audio, subtitles, and chapters are preserved end-to-end.
struct SourceAuxiliary {
    fps: (u32, u32),
    total_frames: Option<u64>,
    audio: Vec<Soundtrack>,
    subtitles: Vec<PassthroughSubtitleConfig>,
    chapters: Vec<MarkerSpan>,
    container_interlaced: bool,
    container_top_first: bool,
}

fn open_safe_source_file(fields: &Value, name: &str) -> R<(PathBuf, File)> {
    let path = required_path(fields, name)?;
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm"
            )
        ),
        target_os = "macos"
    ))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
        opts.custom_flags(0o400000);
        #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
        opts.custom_flags(0o100000);
        #[cfg(target_os = "macos")]
        opts.custom_flags(0x0100);
    }
    let file = opts
        .open(&path)
        .map_err(|e| format!("Cannot open {name} {}: {e}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("Cannot inspect {name} {}: {e}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!("The {name} {} is not a file", path.display()));
    }
    Ok((path, file))
}

fn open_exclusive_new_file(path: &Path) -> R<File> {
    validate_new_output_path(path)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    reject_symlink_ancestors(path, "output")?;
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create_new(true);
    #[cfg(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm"
            )
        ),
        target_os = "macos"
    ))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
        opts.custom_flags(0o400000);
        #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
        opts.custom_flags(0o100000);
        #[cfg(target_os = "macos")]
        opts.custom_flags(0x0100);
    }
    opts.open(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::AlreadyExists => format!(
            "The output {} already exists; refusing to overwrite",
            path.display()
        ),
        _ => format!("{}: {e}", path.display()),
    })
}

fn decode_mp4_audio_tracks(file: &mut File, tracks: &[mp4::Mp4Track]) -> R<Vec<Soundtrack>> {
    let mut sound_tracks: Vec<_> = tracks.iter().filter(|t| &t.handler == b"soun").collect();
    sound_tracks.sort_by_key(|track| {
        let english = track.language.eq_ignore_ascii_case(b"eng");
        let primary_group = track.alternate_group == 1;
        match (english, track.enabled, primary_group) {
            (true, true, true) => 0,
            (true, true, false) => 1,
            (true, false, true) => 2,
            (true, false, false) => 3,
            (false, true, true) => 4,
            (false, true, false) => 5,
            (false, false, true) => 6,
            (false, false, false) => 7,
        }
    });
    let mut audio = Vec::with_capacity(sound_tracks.len());
    for track in sound_tracks {
        let mut sound = if track.is_ac3 {
            let mut bytes = Vec::new();
            for index in 0..track.sizes.len() {
                bytes.extend(mp4::read_sample(file, track, index)?);
            }
            let pcm = crate::media_pipeline::ac3::decode_pcm(&bytes)?;
            let frames = pcm.planes.first().map_or(0, Vec::len);
            let mut samples = Vec::with_capacity(frames * pcm.channels);
            for idx in 0..frames {
                for plane in &pcm.planes {
                    samples.push(f32::from(plane[idx]) / 32768.0);
                }
            }
            Soundtrack::new(pcm.sample_rate, pcm.channels, samples)
        } else if matches!(track.codec.as_str(), ".mp2" | ".mp3") {
            let mut bytes = Vec::new();
            for index in 0..track.sizes.len() {
                bytes.extend(mp4::read_sample(file, track, index)?);
            }
            let pcm = crate::media_pipeline::mp2::decode_pcm(&bytes)?;
            Soundtrack::new(pcm.sample_rate, pcm.channels, pcm.samples)
        } else if track.codec == "mp4a" {
            let (rate, channels) =
                crate::media_pipeline::aac_lc::validate_aac_lc_config(track.aac_config())?;
            let mut samples = Vec::with_capacity(track.sizes.len());
            for index in 0..track.sizes.len() {
                samples.push(mp4::read_sample(file, track, index)?);
            }
            let pcm = if rate == 48_000 {
                crate::media_pipeline::aac_lc::decode_audio(&samples, usize::from(channels))?
            } else {
                crate::media_pipeline::aac_lc::decode_audio_with_rate(
                    &samples,
                    usize::from(channels),
                    rate,
                )?
            };
            Soundtrack::new(rate, usize::from(channels), pcm)
        } else {
            return Err(format!(
                "Audio codec {} is not decodable; sound cannot be preserved",
                track.codec
            ));
        };
        sound.language = track.language;
        sound.name = track.name.clone();
        audio.push(sound);
    }
    Ok(audio)
}

fn extract_mp4_subtitles(
    file: &mut File,
    tracks: &[mp4::Mp4Track],
    width: u32,
    height: u32,
) -> R<Vec<PassthroughSubtitleConfig>> {
    let mut out = Vec::new();
    for track in tracks {
        if !track.is_subtitle() {
            continue;
        }
        let scale = u64::from(track.timescale.max(1));
        let mut cursor_ticks = 0u64;
        let mut cues = Vec::new();
        for idx in 0..track.sizes.len() {
            let dur_ticks = u64::from(
                track
                    .sample_durations
                    .get(idx)
                    .copied()
                    .unwrap_or(track.sample_delta.max(1)),
            );
            let data = mp4::read_sample(file, track, idx)?;
            let pts_ms = cursor_ticks.saturating_mul(1000) / scale;
            let duration_ms = (dur_ticks.saturating_mul(1000) / scale).max(1);
            cursor_ticks = cursor_ticks.saturating_add(dur_ticks);
            if !data.is_empty() && data != [0u8, 0u8] {
                cues.push(SubtitleCue {
                    pts_ms,
                    duration_ms,
                    data,
                });
            }
        }
        if !cues.is_empty() {
            out.push(PassthroughSubtitleConfig {
                name: if track.name.trim().is_empty() {
                    format!("Subtitles {}", out.len() + 1)
                } else {
                    track.name.clone()
                },
                language: track.language,
                codec: track.codec.clone(),
                width: track.width.max(width),
                height: track.height.max(height),
                palette_yuv: [0u8; 64],
                enabled: track.enabled,
                cues,
            });
        }
    }
    Ok(out)
}

fn mp4_video_fps(video: &mp4::Mp4Track) -> R<(u32, u32)> {
    if video.timescale == 0 || video.sizes.is_empty() {
        return Ok((25, 1));
    }
    let uniform = video
        .sample_durations
        .iter()
        .all(|duration| *duration == video.sample_delta);
    if uniform && video.sample_delta > 0 {
        return Ok((video.timescale, video.sample_delta));
    }
    let mut numerator = u128::from(video.timescale) * video.sizes.len() as u128;
    let mut denominator = u128::from(video.duration_ticks.max(1));
    let (mut left, mut right) = (numerator, denominator);
    while right != 0 {
        (left, right) = (right, left % right);
    }
    if left > 0 {
        numerator /= left;
        denominator /= left;
    }
    Ok((
        u32::try_from(numerator).unwrap_or(25).max(1),
        u32::try_from(denominator).unwrap_or(1).max(1),
    ))
}

fn mp4_field_flags(video: &mp4::Mp4Track, profile_interlaced: bool) -> (bool, bool) {
    match video.field_order {
        Some((1, _)) => (false, true),
        Some((2, detail)) => {
            let bff = matches!(detail, 6 | 14);
            (true, !bff)
        }
        _ => (profile_interlaced, true),
    }
}

fn rgb24_to_yuv_with_matrix(
    rgb: &[u8],
    width: usize,
    height: usize,
    matrix: u16,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    match matrix {
        1 => rgb24_to_yuv420p_bt709(rgb, width, height),
        9 => rgb24_to_yuv420p_bt2020(rgb, width, height),
        _ => rgb24_to_yuv420p(rgb, width, height),
    }
}

fn yuv_to_rgb24_with_matrix(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
    matrix: u16,
) -> R<Vec<u8>> {
    match matrix {
        1 => yuv420p_bt709_to_rgb24(y, cb, cr, width, height),
        9 => yuv420p_bt2020_to_rgb24(y, cb, cr, width, height),
        _ => yuv420p_to_rgb24(y, cb, cr, width, height),
    }
}

/// Inspect source auxiliary metadata (fps, audio tracks, subtitles, chapters,
/// container field flags) without buffering uncompressed video frames in RAM.
fn read_source_auxiliary(
    source: &Path,
    file: &mut File,
    kind: SourceKind,
    profile: &crate::media_pipeline::profile::Profile,
    topology: &ComputeTopology,
) -> R<SourceAuxiliary> {
    match kind {
        SourceKind::Mp4 => {
            let tracks = mp4::read_tracks(source)?;
            let video = tracks
                .iter()
                .find(|t| t.is_video())
                .ok_or_else(|| format!("The source {} carries no video track", source.display()))?;
            let fps = mp4_video_fps(video)?;
            let (interlaced, top_first) = mp4_field_flags(video, profile.interlaced);
            let audio = decode_mp4_audio_tracks(file, &tracks)?;
            let subtitles = extract_mp4_subtitles(file, &tracks, profile.width, profile.height)?;
            let chapters = mp4::read_chapters(source).unwrap_or_default();
            Ok(SourceAuxiliary {
                fps,
                total_frames: Some(video.sizes.len() as u64),
                audio,
                subtitles,
                chapters,
                container_interlaced: interlaced,
                container_top_first: top_first,
            })
        }
        SourceKind::ProgramStream => {
            let info = source::probe(source)?;
            let mut demux = PsDemuxer::open(source)?.all_audio();
            let mut audio_raw: Vec<(u8, Vec<u8>)> = Vec::new();
            let mut audio_bytes_total = 0u64;
            while let Some(chunk) = demux.next_chunk()? {
                if chunk.kind == EsKind::Audio {
                    let id = chunk.substream_id.unwrap_or(chunk.stream_id);
                    if !matches!(id, 0x80..=0x87 | 0xC0..=0xDF) {
                        continue;
                    }
                    audio_bytes_total = audio_bytes_total.saturating_add(chunk.data.len() as u64);
                    if !topology.memory.allows(audio_bytes_total) {
                        return Err(
                            "R16 memory budget exceeded while buffering MPEG program stream audio"
                                .into(),
                        );
                    }
                    if let Some((_, bytes)) = audio_raw.iter_mut().find(|(t, _)| *t == id) {
                        bytes.extend_from_slice(&chunk.data);
                    } else {
                        audio_raw.push((id, chunk.data));
                    }
                }
            }
            let mut audio = Vec::with_capacity(audio_raw.len());
            for (id, bytes) in audio_raw {
                let (mut track, num) = if (0xC0..=0xDF).contains(&id) {
                    let pcm = crate::media_pipeline::mp2::decode_pcm(&bytes)?;
                    (
                        Soundtrack::new(pcm.sample_rate, pcm.channels, pcm.samples),
                        id - 0xC0 + 1,
                    )
                } else {
                    let pcm = crate::media_pipeline::ac3::decode_pcm(&bytes)?;
                    let frames = pcm.planes.first().map_or(0, Vec::len);
                    let mut samples = Vec::with_capacity(frames * pcm.channels);
                    for idx in 0..frames {
                        for plane in &pcm.planes {
                            samples.push(f32::from(plane[idx]) / 32768.0);
                        }
                    }
                    (
                        Soundtrack::new(pcm.sample_rate, pcm.channels, samples),
                        id - 0x80 + 1,
                    )
                };
                track.name = format!("Sound {num}");
                track.language = crate::footage::dvd_language(source, id).unwrap_or(*b"und");
                audio.push(track);
            }
            audio.sort_by_key(|t| if t.language == *b"eng" { 0 } else { 1 });
            Ok(SourceAuxiliary {
                fps: if info.fps.0 > 0 && info.fps.1 > 0 {
                    info.fps
                } else {
                    (25, 1)
                },
                total_frames: None,
                audio,
                subtitles: Vec::new(),
                chapters: Vec::new(),
                container_interlaced: profile.interlaced,
                container_top_first: true,
            })
        }
        SourceKind::Mpeg2Elementary => {
            let info = source::probe(source)?;
            Ok(SourceAuxiliary {
                fps: if info.fps.0 > 0 && info.fps.1 > 0 {
                    info.fps
                } else {
                    (25, 1)
                },
                total_frames: None,
                audio: Vec::new(),
                subtitles: Vec::new(),
                chapters: Vec::new(),
                container_interlaced: profile.interlaced,
                container_top_first: true,
            })
        }
        SourceKind::Matroska => {
            let chapters = crate::media_pipeline::containers::read_matroska_chapters(source)
                .unwrap_or_default();
            let total_frames =
                crate::media_pipeline::containers::count_matroska_video_frames(source)
                    .ok()
                    .filter(|&n| n > 0);
            let fps = profile
                .frame_rate
                .filter(|(n, d)| *n > 0 && *d > 0)
                .unwrap_or((25, 1));
            Ok(SourceAuxiliary {
                fps,
                total_frames,
                audio: Vec::new(),
                subtitles: Vec::new(),
                chapters,
                container_interlaced: profile.interlaced,
                container_top_first: true,
            })
        }
        _ => {
            let fps = profile
                .frame_rate
                .filter(|(n, d)| *n > 0 && *d > 0)
                .unwrap_or((25, 1));
            Ok(SourceAuxiliary {
                fps,
                total_frames: None,
                audio: Vec::new(),
                subtitles: Vec::new(),
                chapters: Vec::new(),
                container_interlaced: profile.interlaced,
                container_top_first: true,
            })
        }
    }
}

/// Stream decoded YUV420p video frames one-by-one into `on_frame`, never
/// materializing the full clip in RAM for MP4 H.264 or MPEG-2 streams and
/// strictly enforcing `topology.memory.allows(...)` on every format.
fn stream_source_frames(
    source: &Path,
    file: &mut File,
    kind: SourceKind,
    profile: &crate::media_pipeline::profile::Profile,
    color: &ColorimetryPlan,
    topology: &ComputeTopology,
    aux: &mut SourceAuxiliary,
    mut on_frame: impl FnMut(StreamFrame, &SourceAuxiliary) -> R<bool>,
) -> R<u64> {
    match kind {
        SourceKind::Mp4 => {
            let tracks = mp4::read_tracks(source)?;
            let video = tracks
                .iter()
                .find(|t| t.is_video())
                .ok_or_else(|| format!("The source {} carries no video track", source.display()))?;
            let (interlaced, top_first) = mp4_field_flags(video, profile.interlaced);
            let mut decoded = 0u64;
            if matches!(video.codec.as_str(), "avc1" | "avc3") {
                crate::media_pipeline::video_track::stream_ordered_avc_frames(
                    file,
                    video,
                    |_idx, frame| {
                        if frame.width as u32 != profile.width
                            || frame.height as u32 != profile.height
                        {
                            return Err(format!(
                                "The source {} decoded to {}x{} but its header says {}x{}",
                                source.display(),
                                frame.width,
                                frame.height,
                                profile.width,
                                profile.height
                            ));
                        }
                        decoded += 1;
                        on_frame(
                            StreamFrame {
                                y: frame.y,
                                cb: frame.u,
                                cr: frame.v,
                                width: frame.width,
                                height: frame.height,
                                top_field_first: top_first,
                                progressive_frame: !interlaced,
                            },
                            aux,
                        )
                    },
                )?;
                return Ok(decoded);
            }
            if matches!(video.codec.as_str(), "hvc1" | "hev1") {
                let est_bytes = u64::from(profile.width)
                    .saturating_mul(u64::from(profile.height))
                    .saturating_mul(3)
                    .saturating_mul(video.sizes.len().max(1) as u64);
                if !topology.memory.allows(est_bytes) {
                    return Err(format!(
                        "R16 memory budget ceiling ({} bytes) cannot buffer HEVC GOP frames ({est_bytes} bytes); switch to Performance or YOLO mode",
                        topology.memory.resident_ceiling_bytes
                    ));
                }
                let mut samples = Vec::with_capacity(video.sizes.len());
                for idx in 0..video.sizes.len() {
                    samples.push(mp4::read_sample(file, video, idx)?);
                }
                let (w, h, pictures) =
                    crate::legacy_footage::hevc::decode_hvcc_samples(&video.avcc_record, &samples)?;
                for rgb in pictures {
                    let (y, cb, cr) = rgb24_to_yuv_with_matrix(&rgb, w, h, color.src_matrix)?;
                    decoded += 1;
                    if !on_frame(
                        StreamFrame {
                            y,
                            cb,
                            cr,
                            width: w,
                            height: h,
                            top_field_first: top_first,
                            progressive_frame: !interlaced,
                        },
                        aux,
                    )? {
                        break;
                    }
                }
                return Ok(decoded);
            }
            Err(format!("Video codec {} is not decodable", video.codec))
        }
        SourceKind::ProgramStream => {
            let mut demux = PsDemuxer::open(source)?;
            let mut decoder = Mpeg2Reader::new();
            let mut decoded = 0u64;
            let mut stop = false;
            while let Some(chunk) = demux.next_chunk()? {
                if chunk.kind != EsKind::Video {
                    continue;
                }
                decoder.push(&chunk.data);
                for pic in decoder.next_pictures()? {
                    decoded += 1;
                    if !on_frame(
                        StreamFrame {
                            y: pic.y,
                            cb: pic.cb,
                            cr: pic.cr,
                            width: pic.width,
                            height: pic.height,
                            top_field_first: pic.top_field_first,
                            progressive_frame: pic.progressive_frame,
                        },
                        aux,
                    )? {
                        stop = true;
                        break;
                    }
                }
                if stop {
                    break;
                }
            }
            if !stop {
                decoder.finish();
                for pic in decoder.next_pictures()? {
                    decoded += 1;
                    if !on_frame(
                        StreamFrame {
                            y: pic.y,
                            cb: pic.cb,
                            cr: pic.cr,
                            width: pic.width,
                            height: pic.height,
                            top_field_first: pic.top_field_first,
                            progressive_frame: pic.progressive_frame,
                        },
                        aux,
                    )? {
                        break;
                    }
                }
            }
            Ok(decoded)
        }
        SourceKind::Mpeg2Elementary => {
            use std::io::Seek;
            file.seek(std::io::SeekFrom::Start(0))
                .map_err(|e| format!("Cannot rewind source: {e}"))?;
            let mut decoder = Mpeg2Reader::new();
            let mut buf = vec![0u8; 1 << 20];
            let mut decoded = 0u64;
            let mut stop = false;
            loop {
                let n = file
                    .read(&mut buf)
                    .map_err(|e| format!("Cannot read source: {e}"))?;
                if n == 0 {
                    break;
                }
                decoder.push(&buf[..n]);
                for pic in decoder.next_pictures()? {
                    decoded += 1;
                    if !on_frame(
                        StreamFrame {
                            y: pic.y,
                            cb: pic.cb,
                            cr: pic.cr,
                            width: pic.width,
                            height: pic.height,
                            top_field_first: pic.top_field_first,
                            progressive_frame: pic.progressive_frame,
                        },
                        aux,
                    )? {
                        stop = true;
                        break;
                    }
                }
                if stop {
                    break;
                }
            }
            if !stop {
                decoder.finish();
                for pic in decoder.next_pictures()? {
                    decoded += 1;
                    if !on_frame(
                        StreamFrame {
                            y: pic.y,
                            cb: pic.cb,
                            cr: pic.cr,
                            width: pic.width,
                            height: pic.height,
                            top_field_first: pic.top_field_first,
                            progressive_frame: pic.progressive_frame,
                        },
                        aux,
                    )? {
                        break;
                    }
                }
            }
            Ok(decoded)
        }
        _ => {
            // Other container formats (Matroska/AVI/TS/ASF/Legacy): verify estimated
            // uncompressed clip size fits the active R16 MemoryBudget before reading,
            // then stream frames out via `.into_iter()` releasing each frame immediately.
            let file_bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
            let est_frames = aux.total_frames.unwrap_or_else(|| {
                let dur = profile.duration.unwrap_or(1.0).max(0.1);
                let fps_f = f64::from(aux.fps.0.max(1)) / f64::from(aux.fps.1.max(1));
                (dur * fps_f).ceil() as u64
            });
            let est_rgb_bytes = u64::from(profile.width)
                .saturating_mul(u64::from(profile.height))
                .saturating_mul(3)
                .saturating_mul(est_frames.max(1))
                .max(file_bytes);
            if !topology.memory.allows(est_rgb_bytes) {
                return Err(format!(
                    "R16 memory budget ceiling ({} bytes in {:?} mode) cannot materialize legacy container {} (estimated {est_rgb_bytes} bytes); switch to Performance or YOLO mode or remux to MP4/MPEG-2 for constant-memory streaming",
                    topology.memory.resident_ceiling_bytes,
                    topology.memory.policy,
                    source.display()
                ));
            }
            let clip = crate::footage::read(source)
                .map_err(|e| format!("Cannot read the source {}: {e}", source.display()))?;
            if clip.fps.0 > 0 && clip.fps.1 > 0 {
                aux.fps = clip.fps;
            }
            aux.audio = clip.audio;
            aux.total_frames = Some(clip.frames.len() as u64);
            let w = clip.width;
            let h = clip.height;
            let mut decoded = 0u64;
            for rgb in clip.frames {
                let (y, cb, cr) = rgb24_to_yuv_with_matrix(&rgb, w, h, color.src_matrix)?;
                decoded += 1;
                if !on_frame(
                    StreamFrame {
                        y,
                        cb,
                        cr,
                        width: w,
                        height: h,
                        top_field_first: aux.container_top_first,
                        progressive_frame: !aux.container_interlaced,
                    },
                    aux,
                )? {
                    break;
                }
            }
            Ok(decoded)
        }
    }
}

/// The `apply` action: bounded streaming decode -> field-order-aware deinterlace
/// -> clean/detail/grain/rescale -> direct YUV420p multi-container encode with
/// BT.601/BT.709/BT.2020 colorimetry, multi-track audio/subtitles/chapters,
/// R16 memory budget enforcement, R4/R20 default accelerators, and byte audit.
fn apply_operation(fields: &Value, registry: &Registry) -> R<Value> {
    apply_operation_with_control(fields, registry, None, None)
}

/// Cancelable, progress-reporting entry point for `restore_presets` apply.
pub fn apply_operation_with_control(
    fields: &Value,
    registry: &Registry,
    cancel: Option<&AtomicBool>,
    mut progress: Option<&mut dyn FnMut(ApplyProgress)>,
) -> R<Value> {
    let (source, mut source_file) = open_safe_source_file(fields, "source")?;
    let output = output_path(fields)?;
    let (preset, requested) = resolve_owned_preset_and_target(fields)?;
    let field_override = parse_field_order_field(fields)?;
    let profile = source_profile(&source)?;
    let built = plan_owned(&preset, (profile.width, profile.height), requested)?;
    let (container, output) = resolve_container_and_output(fields, &output)?;
    let color = ColorimetryPlan::resolve(&profile, built.oh);

    // R4/R20 compute topology + R16 memory budget enforcement & on-demand residency.
    let topology = active_restore_topology();
    let working_set_bytes =
        streaming_working_set_bytes(profile.width, profile.height, built.ow, built.oh);
    let _residency_guard =
        ResidencyGuard::acquire("restore_presets.apply", working_set_bytes, &topology)?;

    let ai_refine = resolve_ai_flag(fields)?;
    let refinement = refine_owned(&preset, ai_refine, registry);
    let recipe = &refinement.recipe;
    let cleanup = recipe.to_cleanup();
    let resampler = pipeline_resampler(recipe.resampler);
    let grain_settings = build_grain_settings(recipe);
    let detail_enabled = recipe.sharpen > 0.0 && built.oh > profile.height;

    let kind = source::detect(&source)
        .map_err(|e| format!("Cannot read the source {}: {e}", source.display()))?;
    let mut aux = read_source_auxiliary(&source, &mut source_file, kind, &profile, &topology)?;

    // Determine effective deinterlacing mode and output frame rate.
    let bob_2x = recipe.field_policy == FieldPolicy::Bob
        && match field_override {
            FieldOrderOverride::Progressive => false,
            FieldOrderOverride::TopFirst | FieldOrderOverride::BottomFirst => true,
            FieldOrderOverride::Auto => aux.container_interlaced,
        };
    let mut deinterlacer = effective_deinterlacer(recipe.field_policy, field_override, bob_2x);
    let output_fps = if bob_2x {
        (aux.fps.0.saturating_mul(2), aux.fps.1)
    } else {
        aux.fps
    };
    let kbps = crate::restoration::Quality::default().kbps(built.oh, false);

    // For legacy containers whose audio is discovered during `footage::read`,
    // `aux.audio` is populated during streaming; for MP4/MPEG-2 it is already known.
    let mut deferred_audio = matches!(
        kind,
        SourceKind::Matroska
            | SourceKind::TransportStream
            | SourceKind::Avi
            | SourceKind::Asf
            | SourceKind::Legacy(_)
    );
    if !aux.audio.is_empty() {
        deferred_audio = false;
    }

    let mut sink: Option<ContainerMediaSink> = None;
    let create_sink = |aux_ref: &SourceAuxiliary, fps_out: (u32, u32)| -> R<ContainerMediaSink> {
        let primary_audio = aux_ref.audio.first().map(|t| (t.sample_rate, t.channels));
        let mut options = ContainerEncodeOptions::basic_default(
            container,
            built.ow as usize,
            built.oh as usize,
            fps_out,
            kbps,
            primary_audio,
        );
        options.write_colr_nclx = true;
        options.color_primaries = color.dst_primaries;
        options.transfer_characteristics = color.dst_transfer;
        options.matrix_coefficients = color.dst_matrix;
        options.full_range = color.dst_full_range;
        if let Some(first) = aux_ref.audio.first() {
            if !first.name.trim().is_empty() {
                options.primary_audio_name = first.name.clone();
            }
            if first.language.iter().all(u8::is_ascii_lowercase) {
                options.primary_audio_language = first.language;
            }
        }
        for track in aux_ref.audio.iter().skip(1) {
            options.extra_audio_tracks.push(ExtraAudioTrackConfig {
                name: track.name.clone(),
                language: track.language,
                sample_rate: track.sample_rate,
                channels: track.channels,
                source: crate::container_recording::AudioTrackSource::MixBus("source".into()),
            });
        }
        options.chapters = aux_ref.chapters.clone();
        options.subtitles = aux_ref.subtitles.clone();
        ContainerMediaSink::create(&output, options)
    };

    if !deferred_audio {
        sink = Some(create_sink(&aux, output_fps)?);
    }

    let mut state = PictureState::new(detail_enabled, grain_settings.clone(), None)
        .with_preserve_source_color(color.preserve_source_matrix);
    let mut pictures_written = 0u64;
    let mut source_pictures = 0u64;
    let mut canceled = false;

    let emit_frame = |sink_ref: &mut ContainerMediaSink,
                      y: &[u8],
                      cb: &[u8],
                      cr: &[u8],
                      w: usize,
                      h: usize,
                      state_ref: &mut PictureState|
     -> R<()> {
        let (ry, rcb, rcr) = prepare(
            y,
            cb,
            cr,
            w,
            h,
            built.ow as usize,
            built.oh as usize,
            None,
            &topology,
            &cleanup,
            resampler,
            state_ref,
        )?;
        sink_ref.push_yuv420p(ry, rcb, rcr)
    };

    let emit_deinterlaced = |sink_ref: &mut ContainerMediaSink,
                             deint: crate::media_pipeline::deinterlace::Deinterlaced,
                             is_bob_stacked: bool,
                             state_ref: &mut PictureState,
                             written: &mut u64|
     -> R<()> {
        if is_bob_stacked && deint.height % 2 == 0 {
            let fh = deint.height / 2;
            let fw = deint.width;
            let y_half = fw * fh;
            let c_half = (fw / 2) * (fh / 2);
            emit_frame(
                sink_ref,
                &deint.y[..y_half],
                &deint.cb[..c_half],
                &deint.cr[..c_half],
                fw,
                fh,
                state_ref,
            )?;
            *written += 1;
            emit_frame(
                sink_ref,
                &deint.y[y_half..],
                &deint.cb[c_half..],
                &deint.cr[c_half..],
                fw,
                fh,
                state_ref,
            )?;
            *written += 1;
            Ok(())
        } else if bob_2x {
            // Progressive picture inside a 2x-fps bob stream: emit twice to keep
            // 2x CFR cadence locked without bob-stacking or combing a progressive frame.
            emit_frame(
                sink_ref,
                &deint.y,
                &deint.cb,
                &deint.cr,
                deint.width,
                deint.height,
                state_ref,
            )?;
            *written += 1;
            emit_frame(
                sink_ref,
                &deint.y,
                &deint.cb,
                &deint.cr,
                deint.width,
                deint.height,
                state_ref,
            )?;
            *written += 1;
            Ok(())
        } else {
            emit_frame(
                sink_ref,
                &deint.y,
                &deint.cb,
                &deint.cr,
                deint.width,
                deint.height,
                state_ref,
            )?;
            *written += 1;
            Ok(())
        }
    };

    let mut deferred_aux_snapshot: Option<(Vec<Soundtrack>, (u32, u32))> = None;
    let mut last_input_height = profile.height as usize;
    let stream_res = stream_source_frames(
        &source,
        &mut source_file,
        kind,
        &profile,
        &color,
        &topology,
        &mut aux,
        |frame, aux_ref| {
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                canceled = true;
                return Ok(false);
            }
            if sink.is_none() {
                let effective_fps = if bob_2x {
                    (aux_ref.fps.0.saturating_mul(2), aux_ref.fps.1)
                } else {
                    aux_ref.fps
                };
                sink = Some(create_sink(aux_ref, effective_fps)?);
                deferred_aux_snapshot = Some((aux_ref.audio.clone(), effective_fps));
            }
            let sink_ref = sink.as_mut().ok_or("Output writer is not open")?;
            source_pictures += 1;
            last_input_height = frame.height;
            let (is_progressive, top_first) = match field_override {
                FieldOrderOverride::Progressive => (true, true),
                FieldOrderOverride::TopFirst => (false, true),
                FieldOrderOverride::BottomFirst => (false, false),
                FieldOrderOverride::Auto => (frame.progressive_frame, frame.top_field_first),
            };
            match deinterlacer.as_mut() {
                None => {
                    emit_frame(
                        sink_ref,
                        &frame.y,
                        &frame.cb,
                        &frame.cr,
                        frame.width,
                        frame.height,
                        &mut state,
                    )?;
                    pictures_written += 1;
                }
                Some(deint) => {
                    if let Some(out_pic) = deint.push_adaptive(
                        frame.y,
                        frame.cb,
                        frame.cr,
                        frame.width,
                        frame.height,
                        top_first,
                        is_progressive,
                    ) {
                        let is_bob_stacked = bob_2x && out_pic.height == last_input_height * 2;
                        emit_deinterlaced(
                            sink_ref,
                            out_pic,
                            is_bob_stacked,
                            &mut state,
                            &mut pictures_written,
                        )?;
                    }
                }
            }
            if let Some(cb) = progress.as_deref_mut() {
                let frac = aux_ref
                    .total_frames
                    .filter(|&t| t > 0)
                    .map_or(0.0, |t| (source_pictures as f32 / t as f32).clamp(0.0, 1.0));
                cb(ApplyProgress {
                    frame: source_pictures,
                    total_frames: aux_ref.total_frames,
                    fraction: frac,
                    stage: "video",
                    working_set_bytes,
                });
            }
            Ok(true)
        },
    );

    if canceled {
        drop(sink);
        let _ = std::fs::remove_file(&output);
        return Err("Restoration canceled".into());
    }
    if let Err(err) = stream_res {
        drop(sink);
        let _ = std::fs::remove_file(&output);
        return Err(err);
    }

    let mut sink = match sink {
        Some(s) => s,
        None => {
            let _ = std::fs::remove_file(&output);
            return Err(format!(
                "The source {} carries no pictures",
                source.display()
            ));
        }
    };

    if let Some(deint) = deinterlacer.as_mut() {
        if let Some(out_pic) = deint.flush() {
            let is_bob_stacked = bob_2x && out_pic.height == last_input_height * 2;
            if let Err(err) = emit_deinterlaced(
                &mut sink,
                out_pic,
                is_bob_stacked,
                &mut state,
                &mut pictures_written,
            ) {
                drop(sink);
                let _ = std::fs::remove_file(&output);
                return Err(err);
            }
        }
    }

    let final_fps = deferred_aux_snapshot
        .as_ref()
        .map_or(output_fps, |(_, f)| *f);
    let extra_carried = sink.extra_audio_tracks_carried();
    let subtitles_carried = sink.subtitles_carried();
    let chapters_carried = sink.chapters_carried();
    let total_audio = aux.audio.len();
    let sound = match aux.audio.first() {
        Some(track) => {
            if let Err(err) = sink.push_audio(&track.samples) {
                drop(sink);
                let _ = std::fs::remove_file(&output);
                return Err(err);
            }
            for (extra_idx, extra_track) in aux.audio.iter().skip(1).enumerate() {
                if extra_idx < extra_carried {
                    if let Err(err) = sink.push_extra_audio(extra_idx, &extra_track.samples) {
                        drop(sink);
                        let _ = std::fs::remove_file(&output);
                        return Err(err);
                    }
                }
            }
            let audio_carried_count = 1 + extra_carried.min(total_audio.saturating_sub(1));
            json!({
                "tracks": total_audio,
                "tracks_carried": audio_carried_count,
                "carried": true,
                "sample_rate": track.sample_rate,
                "channels": track.channels,
                "samples": track.samples.len(),
            })
        }
        None => json!({"tracks": 0, "tracks_carried": 0, "carried": false}),
    };

    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        drop(sink);
        let _ = std::fs::remove_file(&output);
        return Err("Restoration canceled".into());
    }

    let sink_accelerators_enabled = sink.topology().accelerators_enabled;
    if let Err(err) = sink.finish() {
        let _ = std::fs::remove_file(&output);
        return Err(err);
    }

    let final_progress = ApplyProgress {
        frame: source_pictures,
        total_frames: aux.total_frames.or(Some(source_pictures)),
        fraction: 1.0,
        stage: "audit",
        working_set_bytes,
    };
    if let Some(cb) = progress.as_deref_mut() {
        cb(final_progress);
    }

    let receipt = crate::output_audit::audit_file(&output)?;
    let provider = if ai_refine {
        registry
            .select(Capability::Vision)
            .provider_id()
            .map(str::to_owned)
    } else {
        None
    };
    let audio_carried = if total_audio == 0 {
        0
    } else {
        1 + extra_carried.min(total_audio.saturating_sub(1))
    };
    Ok(json!({
        "preset": preset.summary_json(),
        "source": {
            "path": source.display().to_string(),
            "width": profile.width,
            "height": profile.height,
            "codec": profile.video,
            "interlaced": profile.interlaced,
            "pictures": source_pictures,
        },
        "output": {
            "path": output.display().to_string(),
            "container": container.key(),
            "width": built.ow,
            "height": built.oh,
            "pictures": pictures_written,
            "fps": [final_fps.0, final_fps.1],
            "bitrate_kbps": kbps,
        },
        "recipe": describe_recipe(recipe),
        "cleanup": describe_cleanup(&cleanup),
        "sound": sound,
        "tracks": {
            "audio_total": total_audio,
            "audio_carried": audio_carried,
            "subtitles_total": aux.subtitles.len(),
            "subtitles_carried": subtitles_carried,
            "chapters_total": aux.chapters.len(),
            "chapters_carried": chapters_carried,
        },
        "color": color.to_json(),
        "deinterlace": {
            "policy": recipe.field_policy.name(),
            "field_order": field_override.name(),
            "source_interlaced": aux.container_interlaced,
            "bob_2x": bob_2x,
        },
        "engines": {
            "detail": detail_enabled,
            "grain_dither": grain_settings.is_some(),
        },
        "compute": {
            "cpu_cores": topology.cpu_cores,
            "workers": topology.default_workers,
            "accelerators_enabled": topology.accelerators_enabled,
            "sink_accelerators_enabled": sink_accelerators_enabled,
        },
        "memory": {
            "mode": format!("{:?}", topology.memory.policy).to_ascii_lowercase(),
            "streaming": true,
            "working_set_bytes": working_set_bytes,
            "ceiling_bytes": topology.memory.resident_ceiling_bytes,
        },
        "progress": final_progress.to_json(),
        "ai": {
            "asked": ai_refine,
            "provider": provider.map(Value::String).unwrap_or(Value::Null),
            "advised": refinement.advised,
            "applied": refinement
                .applied
                .iter()
                .map(|(name, value)| json!({"name": name, "value": value}))
                .collect::<Vec<_>>(),
            "refused": refinement.refused,
        },
        "audit": {
            "path": receipt.path,
            "bytes": receipt.bytes,
            "container": receipt.container,
            "findings": receipt.findings,
            "clean": receipt.clean,
            "digest": receipt.digest,
        },
    }))
}

/// Before/after single-frame restoration preview with objective picture metrics
/// and optional split-screen PPM image output (left = before, right = after).
fn preview_operation(fields: &Value, registry: &Registry) -> R<Value> {
    let (source, mut source_file) = open_safe_source_file(fields, "source")?;
    let (preset, requested) = resolve_owned_preset_and_target(fields)?;
    let field_override = parse_field_order_field(fields)?;
    let frame_index = optional_u32(fields, "frame_index")?.unwrap_or(0) as u64;
    let profile = source_profile(&source)?;
    let built = plan_owned(&preset, (profile.width, profile.height), requested)?;
    let color = ColorimetryPlan::resolve(&profile, built.oh);
    let topology = active_restore_topology();
    let working_set_bytes =
        streaming_working_set_bytes(profile.width, profile.height, built.ow, built.oh);
    let _residency_guard =
        ResidencyGuard::acquire("restore_presets.preview", working_set_bytes, &topology)?;

    let ai_refine = resolve_ai_flag(fields)?;
    let refinement = refine_owned(&preset, ai_refine, registry);
    let recipe = &refinement.recipe;
    let cleanup = recipe.to_cleanup();
    let resampler = pipeline_resampler(recipe.resampler);
    let grain_settings = build_grain_settings(recipe);
    let detail_enabled = recipe.sharpen > 0.0 && built.oh > profile.height;

    let kind = source::detect(&source)
        .map_err(|e| format!("Cannot read the source {}: {e}", source.display()))?;
    let mut aux = read_source_auxiliary(&source, &mut source_file, kind, &profile, &topology)?;

    let bob_2x = recipe.field_policy == FieldPolicy::Bob
        && match field_override {
            FieldOrderOverride::Progressive => false,
            FieldOrderOverride::TopFirst | FieldOrderOverride::BottomFirst => true,
            FieldOrderOverride::Auto => aux.container_interlaced,
        };
    let deinterlacer = effective_deinterlacer(recipe.field_policy, field_override, bob_2x);
    let need_neighbor = deinterlacer.is_some();

    let mut chosen: Option<StreamFrame> = None;
    let mut next_frame: Option<StreamFrame> = None;
    let mut seen = 0u64;
    stream_source_frames(
        &source,
        &mut source_file,
        kind,
        &profile,
        &color,
        &topology,
        &mut aux,
        |frame, _aux_ref| {
            let idx = seen;
            seen += 1;
            if idx == frame_index {
                chosen = Some(frame);
                return Ok(need_neighbor);
            }
            if need_neighbor && idx == frame_index + 1 {
                next_frame = Some(frame);
                return Ok(false);
            }
            Ok(true)
        },
    )?;
    let frame = chosen.ok_or_else(|| {
        format!("Frame {frame_index} is beyond the source ({seen} frame(s) available)")
    })?;

    // Build baseline scaled "before" reference at output dimensions so before/after
    // metrics and split-screen comparison align pixel-for-pixel.
    let mut baseline_state = PictureState::new(false, None, None)
        .with_preserve_source_color(color.preserve_source_matrix);
    let (before_y, before_cb, before_cr) = prepare(
        &frame.y,
        &frame.cb,
        &frame.cr,
        frame.width,
        frame.height,
        built.ow as usize,
        built.oh as usize,
        None,
        &topology,
        &Cleanup::default(),
        crate::media_pipeline::scale::Resampler::Bicubic,
        &mut baseline_state,
    )?;
    let before_y = before_y.to_vec();
    let before_cb = before_cb.to_vec();
    let before_cr = before_cr.to_vec();

    // Run the exact same deinterlacing decision as `apply_operation()` before
    // restoration cleanup and scaling so preview pixels and metrics truthfully
    // reflect `field_policy` and `field_order`.
    let frame_flags = |f: &StreamFrame| match field_override {
        FieldOrderOverride::Progressive => (true, true),
        FieldOrderOverride::TopFirst => (false, true),
        FieldOrderOverride::BottomFirst => (false, false),
        FieldOrderOverride::Auto => (f.progressive_frame, f.top_field_first),
    };
    let mut deinterlace_applied = false;
    let (after_src_y, after_src_cb, after_src_cr, after_src_w, after_src_h) =
        if let Some(mut deint) = deinterlacer {
            let orig_h = frame.height;
            let (is_prog, top_first) = frame_flags(&frame);
            let _ = deint.push_adaptive(
                frame.y,
                frame.cb,
                frame.cr,
                frame.width,
                frame.height,
                top_first,
                is_prog,
            );
            let deint_out = if let Some(nf) = next_frame {
                let (n_prog, n_top) = frame_flags(&nf);
                deint
                    .push_adaptive(nf.y, nf.cb, nf.cr, nf.width, nf.height, n_top, n_prog)
                    .or_else(|| deint.flush())
            } else {
                deint.flush()
            }
            .ok_or("Deinterlacer yielded no preview picture")?;
            deinterlace_applied = !is_prog;
            if bob_2x && deint_out.height == orig_h * 2 && deint_out.height % 2 == 0 {
                let fh = deint_out.height / 2;
                let fw = deint_out.width;
                let y_half = fw * fh;
                let c_half = (fw / 2) * (fh / 2);
                (
                    deint_out.y[..y_half].to_vec(),
                    deint_out.cb[..c_half].to_vec(),
                    deint_out.cr[..c_half].to_vec(),
                    fw,
                    fh,
                )
            } else {
                (
                    deint_out.y,
                    deint_out.cb,
                    deint_out.cr,
                    deint_out.width,
                    deint_out.height,
                )
            }
        } else {
            (frame.y, frame.cb, frame.cr, frame.width, frame.height)
        };

    let mut restore_state = PictureState::new(detail_enabled, grain_settings.clone(), None)
        .with_preserve_source_color(color.preserve_source_matrix);
    let (after_y, after_cb, after_cr) = prepare(
        &after_src_y,
        &after_src_cb,
        &after_src_cr,
        after_src_w,
        after_src_h,
        built.ow as usize,
        built.oh as usize,
        None,
        &topology,
        &cleanup,
        resampler,
        &mut restore_state,
    )?;

    let ow = built.ow as usize;
    let oh = built.oh as usize;
    let n = (ow * oh).max(1) as f64;
    let before_mean = before_y.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let after_mean = after_y.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mut abs_sum = 0.0f64;
    let mut sq_sum = 0.0f64;
    for (&b, &a) in before_y.iter().zip(after_y.iter()) {
        let d = f64::from(a) - f64::from(b);
        abs_sum += d.abs();
        sq_sum += d * d;
    }
    let luma_mae = abs_sum / n;
    let mse = sq_sum / n;
    let psnr_db = if mse <= 1.0e-12 {
        99.9
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    };

    let mut preview_output = Value::Null;
    if fields.get("output").is_some() {
        let out_path = output_path(fields)?;
        let before_rgb =
            yuv_to_rgb24_with_matrix(&before_y, &before_cb, &before_cr, ow, oh, color.dst_matrix)?;
        let after_rgb =
            yuv_to_rgb24_with_matrix(after_y, after_cb, after_cr, ow, oh, color.dst_matrix)?;
        let split_x = ow / 2;
        let mut split_rgb = vec![0u8; ow * oh * 3];
        for row in 0..oh {
            for col in 0..ow {
                let off = (row * ow + col) * 3;
                if col == split_x || col + 1 == split_x {
                    split_rgb[off] = 240;
                    split_rgb[off + 1] = 240;
                    split_rgb[off + 2] = 240;
                } else if col < split_x {
                    split_rgb[off..off + 3].copy_from_slice(&before_rgb[off..off + 3]);
                } else {
                    split_rgb[off..off + 3].copy_from_slice(&after_rgb[off..off + 3]);
                }
            }
        }
        let mut f = open_exclusive_new_file(&out_path)?;
        let header = format!("P6\n{ow} {oh}\n255\n");
        f.write_all(header.as_bytes())
            .and_then(|_| f.write_all(&split_rgb))
            .and_then(|_| f.sync_data())
            .map_err(|e| {
                let _ = std::fs::remove_file(&out_path);
                format!("Cannot write split preview {}: {e}", out_path.display())
            })?;
        preview_output = json!({
            "path": out_path.display().to_string(),
            "format": "ppm_split_before_after",
            "width": ow,
            "height": oh,
            "bytes": header.len() + split_rgb.len(),
        });
    }

    Ok(json!({
        "action": "preview",
        "preset": preset.summary_json(),
        "frame_index": frame_index,
        "source": {
            "path": source.display().to_string(),
            "width": profile.width,
            "height": profile.height,
            "codec": profile.video,
            "interlaced": profile.interlaced,
        },
        "plan": {"sw": built.sw, "sh": built.sh, "ow": built.ow, "oh": built.oh},
        "metrics": {
            "before_luma_mean": (before_mean * 100.0).round() / 100.0,
            "after_luma_mean": (after_mean * 100.0).round() / 100.0,
            "luma_mae": (luma_mae * 1000.0).round() / 1000.0,
            "psnr_db": (psnr_db * 100.0).round() / 100.0,
        },
        "color": color.to_json(),
        "field_order": field_override.name(),
        "deinterlace": {
            "policy": recipe.field_policy.name(),
            "field_order": field_override.name(),
            "applied": deinterlace_applied,
            "bob_2x": bob_2x,
        },
        "engines": {
            "detail": detail_enabled,
            "grain_dither": grain_settings.is_some(),
        },
        "preview_output": preview_output,
        "recipe": describe_recipe(recipe),
        "cleanup": describe_cleanup(&cleanup),
    }))
}

/// The pipeline kernel a recipe's resampling policy drives. The recipe names
/// its kernels by the feel the restoration wants, and the pipeline carries
/// three kernels with the same characters: the recipe's compact cubic is the
/// pipeline's Catmull-Rom bicubic, its soft bicubic is the pipeline's
/// B-spline, and its three-lobe window is the pipeline's three-lobe Lanczos.
fn pipeline_resampler(policy: Resampler) -> crate::media_pipeline::scale::Resampler {
    match policy {
        Resampler::Cubic => crate::media_pipeline::scale::Resampler::Bicubic,
        Resampler::Bicubic => crate::media_pipeline::scale::Resampler::Spline,
        Resampler::Lanczos3 => crate::media_pipeline::scale::Resampler::Lanczos,
    }
}

/// Resolve the effective deinterlacer for a stream given whether 2x bob frame
/// doubling is active. When `policy == FieldPolicy::Bob` and `bob_2x == false`
/// (e.g. `field_order == Auto` on a progressive or unflagged container), never
/// instantiate `OutputMode::Bob` stacked output: pass progressive frames through
/// untouched in `OutputMode::FrameRate` (or skip entirely for `Progressive`).
fn effective_deinterlacer(
    policy: FieldPolicy,
    field_override: FieldOrderOverride,
    bob_2x: bool,
) -> Option<Deinterlacer> {
    if policy == FieldPolicy::Bob && !bob_2x {
        return match field_override {
            FieldOrderOverride::Progressive => None,
            _ => Some(Deinterlacer::new(Parity::Auto)),
        };
    }
    field_policy_deinterlacer(policy, field_override)
}

/// The deinterlacer a recipe's field policy and field-order override drive.
/// Progressive and Weave keep full-height frames without bob stacking;
/// Adaptive runs field-order-aware BWDIF frame-rate reconstruction with
/// progressive pass-through; Bob runs true 2x field-rate reconstruction.
fn field_policy_deinterlacer(
    policy: FieldPolicy,
    field_override: FieldOrderOverride,
) -> Option<Deinterlacer> {
    if field_override == FieldOrderOverride::Progressive {
        return None;
    }
    let parity = match field_override {
        FieldOrderOverride::TopFirst => Parity::Top,
        FieldOrderOverride::BottomFirst => Parity::Bottom,
        FieldOrderOverride::Auto | FieldOrderOverride::Progressive => Parity::Auto,
    };
    match policy {
        FieldPolicy::Progressive | FieldPolicy::Weave => None,
        FieldPolicy::Adaptive => Some(Deinterlacer::new(parity)),
        FieldPolicy::Bob => Some(Deinterlacer::new(parity).with_output_mode(OutputMode::Bob)),
    }
}

fn requested_container(text: &str) -> R<RecordingContainer> {
    RecordingContainer::parse(text).ok_or_else(|| {
        format!(
            "The output container {text:?} is not one the apply action writes; \
it writes {}",
            containers().join(", ")
        )
    })
}

/// The container the work writes and the name it writes under. The request's
/// container names the work when it gives one; otherwise the output name's
/// extension decides. A name that carries no extension takes the container's
/// extension, and a name whose extension belongs to a different container is
/// refused rather than silently rewritten.
fn resolve_container_and_output(fields: &Value, output: &Path) -> R<(RecordingContainer, PathBuf)> {
    let explicit = match fields.get("container") {
        None => None,
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| "The container field must be a name".to_owned())?
                .trim();
            if text.is_empty() {
                return Err("The container field is empty".into());
            }
            if text.len() > MAX_CONTAINER_LEN {
                return Err(format!(
                    "The container field exceeds {MAX_CONTAINER_LEN} bytes"
                ));
            }
            Some(text)
        }
    };
    let extension_container = output
        .extension()
        .and_then(|extension| extension.to_str())
        .and_then(RecordingContainer::parse);
    let container = match (&explicit, extension_container) {
        (Some(text), _) => requested_container(text)?,
        (None, Some(container)) => container,
        (None, None) => {
            return Err(format!(
                "The output name carries no container the apply action knows; name \
it with one of {}",
                containers().join(", ")
            ))
        }
    };
    if let Some(extension_container) = extension_container {
        if extension_container != container
            && extension_container.extension() != container.extension()
        {
            return Err(format!(
                "The output name says {} but the request asks for {}",
                extension_container.key(),
                container.key()
            ));
        }
    }
    let mut final_output = output.to_path_buf();
    if output.extension().is_none() {
        final_output.set_extension(container.extension());
    }
    if final_output.as_os_str().len() > MAX_PATH_LEN {
        return Err(format!("The output path exceeds {MAX_PATH_LEN} bytes"));
    }
    validate_new_output_path(&final_output)?;
    Ok((container, final_output))
}

/// The preset (built-in or custom) the work runs under and the output height
/// it drives (`target` outranks `target_height`, and `0` keeps the preset default).
fn resolve_owned_preset_and_target(fields: &Value) -> R<(OwnedPreset, Option<u32>)> {
    let default = match fields.get("default_preset") {
        None => None,
        Some(value) => {
            let text = value
                .as_str()
                .ok_or("The default_preset field must be a preset name")?
                .trim();
            if text.len() > MAX_PRESET_ID_LEN {
                return Err(format!(
                    "The default_preset field exceeds {MAX_PRESET_ID_LEN} bytes"
                ));
            }
            Some(text)
        }
    };
    let preset = match preset_id_field(fields)? {
        Some(id) => {
            resolve_any_preset(id)?.ok_or_else(|| format!("The catalog has no preset {id}"))?
        }
        None => {
            let default = default.unwrap_or("");
            if default.is_empty() {
                return Err(
                    "Name the preset with id or preset, or set the default_preset setting".into(),
                );
            }
            resolve_any_preset(default)?
                .ok_or_else(|| format!("The default preset {default} is not in the catalog"))?
        }
    };
    let requested = resolve_requested_height(fields)?;
    Ok((preset, requested))
}

/// The preset identifier named by the request, under `id` or `preset`.
fn preset_id_field(fields: &Value) -> R<Option<&str>> {
    let mut found = None;
    for name in ["id", "preset"] {
        if let Some(value) = fields.get(name) {
            let text = value
                .as_str()
                .ok_or_else(|| format!("The {name} field must be a preset name"))?
                .trim();
            if text.is_empty() {
                return Err(format!("The {name} field is empty"));
            }
            if text.len() > MAX_PRESET_ID_LEN {
                return Err(format!(
                    "The {name} field exceeds {MAX_PRESET_ID_LEN} bytes"
                ));
            }
            if found.is_none() {
                found = Some(text);
            }
        }
    }
    Ok(found)
}

/// Reject empty, oversized, control-character, or `..`-traversing path strings.
fn reject_unsafe_path_syntax(path: &Path, text: &str, name: &str) -> R<()> {
    if text.is_empty() {
        return Err(format!("The {name} field is empty"));
    }
    if text.len() > MAX_PATH_LEN {
        return Err(format!("The {name} field exceeds {MAX_PATH_LEN} bytes"));
    }
    if text.chars().any(char::is_control) {
        return Err(format!(
            "The {name} field must not contain control characters"
        ));
    }
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "The {name} {} must not contain parent directory traversal (..)",
            path.display()
        ));
    }
    Ok(())
}

/// Refuse any existing ancestor directory that is a symbolic link or not a directory.
fn reject_symlink_ancestors(path: &Path, name: &str) -> R<()> {
    if let Some(parent) = path.parent() {
        for ancestor in parent.ancestors() {
            if ancestor.as_os_str().is_empty() {
                break;
            }
            if ancestor.components().count() == 1
                && matches!(ancestor.components().next(), Some(Component::Prefix(_)))
            {
                break;
            }
            match std::fs::symlink_metadata(ancestor) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(format!(
                            "The {name} {} must not traverse a symbolic link ({})",
                            path.display(),
                            ancestor.display()
                        ));
                    }
                    if !meta.file_type().is_dir() {
                        return Err(format!(
                            "The {name} parent {} is not a directory",
                            ancestor.display()
                        ));
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => {
                    return Err(format!(
                        "Cannot inspect {name} ancestor {}: {e}",
                        ancestor.display()
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Validate that an output path does not traverse `..`, does not pass through
/// a symlinked ancestor, is not a symbolic link (even dangling), and does not
/// already exist on disk.
fn validate_new_output_path(path: &Path) -> R<()> {
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "The output {} must not contain parent directory traversal (..)",
            path.display()
        ));
    }
    if path.file_name().is_none() {
        return Err(format!("The output {} must name a file", path.display()));
    }
    reject_symlink_ancestors(path, "output")?;
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(format!(
            "The output {} must not be a symbolic link",
            path.display()
        )),
        Ok(_) => Err(format!(
            "The output {} already exists; refusing to overwrite",
            path.display()
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("Cannot inspect output {}: {e}", path.display())),
    }
}

/// A path field the request must name, and that must be a regular, non-symlink
/// file on disk without `..` traversal or symlinked ancestors.
fn required_path(fields: &Value, name: &str) -> R<PathBuf> {
    let value = fields
        .get(name)
        .ok_or_else(|| format!("Name the {name} to work on"))?;
    let text = value
        .as_str()
        .ok_or_else(|| format!("The {name} field must be a path"))?
        .trim();
    let path = PathBuf::from(text);
    reject_unsafe_path_syntax(&path, text, name)?;
    reject_symlink_ancestors(&path, name)?;
    let meta = std::fs::symlink_metadata(&path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => format!("The {name} {} is not a file", path.display()),
        _ => format!("Cannot inspect {name} {}: {e}", path.display()),
    })?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "The {name} {} must not be a symbolic link",
            path.display()
        ));
    }
    if !meta.file_type().is_file() {
        return Err(format!("The {name} {} is not a file", path.display()));
    }
    Ok(path)
}

/// The output path the request must name. The file itself must not exist yet,
/// must not be a symbolic link, and must not traverse `..` or symlinked
/// parent directories.
fn output_path(fields: &Value) -> R<PathBuf> {
    let value = fields
        .get("output")
        .ok_or("Name the output file with output")?;
    let text = value
        .as_str()
        .ok_or_else(|| "The output field must be a path".to_owned())?
        .trim();
    let path = PathBuf::from(text);
    reject_unsafe_path_syntax(&path, text, "output")?;
    validate_new_output_path(&path)?;
    Ok(path)
}

/// Recover the operation's detailed field diagnostics without opening a
/// source, creating an output or consulting the user's preset catalog.
pub(crate) fn validate_options(fields: &Value) -> R<()> {
    preset_id_field(fields)?;
    optional_u32(fields, "target_height")?;
    optional_u32(fields, "frame_index")?;
    bool_field(fields, "ai_refine")?;
    bool_field(fields, "overwrite")?;
    if let Some(container) = fields["container"]
        .as_str()
        .filter(|s| s.len() <= MAX_CONTAINER_LEN)
    {
        requested_container(container.trim())?;
    }
    Ok(())
}

/// A whole number field the request may name. Zero is reported as it stands,
/// so the caller can read it as "keep the preset height".
fn optional_u32(fields: &Value, name: &str) -> R<Option<u32>> {
    match fields.get(name) {
        None => Ok(None),
        Some(value) => {
            let raw = match value {
                Value::Number(number) => number.as_u64(),
                Value::String(text) => text.trim().parse::<u64>().ok(),
                _ => None,
            };
            match raw {
                Some(raw) if raw <= u64::from(u32::MAX) => Ok(Some(raw as u32)),
                Some(_) => Err(format!("The {name} field does not fit a whole number")),
                None => Err(format!("The {name} field is not a whole number")),
            }
        }
    }
}

/// A true or false field the request may name. A missing field is false.
fn bool_field(fields: &Value, name: &str) -> R<bool> {
    match fields.get(name) {
        None => Ok(false),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(Value::String(text)) => match text.trim() {
            "true" | "1" | "yes" => Ok(true),
            "false" | "0" | "no" => Ok(false),
            _ => Err(format!("The {name} field is not a true or false value")),
        },
        Some(_) => Err(format!("The {name} field must be true or false")),
    }
}

fn parse_preset_u32(x: &Value, name: &str) -> Result<Option<u32>, String> {
    match x.get(name) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{name} must not be null")),
        Some(Value::Number(n)) => {
            if let Some(u) = n.as_u64() {
                let v = u32::try_from(u)
                    .map_err(|_| format!("The {name} exceeds the supported range"))?;
                if v == 0 {
                    return Err(format!("The {name} must be a positive whole number"));
                }
                return Ok(Some(v));
            }
            Err(format!("The {name} must be a positive whole number"))
        }
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err(format!("{name} must not be empty"));
            }
            let v = trimmed
                .parse::<u32>()
                .map_err(|_| format!("The {name} must be a positive whole number"))?;
            if v == 0 {
                return Err(format!("The {name} must be a positive whole number"));
            }
            Ok(Some(v))
        }
        Some(_) => Err(format!("The {name} must be a positive whole number")),
    }
}

/// Validate saved default settings for `restore_presets` at write time.
///
/// Accepts both the action-surface defaults (`default_preset`, `target_height`,
/// `ai_refine`) and the geometry-plan defaults (`preset`, `width`, `height`,
/// `target`, `ask`) while rejecting unknown keys, nonexistent preset ids, and
/// out-of-range values.
pub fn validate_defaults(x: &Value) -> R<()> {
    validate_defaults_inner(x, true)
}

/// Validate already-persisted default settings for `restore_presets` on read.
///
/// Preserves strict schema, syntax, and numeric validation while allowing a
/// previously saved custom preset slug whose `restore-presets.json` entry was
/// externally removed or moved so unrelated commands remain operational.
pub fn validate_persisted_defaults(x: &Value) -> R<()> {
    validate_defaults_inner(x, false)
}

fn validate_defaults_inner(x: &Value, require_preset_exists: bool) -> R<()> {
    let obj = x
        .as_object()
        .ok_or("restore_presets defaults must be a JSON object")?;
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "default_preset"
                | "target_height"
                | "ai_refine"
                | "preset"
                | "width"
                | "height"
                | "target"
                | "ask"
        ) {
            return Err(format!("Unknown restore_presets field {key:?}"));
        }
    }
    if let Some(value) = obj.get("default_preset") {
        let preset = value
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("restore_presets default_preset must be a preset name")?;
        if preset.len() > MAX_PRESET_ID_LEN {
            return Err(format!(
                "The default_preset field exceeds {MAX_PRESET_ID_LEN} bytes"
            ));
        }
        if resolve_any_preset(preset)?.is_none() {
            if require_preset_exists {
                return Err(format!("The default preset {preset} is not in the catalog"));
            }
            validate_preset_slug(preset)?;
        }
    }
    if let Some(value) = obj.get("target_height") {
        let height = value
            .as_u64()
            .ok_or("restore_presets target_height must be a non-negative integer")?;
        if height != 0 && (height < u64::from(MIN_DIM) || height > u64::from(MAX_TARGET_HEIGHT)) {
            return Err(format!(
                "restore_presets target_height must be 0 or between {MIN_DIM} and {MAX_TARGET_HEIGHT}"
            ));
        }
    }
    if let Some(value) = obj.get("ai_refine") {
        if !value.is_boolean() {
            return Err("restore_presets ai_refine must be true or false".into());
        }
    }
    let preset_obj = if let Some(value) = obj.get("preset") {
        if value.is_null() {
            return Err("preset must not be null".into());
        }
        let s = value
            .as_str()
            .ok_or("The preset must be a string identifier")?
            .trim();
        if s.is_empty() {
            return Err("preset must not be empty".into());
        }
        if s.len() > MAX_PRESET_ID_LEN {
            return Err(format!(
                "The preset field exceeds {MAX_PRESET_ID_LEN} bytes"
            ));
        }
        match resolve_any_preset(s)? {
            Some(found) => Some(found),
            None if require_preset_exists => {
                return Err(format!("The catalog has no preset {s}"));
            }
            None => {
                validate_preset_slug(s)?;
                None
            }
        }
    } else {
        None
    };
    let sw = parse_preset_u32(x, "width")?;
    let sh = parse_preset_u32(x, "height")?;
    let target = parse_preset_u32(x, "target")?;
    if sw.is_some() != sh.is_some() {
        return Err("Provide both width and height together".into());
    }
    if target.is_some() && sw.is_none() {
        return Err("target requires width and height".into());
    }
    if let (Some(sw), Some(sh)) = (sw, sh) {
        if let Some(chosen) = preset_obj {
            let _ = plan_owned(&chosen, (sw, sh), target)?;
        } else if obj.get("preset").is_none() {
            let class = match sh {
                0..=576 => SourceClass::Dvd,
                577..=1080 => SourceClass::Hd,
                _ => SourceClass::Uhd,
            };
            let chosen = OwnedPreset::from_builtin(select(class, target)?);
            let _ = plan_owned(&chosen, (sw, sh), target)?;
        }
    }
    if let Some(value) = obj.get("ask") {
        if value.is_null() {
            return Err("ask must not be null".into());
        }
        if !value.is_boolean() {
            return Err("The ask option must be true or false".into());
        }
    }
    Ok(())
}

/// The unified operation entry the command line, the bridge and the operations
/// panel run.
///
/// When `action` is supplied (`list`, `show`, `plan`, `apply`, `status`), it
/// executes the full action surface including real file decoding, container
/// encoding, and byte-level output auditing. When `action` is omitted, it
/// answers the restoration catalog, one preset, or a geometry-validated plan
/// from `preset`, `width`, `height`, `target`, and `ask`.
pub fn operation(x: &Value) -> R<Value> {
    let config = crate::ai_providers::config_path(&crate::queue::home());
    if let Some(action_value) = x.get("action") {
        let action = action_value
            .as_str()
            .ok_or("The restore presets action must be text")?
            .trim();
        return operation_action(action, x, &config);
    }
    validate_defaults(x)?;
    let registry = Registry::read(&config)?;
    let ask = x.get("ask").and_then(|v| v.as_bool()).unwrap_or(false);
    let preset_id = x
        .get("preset")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let sw = parse_preset_u32(x, "width")?;
    let sh = parse_preset_u32(x, "height")?;
    let target = parse_preset_u32(x, "target")?;
    let answer = match (preset_id, sw, sh) {
        (Some(id), Some(sw), Some(sh)) => {
            let preset =
                resolve_any_preset(id)?.ok_or_else(|| format!("The catalog has no preset {id}"))?;
            plan_value_owned(&preset, sw, sh, target, ask, &registry)
        }
        (Some(id), _, _) => {
            let preset =
                resolve_any_preset(id)?.ok_or_else(|| format!("The catalog has no preset {id}"))?;
            json!({
                "preset": preset.describe_json(),
                "labels": {
                    "class": preset.class.label(),
                    "resampler": preset.recipe.resampler.label(),
                    "field_policy": preset.recipe.field_policy.label(),
                },
                "ai": ai_block(&registry),
            })
        }
        (None, Some(sw), Some(sh)) => auto_plan(
            &sw.to_string(),
            &sh.to_string(),
            target.map(|t| t.to_string()).as_deref(),
            None,
            ask,
            &registry,
        ),
        (None, _, _) => list_operation(&registry)?,
    };
    if let Some(err) = answer.get("error").and_then(Value::as_str) {
        return Err(err.to_owned());
    }
    Ok(answer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai_providers::Registry as AiRegistry;
    use std::{
        fs,
        io::{Read, Write},
        net::{Shutdown, TcpListener},
        path::PathBuf,
        thread,
        time::Duration,
    };

    fn preset(id: &str) -> &'static Preset {
        by_id(id).expect("the catalog carries the preset")
    }

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "restore-presets-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn the_catalog_covers_every_material_class() {
        assert_eq!(CATALOG.len(), 7);
        let mut ids: Vec<&str> = Vec::new();
        for class in SourceClass::ALL {
            let held: Vec<&Preset> = CATALOG.iter().filter(|p| p.class == class).collect();
            assert!(
                !held.is_empty(),
                "no preset carries the {} class",
                class.name()
            );
            for entry in held {
                assert!(!entry.id.is_empty());
                assert!(!entry.label.is_empty());
                assert!(!entry.description.is_empty());
                assert!(!ids.contains(&entry.id), "the id {} repeats", entry.id);
                ids.push(entry.id);
            }
        }
        assert_eq!(ids.len(), CATALOG.len());
    }

    #[test]
    fn every_recipe_sits_inside_its_documented_range() {
        for entry in CATALOG.iter() {
            assert!(entry.recipe.within_bounds(), "{}", entry.id);
            assert!(entry.max_height >= entry.source_height, "{}", entry.id);
            assert!(entry.default_height <= entry.max_height, "{}", entry.id);
            assert_eq!(
                entry.recipe.grain_preserved,
                entry.id == "film-grain",
                "{}",
                entry.id
            );
        }
    }

    fn carries_word(text: &str, word: &str) -> bool {
        let tb = text.as_bytes();
        let wb = word.as_bytes();
        if wb.is_empty() || wb.len() > tb.len() {
            return false;
        }
        let mut i = 0usize;
        while i + wb.len() <= tb.len() {
            if &tb[i..i + wb.len()] == wb {
                let before_ok = i == 0 || !(tb[i - 1].is_ascii_alphanumeric() || tb[i - 1] == b'_');
                let after = i + wb.len();
                let after_ok =
                    after >= tb.len() || !(tb[after].is_ascii_alphanumeric() || tb[after] == b'_');
                if before_ok && after_ok {
                    return true;
                }
            }
            i += 1;
        }
        false
    }

    fn forbidden_tokens() -> Vec<String> {
        let gates = include_str!("../tests/product_quality_checks.rs");
        let start = gates
            .find("const NEUTRAL_FORBIDDEN")
            .expect("the gate carries the forbidden list");
        let open = gates[start..].find("= &[").expect("the list opens") + start;
        let close = gates[open..].find("];").expect("the list closes") + open;
        // "= &[" is four characters; the list contents start behind the bracket.
        let body = &gates[open + 4..close];
        let mut out = Vec::new();
        for item in body.split(',') {
            let item = item.trim();
            if let Some(rest) = item.strip_prefix('"') {
                if let Some(end) = rest.find('"') {
                    out.push(rest[..end].to_ascii_lowercase());
                }
            }
        }
        out
    }

    #[test]
    fn labels_carry_no_model_or_company_name() {
        let forbidden = forbidden_tokens();
        assert!(forbidden.len() >= 20, "the gate list was not found");
        for entry in CATALOG.iter() {
            let texts = [
                entry.id.to_owned(),
                entry.label.to_owned(),
                entry.description.to_owned(),
                entry.class.name().to_owned(),
                entry.class.label().to_owned(),
                entry.recipe.resampler.name().to_owned(),
                entry.recipe.resampler.label().to_owned(),
                entry.recipe.field_policy.name().to_owned(),
                entry.recipe.field_policy.label().to_owned(),
            ];
            for text in &texts {
                let low = text.to_lowercase();
                for token in &forbidden {
                    assert!(
                        !carries_word(&low, token),
                        "the {} label carries {token:?}",
                        entry.id
                    );
                }
            }
        }
    }

    #[test]
    fn the_documented_ranges_are_ordered_and_complete() {
        assert_eq!(RECIPE_BOUNDS.len(), 6);
        for (name, lo, hi) in RECIPE_BOUNDS {
            assert!(lo <= hi, "{name} is inverted");
            assert!(lo >= 0.0, "{name} starts below zero");
        }
        let names: Vec<&str> = RECIPE_BOUNDS.iter().map(|(n, _, _)| *n).collect();
        for key in [
            "block",
            "denoise_luma",
            "denoise_chroma",
            "denoise_temporal",
            "deband",
            "sharpen",
        ] {
            assert!(names.contains(&key), "{key} has no documented range");
        }
        let block = RECIPE_BOUNDS
            .iter()
            .find(|(n, _, _)| *n == "block")
            .unwrap();
        assert_eq!(block.1, 0.0);
        assert_eq!(block.2, 3.0);
    }

    #[test]
    fn selection_follows_the_documented_ladder() {
        assert_eq!(
            select(SourceClass::Dvd, None).unwrap().id,
            "dvd-480-to-1080"
        );
        assert_eq!(
            select(SourceClass::Dvd, Some(1080)).unwrap().id,
            "dvd-480-to-1080"
        );
        assert_eq!(
            select(SourceClass::Dvd, Some(2160)).unwrap().id,
            "dvd-480-to-2160"
        );
        assert!(select(SourceClass::Dvd, Some(3000)).is_err());
        assert_eq!(select(SourceClass::Hd, None).unwrap().id, "hd-1080-to-2160");
        assert_eq!(
            select(SourceClass::Uhd, Some(4320)).unwrap().id,
            "uhd-8k-ready"
        );
        assert_eq!(
            select(SourceClass::Tape, None).unwrap().id,
            "tape-interlaced"
        );
        assert_eq!(select(SourceClass::Film, None).unwrap().id, "film-grain");
        assert_eq!(
            select(SourceClass::Animation, None).unwrap().id,
            "animation"
        );
    }

    #[test]
    fn an_unknown_id_finds_nothing() {
        assert!(by_id("no-such-preset").is_none());
        assert!(by_id("").is_none());
    }

    #[test]
    fn the_ladder_builds_the_documented_plans() {
        assert_eq!(
            plan(preset("dvd-480-to-1080"), (720, 480), None).unwrap(),
            Plan {
                sw: 720,
                sh: 480,
                ow: 1620,
                oh: 1080
            }
        );
        assert_eq!(
            plan(preset("dvd-480-to-2160"), (720, 480), None).unwrap(),
            Plan {
                sw: 720,
                sh: 480,
                ow: 3240,
                oh: 2160
            }
        );
        assert_eq!(
            plan(preset("hd-1080-to-2160"), (1920, 1080), None).unwrap(),
            Plan {
                sw: 1920,
                sh: 1080,
                ow: 3840,
                oh: 2160
            }
        );
        assert_eq!(
            plan(preset("uhd-8k-ready"), (3840, 2160), Some(4320)).unwrap(),
            Plan {
                sw: 3840,
                sh: 2160,
                ow: 7680,
                oh: 4320
            }
        );
        assert_eq!(
            plan(preset("tape-interlaced"), (720, 480), None).unwrap(),
            Plan {
                sw: 720,
                sh: 480,
                ow: 1620,
                oh: 1080
            }
        );
        assert_eq!(
            plan(preset("animation"), (720, 480), None).unwrap(),
            Plan {
                sw: 720,
                sh: 480,
                ow: 1620,
                oh: 1080
            }
        );
        assert_eq!(
            plan(preset("film-grain"), (2048, 858), None).unwrap(),
            Plan {
                sw: 2048,
                sh: 858,
                ow: 2048,
                oh: 858
            }
        );
        // A source wider than 16:9 is fitted inside the requested height's
        // 16:9 envelope, exactly as the pipeline's own target size does.
        assert_eq!(
            plan(preset("film-grain"), (2048, 858), Some(4320)).unwrap(),
            Plan {
                sw: 2048,
                sh: 858,
                ow: 7680,
                oh: 3218
            }
        );
    }

    #[test]
    fn plans_refuse_geometry_the_ladder_cannot_reach() {
        assert!(plan(preset("uhd-8k-ready"), (3840, 2160), Some(5000)).is_err());
        assert!(plan(preset("dvd-480-to-1080"), (1920, 1080), None).is_err());
        assert!(plan(preset("uhd-8k-ready"), (720, 480), None).is_err());
        assert!(plan(preset("hd-1080-to-2160"), (720, 480), None).is_err());
        assert!(plan(preset("film-grain"), (0, 480), None).is_err());
        assert!(plan(preset("film-grain"), (10000, 4000), None).is_err());
        assert!(plan(preset("uhd-8k-ready"), (8000, 5000), None).is_err());
        assert!(plan(preset("dvd-480-to-1080"), (720, 480), Some(480)).is_err());
        assert!(plan(preset("dvd-480-to-2160"), (720, 480), Some(2500)).is_err());
        assert!(plan(preset("dvd-480-to-2160"), (100, 480), None).is_err());
    }

    #[test]
    fn plans_make_odd_geometry_even() {
        assert_eq!(
            plan(preset("film-grain"), (2047, 857), None).unwrap(),
            Plan {
                sw: 2047,
                sh: 857,
                ow: 2046,
                oh: 856
            }
        );
        assert_eq!(
            plan(preset("film-grain"), (2047, 857), Some(1080)).unwrap(),
            Plan {
                sw: 2047,
                sh: 857,
                ow: 1920,
                oh: 804
            }
        );
    }

    #[test]
    fn the_geometry_matches_the_pipeline_own_target_size() {
        let pairs = [
            ((720u32, 480u32), 1080u32),
            ((720, 576), 1080),
            ((1280, 720), 2160),
            ((1920, 1080), 2160),
            ((3840, 2160), 4320),
            ((2048, 858), 4320),
            ((2047, 857), 1080),
        ];
        for (source, height) in pairs {
            let built = plan(preset("film-grain"), source, Some(height)).unwrap();
            let (ow, oh) = crate::media_pipeline::target_size(source, height).unwrap();
            assert_eq!((built.ow, built.oh), (ow, oh), "{source:?} at {height}");
        }
    }

    #[test]
    fn plans_are_deterministic() {
        let first = plan(preset("dvd-480-to-1080"), (720, 480), None).unwrap();
        for _ in 0..8 {
            assert_eq!(
                plan(preset("dvd-480-to-1080"), (720, 480), None).unwrap(),
                first
            );
        }
        let copied = *preset("hd-1080-to-2160");
        assert_eq!(
            plan(&copied, (1920, 1080), None).unwrap(),
            plan(preset("hd-1080-to-2160"), (1920, 1080), None).unwrap()
        );
    }

    #[test]
    fn a_proposal_is_read_and_unknown_keys_ignored() {
        let advice = parse_advice(r#"{"sharpen": 0.2, "block": 2, "noise": 99}"#).unwrap();
        assert_eq!(advice.sharpen, Some(0.2));
        assert_eq!(advice.block, Some(2.0));
        assert_eq!(advice.denoise_luma, None);
        assert_eq!(advice.deband, None);
    }

    #[test]
    fn a_proposal_is_found_inside_prose() {
        let advice = parse_advice("Sure! {\"deband\": 0.01}\nHope that helps.").unwrap();
        assert_eq!(advice.deband, Some(0.01));
    }

    #[test]
    fn a_malformed_answer_is_refused() {
        assert!(parse_advice("not json at all").is_err());
        assert!(parse_advice("[1, 2, 3]").is_err());
        assert!(parse_advice("{\"sharpen\": \"hard\"}").is_err());
        assert!(parse_advice("{broken}").is_err());
        assert!(parse_advice("").is_err());
    }

    #[test]
    fn a_proposal_is_clamped_to_its_documented_range() {
        let mut recipe = preset("dvd-480-to-1080").recipe;
        let advice = Advice {
            block: Some(17.0),
            denoise_luma: Some(50.0),
            denoise_chroma: None,
            denoise_temporal: None,
            deband: Some(-1.0),
            sharpen: Some(99.0),
        };
        let applied = apply_advice(&mut recipe, &advice).unwrap();
        assert_eq!(recipe.block, 3);
        assert_eq!(recipe.denoise_luma, 3.0);
        assert_eq!(recipe.deband, 0.0);
        assert_eq!(recipe.sharpen, 0.5);
        let names: Vec<&str> = applied.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["block", "denoise_luma", "deband", "sharpen"]);
        assert!(recipe.within_bounds());
    }

    #[test]
    fn a_non_finite_proposal_is_refused() {
        let mut recipe = preset("animation").recipe;
        let advice = Advice {
            sharpen: Some(f64::NAN),
            ..Advice::default()
        };
        assert!(apply_advice(&mut recipe, &advice).is_err());
        let advice = Advice {
            deband: Some(f64::INFINITY),
            ..Advice::default()
        };
        assert!(apply_advice(&mut recipe, &advice).is_err());
        // A peer can send an overflowing number; whichever way the JSON
        // reader resolves it, the recipe either never sees it or refuses it.
        if let Ok(advice) = parse_advice("{\"sharpen\": 1e999}") {
            let mut recipe = preset("animation").recipe;
            assert!(apply_advice(&mut recipe, &advice).is_err());
        }
    }

    #[test]
    fn an_empty_proposal_changes_nothing() {
        let mut recipe = preset("film-grain").recipe;
        let applied = apply_advice(&mut recipe, &Advice::default()).unwrap();
        assert!(applied.is_empty());
        assert_eq!(recipe, preset("film-grain").recipe);
    }

    struct FixedAdvisor(Advice);
    struct BrokenAdvisor;
    struct SilentAdvisor;

    impl RestorationAdvisor for FixedAdvisor {
        fn advise(&self, _preset: &Preset) -> R<Option<Advice>> {
            Ok(Some(self.0))
        }
    }
    impl RestorationAdvisor for BrokenAdvisor {
        fn advise(&self, _preset: &Preset) -> R<Option<Advice>> {
            Err("the peer could not be reached".into())
        }
    }
    impl RestorationAdvisor for SilentAdvisor {
        fn advise(&self, _preset: &Preset) -> R<Option<Advice>> {
            Ok(None)
        }
    }

    #[test]
    fn refinement_without_an_advisor_keeps_the_recipe() {
        let entry = preset("tape-interlaced");
        let refinement = refine(entry, None);
        assert_eq!(refinement.recipe, entry.recipe);
        assert!(refinement.applied.is_empty());
        assert!(!refinement.advised);
        assert!(refinement.refused.is_none());
    }

    #[test]
    fn refinement_applies_a_clamped_proposal() {
        let entry = preset("hd-1080-to-2160");
        let advisor = FixedAdvisor(Advice {
            sharpen: Some(99.0),
            ..Advice::default()
        });
        let refinement = refine(entry, Some(&advisor));
        assert!(refinement.advised);
        assert!(refinement.refused.is_none());
        assert_eq!(refinement.recipe.sharpen, 0.5);
        assert_eq!(refinement.applied, vec![("sharpen".to_owned(), 0.5f64)]);
    }

    #[test]
    fn a_refused_proposal_leaves_the_recipe_alone() {
        let entry = preset("animation");
        let advisor = FixedAdvisor(Advice {
            sharpen: Some(f64::NAN),
            ..Advice::default()
        });
        let refinement = refine(entry, Some(&advisor));
        assert!(!refinement.advised);
        assert_eq!(refinement.recipe, entry.recipe);
        assert!(refinement.refused.is_some());
        assert!(refinement.applied.is_empty());
    }

    #[test]
    fn a_broken_peer_is_reported_not_fatal() {
        let entry = preset("dvd-480-to-2160");
        let refinement = refine(entry, Some(&BrokenAdvisor));
        assert!(!refinement.advised);
        assert_eq!(refinement.recipe, entry.recipe);
        assert_eq!(
            refinement.refused.as_deref(),
            Some("the peer could not be reached")
        );
    }

    #[test]
    fn a_silent_peer_is_the_same_as_no_peer() {
        let entry = preset("film-grain");
        let refinement = refine(entry, Some(&SilentAdvisor));
        assert_eq!(refinement.recipe, entry.recipe);
        assert!(!refinement.advised);
        assert!(refinement.refused.is_none());
    }

    #[test]
    fn a_refined_recipe_stays_in_range() {
        let entry = preset("dvd-480-to-1080");
        let advisor = FixedAdvisor(Advice {
            block: Some(1.0e6),
            denoise_luma: Some(1.0e6),
            denoise_chroma: Some(-1.0e6),
            denoise_temporal: Some(1.0e6),
            deband: Some(1.0e6),
            sharpen: Some(1.0e6),
        });
        let refinement = refine(entry, Some(&advisor));
        assert!(refinement.advised);
        assert!(refinement.recipe.within_bounds());
        assert_eq!(refinement.recipe.block, 3);
        assert_eq!(refinement.recipe.sharpen, 0.5);
        assert_eq!(refinement.recipe.denoise_chroma, 0.0);
    }

    #[test]
    fn the_peer_advisor_is_silent_without_peers() {
        let entry = preset("film-grain");
        let empty = AiRegistry::empty();
        let advisor = PeerAdvisor::new(&empty);
        assert_eq!(advisor.advise(entry).unwrap(), None);

        let off = AiRegistry::parse(
            r#"{"enabled": false, "providers": [{"id": "peer-a", "kind": "chat", "url": "http://127.0.0.1:9", "capabilities": ["vision"]}]}"#,
            Path::new("."),
        )
        .unwrap();
        let advisor = PeerAdvisor::new(&off);
        assert_eq!(advisor.advise(entry).unwrap(), None);

        let blind = AiRegistry::parse(
            r#"{"enabled": true, "providers": [{"id": "peer-a", "kind": "chat", "url": "http://127.0.0.1:9", "capabilities": ["text"]}]}"#,
            Path::new("."),
        )
        .unwrap();
        let advisor = PeerAdvisor::new(&blind);
        assert_eq!(advisor.advise(entry).unwrap(), None);
    }

    /// One local HTTP peer that answers with the given chat reply, and the
    /// port it listens on.
    fn answer_with(reply: String) -> (u16, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
            let mut buf: Vec<u8> = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
                if let Some(head_end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
                    let mut want = 0usize;
                    for line in head.lines() {
                        if let Some((key, value)) = line.split_once(':') {
                            if key.trim().eq_ignore_ascii_case("content-length") {
                                want = value.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    if buf.len() >= head_end + 4 + want {
                        break;
                    }
                }
            }
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
Content-Length: {}\r\nConnection: close\r\n\r\n",
                reply.as_bytes().len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(reply.as_bytes());
            let _ = stream.flush();
            let _ = stream.shutdown(Shutdown::Both);
        });
        (port, handle)
    }

    #[test]
    fn the_peer_advisor_asks_a_configured_peer() {
        let reply =
            json!({"choices": [{"message": {"content": "{\"sharpen\": 0.25}"}}]}).to_string();
        let (port, handle) = answer_with(reply);
        let registry = AiRegistry::parse(
            &format!(
                r#"{{"enabled":true,"providers":[{{"id":"local-peer","kind":"chat","url":"http://127.0.0.1:{port}","capabilities":["vision"]}}]}}"#
            ),
            Path::new("."),
        )
        .unwrap();
        let advisor = PeerAdvisor::new(&registry);
        let advice = advisor.advise(preset("film-grain")).unwrap();
        let advice = advice.expect("the peer answered with a proposal");
        assert_eq!(advice.sharpen, Some(0.25));
        assert_eq!(advice.block, None);
        handle.join().unwrap();

        let (port, handle) = answer_with("all done, my friend".to_owned());
        let registry = AiRegistry::parse(
            &format!(
                r#"{{"enabled":true,"providers":[{{"id":"local-peer","kind":"chat","url":"http://127.0.0.1:{port}","capabilities":["vision"]}}]}}"#
            ),
            Path::new("."),
        )
        .unwrap();
        let advisor = PeerAdvisor::new(&registry);
        assert!(advisor.advise(preset("film-grain")).is_err());
        handle.join().unwrap();
    }

    #[test]
    fn the_report_names_every_preset() {
        let report = report(&AiRegistry::empty());
        let presets = report["presets"].as_array().unwrap();
        assert_eq!(presets.len(), CATALOG.len());
        for (entry, preset) in presets.iter().zip(CATALOG.iter()) {
            assert_eq!(entry["id"], preset.id);
            assert_eq!(entry["label"], preset.label);
            assert_eq!(entry["class"], preset.class.name());
            assert_eq!(entry["recipe"]["resampler"], preset.recipe.resampler.name());
            assert!(entry["bounds"]["sharpen"].is_array());
        }
        assert_eq!(report["ai"]["enabled"], false);
        assert_eq!(report["ai"]["configured"], 0);
        assert_eq!(report["ai"]["vision_ready"], false);
        assert!(report["ai"]["provider"].is_null());
    }

    #[test]
    fn the_report_shows_the_configured_peer_and_hides_the_credential() {
        let registry = AiRegistry::parse(
            r#"{"enabled":true,"providers":[{"id":"peer-a","kind":"chat","url":"http://127.0.0.1:9","key":"secret-value","capabilities":["vision"]}]}"#,
            Path::new("."),
        )
        .unwrap();
        let report = report(&registry);
        assert_eq!(report["ai"]["enabled"], true);
        assert_eq!(report["ai"]["configured"], 1);
        assert_eq!(report["ai"]["vision_ready"], true);
        assert_eq!(report["ai"]["provider"], "peer-a");
        assert!(!report.to_string().contains("secret-value"));
    }

    #[test]
    fn the_cli_answers_the_catalog() {
        let missing = Path::new("/nonexistent/providers.json");
        let args = vec!["disc-library".to_owned(), "--presets".to_owned()];
        let out = cli(&args, missing).expect("the catalog answers");
        let report: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(report["presets"].as_array().unwrap().len(), CATALOG.len());
        assert_eq!(report["ai"]["enabled"], false);

        assert!(cli(&["disc-library".to_owned()], missing).is_none());
        assert!(cli(&["disc-library".to_owned(), "--other".to_owned()], missing).is_none());

        let args = vec![
            "disc-library".to_owned(),
            "--presets".to_owned(),
            "dvd-480-to-1080".to_owned(),
        ];
        let out = cli(&args, missing).unwrap();
        let detail: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(detail["preset"]["id"], "dvd-480-to-1080");
        assert_eq!(detail["ai"]["enabled"], false);

        let args = vec![
            "disc-library".to_owned(),
            "--presets".to_owned(),
            "no-such-preset".to_owned(),
        ];
        let out = cli(&args, missing).unwrap();
        assert!(out.contains("error"));

        let args = vec![
            "disc-library".to_owned(),
            "--presets".to_owned(),
            "dvd-480-to-1080".to_owned(),
            "720".to_owned(),
        ];
        let out = cli(&args, missing).unwrap();
        assert!(out.contains("error"));
    }

    #[test]
    fn the_operation_answers_the_catalog_preset_and_plan() {
        let answer = operation(&json!({})).expect("the catalog answers");
        assert_eq!(answer["presets"].as_array().unwrap().len(), CATALOG.len());
        let answer = operation(&json!({"preset": "dvd-480-to-1080"})).expect("the preset answers");
        assert_eq!(answer["preset"]["id"], "dvd-480-to-1080");
        assert!(operation(&json!({"preset": "no-such-preset"})).is_err());
        let answer = operation(&json!({
            "preset": "dvd-480-to-1080",
            "width": "720",
            "height": "480",
        }))
        .expect("the plan builds");
        assert_eq!(answer["id"], "dvd-480-to-1080");
        assert_eq!(answer["plan"]["sw"], 720);
        assert_eq!(answer["plan"]["sh"], 480);
        assert_eq!(answer["ai"]["asked"], false);
        assert!(answer["recipe"].is_object());
        let answer = operation(&json!({"width": 720, "height": 480})).expect("the plan builds");
        assert_eq!(answer["id"], "dvd-480-to-1080");
        let answer = operation(&json!({
            "preset": "dvd-480-to-1080",
            "width": 720,
            "height": 480,
            "target": 1080,
        }))
        .expect("the plan builds");
        assert_eq!(answer["plan"]["oh"], 1080);
        assert_eq!(answer["plan"]["ow"], 1620);
        assert!(operation(&json!({"width": "wide", "height": 480})).is_err());
        assert!(operation(&json!({"width": -10, "height": 480})).is_err());
        assert!(operation(&json!({"ask": "yes"})).is_err());
    }

    #[test]
    fn the_cli_builds_plans() {
        let missing = Path::new("/nonexistent/providers.json");
        let args = vec![
            "disc-library".to_owned(),
            "--presets".to_owned(),
            "dvd-480-to-1080".to_owned(),
            "720".to_owned(),
            "480".to_owned(),
        ];
        let out = cli(&args, missing).unwrap();
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["id"], "dvd-480-to-1080");
        assert_eq!(value["plan"]["sw"], 720);
        assert_eq!(value["plan"]["sh"], 480);
        assert_eq!(value["plan"]["ow"], 1620);
        assert_eq!(value["plan"]["oh"], 1080);
        assert_eq!(value["cleanup"]["block"], 3);
        assert_eq!(value["ai"]["asked"], false);
        assert!(value["ai"]["provider"].is_null());

        let args = vec![
            "disc-library".to_owned(),
            "--presets".to_owned(),
            "dvd-480-to-1080".to_owned(),
            "720".to_owned(),
            "480".to_owned(),
            "2160".to_owned(),
        ];
        let out = cli(&args, missing).unwrap();
        let value: Value = serde_json::from_str(&out).unwrap();
        assert!(value["error"].as_str().unwrap().contains("tops out"));

        let args = vec![
            "disc-library".to_owned(),
            "--presets".to_owned(),
            "--auto".to_owned(),
            "1920".to_owned(),
            "1080".to_owned(),
        ];
        let out = cli(&args, missing).unwrap();
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["id"], "hd-1080-to-2160");
        assert_eq!(value["plan"]["ow"], 3840);
        assert_eq!(value["plan"]["oh"], 2160);

        let args = vec![
            "disc-library".to_owned(),
            "--presets".to_owned(),
            "--auto".to_owned(),
            "720".to_owned(),
            "480".to_owned(),
        ];
        let out = cli(&args, missing).unwrap();
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["id"], "dvd-480-to-1080");

        let args = vec![
            "disc-library".to_owned(),
            "--presets".to_owned(),
            "--auto".to_owned(),
            "3840".to_owned(),
            "2160".to_owned(),
            "4320".to_owned(),
        ];
        let out = cli(&args, missing).unwrap();
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["id"], "uhd-8k-ready");
        assert_eq!(value["plan"]["ow"], 7680);
        assert_eq!(value["plan"]["oh"], 4320);

        let args = vec![
            "disc-library".to_owned(),
            "--presets".to_owned(),
            "dvd-480-to-1080".to_owned(),
            "wide".to_owned(),
            "480".to_owned(),
        ];
        let out = cli(&args, missing).unwrap();
        assert!(out.contains("not a number"));
    }

    #[test]
    fn the_cli_reports_a_broken_registry() {
        let dir = scratch("cli");
        let path = dir.join("providers.json");
        fs::write(&path, "not json at all").unwrap();
        let args = vec!["disc-library".to_owned(), "--presets".to_owned()];
        let out = cli(&args, &path).unwrap();
        assert!(out.contains("error"));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_recipe_converts_to_the_pipeline_clean_up() {
        let film = preset("film-grain");
        let cleanup = film.recipe.to_cleanup();
        assert_eq!(cleanup.block, 0);
        assert_eq!(cleanup.denoise_luma, 0.35);
        assert_eq!(cleanup.denoise_chroma, 0.5);
        assert_eq!(cleanup.denoise_temporal, 0.5);
        assert_eq!(cleanup.deband, 0.004);
        assert_eq!(cleanup.sharpen, 0.0);
        assert!(!cleanup.is_empty());

        let dvd = preset("dvd-480-to-1080");
        let cleanup = dvd.recipe.to_cleanup();
        assert_eq!(cleanup.block, 3);
        assert_eq!(cleanup.sharpen, 0.10);

        let zero = Recipe::default();
        assert!(zero.within_bounds());
        assert!(zero.to_cleanup().is_empty());
    }

    #[test]
    fn class_and_policy_names_round_trip() {
        for class in SourceClass::ALL {
            assert_eq!(SourceClass::parse(class.name()), Some(class));
            assert_eq!(
                SourceClass::parse(&class.name().to_uppercase()),
                Some(class)
            );
        }
        assert_eq!(SourceClass::parse("nope"), None);
        for policy in [
            FieldPolicy::Progressive,
            FieldPolicy::Adaptive,
            FieldPolicy::Weave,
            FieldPolicy::Bob,
        ] {
            assert_eq!(FieldPolicy::parse(policy.name()), Some(policy));
        }
        assert_eq!(FieldPolicy::parse("nope"), None);
        for resampler in [Resampler::Cubic, Resampler::Bicubic, Resampler::Lanczos3] {
            assert_eq!(Resampler::parse(resampler.name()), Some(resampler));
        }
        assert_eq!(Resampler::parse("nope"), None);
    }

    #[test]
    fn colorimetry_plan_preserves_bt709_and_bt2020_hdr_without_bt601_downgrade() {
        let mut p = crate::media_pipeline::profile::Profile {
            width: 1920,
            height: 1080,
            video: "h264".into(),
            audio: "aac".into(),
            audio_tracks: 1,
            subtitles: 0,
            duration: Some(1.0),
            colour: crate::media_pipeline::profile::Colour {
                primaries: Some("bt709".into()),
                transfer: Some("bt709".into()),
                space: Some("bt709".into()),
                range: Some("tv".into()),
            },
            format: "yuv420p".into(),
            frame_rate: Some((25, 1)),
            pixel_aspect: Some((1, 1)),
            interlaced: false,
        };
        let c709 = ColorimetryPlan::resolve(&p, 2160);
        assert_eq!(
            (c709.dst_primaries, c709.dst_transfer, c709.dst_matrix),
            (1, 1, 1)
        );
        assert!(c709.preserve_source_matrix);
        assert!(!c709.hdr);

        p.width = 3840;
        p.height = 2160;
        p.format = "yuv420p10le".into();
        p.colour = crate::media_pipeline::profile::Colour {
            primaries: Some("bt2020".into()),
            transfer: Some("smpte2084".into()),
            space: Some("bt2020nc".into()),
            range: Some("tv".into()),
        };
        let c2020 = ColorimetryPlan::resolve(&p, 4320);
        assert_eq!(
            (c2020.dst_primaries, c2020.dst_transfer, c2020.dst_matrix),
            (9, 16, 9)
        );
        assert!(c2020.preserve_source_matrix);
        assert!(c2020.hdr);
        assert_eq!(c2020.bit_depth, 10);
    }

    #[test]
    fn field_policy_weave_preserves_full_height_and_cancellation_cleans_output() {
        assert!(field_policy_deinterlacer(FieldPolicy::Weave, FieldOrderOverride::Auto).is_none());
        assert!(
            field_policy_deinterlacer(FieldPolicy::Adaptive, FieldOrderOverride::Auto).is_some()
        );
        assert!(
            field_policy_deinterlacer(FieldPolicy::Adaptive, FieldOrderOverride::Progressive)
                .is_none()
        );
        assert!(
            field_policy_deinterlacer(FieldPolicy::Bob, FieldOrderOverride::TopFirst).is_some()
        );

        let dir = scratch("cancel-apply");
        let source = dir.join("src.mp4");
        let opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Mp4,
            64,
            48,
            (25, 1),
            256,
            None,
        );
        let mut sink = ContainerMediaSink::create(&source, opts).unwrap();
        for _ in 0..5 {
            sink.push_yuv420p(
                &vec![96u8; 64 * 48],
                &vec![128u8; 32 * 24],
                &vec![128u8; 32 * 24],
            )
            .unwrap();
        }
        sink.finish().unwrap();

        let output = dir.join("canceled.mp4");
        let cancel = AtomicBool::new(true);
        let mut ticks = 0usize;
        let mut cb = |_p: ApplyProgress| {
            ticks += 1;
        };
        let err = apply_operation_with_control(
            &json!({
                "id": "film-grain",
                "source": source.to_str().unwrap(),
                "output": output.to_str().unwrap(),
            }),
            &AiRegistry::empty(),
            Some(&cancel),
            Some(&mut cb),
        )
        .unwrap_err();
        assert!(err.contains("canceled"), "{err}");
        assert!(
            !output.exists(),
            "canceled apply must clean up partial output"
        );
        assert_eq!(ticks, 0);

        // Uncanceled run reports progress monotonically and uses accelerators by default.
        let cancel_off = AtomicBool::new(false);
        let out_ok = dir.join("ok.mp4");
        let mut stages = Vec::new();
        let mut cb_ok = |p: ApplyProgress| {
            stages.push((p.stage, p.frame));
        };
        let res = apply_operation_with_control(
            &json!({
                "id": "film-grain",
                "source": source.to_str().unwrap(),
                "output": out_ok.to_str().unwrap(),
            }),
            &AiRegistry::empty(),
            Some(&cancel_off),
            Some(&mut cb_ok),
        )
        .unwrap();
        assert_eq!(res["compute"]["accelerators_enabled"], json!(true));
        assert_eq!(res["memory"]["streaming"], json!(true));
        assert!(stages.iter().any(|(s, _)| *s == "video"));
        assert!(stages.iter().any(|(s, _)| *s == "audit"));
        fs::remove_dir_all(&dir).ok();
    }
}
