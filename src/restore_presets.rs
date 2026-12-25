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
use crate::container_recording::{
    ContainerEncodeOptions, ContainerMediaSink, RecordingContainer,
};
use crate::disc::R;
use crate::media_pipeline::cleanup::Cleanup;
use crate::media_pipeline::color::{rgb24_to_yuv420p, yuv420p_to_rgb24};
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::deinterlace::{Deinterlacer, OutputMode, Parity};
use crate::media_pipeline::types::MemoryPolicy;
use crate::media_pipeline::{PictureState, prepare};
use serde_json::{json, Value};
use std::path::{Component, Path, PathBuf};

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

/// How a preset treats the field structure of its source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FieldPolicy {
    /// The pictures are progressive; nothing is done to the fields.
    #[default]
    Progressive,
    /// The fields are rejoined by an adaptive decision over each line pair.
    Adaptive,
    /// The fields are woven into one frame per source field.
    Weave,
}

impl FieldPolicy {
    pub fn name(self) -> &'static str {
        match self {
            Self::Progressive => "progressive",
            Self::Adaptive => "adaptive",
            Self::Weave => "weave",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Progressive => "Progressive",
            Self::Adaptive => "Adaptive fields",
            Self::Weave => "Woven fields",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Some(match text.trim().to_ascii_lowercase().as_str() {
            "progressive" | "psf" | "off" => Self::Progressive,
            "adaptive" | "auto" => Self::Adaptive,
            "weave" | "bob" => Self::Weave,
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
                    return Some(json!({"error": "Provide a material class after --class"}).to_string());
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
                    return Some(json!({"error": "Provide a resampler after --resampler"}).to_string());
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

/// Run one explicit action of the restore presets operation.
///
/// The action names what the operation does: `list` answers with the whole
/// catalog; `show` answers with one preset and the AI availability beside
/// it; `plan` builds the geometry-validated plan over a real source file or
/// explicit dimensions; `apply` restores the real source file into the
/// requested container and answers with the receipt of the work; `status`
/// answers with the saved defaults the operation runs under and the
/// containers it writes.
///
/// The provider registry at `config` is read for the AI availability block.
/// A missing registry leaves the operation working with the deterministic
/// recipe alone, which stays the authoritative path; a registry that cannot
/// be read is reported, because a broken configuration is a fault the caller
/// should hear about.
pub fn operation_action(action: &str, fields: &Value, config: &Path) -> R<Value> {
    if action.len() > MAX_ACTION_LEN {
        return Err(format!(
            "The action field exceeds {MAX_ACTION_LEN} bytes"
        ));
    }
    match action {
        "list" => Ok(report(&Registry::read(config)?)),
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
        other => Err(format!(
            "Unknown restore presets action {other:?}; the operation answers \
list, show, plan, apply and status"
        )),
    }
}

/// Geometry-only plan for `action: "plan"` when `width`/`height` are passed
/// instead of a `source` file path.
fn geometry_plan_operation(fields: &Value, registry: &Registry) -> R<Value> {
    let sw = parse_preset_u32(fields, "width")?;
    let sh = parse_preset_u32(fields, "height")?;
    let target = parse_preset_u32(fields, "target")?;
    if sw.is_some() != sh.is_some() {
        return Err("Provide both width and height together".into());
    }
    let (Some(sw), Some(sh)) = (sw, sh) else {
        return Err("target requires width and height".into());
    };
    let ask = if fields.get("ask").is_some() {
        let v = &fields["ask"];
        if v.is_null() {
            return Err("ask must not be null".into());
        }
        v.as_bool().ok_or("The ask option must be true or false")?
    } else {
        bool_field(fields, "ai_refine")?
    };
    let answer = match preset_id_field(fields)? {
        Some(id) => {
            let preset = by_id(id).ok_or_else(|| format!("The catalog has no preset {id}"))?;
            plan_value(preset, sw, sh, target, ask, registry)
        }
        None => auto_plan(
            &sw.to_string(),
            &sh.to_string(),
            target.map(|t| t.to_string()).as_deref(),
            None,
            ask,
            registry,
        ),
    };
    if let Some(err) = answer.get("error").and_then(Value::as_str) {
        return Err(err.to_owned());
    }
    Ok(answer)
}

/// The `show` action: one preset in full, with the AI availability beside it.
fn show_operation(fields: &Value, registry: &Registry) -> R<Value> {
    let id = preset_id_field(fields)?.ok_or("Name the preset with id or preset")?;
    let preset = by_id(id).ok_or_else(|| format!("The catalog has no preset {id}"))?;
    let mut answer = describe_preset(preset);
    answer["ai"] = ai_block(registry);
    Ok(answer)
}

/// The `status` action: the saved defaults the operation runs under, the
/// containers it writes and the AI availability beside them.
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
    Ok(json!({
        "operation": "restore_presets",
        "actions": ["list", "show", "plan", "apply", "status"],
        "presets": CATALOG.len(),
        "containers": containers(),
        "defaults": {
            "default_preset": default_preset,
            "default_preset_resolves": !default_preset.is_empty()
                && by_id(&default_preset).is_some(),
            "target_height": target_height,
            "ai_refine": bool_field(fields, "ai_refine")?,
        },
        "ai": ai_block(registry),
    }))
}

/// The `plan` action: the geometry-validated plan of one preset over the
/// real source file, before anything is written.
fn plan_operation(fields: &Value, registry: &Registry) -> R<Value> {
    let source = required_path(fields, "source")?;
    let (preset, requested) = resolve_preset_and_target(fields)?;
    let profile = source_profile(&source)?;
    let built = plan(preset, (profile.width, profile.height), requested)?;
    let mut answer = plan_value(
        preset,
        profile.width,
        profile.height,
        requested,
        bool_field(fields, "ai_refine")?,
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
    Ok(answer)
}

/// The source header of one file: the geometry the plan is validated
/// against, read without decoding a single picture.
fn source_profile(source: &Path) -> R<crate::media_pipeline::profile::Profile> {
    let profile = crate::media_pipeline::profile::profile(source)
        .map_err(|e| format!("Cannot read the source {}: {e}", source.display()))?;
    if profile.width == 0 || profile.height == 0 {
        return Err(format!("The source {} carries no picture", source.display()));
    }
    Ok(profile)
}

/// The `apply` action: the real source is decoded in process, every picture
/// is cleaned, restored and resampled under the recipe, the sound travels
/// with it, and the written file is audited at the byte level.
fn apply_operation(fields: &Value, registry: &Registry) -> R<Value> {
    let source = required_path(fields, "source")?;
    let output = output_path(fields)?;
    let (preset, requested) = resolve_preset_and_target(fields)?;
    let profile = source_profile(&source)?;
    let built = plan(preset, (profile.width, profile.height), requested)?;
    let (container, output) = resolve_container_and_output(fields, &output)?;

    // The recipe the work runs under: the deterministic recipe, plus any
    // clamped proposal a configured peer contributed. The peer is consulted
    // only when the request or the saved setting asks for it, and the
    // deterministic recipe stays the authoritative path.
    let ai_refine = bool_field(fields, "ai_refine")?;
    let refinement = if ai_refine {
        refine(preset, Some(&PeerAdvisor::new(registry)))
    } else {
        refine(preset, None)
    };
    let recipe = &refinement.recipe;
    let cleanup = recipe.to_cleanup();
    let resampler = pipeline_resampler(recipe.resampler);
    let mut deinterlacer = field_policy_deinterlacer(recipe.field_policy);

    // The real source is decoded in process: every picture and every sound
    // track the file carries comes back as samples this operation works
    // with. Nothing outside this process is started.
    let clip = crate::footage::read(&source)
        .map_err(|e| format!("Cannot read the source {}: {e}", source.display()))?;
    if clip.frames.is_empty() {
        return Err(format!("The source {} carries no pictures", source.display()));
    }
    if clip.width as u32 != profile.width || clip.height as u32 != profile.height {
        return Err(format!(
            "The source {} decoded to {}x{} but its header says {}x{}",
            source.display(),
            clip.width,
            clip.height,
            profile.width,
            profile.height
        ));
    }

    // The picture rate comes from the source's own timing; the bitrate comes
    // from the product's quality ladder at the output height, so no number
    // is invented here.
    let fps = if clip.fps.0 > 0 && clip.fps.1 > 0 {
        clip.fps
    } else {
        (25, 1)
    };
    let kbps = crate::restoration::Quality::default().kbps(built.oh, false);
    let audio_format = clip
        .audio
        .first()
        .map(|track| (track.sample_rate, track.channels));
    let options = ContainerEncodeOptions::basic_default(
        container,
        built.ow as usize,
        built.oh as usize,
        fps,
        kbps,
        audio_format,
    );
    let mut sink = ContainerMediaSink::create(&output, options)?;

    let policy = match crate::memory_budget::shared_policy().mode {
        crate::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
        crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
        crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
    };
    let topology = ComputeTopology::discover(policy, false);
    let mut state = PictureState::new(false, None, None);
    let mut pictures = 0u64;
    for frame in &clip.frames {
        let (luma, cb, cr) = rgb24_to_yuv420p(frame, clip.width, clip.height)?;
        let (luma, cb, cr, width, height) = match deinterlacer.as_mut() {
            None => (luma, cb, cr, clip.width, clip.height),
            Some(deinterlacer) => {
                // The decoded frames do not carry the field order, so the
                // deinterlacer is told the top field leads, the common order
                // of the interlaced materials these presets were written for.
                match deinterlacer.push(
                    luma,
                    cb,
                    cr,
                    clip.width,
                    clip.height,
                    true,
                ) {
                    Some(deinterlaced) => (
                        deinterlaced.y,
                        deinterlaced.cb,
                        deinterlaced.cr,
                        deinterlaced.width,
                        deinterlaced.height,
                    ),
                    None => continue,
                }
            }
        };
        let (luma, cb, cr) = prepare(
            &luma,
            &cb,
            &cr,
            width,
            height,
            built.ow as usize,
            built.oh as usize,
            None,
            &topology,
            &cleanup,
            resampler,
            &mut state,
        )?;
        push_picture(&mut sink, &luma, &cb, &cr, built.ow as usize, built.oh as usize)?;
        pictures += 1;
    }
    // The deinterlacer holds the last picture back; flushing releases it, so
    // every picture of the source reaches the writer.
    if let Some(deinterlacer) = deinterlacer.as_mut() {
        if let Some(deinterlaced) = deinterlacer.flush() {
            let (luma, cb, cr) = prepare(
                &deinterlaced.y,
                &deinterlaced.cb,
                &deinterlaced.cr,
                deinterlaced.width,
                deinterlaced.height,
                built.ow as usize,
                built.oh as usize,
                None,
                &topology,
                &cleanup,
                resampler,
                &mut state,
            )?;
            push_picture(
                &mut sink,
                &luma,
                &cb,
                &cr,
                built.ow as usize,
                built.oh as usize,
            )?;
            pictures += 1;
        }
    }

    // The sound the source carries goes into the writer as it was decoded.
    // The writer carries one sound track, so the primary soundtrack - the
    // first one the source ordered - is the one that travels; the answer
    // reports how many the source carried.
    let sound = match clip.audio.first() {
        Some(track) => {
            sink.push_audio(&track.samples)?;
            json!({
                "tracks": clip.audio.len(),
                "carried": true,
                "sample_rate": track.sample_rate,
                "channels": track.channels,
                "samples": track.samples.len(),
            })
        }
        None => json!({"tracks": clip.audio.len(), "carried": false}),
    };
    sink.finish()?;

    // The written file is audited at the byte level: the receipt names the
    // container the auditor finds, its size, its findings and its digest.
    let receipt = crate::output_audit::audit_file(&output)?;
    let provider = if ai_refine {
        registry
            .select(Capability::Vision)
            .provider_id()
            .map(str::to_owned)
    } else {
        None
    };
    Ok(json!({
        "preset": preset_json(preset),
        "source": {
            "path": source.display().to_string(),
            "width": profile.width,
            "height": profile.height,
            "codec": profile.video,
            "interlaced": profile.interlaced,
            "pictures": clip.frames.len(),
        },
        "output": {
            "path": output.display().to_string(),
            "container": container.key(),
            "width": built.ow,
            "height": built.oh,
            "pictures": pictures,
            "fps": [fps.0, fps.1],
            "bitrate_kbps": kbps,
        },
        "recipe": describe_recipe(recipe),
        "cleanup": describe_cleanup(&cleanup),
        "sound": sound,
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

/// One restored picture into the writer. The pipeline works in YUV and the
/// writer takes BGRA, so the picture crosses the two colour spaces exactly
/// as the product's own recording path does.
fn push_picture(
    sink: &mut ContainerMediaSink,
    luma: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
) -> R<()> {
    let rgb = yuv420p_to_rgb24(luma, cb, cr, width, height)?;
    let mut bgra = vec![0u8; width * height * 4];
    for (pixel, triplet) in bgra.chunks_exact_mut(4).zip(rgb.chunks_exact(3)) {
        pixel[0] = triplet[2];
        pixel[1] = triplet[1];
        pixel[2] = triplet[0];
        pixel[3] = 255;
    }
    sink.push_bgra(&bgra)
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

/// The deinterlacer a recipe's field policy drives. The progressive policy
/// needs none; the adaptive policy is the pipeline's adaptive rebuild, which
/// decides line by line; the weave policy keeps every field's lines by
/// stacking the two field pictures, exactly as the recipe documents.
fn field_policy_deinterlacer(policy: FieldPolicy) -> Option<Deinterlacer> {
    match policy {
        FieldPolicy::Progressive => None,
        FieldPolicy::Adaptive => Some(Deinterlacer::new(Parity::Auto)),
        FieldPolicy::Weave => Some(
            Deinterlacer::new(Parity::Top)
                .with_output_mode(OutputMode::Bob),
        ),
    }
}

/// The container the work writes and the name it writes under. The request's
/// container names the work when it gives one; otherwise the output name's
/// extension decides. A name that carries no extension takes the container's
/// extension, and a name whose extension belongs to a different container is
/// refused rather than silently rewritten.
fn resolve_container_and_output(
    fields: &Value,
    output: &Path,
) -> R<(RecordingContainer, PathBuf)> {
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
        (Some(text), _) => RecordingContainer::parse(text).ok_or_else(|| {
            format!(
                "The output container {text:?} is not one the apply action writes; \
it writes {}",
                containers().join(", ")
            )
        })?,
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
        return Err(format!(
            "The output path exceeds {MAX_PATH_LEN} bytes"
        ));
    }
    validate_new_output_path(&final_output)?;
    Ok((container, final_output))
}

/// The preset the work runs under and the output height it drives. The
/// request names the preset with `id` or `preset`; when it names none, the
/// saved default preset names it. The output height is the request's own
/// `target_height`, and zero keeps the preset's documented height.
fn resolve_preset_and_target(fields: &Value) -> R<(&'static Preset, Option<u32>)> {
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
        Some(id) => by_id(id).ok_or_else(|| format!("The catalog has no preset {id}"))?,
        None => {
            let default = default.unwrap_or("");
            if default.is_empty() {
                return Err(
                    "Name the preset with id or preset, or set the default_preset setting"
                        .into(),
                );
            }
            by_id(default)
                .ok_or_else(|| format!("The default preset {default} is not in the catalog"))?
        }
    };
    let requested = match optional_u32(fields, "target_height")? {
        Some(0) | None => None,
        Some(height) => Some(height),
    };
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

/// Validate saved default settings for `restore_presets`.
///
/// Accepts both the action-surface defaults (`default_preset`, `target_height`,
/// `ai_refine`) and the geometry-plan defaults (`preset`, `width`, `height`,
/// `target`, `ask`) while rejecting unknown keys and out-of-range values.
pub fn validate_defaults(x: &Value) -> R<()> {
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
        if by_id(preset).is_none() {
            return Err(format!(
                "The default preset {preset} is not in the catalog"
            ));
        }
    }
    if let Some(value) = obj.get("target_height") {
        let height = value
            .as_u64()
            .ok_or("restore_presets target_height must be a non-negative integer")?;
        if height != 0
            && (height < u64::from(MIN_DIM) || height > u64::from(MAX_TARGET_HEIGHT))
        {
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
        Some(by_id(s).ok_or_else(|| format!("The catalog has no preset {s}"))?)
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
        let chosen = match preset_obj {
            Some(p) => p,
            None => {
                let class = match sh {
                    0..=576 => SourceClass::Dvd,
                    577..=1080 => SourceClass::Hd,
                    _ => SourceClass::Uhd,
                };
                select(class, target)?
            }
        };
        let _ = plan(chosen, (sw, sh), target)?;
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
            let preset = by_id(id).ok_or_else(|| format!("The catalog has no preset {id}"))?;
            plan_value(preset, sw, sh, target, ask, &registry)
        }
        (Some(id), _, _) => {
            let preset = by_id(id).ok_or_else(|| format!("The catalog has no preset {id}"))?;
            preset_report(preset, &registry)
        }
        (None, Some(sw), Some(sh)) => auto_plan(
            &sw.to_string(),
            &sh.to_string(),
            target.map(|t| t.to_string()).as_deref(),
            None,
            ask,
            &registry,
        ),
        (None, _, _) => report(&registry),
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
            assert!(!held.is_empty(), "no preset carries the {} class", class.name());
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
        let gates = include_str!("../tests/release_gates.rs");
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
        for key in ["block", "denoise_luma", "denoise_chroma", "denoise_temporal", "deband", "sharpen"] {
            assert!(names.contains(&key), "{key} has no documented range");
        }
        let block = RECIPE_BOUNDS.iter().find(|(n, _, _)| *n == "block").unwrap();
        assert_eq!(block.1, 0.0);
        assert_eq!(block.2, 3.0);
    }

    #[test]
    fn selection_follows_the_documented_ladder() {
        assert_eq!(select(SourceClass::Dvd, None).unwrap().id, "dvd-480-to-1080");
        assert_eq!(select(SourceClass::Dvd, Some(1080)).unwrap().id, "dvd-480-to-1080");
        assert_eq!(select(SourceClass::Dvd, Some(2160)).unwrap().id, "dvd-480-to-2160");
        assert!(select(SourceClass::Dvd, Some(3000)).is_err());
        assert_eq!(select(SourceClass::Hd, None).unwrap().id, "hd-1080-to-2160");
        assert_eq!(select(SourceClass::Uhd, Some(4320)).unwrap().id, "uhd-8k-ready");
        assert_eq!(select(SourceClass::Tape, None).unwrap().id, "tape-interlaced");
        assert_eq!(select(SourceClass::Film, None).unwrap().id, "film-grain");
        assert_eq!(select(SourceClass::Animation, None).unwrap().id, "animation");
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
            Plan { sw: 720, sh: 480, ow: 1620, oh: 1080 }
        );
        assert_eq!(
            plan(preset("dvd-480-to-2160"), (720, 480), None).unwrap(),
            Plan { sw: 720, sh: 480, ow: 3240, oh: 2160 }
        );
        assert_eq!(
            plan(preset("hd-1080-to-2160"), (1920, 1080), None).unwrap(),
            Plan { sw: 1920, sh: 1080, ow: 3840, oh: 2160 }
        );
        assert_eq!(
            plan(preset("uhd-8k-ready"), (3840, 2160), Some(4320)).unwrap(),
            Plan { sw: 3840, sh: 2160, ow: 7680, oh: 4320 }
        );
        assert_eq!(
            plan(preset("tape-interlaced"), (720, 480), None).unwrap(),
            Plan { sw: 720, sh: 480, ow: 1620, oh: 1080 }
        );
        assert_eq!(
            plan(preset("animation"), (720, 480), None).unwrap(),
            Plan { sw: 720, sh: 480, ow: 1620, oh: 1080 }
        );
        assert_eq!(
            plan(preset("film-grain"), (2048, 858), None).unwrap(),
            Plan { sw: 2048, sh: 858, ow: 2048, oh: 858 }
        );
        // A source wider than 16:9 is fitted inside the requested height's
        // 16:9 envelope, exactly as the pipeline's own target size does.
        assert_eq!(
            plan(preset("film-grain"), (2048, 858), Some(4320)).unwrap(),
            Plan { sw: 2048, sh: 858, ow: 7680, oh: 3218 }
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
            Plan { sw: 2047, sh: 857, ow: 2046, oh: 856 }
        );
        assert_eq!(
            plan(preset("film-grain"), (2047, 857), Some(1080)).unwrap(),
            Plan { sw: 2047, sh: 857, ow: 1920, oh: 804 }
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
            assert_eq!(plan(preset("dvd-480-to-1080"), (720, 480), None).unwrap(), first);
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
        assert_eq!(
            refinement.applied,
            vec![("sharpen".to_owned(), 0.5f64)]
        );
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
        let reply = json!({"choices": [{"message": {"content": "{\"sharpen\": 0.25}"}}]})
            .to_string();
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
            assert_eq!(
                entry["recipe"]["resampler"],
                preset.recipe.resampler.name()
            );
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
            assert_eq!(SourceClass::parse(&class.name().to_uppercase()), Some(class));
        }
        assert_eq!(SourceClass::parse("nope"), None);
        for policy in [FieldPolicy::Progressive, FieldPolicy::Adaptive, FieldPolicy::Weave] {
            assert_eq!(FieldPolicy::parse(policy.name()), Some(policy));
        }
        assert_eq!(FieldPolicy::parse("nope"), None);
        for resampler in [Resampler::Cubic, Resampler::Bicubic, Resampler::Lanczos3] {
            assert_eq!(Resampler::parse(resampler.name()), Some(resampler));
        }
        assert_eq!(Resampler::parse("nope"), None);
    }
}