//! Tile-kernel dispatch for 4K/8K frame upscaling: the owned frame ring,
//! the R16-budgeted dispatch descriptors, the NPU / GPU /
//! Vulkan compute graph bindings and the deterministic CPU reference
//! execution.
//!
//! The frame ring owns every slot buffer. A pipeline stage hands its output
//! to the next stage by moving an owned frame into a slot and passing a slot
//! reference, never by copying pixel data, and every slot is accounted for
//! against the R16 system ceiling when the ring is built. Dispatch
//! descriptors name the kernel, the ring slots and the destination tile one
//! dispatch covers, and each one accounts for the bytes it keeps resident.
//! The bindings lower a compute graph onto each engine's own command
//! vocabulary - vector nodes for the NPU, thread-group passes for
//! GPU, workgroups and descriptor sets for Vulkan - as pure data the
//! platform layer submits. The CPU reference execution is the authority:
//! every output sample is a pure function of its coordinates, work is split
//! into fixed bands assembled in a fixed order, and the result is
//! byte-identical for any worker count.
//!
//! The module starts no external program and holds no unsafe code. Its only
//! dependencies are the product's own memory budget, engine and frame
//! vocabulary.

use std::collections::VecDeque;

use crate::memory_budget::BudgetPolicy;
use crate::net::R;
use crate::npu_scheduler::{Engine, MemoryPool, TileShape};
use disc_os_ffi::accel::{Accelerator as OsAccelerator, Kind as OsKind};

// ---------------------------------------------------------------------------
// Frame geometry, formats, specs, planes and frames
// ---------------------------------------------------------------------------

/// The standard frame geometries the ring carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameGeometry {
    /// 3840 x 2160.
    K4,
    /// 7680 x 4320.
    K8,
}

impl FrameGeometry {
    /// The width in pixels.
    pub fn width(self) -> u32 {
        match self {
            FrameGeometry::K4 => 3840,
            FrameGeometry::K8 => 7680,
        }
    }

    /// The height in pixels.
    pub fn height(self) -> u32 {
        match self {
            FrameGeometry::K4 => 2160,
            FrameGeometry::K8 => 4320,
        }
    }

    /// The neutral label used in reports.
    pub fn label(self) -> &'static str {
        match self {
            FrameGeometry::K4 => "4K",
            FrameGeometry::K8 => "8K",
        }
    }

    /// The frame spec of this geometry in the given format.
    pub fn spec(self, format: FrameFormat) -> R<FrameSpec> {
        FrameSpec::new(format, self.width(), self.height())
    }
}

/// The sample layout a frame carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameFormat {
    /// One luma plane, one 8-bit sample per pixel.
    Gray8,
    /// One plane, three 8-bit samples per pixel, interleaved.
    Rgb24,
    /// One plane, four 8-bit samples per pixel, interleaved.
    Rgba8,
    /// One full-size luma plane and two half-size chroma planes, each
    /// carrying one 8-bit sample per sample position.
    Yuv420,
}

impl FrameFormat {
    /// The neutral label used in reports.
    pub fn label(self) -> &'static str {
        match self {
            FrameFormat::Gray8 => "Gray8",
            FrameFormat::Rgb24 => "RGB24",
            FrameFormat::Rgba8 => "RGBA8",
            FrameFormat::Yuv420 => "YUV420",
        }
    }

    /// The plane layouts one frame of this format carries at the given
    /// geometry. A chroma plane is half the luma width and height on each
    /// axis, rounded up.
    pub fn layouts(self, width: u32, height: u32) -> Vec<PlaneLayout> {
        match self {
            FrameFormat::Gray8 => vec![PlaneLayout {
                width,
                height,
                channels: 1,
            }],
            FrameFormat::Rgb24 => vec![PlaneLayout {
                width,
                height,
                channels: 3,
            }],
            FrameFormat::Rgba8 => vec![PlaneLayout {
                width,
                height,
                channels: 4,
            }],
            FrameFormat::Yuv420 => vec![
                PlaneLayout {
                    width,
                    height,
                    channels: 1,
                },
                PlaneLayout {
                    width: width.div_ceil(2),
                    height: height.div_ceil(2),
                    channels: 1,
                },
                PlaneLayout {
                    width: width.div_ceil(2),
                    height: height.div_ceil(2),
                    channels: 1,
                },
            ],
        }
    }
}

/// One plane's geometry: an extent and a sample count per pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneLayout {
    /// The plane width in samples.
    pub width: u32,
    /// The plane height in samples.
    pub height: u32,
    /// The samples one pixel carries.
    pub channels: usize,
}

impl PlaneLayout {
    /// The sample count of the plane.
    pub fn pixels(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    /// The byte count of the plane: samples times the sample width.
    pub fn bytes(&self) -> u64 {
        self.pixels() * self.channels as u64
    }

    /// The row stride in bytes.
    pub fn stride(&self) -> u64 {
        u64::from(self.width) * self.channels as u64
    }
}

/// A frame geometry and format without its pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameSpec {
    format: FrameFormat,
    width: u32,
    height: u32,
    planes: Vec<PlaneLayout>,
}

impl FrameSpec {
    /// A spec from a format and a geometry. Extents must be positive and
    /// carry no artificial pixel ceiling beyond 64-bit byte accounting.
    pub fn new(format: FrameFormat, width: u32, height: u32) -> R<Self> {
        if width == 0 || height == 0 {
            return Err("a frame needs at least one pixel in both extents".to_string());
        }
        let planes = format.layouts(width, height);
        planes
            .iter()
            .try_fold(0u64, |acc, plane| {
                plane
                    .pixels()
                    .checked_mul(plane.channels as u64)
                    .and_then(|bytes| acc.checked_add(bytes))
            })
            .ok_or_else(|| "frame byte footprint overflows 64 bits".to_string())?;
        Ok(Self {
            format,
            width,
            height,
            planes,
        })
    }

    /// The frame format.
    pub fn format(&self) -> FrameFormat {
        self.format
    }

    /// The luma-plane width.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The luma-plane height.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The plane layouts, luma first.
    pub fn planes(&self) -> &[PlaneLayout] {
        &self.planes
    }

    /// One plane layout, when the index is in range.
    pub fn plane(&self, index: usize) -> Option<&PlaneLayout> {
        self.planes.get(index)
    }

    /// The byte count of a whole frame: every plane's bytes.
    pub fn bytes(&self) -> u64 {
        self.planes.iter().map(PlaneLayout::bytes).sum()
    }

    /// A one-line description of the geometry and format.
    pub fn describe(&self) -> String {
        format!("{} {}x{}", self.format.label(), self.width, self.height)
    }
}

/// One owned plane: its layout and its samples, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Plane {
    layout: PlaneLayout,
    samples: Vec<u8>,
}

impl Plane {
    /// A plane from a layout and its samples. The sample count must match
    /// the layout exactly.
    pub fn new(layout: PlaneLayout, samples: Vec<u8>) -> R<Self> {
        if samples.len() as u64 != layout.bytes() {
            return Err(format!(
                "a {}x{} plane with {} channel(s) carries {} samples, not {}",
                layout.width,
                layout.height,
                layout.channels,
                samples.len(),
                layout.bytes()
            ));
        }
        Ok(Self { layout, samples })
    }

    /// The plane layout.
    pub fn layout(&self) -> PlaneLayout {
        self.layout
    }

    /// The samples, row-major.
    pub fn samples(&self) -> &[u8] {
        &self.samples
    }
}

/// An owned frame: its spec and its planes.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    spec: FrameSpec,
    planes: Vec<Plane>,
}

impl Frame {
    /// A frame from a spec and its planes. The plane count and every plane
    /// layout must match the spec exactly.
    pub fn new(spec: FrameSpec, planes: Vec<Plane>) -> R<Self> {
        if planes.len() != spec.planes().len() {
            return Err(format!(
                "a {} frame carries {} plane(s), not {}",
                spec.format.label(),
                planes.len(),
                spec.planes().len()
            ));
        }
        for (index, plane) in planes.iter().enumerate() {
            if plane.layout != spec.planes()[index] {
                return Err(format!(
                    "plane {index} carries {}x{} but the spec lays it out as {}x{}",
                    plane.layout.width,
                    plane.layout.height,
                    spec.planes()[index].width,
                    spec.planes()[index].height
                ));
            }
        }
        Ok(Self { spec, planes })
    }

    /// An owned frame of zeroed samples at the spec's geometry.
    pub fn blank(spec: FrameSpec) -> Frame {
        let planes = spec
            .planes()
            .iter()
            .map(|layout| Plane {
                layout: *layout,
                samples: vec![0; layout.bytes() as usize],
            })
            .collect();
        Frame { spec, planes }
    }

    /// Fallibly allocate an owned frame of zeroed samples at the spec's
    /// geometry so allocation exhaustion returns an error instead of aborting.
    pub fn try_blank(spec: FrameSpec) -> R<Frame> {
        let mut planes = Vec::with_capacity(spec.planes().len());
        for layout in spec.planes() {
            let len = usize::try_from(layout.bytes()).map_err(|_| {
                format!(
                    "frame allocation failed: {} bytes exceeds host address space",
                    layout.bytes()
                )
            })?;
            let mut samples = Vec::new();
            samples.try_reserve_exact(len).map_err(|_| {
                format!(
                    "frame allocation failed: host could not allocate {} bytes",
                    layout.bytes()
                )
            })?;
            samples.resize(len, 0);
            planes.push(Plane {
                layout: *layout,
                samples,
            });
        }
        Ok(Frame { spec, planes })
    }

    /// A Gray8 frame from its samples.
    pub fn gray8(width: u32, height: u32, samples: Vec<u8>) -> R<Frame> {
        let spec = FrameSpec::new(FrameFormat::Gray8, width, height)?;
        Frame::new(
            spec.clone(),
            vec![Plane::new(spec.planes()[0], samples)?],
        )
    }

    /// An Rgb24 frame from its samples.
    pub fn rgb24(width: u32, height: u32, samples: Vec<u8>) -> R<Frame> {
        let spec = FrameSpec::new(FrameFormat::Rgb24, width, height)?;
        Frame::new(
            spec.clone(),
            vec![Plane::new(spec.planes()[0], samples)?],
        )
    }

    /// An Rgba8 frame from its samples.
    pub fn rgba8(width: u32, height: u32, samples: Vec<u8>) -> R<Frame> {
        let spec = FrameSpec::new(FrameFormat::Rgba8, width, height)?;
        Frame::new(
            spec.clone(),
            vec![Plane::new(spec.planes()[0], samples)?],
        )
    }

    /// A Yuv420 frame from its three plane samples.
    pub fn yuv420(width: u32, height: u32, y: Vec<u8>, u: Vec<u8>, v: Vec<u8>) -> R<Frame> {
        let spec = FrameSpec::new(FrameFormat::Yuv420, width, height)?;
        Frame::new(
            spec.clone(),
            vec![
                Plane::new(spec.planes()[0], y)?,
                Plane::new(spec.planes()[1], u)?,
                Plane::new(spec.planes()[2], v)?,
            ],
        )
    }

    /// The frame spec.
    pub fn spec(&self) -> &FrameSpec {
        &self.spec
    }

    /// The planes, luma first.
    pub fn planes(&self) -> &[Plane] {
        &self.planes
    }

    /// One plane, when the index is in range.
    pub fn plane(&self, index: usize) -> Option<&Plane> {
        self.planes.get(index)
    }

    /// The byte count of the whole frame.
    pub fn bytes(&self) -> u64 {
        self.spec.bytes()
    }
}

// ---------------------------------------------------------------------------
// The owned frame ring
// ---------------------------------------------------------------------------

/// A reference to one ring slot: the slot index and the generation the
/// reference was issued at. A reference whose generation no longer matches
/// the slot's is stale and every operation on it is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotRef {
    /// The slot index.
    pub slot: u32,
    /// The generation the reference was issued at.
    pub generation: u64,
}

/// What a slot currently holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    /// Available to acquire.
    Free,
    /// Acquired, no frame written yet.
    Reserved,
    /// Carrying a frame.
    Live,
}

/// One ring slot: its generation, its state and the frame it carries.
#[derive(Clone, Debug)]
struct RingSlot {
    generation: u64,
    state: SlotState,
    frame: Option<Frame>,
}

/// Why a ring operation failed.
#[derive(Clone, Debug, PartialEq)]
pub enum RingError {
    /// The geometry carries a zero extent.
    ZeroExtent { width: u32, height: u32 },
    /// The geometry exceeds the pipeline's dimension limit.
    Oversized { width: u32, height: u32, limit: u32 },
    /// The ring was built with no slots.
    ZeroDepth,
    /// The slot count times the slot size overflows 64 bits.
    CapacityOverflow,
    /// The geometry or format is invalid.
    InvalidSpec(String),
    /// The whole ring does not fit the R16 ceiling.
    OverBudget { resident: u64, ceiling: u64 },
    /// The slot index is not one of the ring's slots.
    UnknownSlot { index: u32 },
    /// Every slot is in flight.
    Full,
    /// The slot the reference names is not held by anyone.
    NotHeld { held: SlotRef },
    /// The slot the reference names carries no frame.
    NotLive { held: SlotRef },
    /// The reference carries an older generation than the slot.
    Stale { held: SlotRef, current: SlotRef },
    /// The frame does not carry the ring's geometry and format.
    SpecMismatch {
        held: SlotRef,
        expected: String,
        found: String,
    },
}

impl std::fmt::Display for RingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RingError::ZeroExtent { width, height } => {
                write!(f, "a frame needs at least one pixel, got {width}x{height}")
            }
            RingError::Oversized {
                width,
                height,
                limit,
            } => write!(
                f,
                "the {width}x{height} frame exceeds the {limit}-pixel limit"
            ),
            RingError::ZeroDepth => write!(f, "a ring needs at least one slot"),
            RingError::CapacityOverflow => {
                write!(f, "the ring capacity overflows 64 bits")
            }
            RingError::InvalidSpec(reason) => write!(f, "invalid frame spec: {reason}"),
            RingError::OverBudget { resident, ceiling } => write!(
                f,
                "the ring keeps {resident} bytes resident but the ceiling is {ceiling}"
            ),
            RingError::UnknownSlot { index } => write!(f, "slot {index} is not a ring slot"),
            RingError::Full => write!(f, "every ring slot is in flight"),
            RingError::NotHeld { held } => {
                write!(f, "slot {} is not held", held.slot)
            }
            RingError::NotLive { held } => {
                write!(f, "slot {} carries no frame", held.slot)
            }
            RingError::Stale { held, current } => write!(
                f,
                "the reference to slot {} is stale: the slot is at generation {}",
                held.slot, current.generation
            ),
            RingError::SpecMismatch {
                held,
                expected,
                found,
            } => write!(
                f,
                "the frame written to slot {} is {found} but the ring carries {expected}",
                held.slot
            ),
        }
    }
}

impl std::error::Error for RingError {}

/// The ring's R16 accounting at one moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingBudget {
    /// The slot count.
    pub depth: usize,
    /// The slots currently in flight.
    pub in_flight: usize,
    /// The bytes one slot can carry.
    pub per_slot_bytes: u64,
    /// The bytes the ring keeps resident: every slot, live or not.
    pub resident_bytes: u64,
    /// The R16 system ceiling the ring was admitted under.
    pub ceiling: u64,
    /// The ceiling minus the residency.
    pub headroom: u64,
}

/// An owned ring of frame slots. Every slot owns its buffer; a consumer
/// acquires a slot, writes an owned frame into it, and hands the slot
/// reference on. Reads borrow the frame, `take` moves it out, and release
/// returns the slot to the pool for the next holder. Nothing in the ring
/// copies pixel data between stages.
#[derive(Clone, Debug)]
pub struct FrameRing {
    spec: FrameSpec,
    ceiling: u64,
    slots: Vec<RingSlot>,
    free: VecDeque<u32>,
    next_generation: u64,
}

impl FrameRing {
    /// Build a ring of `depth` slots at one geometry and format. The whole
    /// ring must fit the policy's system ceiling: the ring is system
    /// resident, and on a coherent pool the system ceiling is the single
    /// pool ceiling counted once.
    pub fn new(
        policy: &BudgetPolicy,
        format: FrameFormat,
        width: u32,
        height: u32,
        depth: usize,
    ) -> Result<FrameRing, RingError> {
        if width == 0 || height == 0 {
            return Err(RingError::ZeroExtent { width, height });
        }
        if depth == 0 {
            return Err(RingError::ZeroDepth);
        }
        let spec = FrameSpec::new(format, width, height).map_err(RingError::InvalidSpec)?;
        let per_slot = spec.bytes();
        let resident = (depth as u64)
            .checked_mul(per_slot)
            .ok_or(RingError::CapacityOverflow)?;
        let ceiling = policy.system_ceiling();
        if resident > ceiling {
            return Err(RingError::OverBudget { resident, ceiling });
        }
        Ok(FrameRing {
            spec,
            ceiling,
            slots: (0..depth)
                .map(|_| RingSlot {
                    generation: 0,
                    state: SlotState::Free,
                    frame: None,
                })
                .collect(),
            free: (0..depth as u32).collect(),
            next_generation: 0,
        })
    }

    /// The geometry and format every slot carries.
    pub fn spec(&self) -> &FrameSpec {
        &self.spec
    }

    /// The slot count.
    pub fn depth(&self) -> usize {
        self.slots.len()
    }

    /// The slots currently in flight: acquired and not yet released.
    pub fn in_flight(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.state != SlotState::Free)
            .count()
    }

    /// The ring's R16 accounting at this moment.
    pub fn budget(&self) -> RingBudget {
        let per_slot = self.spec.bytes();
        let resident = self.slots.len() as u64 * per_slot;
        RingBudget {
            depth: self.slots.len(),
            in_flight: self.in_flight(),
            per_slot_bytes: per_slot,
            resident_bytes: resident,
            ceiling: self.ceiling,
            headroom: self.ceiling.saturating_sub(resident),
        }
    }

    /// Acquire the next free slot and hand out its reference. Every acquire
    /// bumps the slot's generation, so references issued before the last
    /// release of the slot go stale.
    pub fn acquire(&mut self) -> Result<SlotRef, RingError> {
        let index = self.free.pop_front().ok_or(RingError::Full)?;
        let slot = &mut self.slots[index as usize];
        self.next_generation += 1;
        slot.generation = self.next_generation;
        slot.state = SlotState::Reserved;
        Ok(SlotRef {
            slot: index as u32,
            generation: slot.generation,
        })
    }

    /// Move an owned frame into a held slot. The frame must carry the
    /// ring's geometry and format; the move transfers ownership, it does
    /// not copy.
    pub fn write(&mut self, held: SlotRef, frame: Frame) -> Result<(), RingError> {
        let index = self.resolve(held)?;
        let slot = &mut self.slots[index];
        if slot.state == SlotState::Free {
            return Err(RingError::NotHeld { held });
        }
        if frame.spec != self.spec {
            return Err(RingError::SpecMismatch {
                held,
                expected: self.spec.describe(),
                found: frame.spec.describe(),
            });
        }
        slot.frame = Some(frame);
        slot.state = SlotState::Live;
        Ok(())
    }

    /// Borrow the frame a held slot carries.
    pub fn read(&self, held: SlotRef) -> Result<&Frame, RingError> {
        let index = self.resolve(held)?;
        match &self.slots[index] {
            RingSlot {
                state: SlotState::Live,
                frame: Some(frame),
                ..
            } => Ok(frame),
            RingSlot {
                state: SlotState::Free, ..
            } => Err(RingError::NotHeld { held }),
            _ => Err(RingError::NotLive { held }),
        }
    }

    /// Move the frame out of a held slot. The slot stays with the holder,
    /// ready for a new frame or a release.
    pub fn take(&mut self, held: SlotRef) -> Result<Frame, RingError> {
        let index = self.resolve(held)?;
        let slot = &mut self.slots[index];
        let frame = match slot.state {
            SlotState::Live => slot.frame.take(),
            SlotState::Free => return Err(RingError::NotHeld { held }),
            SlotState::Reserved => return Err(RingError::NotLive { held }),
        };
        let frame = frame.ok_or(RingError::NotLive { held })?;
        slot.state = SlotState::Reserved;
        Ok(frame)
    }

    /// Return a held slot to the pool. Its frame is dropped; the next
    /// acquire of the slot bumps its generation.
    pub fn release(&mut self, held: SlotRef) -> Result<(), RingError> {
        let index = self.resolve(held)?;
        let slot = &mut self.slots[index];
        if slot.state == SlotState::Free {
            return Err(RingError::NotHeld { held });
        }
        slot.frame = None;
        slot.state = SlotState::Free;
        self.free.push_back(index as u32);
        Ok(())
    }

    /// Resolve a reference to a slot index, refusing unknown slots and
    /// stale generations.
    fn resolve(&self, held: SlotRef) -> Result<usize, RingError> {
        let index = usize::try_from(held.slot).map_err(|_| RingError::UnknownSlot {
            index: held.slot,
        })?;
        let slot = self
            .slots
            .get(index)
            .ok_or(RingError::UnknownSlot { index: held.slot })?;
        if slot.generation != held.generation {
            return Err(RingError::Stale {
                held,
                current: SlotRef {
                    slot: held.slot,
                    generation: slot.generation,
                },
            });
        }
        Ok(index)
    }
}

// ---------------------------------------------------------------------------
// Kernel kinds and tap weights
// ---------------------------------------------------------------------------

/// The separable kernel kinds the reference executor and the bindings
/// share. Every kernel is a pure function of its coordinates, so the CPU
/// reference output is the truth every accelerator path must match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelKind {
    /// One tap per axis: the nearest source sample.
    Nearest,
    /// Two taps per axis: linear interpolation.
    Bilinear,
    /// Four taps per axis: the Catmull-Rom cubic.
    Bicubic,
    /// Six taps per axis: the windowed sinc, support three.
    Lanczos3,
}

impl KernelKind {
    /// The neutral label used in reports.
    pub fn label(self) -> &'static str {
        match self {
            KernelKind::Nearest => "Nearest",
            KernelKind::Bilinear => "Bilinear",
            KernelKind::Bicubic => "Bicubic",
            KernelKind::Lanczos3 => "Lanczos3",
        }
    }

    /// The taps one axis carries.
    pub fn taps_per_axis(self) -> u32 {
        match self {
            KernelKind::Nearest => 1,
            KernelKind::Bilinear => 2,
            KernelKind::Bicubic => 4,
            KernelKind::Lanczos3 => 6,
        }
    }

    /// The taps both axes carry together.
    pub fn taps_per_pixel(self) -> u32 {
        let taps = u64::from(self.taps_per_axis());
        (taps * taps) as u32
    }

    /// The support radius in source samples: the halo a tile must carry so
    /// every tap of every covered destination pixel falls inside it.
    pub fn radius(self) -> u32 {
        self.taps_per_axis() / 2
    }
}

/// The weight of one kernel tap at the signed distance from the exact
/// source coordinate. The values are the published kernel shapes: linear,
/// Catmull-Rom and the windowed sinc.
pub fn kernel_weight(kind: KernelKind, d: f64) -> f64 {
    let a = d.abs();
    match kind {
        KernelKind::Nearest => 1.0,
        KernelKind::Bilinear => (1.0 - a).max(0.0),
        KernelKind::Bicubic => {
            if a <= 1.0 {
                1.5 * a * a * a - 2.5 * a * a + 1.0
            } else if a < 2.0 {
                -0.5 * a * a * a + 2.5 * a * a - 4.0 * a + 2.0
            } else {
                0.0
            }
        }
        KernelKind::Lanczos3 => {
            if a >= 3.0 {
                0.0
            } else if a == 0.0 {
                1.0
            } else {
                let p = std::f64::consts::PI * a;
                let q = p / 3.0;
                (p.sin() / p) * (q.sin() / q)
            }
        }
    }
}

/// One kernel tap: an absolute source coordinate and its weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tap {
    /// The absolute source coordinate the tap reads.
    pub at: i64,
    /// The tap weight.
    pub weight: f64,
}

/// The taps one axis carries at the exact source coordinate `s`, with the
/// window the kernel publishes. Samples outside the source extent are
/// clamped at read time; the weights are computed from the unclamped
/// distances. The linear and cubic kernels sum to one exactly; the
/// windowed sinc sums to one up to its windowing error.
pub fn kernel_taps(kind: KernelKind, s: f64) -> Vec<Tap> {
    axis_taps(kind, s).as_slice().to_vec()
}

// At most six taps. No per-pixel allocation, even for a one-pixel tile.
struct AxisTaps {
    values: [Tap; 6],
    len: usize,
}

impl AxisTaps {
    fn as_slice(&self) -> &[Tap] {
        &self.values[..self.len]
    }
}

fn axis_taps(kind: KernelKind, s: f64) -> AxisTaps {
    let len = kind.taps_per_axis() as usize;
    let mut values = [Tap { at: 0, weight: 0.0 }; 6];
    let start = if kind == KernelKind::Nearest {
        (s + 0.5).floor() as i64
    } else {
        s.floor() as i64 + 1 - len as i64 / 2
    };
    for (i, tap) in values[..len].iter_mut().enumerate() {
        tap.at = start + i as i64;
        tap.weight = kernel_weight(kind, tap.at as f64 - s);
    }
    AxisTaps { values, len }
}

// ---------------------------------------------------------------------------
// Tile geometry and dispatch descriptors
// ---------------------------------------------------------------------------

/// An axis-aligned rectangle in frame space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRect {
    /// The origin x.
    pub x: u32,
    /// The origin y.
    pub y: u32,
    /// The width in pixels.
    pub width: u32,
    /// The height in pixels.
    pub height: u32,
}

impl TileRect {
    /// The pixel count of the rect.
    pub fn area(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    /// Whether two rects share at least one pixel.
    pub fn intersects(&self, other: &TileRect) -> bool {
        let left = self.x.max(other.x);
        let right = (self.x + self.width).min(other.x + other.width);
        let top = self.y.max(other.y);
        let bottom = (self.y + self.height).min(other.y + other.height);
        left < right && top < bottom
    }

    /// The row-major tile grid one geometry splits into, last tiles
    /// clipped to the frame edge.
    pub fn grid(width: u32, height: u32, tile: TileShape) -> Vec<TileRect> {
        TileGrid::new(width, height, tile).iter().collect()
    }
}

/// A row-major grid is a partition by construction. Random access also
/// permits bounded receipt pages without scanning all preceding tiles.
#[derive(Clone, Copy)]
pub(crate) struct TileGrid {
    width: u32,
    height: u32,
    tile: TileShape,
    columns: u64,
    pub(crate) count: u64,
}

impl TileGrid {
    pub(crate) fn new(width: u32, height: u32, tile: TileShape) -> Self {
        let columns = u64::from(width.div_ceil(tile.width));
        let count = columns * u64::from(height.div_ceil(tile.height));
        Self {
            width,
            height,
            tile,
            columns,
            count,
        }
    }

    fn rect(self, index: u64) -> TileRect {
        let x = (index % self.columns) as u32 * self.tile.width;
        let y = (index / self.columns) as u32 * self.tile.height;
        TileRect {
            x,
            y,
            width: self.tile.width.min(self.width - x),
            height: self.tile.height.min(self.height - y),
        }
    }

    pub(crate) fn iter(self) -> impl Iterator<Item = TileRect> {
        (0..self.count).map(move |i| self.rect(i))
    }
}

/// Map a rect from the frame's plane-zero space into one plane's space.
/// A plane the same size as plane zero keeps the rect unchanged; a
/// subsampled plane scales by the plane ratio with floor origins and ceil
/// edges, so consecutive rects stay contiguous and may overlap by a pixel
/// or two - overlapping writes carry identical bytes because every output
/// sample is a pure function of its coordinates.
fn map_plane_rect(region: TileRect, plane: &PlaneLayout, plane0: &PlaneLayout) -> Option<TileRect> {
    if plane.width == plane0.width && plane.height == plane0.height {
        return Some(region);
    }
    let pw0 = u64::from(plane0.width);
    let ph0 = u64::from(plane0.height);
    let pw = u64::from(plane.width);
    let ph = u64::from(plane.height);
    let x0 = ((u64::from(region.x) * pw) / pw0).min(pw);
    let x1 = (((u64::from(region.x) + u64::from(region.width)) * pw).div_ceil(pw0)).min(pw);
    let y0 = ((u64::from(region.y) * ph) / ph0).min(ph);
    let y1 = (((u64::from(region.y) + u64::from(region.height)) * ph).div_ceil(ph0)).min(ph);
    if x1 <= x0 || y1 <= y0 {
        None
    } else {
        Some(TileRect {
            x: x0 as u32,
            y: y0 as u32,
            width: (x1 - x0) as u32,
            height: (y1 - y0) as u32,
        })
    }
}

/// The source window one destination rect reads: the mapped coordinate
/// range grown by the kernel halo and clamped to the source extent. The
/// window is an upper bound on what the taps can reach.
fn source_window(
    rect: &TileRect,
    target_plane: &PlaneLayout,
    source_plane: &PlaneLayout,
    radius: u64,
) -> Option<TileRect> {
    let tw = u64::from(target_plane.width);
    let th = u64::from(target_plane.height);
    let sw = u64::from(source_plane.width);
    let sh = u64::from(source_plane.height);
    let x0 = ((u64::from(rect.x) * sw) / tw)
        .saturating_sub(radius + 1)
        .min(sw);
    let x1 = (((u64::from(rect.x) + u64::from(rect.width)) * sw + tw - 1) / tw + radius + 1).min(sw);
    let y0 = ((u64::from(rect.y) * sh) / th)
        .saturating_sub(radius + 1)
        .min(sh);
    let y1 = (((u64::from(rect.y) + u64::from(rect.height)) * sh + th - 1) / th + radius + 1).min(sh);
    if x1 <= x0 || y1 <= y0 {
        None
    } else {
        Some(TileRect {
            x: x0 as u32,
            y: y0 as u32,
            width: (x1 - x0) as u32,
            height: (y1 - y0) as u32,
        })
    }
}

/// One tile-kernel dispatch: the kernel to run, the ring slots it reads
/// and writes, and the destination tile it covers. The descriptor carries
/// no pixel data; the slots name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelDispatch {
    /// The caller's dispatch identifier.
    pub id: u64,
    /// The kernel the dispatch runs.
    pub kernel: KernelKind,
    /// The source slot.
    pub input: SlotRef,
    /// The destination slot.
    pub output: SlotRef,
    /// The destination tile the dispatch covers, in plane-zero space.
    pub region: TileRect,
}

impl KernelDispatch {
    /// A dispatch descriptor. The region must carry at least one pixel.
    pub fn new(
        id: u64,
        kernel: KernelKind,
        input: SlotRef,
        output: SlotRef,
        region: TileRect,
    ) -> R<Self> {
        if region.width == 0 || region.height == 0 {
            return Err(format!("dispatch {id} carries an empty region"));
        }
        Ok(Self {
            id,
            kernel,
            input,
            output,
            region,
        })
    }

    /// The bytes the dispatch keeps resident: every plane's source window
    /// plus every plane's destination tile. All arithmetic is checked.
    pub fn resident_bytes(&self, input: &FrameSpec, target: &FrameSpec) -> R<u64> {
        let plane0 = target
            .planes()
            .first()
            .ok_or_else(|| format!("dispatch {} targets a frame with no planes", self.id))?;
        let radius = u64::from(self.kernel.radius());
        let mut total: u64 = 0;
        for (index, layout) in target.planes().iter().enumerate() {
            let rect = map_plane_rect(self.region, layout, plane0).ok_or_else(|| {
                format!("dispatch {} maps to an empty rect on plane {index}", self.id)
            })?;
            let output_bytes = rect
                .area()
                .checked_mul(layout.channels as u64)
                .ok_or_else(|| format!("dispatch {} output bytes overflow", self.id))?;
            let source_plane = input
                .plane(index)
                .ok_or_else(|| format!("the input carries no plane {index}"))?;
            let window = source_window(&rect, layout, source_plane, radius).ok_or_else(|| {
                format!("dispatch {} reads an empty source window on plane {index}", self.id)
            })?;
            let source_bytes = window
                .area()
                .checked_mul(source_plane.channels as u64)
                .ok_or_else(|| format!("dispatch {} source bytes overflow", self.id))?;
            total = total
                .checked_add(output_bytes)
                .and_then(|sum| sum.checked_add(source_bytes))
                .ok_or_else(|| format!("dispatch {} resident bytes overflow", self.id))?;
        }
        Ok(total)
    }
}

// ---------------------------------------------------------------------------
// The R16 dispatch budget
// ---------------------------------------------------------------------------

/// One admitted dispatch: its identifier, its residency and the admitted
/// total after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Admission {
    /// The dispatch identifier.
    pub dispatch: u64,
    /// The bytes the dispatch keeps resident.
    pub resident_bytes: u64,
    /// The admitted total after this dispatch.
    pub admitted_total: u64,
}

/// Why a dispatch was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum DispatchError {
    /// The dispatch does not fit the ceiling.
    OverBudget {
        dispatch: u64,
        resident: u64,
        ceiling: u64,
        already: u64,
    },
    /// The dispatch was never admitted, so it cannot be released.
    UnknownDispatch { id: u64 },
    /// The dispatch descriptor is invalid.
    Invalid { dispatch: u64, reason: String },
}

impl std::fmt::Display for DispatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DispatchError::OverBudget {
                dispatch,
                resident,
                ceiling,
                already,
            } => write!(
                f,
                "dispatch {dispatch} needs {resident} bytes and {already} are already admitted, but the ceiling is {ceiling}"
            ),
            DispatchError::UnknownDispatch { id } => {
                write!(f, "dispatch {id} was never admitted")
            }
            DispatchError::Invalid { dispatch, reason } => {
                write!(f, "invalid dispatch {dispatch}: {reason}")
            }
        }
    }
}

impl std::error::Error for DispatchError {}

/// The R16 admission controller for kernel dispatches. Every admission is
/// accounted against the ceiling the pool picks; admissions are refused in
/// order once the cumulative residency would pass it, and a release frees
/// the bytes again.
#[derive(Clone, Debug)]
pub struct DispatchBudget {
    ceiling: u64,
    admitted_bytes: u64,
    admissions: Vec<Admission>,
}

impl DispatchBudget {
    /// A budget controller under the policy's ceiling for the pool. The
    /// system pool is the system ceiling; the accelerator pool is the
    /// accelerator ceiling; a coherent pool is counted once.
    pub fn new(policy: &BudgetPolicy, pool: MemoryPool) -> Self {
        Self::with_device_bytes(policy, pool, 0)
    }

    /// A budget controller under the policy's ceiling for the pool,
    /// additionally bounded by the mode-governed per-device share
    /// (`policy.device_ceiling(measured)`: 50% in Standard, reserve-preserving
    /// in Performance, full measured memory in YOLO). When the accelerator
    /// pool aggregate is genuinely unmeasured (`accelerator_total == 0`) and
    /// the device itself reports memory, the device's own mode-governed share
    /// stands in so an unmeasured aggregate never starves a real device while
    /// still honoring R16's 50% Standard cap and Performance reserve.
    pub fn with_device_bytes(policy: &BudgetPolicy, pool: MemoryPool, device_bytes: u64) -> Self {
        let pool_ceiling = match pool {
            MemoryPool::System => policy.system_ceiling(),
            MemoryPool::Accelerator => policy.accelerator_ceiling(),
            MemoryPool::Unified => policy.system_ceiling(),
        };
        let ceiling = match device_bytes {
            0 => pool_ceiling,
            measured => {
                let device_share = policy.device_ceiling(measured);
                if pool == MemoryPool::Accelerator && policy.capacity.accelerator_total == 0 {
                    device_share
                } else {
                    pool_ceiling.min(device_share)
                }
            }
        };
        Self {
            ceiling,
            admitted_bytes: 0,
            admissions: Vec::new(),
        }
    }

    /// The ceiling dispatches are admitted under.
    pub fn ceiling(&self) -> u64 {
        self.ceiling
    }

    /// The bytes admitted so far.
    pub fn admitted_total(&self) -> u64 {
        self.admitted_bytes
    }

    /// The ceiling minus the admitted bytes.
    pub fn headroom(&self) -> u64 {
        self.ceiling.saturating_sub(self.admitted_bytes)
    }

    /// The admissions so far, in admission order.
    pub fn admissions(&self) -> &[Admission] {
        &self.admissions
    }

    /// Account one dispatch against the ceiling. The dispatch is refused
    /// when its residency plus what is already admitted would pass it; the
    /// refusal carries the exact figures.
    pub fn admit(
        &mut self,
        dispatch: &KernelDispatch,
        input: &FrameSpec,
        target: &FrameSpec,
    ) -> Result<Admission, DispatchError> {
        let resident = dispatch
            .resident_bytes(input, target)
            .map_err(|reason| DispatchError::Invalid {
                dispatch: dispatch.id,
                reason,
            })?;
        let total = self
            .admitted_bytes
            .checked_add(resident)
            .ok_or(DispatchError::OverBudget {
                dispatch: dispatch.id,
                resident,
                ceiling: self.ceiling,
                already: self.admitted_bytes,
            })?;
        if total > self.ceiling {
            return Err(DispatchError::OverBudget {
                dispatch: dispatch.id,
                resident,
                ceiling: self.ceiling,
                already: self.admitted_bytes,
            });
        }
        self.admitted_bytes = total;
        let admission = Admission {
            dispatch: dispatch.id,
            resident_bytes: resident,
            admitted_total: total,
        };
        self.admissions.push(admission);
        Ok(admission)
    }

    /// Free one admitted dispatch's bytes. The freed admission is returned.
    pub fn release(&mut self, id: u64) -> Result<Admission, DispatchError> {
        let position = self
            .admissions
            .iter()
            .position(|admission| admission.dispatch == id)
            .ok_or(DispatchError::UnknownDispatch { id })?;
        let admission = self.admissions.remove(position);
        self.admitted_bytes = self.admitted_bytes.saturating_sub(admission.resident_bytes);
        Ok(admission)
    }
}

// ---------------------------------------------------------------------------
// The compute graph
// ---------------------------------------------------------------------------

/// One stage of a compute graph: the kernel to run and the geometry its
/// output carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphStage {
    /// The kernel the stage runs.
    pub kernel: KernelKind,
    /// The output width in pixels.
    pub target_width: u32,
    /// The output height in pixels.
    pub target_height: u32,
}

impl GraphStage {
    /// A stage. The target geometry must be positive; no artificial pixel
    /// cap is imposed.
    pub fn new(kernel: KernelKind, target_width: u32, target_height: u32) -> R<Self> {
        if target_width == 0 || target_height == 0 {
            return Err("a stage needs at least one pixel in both extents".to_string());
        }
        Ok(Self {
            kernel,
            target_width,
            target_height,
        })
    }
}

/// An ordered compute graph: the stages a frame passes through, each one's
/// output feeding the next.
#[derive(Clone, Debug, PartialEq)]
pub struct ComputeGraph {
    stages: Vec<GraphStage>,
}

impl ComputeGraph {
    /// A graph from its stages. A graph needs at least one stage.
    pub fn new(stages: Vec<GraphStage>) -> R<Self> {
        if stages.is_empty() {
            return Err("a compute graph needs at least one stage".to_string());
        }
        Ok(Self { stages })
    }

    /// The stages, in order.
    pub fn stages(&self) -> &[GraphStage] {
        &self.stages
    }

    /// The geometry chain: the frame spec every stage outputs, built on the
    /// input frame's format.
    pub fn geometry(&self, input: &FrameSpec) -> R<Vec<FrameSpec>> {
        self.stages
            .iter()
            .map(|stage| {
                FrameSpec::new(input.format(), stage.target_width, stage.target_height)
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Engine capabilities and the OS scan
// ---------------------------------------------------------------------------

/// What one engine can carry, as measured. A zero vector length or a zero
/// workgroup extent means unmeasured: the engine is present but the binding
/// layer has not measured the figure it needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineCapability {
    /// The immutable pin supplied to the platform for every tile.
    pub device_id: Option<String>,
    pub pool: MemoryPool,
    pub inventory_index: Option<usize>,
    /// The engine the capability describes.
    pub engine: Engine,
    /// Whether the engine is present on this machine.
    pub present: bool,
    /// Whether the engine is enabled by policy.
    pub enabled: bool,
    /// The NPU vector length in bytes; zero when unmeasured.
    pub vector_bytes: u32,
    /// The maximum local workgroup or thread-group extents.
    pub workgroup: (u32, u32, u32),
    /// The measured device-local memory in bytes; zero when the engine
    /// draws from system memory.
    pub device_bytes: u64,
}

impl EngineCapability {
    /// The CPU reference capability: always present and enabled.
    pub fn cpu() -> Self {
        Self {
            device_id: None,
            inventory_index: None,
            pool: MemoryPool::System,
            engine: Engine::Cpu,
            present: true,
            enabled: true,
            vector_bytes: 0,
            workgroup: (1, 1, 1),
            device_bytes: 0,
        }
    }

    /// A NPU capability. The vector length is the measured figure;
    /// zero records it as unmeasured.
    pub fn npu(vector_bytes: u32) -> Self {
        Self {
            device_id: None,
            inventory_index: None,
            pool: MemoryPool::Accelerator,
            engine: Engine::Npu,
            present: true,
            enabled: true,
            vector_bytes,
            workgroup: (1, 1, 1),
            device_bytes: 0,
        }
    }

    /// A GPU capability. The workgroup extents and the device memory
    /// are the measured figures; zeros record them as unmeasured.
    pub fn gpu(workgroup: (u32, u32, u32), device_bytes: u64) -> Self {
        Self {
            device_id: None,
            inventory_index: None,
            pool: MemoryPool::Accelerator,
            engine: Engine::Gpu,
            present: true,
            enabled: true,
            vector_bytes: 0,
            workgroup,
            device_bytes,
        }
    }

    /// A Vulkan capability. The workgroup extents and the device memory are
    /// the measured figures; zeros record them as unmeasured.
    pub fn vulkan(workgroup: (u32, u32, u32), device_bytes: u64) -> Self {
        Self {
            device_id: None,
            inventory_index: None,
            pool: MemoryPool::Accelerator,
            engine: Engine::Vulkan,
            present: true,
            enabled: true,
            vector_bytes: 0,
            workgroup,
            device_bytes,
        }
    }

    /// Whether the engine may carry work: present and enabled.
    pub fn eligible(&self) -> bool {
        self.present && self.enabled
    }

    /// A copy with the enabled flag set. The user may disable any
    /// accelerator explicitly.
    pub fn with_enabled(self, enabled: bool) -> Self {
        Self { enabled, ..self }
    }

    /// A copy with the present flag set.
    pub fn with_present(self, present: bool) -> Self {
        Self { present, ..self }
    }
}

/// Retain *each* physical device. A graphics API being available on a host
/// does not imply an executor for this filter. Keep legacy graph descriptions
/// usable, but only advertise the backend that accepts real submissions.
pub fn capability_scan(accelerators: &[OsAccelerator]) -> Vec<EngineCapability> {
    let mut capabilities = vec![EngineCapability::cpu()];
    for (index, device) in accelerators.iter().enumerate() {
        let mut capability = match device.device.kind {
            OsKind::Npu => EngineCapability::npu(device.vector_bytes),
            OsKind::Gpu => {
                let mut gpu = EngineCapability::gpu(device.workgroup, device.device_bytes);
                if !cfg!(windows) {
                    gpu.engine = Engine::Graphics;
                }
                gpu
            }
        };
        capability.enabled &= device.backing != disc_os_ffi::accel::MemoryBacking::Unknown
            && (device.device.kind != OsKind::Gpu || device.compute);
        capability.device_id = device.dispatch_id();
        capability.inventory_index = Some(index);
        capability.device_bytes = device.device_bytes;
        capability.pool = if device.unified {
            MemoryPool::Unified
        } else {
            MemoryPool::Accelerator
        };
        capabilities.push(capability);
    }
    capabilities[1..].sort_by_key(|c| {
        (
            c.engine != Engine::Npu,
            c.engine != Engine::Npu && (c.workgroup.0 == 0 || c.workgroup.1 == 0),
        )
    });
    capabilities
}

fn apply_selection(caps: &mut [EngineCapability], devices: &[OsAccelerator], selection: &str) {
    for cap in caps {
        let Some(index) = cap.inventory_index else {
            continue;
        };
        let device = &devices[index];
        cap.enabled &= match selection {
            "auto" => true,
            "npu" => device.device.kind == OsKind::Npu,
            "gpu" => device.device.kind == OsKind::Gpu,
            "cpu" | "dsp" => false,
            pin => device.dispatch_id_matches(pin),
        };
    }
}

fn compute_mode(policy: &BudgetPolicy) -> disc_os_ffi::compute::ComputeMemoryMode {
    use crate::memory_budget::ResourceMode;
    use disc_os_ffi::compute::ComputeMemoryMode;
    match policy.mode {
        ResourceMode::Standard => ComputeMemoryMode::Standard,
        ResourceMode::Performance => ComputeMemoryMode::Performance,
        ResourceMode::Yolo => ComputeMemoryMode::Yolo,
    }
}

fn tile_reservation(
    policy: &BudgetPolicy,
    cap: &EngineCapability,
    device: &OsAccelerator,
    pin: &str,
    kernel: KernelKind,
    width: usize,
    height: usize,
) -> R<(crate::memory_budget::DispatchLease, u64, u64)> {
    let shape = || -> Option<(u64, u64)> {
        let (w, h) = (width as u64, height as u64);
        let transfer = w.checked_mul(h)?.checked_mul(20)?; // f32 input + 2x f32 output
        let border = u64::from(kernel.radius().max(1)) * 2;
        let weights = (border + 1) * 8; // two f32 phase tables
        let padded = w.checked_add(border)?.checked_mul(h.checked_add(border)?)?;
        match cap.engine {
            Engine::Gpu => {
                // Both padded staging planes and the cropped result live
                // across readback. Graph resources have an independent lease.
                Some((transfer.checked_add(padded.checked_mul(20)?)?, 0))
            }
            Engine::Npu => {
                let graph = padded
                    .checked_mul(10)?
                    .checked_add((border + 1).pow(2) * 8)?;
                Some((transfer.checked_add(graph)?, graph))
            }
            _ => {
                let bytes = transfer.checked_add(weights)?;
                Some((bytes, bytes))
            }
        }
    };
    let (host, local) = shape().ok_or("tile memory accounting overflow")?;
    // The graph cache owns the actual platform allocation and its lease.
    // Preflight the minimum tensor footprint before invoking the provider.
    let minimum = if cap.engine == Engine::Gpu {
        let border = u64::from(kernel.radius().max(1)) * 2;
        // The larger checked host estimate above already validated the dimensions.
        (width as u64 + border) * (height as u64 + border) * 10
    } else {
        local
    };
    if cap.pool == MemoryPool::Accelerator && minimum > policy.device_ceiling(cap.device_bytes) {
        return Err("device tile exceeds memory ceiling".into());
    }
    if device.dispatch_identity.as_deref() != Some(pin) {
        return Err("device identity changed before reservation".into());
    }
    if disc_os_ffi::accel::dispatch_headroom(pin).is_some_and(|bytes| bytes < minimum) {
        return Err("device tile exceeds measured memory headroom".into());
    }
    let (host, heap) = if cap.pool == MemoryPool::Unified {
        (
            host.checked_add(local)
                .ok_or("shared tile accounting overflow")?,
            None,
        )
    } else {
        if cap.device_bytes == 0 {
            return Err("device memory capacity unmeasured".into());
        }
        (host, Some((pin, local, cap.device_bytes)))
    };
    let lease = crate::memory_budget::reserve_dispatch(policy, host, heap)?;
    Ok((lease, host, local))
}

/// Lower one job across eligible accelerator engines in priority order,
/// enforcing R16 `DispatchBudget`, fallible host allocations, bounded tiled
/// execution with clamp-to-edge halos, `[0.0, 1.0]` normalization, and exact
/// numerical verification against the deterministic CPU reference.
///
/// An unmeasured, over-budget, failing, or verification-mismatched accelerator
/// is recorded in `attempts` and cleanly fails over to the next eligible
/// accelerator before falling back to the CPU reference.
#[allow(clippy::too_many_arguments)]
fn execute_bound(
    capabilities: &[EngineCapability],
    accelerators: &[OsAccelerator],
    policy: &BudgetPolicy,
    graph: &ComputeGraph,
    tile: TileShape,
    source: &Frame,
    target: &FrameSpec,
    reference: &Frame,
    cancel: &AtomicBool,
    mut run_device: impl FnMut(
        &GraphBinding,
        KernelKind,
        &[f32],
        usize,
        usize,
        usize,
    ) -> Result<(Vec<f32>, String), String>,
) -> serde_json::Value {
    let Some(stage) = graph.stages().first() else {
        return serde_json::json!({
            "engine": Engine::Cpu.label(),
            "backend": "CPU reference",
            "bound": false,
            "executed": false,
            "verified": true,
            "error": "compute graph carries no stages",
            "attempts": [],
        });
    };
    if graph.stages().len() != 1 {
        return serde_json::json!({
            "engine": Engine::Cpu.label(),
            "backend": "CPU reference",
            "kernel": stage.kernel.label(),
            "bound": false,
            "executed": false,
            "verified": true,
            "error": "device execution currently supports single-stage graphs only; using CPU reference",
            "attempts": [],
        });
    }
    let kernel = stage.kernel;
    let src_width = source.spec().width();
    let src_height = source.spec().height();
    let dst_width = target.width();
    let dst_height = target.height();
    let scale = if src_width > 0
        && src_height > 0
        && dst_width == src_width.saturating_mul(2)
        && dst_height == src_height.saturating_mul(2)
    {
        2usize
    } else {
        return serde_json::json!({
            "engine": Engine::Cpu.label(),
            "backend": "CPU reference",
            "kernel": kernel.label(),
            "bound": false,
            "executed": false,
            "verified": true,
            "error": "device kernel execution requires 2x scaling; using CPU reference",
            "attempts": [],
        });
    };
    let source_samples = source.planes()[0].samples();
    let reference_samples = reference.planes()[0].samples();
    let out_len = match usize::try_from(u64::from(dst_width) * u64::from(dst_height)) {
        Ok(len) if len == reference_samples.len() => len,
        _ => {
            return serde_json::json!({
                "engine": Engine::Cpu.label(),
                "backend": "CPU reference",
                "kernel": kernel.label(),
                "bound": false,
                "executed": false,
                "verified": true,
                "error": "target dimensions overflow host address space; using CPU reference",
                "attempts": [],
            });
        }
    };
    let grid = TileGrid::new(dst_width, dst_height, tile);
    let halo = kernel.radius() as isize;
    let mut attempts: Vec<serde_json::Value> = Vec::new();
    let mut last_error: Option<String> = None;

    for capability in capabilities
        .iter()
        .filter(|c| c.engine != Engine::Cpu && c.eligible())
    {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let engine = capability.engine;
        let Some(device) = capability.inventory_index.and_then(|i| accelerators.get(i)) else {
            continue;
        };
        let pin = capability.device_id.as_deref();
        let heap = if capability.pool == MemoryPool::Unified {
            Some("system")
        } else {
            pin
        };
        let binding = match bind(engine, 0, graph, capability, tile) {
            Ok(binding) => binding,
            Err(error) => {
                let message = error.to_string();
                attempts.push(serde_json::json!({
                    "engine": engine.label(), "device_id": pin, "heap": heap,
                    "bound": false,
                    "executed": false,
                    "verified": false,
                    "error": message,
                }));
                last_error = Some(message);
                continue;
            }
        };
        let bound_desc = binding.describe();
        let Some(pin) = pin.filter(|id| device.dispatch_identity.as_deref() == Some(*id)) else {
            let message = "device identity unavailable or changed";
            attempts.push(serde_json::json!({"engine": engine.label(), "device_id": pin, "heap": heap, "bound": false, "executed": false, "error": message}));
            last_error = Some(message.to_owned());
            continue;
        };
        let pool = capability.pool;
        let device_budget =
            DispatchBudget::with_device_bytes(policy, pool, capability.device_bytes);
        let budget_ceiling = device_budget.ceiling();
        let tolerance: u8 = match engine {
            Engine::Npu | Engine::Gpu => 2,
            Engine::Graphics | Engine::Vulkan | Engine::Cpu => 1,
        };

        let mut max_abs_diff = 0u8;
        let mut sum_abs_diff = 0u64;
        let mut tiles_executed = 0u64;
        let mut peak_host = 0u64;
        let mut peak_device = 0u64;
        let mut backend_label: Option<String> = None;
        let mut tile_error: Option<String> = None;
        for rect in grid.iter() {
            if let Err(e) = check_cancel(cancel) {
                tile_error = Some(e);
                break;
            }
            let src_x0 = (rect.x / scale as u32) as isize;
            let src_x1 = (rect.x + rect.width).div_ceil(scale as u32) as isize;
            let src_y0 = (rect.y / scale as u32) as isize;
            let src_y1 = (rect.y + rect.height).div_ceil(scale as u32) as isize;
            let tw = (src_x1 - src_x0 + 2 * halo) as usize;
            let th = (src_y1 - src_y0 + 2 * halo) as usize;

            let tile_pixels = match tw.checked_mul(th) {
                Some(n) if n > 0 => n,
                _ => {
                    tile_error = Some("device tile dimensions overflow".into());
                    break;
                }
            };
            // Input and readback overlap. The platform graph guard charges
            // its own cached resources separately until actual eviction.
            let lease = tile_reservation(policy, capability, device, pin, kernel, tw, th);
            let (_lease, host, local) = match lease {
                Ok(reservation) => reservation,
                Err(err) => {
                    tile_error = Some(err);
                    break;
                }
            };
            peak_host = peak_host.max(host);
            peak_device = peak_device.max(local);
            let mut tile_input = Vec::<f32>::new();
            if tile_input.try_reserve_exact(tile_pixels).is_err() {
                tile_error = Some(format!(
                    "device tile host allocation failed ({} bytes)",
                    tile_pixels.saturating_mul(4)
                ));
                break;
            }
            for ty in 0..th {
                let sy = (src_y0 - halo + ty as isize).clamp(0, src_height as isize - 1) as usize;
                let row_off = sy * src_width as usize;
                for tx in 0..tw {
                    let sx =
                        (src_x0 - halo + tx as isize).clamp(0, src_width as isize - 1) as usize;
                    tile_input.push(f32::from(source_samples[row_off + sx]) / 255.0);
                }
            }

            let run_result = disc_os_ffi::compute::with_job_device(pin, || {
                disc_os_ffi::compute::with_job_memory_mode(compute_mode(policy), || {
                    run_device(&binding, kernel, &tile_input, tw, th, scale)
                })
            });
            let (tile_out, label) = match run_result {
                Ok(res) => res,
                Err(err) => {
                    tile_error = Some(err);
                    break;
                }
            };
            let expected_tile_out = tile_pixels.saturating_mul(scale * scale);
            if tile_out.len() != expected_tile_out
                || tile_out.iter().any(|v| !v.is_finite())
            {
                tile_error = Some(format!(
                    "device returned invalid tile output ({} samples, expected {expected_tile_out})",
                    tile_out.len()
                ));
                break;
            }
            if backend_label.as_ref().is_some_and(|first| first != &label) {
                tile_error = Some("backend changed during pinned dispatch".into());
                break;
            }
            backend_label = Some(label);
            tiles_executed += 1;

            let tile_out_stride = tw * scale;
            let origin_x = (src_x0 - halo) * scale as isize;
            let origin_y = (src_y0 - halo) * scale as isize;
            for dy in rect.y..rect.y + rect.height {
                let local_dy = (dy as isize - origin_y) as usize;
                let dst_row = dy as usize * dst_width as usize;
                let src_row = local_dy * tile_out_stride;
                for dx in rect.x..rect.x + rect.width {
                    let local_dx = (dx as isize - origin_x) as usize;
                    let v = f64::from(tile_out[src_row + local_dx]);
                    let sample = (v * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8;
                    let diff = sample.abs_diff(reference_samples[dst_row + dx as usize]);
                    max_abs_diff = max_abs_diff.max(diff);
                    sum_abs_diff += u64::from(diff);
                }
            }
        }

        if let Some(error) = tile_error {
            attempts.push(serde_json::json!({
                "engine": engine.label(), "device_id": pin, "heap": heap,
                "backend": backend_label, "tiles_executed": tiles_executed,
                "bound": bound_desc,
                "executed": false,
                "verified": false,
                "error": error,
            }));
            last_error = Some(error);
            continue;
        }

        let mean_abs_diff = if out_len > 0 {
            sum_abs_diff as f64 / out_len as f64
        } else {
            0.0
        };
        let backend_name = backend_label.unwrap_or_else(|| engine.label().to_string());
        if max_abs_diff > tolerance {
            let message = format!(
                "device output failed numerical verification against CPU reference (max_abs_diff={max_abs_diff} > tolerance={tolerance})"
            );
            attempts.push(serde_json::json!({
                "engine": engine.label(), "device_id": pin, "heap": heap,
                "backend": backend_name,
                "bound": bound_desc,
                "executed": false,
                "verified": false,
                "max_abs_diff": max_abs_diff,
                "mean_abs_diff": mean_abs_diff,
                "error": message,
            }));
            last_error = Some(message);
            continue;
        }

        return serde_json::json!({
            "engine": engine.label(), "device_id": pin, "heap": heap,
            "backend": backend_name,
            "kernel": kernel.label(),
            "bound": bound_desc,
            "executed": true,
            "verified": true,
            "tiles_executed": tiles_executed,
            "device_samples": out_len,
            "peak_transfer_host_bytes": peak_host,
            "peak_tile_device_bytes": peak_device,
            "tile_range": {"first": 0, "count": tiles_executed, "device_id": pin, "heap": heap},
            "device_budget_bytes": budget_ceiling,
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": mean_abs_diff,
            "attempts": attempts,
        });
    }

    serde_json::json!({
        "engine": Engine::Cpu.label(),
        "backend": "CPU reference",
        "kernel": kernel.label(),
        "bound": false,
        "executed": false,
        "verified": true,
        "error": last_error.unwrap_or_else(|| "no eligible accelerator engine is exposed".into()),
        "attempts": attempts,
    })
}

// ---------------------------------------------------------------------------
// Compute graph bindings
// ---------------------------------------------------------------------------

/// One node of a NPU compute graph binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NpuNode {
    /// The graph-local node index: the stage order.
    pub node: u32,
    /// The kernel the node runs.
    pub kernel: KernelKind,
    /// The vector length the node is built for.
    pub vector_bytes: u32,
    /// The taps one pixel carries.
    pub taps_per_pixel: u32,
    /// The tile dispatches the stage needs at the tile geometry.
    pub dispatch_count: u64,
}

/// The NPU binding of a compute graph: one vector node per stage.
#[derive(Clone, Debug, PartialEq)]
pub struct NpuGraphBinding {
    /// The caller's graph identifier.
    pub graph_id: u64,
    /// The nodes, in stage order.
    pub nodes: Vec<NpuNode>,
}

impl NpuGraphBinding {
    /// The graph identifier.
    pub fn graph_id(&self) -> u64 {
        self.graph_id
    }

    /// The nodes.
    pub fn nodes(&self) -> &[NpuNode] {
        &self.nodes
    }

    /// A one-line truthful summary for logs.
    pub fn describe(&self) -> String {
        let vector = self.nodes.first().map(|node| node.vector_bytes).unwrap_or(0);
        format!(
            "{} binding for graph {}: {} node(s) at {}-byte vectors",
            Engine::Npu.label(),
            self.graph_id,
            self.nodes.len(),
            vector
        )
    }
}

/// One pass of a GPU compute graph binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuPass {
    /// The graph-local pass index: the stage order.
    pub pass: u32,
    /// The kernel the pass runs.
    pub kernel: KernelKind,
    /// The thread-group width.
    pub thread_group_x: u32,
    /// The thread-group height.
    pub thread_group_y: u32,
    /// The thread-group dispatches the stage needs.
    pub dispatch_count: u64,
}

/// The GPU binding of a compute graph: one thread-group pass per
/// stage.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuGraphBinding {
    /// The caller's graph identifier.
    pub graph_id: u64,
    /// The passes, in stage order.
    pub passes: Vec<GpuPass>,
}

impl GpuGraphBinding {
    /// The graph identifier.
    pub fn graph_id(&self) -> u64 {
        self.graph_id
    }

    /// The passes.
    pub fn passes(&self) -> &[GpuPass] {
        &self.passes
    }

    /// A one-line truthful summary for logs.
    pub fn describe(&self) -> String {
        format!(
            "{} plan for graph {}: {} pass(es), provider chooses actual workgroups",
            Engine::Gpu.label(),
            self.graph_id,
            self.passes.len()
        )
    }
}

/// One node of a Vulkan compute graph binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanNode {
    /// The graph-local stage index.
    pub stage: u32,
    /// The kernel the node runs.
    pub kernel: KernelKind,
    /// The local workgroup width.
    pub workgroup_x: u32,
    /// The local workgroup height.
    pub workgroup_y: u32,
    /// The descriptor set the node binds: one set per stage.
    pub descriptor_set: u32,
    /// The workgroup dispatches the stage needs.
    pub dispatch_count: u64,
}

/// The Vulkan binding of a compute graph: one workgroup node per stage.
#[derive(Clone, Debug, PartialEq)]
pub struct VulkanGraphBinding {
    /// The caller's graph identifier.
    pub graph_id: u64,
    /// The nodes, in stage order.
    pub nodes: Vec<VulkanNode>,
}

impl VulkanGraphBinding {
    /// The graph identifier.
    pub fn graph_id(&self) -> u64 {
        self.graph_id
    }

    /// The nodes.
    pub fn nodes(&self) -> &[VulkanNode] {
        &self.nodes
    }

    /// A one-line truthful summary for logs.
    pub fn describe(&self) -> String {
        format!(
            "{} binding for graph {}: {} node(s), {} descriptor set(s)",
            Engine::Vulkan.label(),
            self.graph_id,
            self.nodes.len(),
            self.nodes.len()
        )
    }
}

/// The compute graph binding of one engine.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphBinding {
    /// The resampling kernel uses a one-dimensional block on the driver.
    Graphics {
        graph_id: u64,
        stages: usize,
        threads: u32,
    },
    /// The system neural graph owns vectorization and exposes no lane width.
    Neural { graph_id: u64, stages: usize },
    /// The NPU binding.
    Npu(NpuGraphBinding),
    /// The GPU binding.
    Gpu(GpuGraphBinding),
    /// The Vulkan binding.
    Vulkan(VulkanGraphBinding),
}

impl GraphBinding {
    fn launch(&self, kernel: KernelKind) -> R<disc_os_ffi::compute::KernelLaunch> {
        use disc_os_ffi::compute::KernelLaunch;
        match self {
            Self::Graphics { threads, stages: 1, .. } if *threads > 0 => {
                Ok(KernelLaunch::Driver { threads: *threads })
            }
            Self::Gpu(plan) if plan.passes.len() == 1 && plan.passes[0].kernel == kernel => {
                Ok(KernelLaunch::SystemGraphics)
            }
            Self::Neural { stages: 1, .. } => Ok(KernelLaunch::Neural),
            Self::Npu(plan) if plan.nodes.len() == 1 && plan.nodes[0].kernel == kernel => {
                Ok(KernelLaunch::Neural)
            }
            _ => Err("no matching single-stage resampling launch for this binding".into()),
        }
    }

    /// The engine the binding describes.
    pub fn engine(&self) -> Engine {
        match self {
            GraphBinding::Graphics { .. } => Engine::Graphics,
            GraphBinding::Npu(_) | GraphBinding::Neural { .. } => Engine::Npu,
            GraphBinding::Gpu(_) => Engine::Gpu,
            GraphBinding::Vulkan(_) => Engine::Vulkan,
        }
    }

    /// The node count of the binding.
    pub fn node_count(&self) -> usize {
        match self {
            GraphBinding::Graphics { stages, .. } | GraphBinding::Neural { stages, .. } => *stages,
            GraphBinding::Npu(binding) => binding.nodes.len(),
            GraphBinding::Gpu(binding) => binding.passes.len(),
            GraphBinding::Vulkan(binding) => binding.nodes.len(),
        }
    }

    /// A one-line truthful summary for logs.
    pub fn describe(&self) -> String {
        match self {
            GraphBinding::Graphics {
                graph_id,
                stages,
                threads,
            } => format!("GPU compute graph {graph_id}, {stages} stage(s), {threads}x1x1 threads"),
            GraphBinding::Neural { graph_id, stages } => format!(
                "Neural graph {graph_id}: {stages} stage(s), provider-managed vector width unknown"
            ),
            GraphBinding::Npu(binding) => binding.describe(),
            GraphBinding::Gpu(binding) => binding.describe(),
            GraphBinding::Vulkan(binding) => binding.describe(),
        }
    }
}

/// Why a binding was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum BindingError {
    /// The CPU reference executes dispatches directly and carries no
    /// binding.
    NotAnAccelerator { engine: Engine },
    /// The capability describes a different engine.
    MismatchedCapability { engine: Engine, capability: Engine },
    /// The engine is not present or not enabled.
    NotEligible { engine: Engine },
    /// The vector length was never measured.
    VectorLengthUnmeasured { engine: Engine },
    /// The vector length is not a power of two.
    VectorLengthInvalid { engine: Engine, bytes: u32 },
    /// The workgroup limits were never measured.
    WorkgroupUnmeasured { engine: Engine },
    /// The tile carries a zero extent.
    InvalidTile { width: u32, height: u32 },
}

impl std::fmt::Display for BindingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BindingError::NotAnAccelerator { engine } => {
                write!(f, "{} carries no compute graph binding", engine.label())
            }
            BindingError::MismatchedCapability { engine, capability } => write!(
                f,
                "the capability describes {} but the binding targets {}",
                capability.label(),
                engine.label()
            ),
            BindingError::NotEligible { engine } => {
                write!(f, "{} is not present or not enabled", engine.label())
            }
            BindingError::VectorLengthUnmeasured { engine } => {
                write!(f, "the {} vector length was never measured", engine.label())
            }
            BindingError::VectorLengthInvalid { engine, bytes } => write!(
                f,
                "the {} vector length {bytes} is not a power of two",
                engine.label()
            ),
            BindingError::WorkgroupUnmeasured { engine } => {
                write!(f, "the {} workgroup limits were never measured", engine.label())
            }
            BindingError::InvalidTile { width, height } => {
                write!(f, "a tile needs at least one pixel, got {width}x{height}")
            }
        }
    }
}

impl std::error::Error for BindingError {}

/// The tile dispatches one stage needs at the tile geometry.
fn stage_dispatch_count(stage: &GraphStage, tile: TileShape) -> u64 {
    let columns = u64::from(stage.target_width).div_ceil(u64::from(tile.width));
    let rows = u64::from(stage.target_height).div_ceil(u64::from(tile.height));
    columns * rows
}

/// Lower a compute graph onto one engine's command vocabulary. The binding
/// is pure data: the platform layer submits it, and this module never
/// touches a driver. Every figure derives from the graph, the capability
/// and the tile geometry, so the same inputs always produce the same
/// binding.
pub fn bind(
    engine: Engine,
    graph_id: u64,
    graph: &ComputeGraph,
    capability: &EngineCapability,
    tile: TileShape,
) -> Result<GraphBinding, BindingError> {
    if tile.width == 0 || tile.height == 0 {
        return Err(BindingError::InvalidTile {
            width: tile.width,
            height: tile.height,
        });
    }
    match engine {
        Engine::Cpu => Err(BindingError::NotAnAccelerator { engine }),
        Engine::Graphics => {
            if capability.engine != engine {
                return Err(BindingError::MismatchedCapability {
                    engine,
                    capability: capability.engine,
                });
            }
            if !capability.eligible() {
                return Err(BindingError::NotEligible { engine });
            }
            let threads = disc_os_ffi::compute::RESAMPLE_THREADS;
            let (x, y, z) = capability.workgroup;
            if x < threads || y == 0 || z == 0 {
                return Err(BindingError::WorkgroupUnmeasured { engine });
            }
            Ok(GraphBinding::Graphics {
                graph_id,
                stages: graph.stages.len(),
                threads,
            })
        }
        Engine::Npu => {
            if capability.engine != engine {
                return Err(BindingError::MismatchedCapability {
                    engine,
                    capability: capability.engine,
                });
            }
            if !capability.eligible() {
                return Err(BindingError::NotEligible { engine });
            }
            if capability.vector_bytes == 0 {
                if cfg!(windows)
                    && capability
                        .device_id
                        .as_deref()
                        .and_then(|pin| pin.strip_prefix("npu:"))
                        .is_some_and(|id| {
                            id.len() == 16 && id.bytes().all(|b| b.is_ascii_hexdigit())
                        })
                {
                    return Ok(GraphBinding::Neural {
                        graph_id,
                        stages: graph.stages.len(),
                    });
                }
                return Err(BindingError::VectorLengthUnmeasured { engine });
            }
            if !capability.vector_bytes.is_power_of_two() {
                return Err(BindingError::VectorLengthInvalid {
                    engine,
                    bytes: capability.vector_bytes,
                });
            }
            let nodes = graph
                .stages()
                .iter()
                .enumerate()
                .map(|(index, stage)| NpuNode {
                    node: index as u32,
                    kernel: stage.kernel,
                    vector_bytes: capability.vector_bytes,
                    taps_per_pixel: stage.kernel.taps_per_pixel(),
                    dispatch_count: stage_dispatch_count(stage, tile),
                })
                .collect();
            Ok(GraphBinding::Npu(NpuGraphBinding { graph_id, nodes }))
        }
        Engine::Gpu => {
            if capability.engine != engine {
                return Err(BindingError::MismatchedCapability {
                    engine,
                    capability: capability.engine,
                });
            }
            if !capability.eligible() {
                return Err(BindingError::NotEligible { engine });
            }
            if capability.workgroup.0 == 0
                || capability.workgroup.1 == 0
                || capability.workgroup.2 == 0
            {
                return Err(BindingError::WorkgroupUnmeasured { engine });
            }
            let passes = graph
                .stages()
                .iter()
                .enumerate()
                .map(|(index, stage)| {
                    let group_x = tile.width.min(capability.workgroup.0).min(1024);
                    let group_y = tile.height.min(capability.workgroup.1).min(1024 / group_x);
                    GpuPass {
                        pass: index as u32,
                        kernel: stage.kernel,
                        thread_group_x: group_x,
                        thread_group_y: group_y,
                        dispatch_count: u64::from(stage.target_width)
                            .div_ceil(u64::from(group_x))
                            * u64::from(stage.target_height).div_ceil(u64::from(group_y)),
                    }
                })
                .collect();
            Ok(GraphBinding::Gpu(GpuGraphBinding {
                graph_id,
                passes,
            }))
        }
        Engine::Vulkan => {
            if capability.engine != engine {
                return Err(BindingError::MismatchedCapability {
                    engine,
                    capability: capability.engine,
                });
            }
            if !capability.eligible() {
                return Err(BindingError::NotEligible { engine });
            }
            if capability.workgroup.0 == 0 || capability.workgroup.1 == 0 {
                return Err(BindingError::WorkgroupUnmeasured { engine });
            }
            let nodes = graph
                .stages()
                .iter()
                .enumerate()
                .map(|(index, stage)| {
                    let group_x = tile.width.min(capability.workgroup.0).min(1024);
                    let group_y = tile.height.min(capability.workgroup.1).min(1024 / group_x);
                    VulkanNode {
                        stage: index as u32,
                        kernel: stage.kernel,
                        workgroup_x: group_x,
                        workgroup_y: group_y,
                        descriptor_set: index as u32,
                        dispatch_count: stage_dispatch_count(stage, tile),
                    }
                })
                .collect();
            Ok(GraphBinding::Vulkan(VulkanGraphBinding { graph_id, nodes }))
        }
    }
}

// ---------------------------------------------------------------------------
// The deterministic CPU reference execution
// ---------------------------------------------------------------------------

/// The rows one work band carries. The band height is fixed, so the work
/// decomposition never depends on the worker count and the result is
/// byte-identical for any worker count.
const BAND_ROWS: u32 = 64;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

fn check_cancel(cancel: &AtomicBool) -> R<()> {
    if cancel.load(Ordering::Relaxed) {
        return Err("kernel dispatch cancelled".into());
    }
    Ok(())
}

static ACTIVE: Mutex<Vec<(u64, Arc<AtomicBool>)>> = Mutex::new(Vec::new());

struct Job {
    id: Option<u64>,
    cancel: Arc<AtomicBool>,
}

impl Job {
    fn begin(id: Option<u64>) -> R<Self> {
        let cancel = Arc::new(AtomicBool::new(false));
        if let Some(id) = id {
            let mut jobs = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
            if jobs.iter().any(|(key, _)| *key == id) {
                return Err(format!("dispatch job {id} already active"));
            }
            jobs.try_reserve(1)
                .map_err(|_| "dispatch tracking allocation failed")?;
            jobs.push((id, cancel.clone()));
        }
        Ok(Self { id, cancel })
    }

    fn cancel(id: u64) -> R<()> {
        let jobs = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        let (_, flag) = jobs
            .iter()
            .find(|(key, _)| *key == id)
            .ok_or_else(|| format!("no active dispatch job {id}"))?;
        flag.store(true, Ordering::Relaxed);
        Ok(())
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            ACTIVE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(key, _)| *key != id);
        }
    }
}

/// The deterministic CPU reference executor. It runs the tile kernels over
/// frame-ring slots: every output sample is a pure function of its
/// coordinates, work is split into fixed bands assembled in a fixed order,
/// and overlapping writes on subsampled planes carry identical bytes, so
/// the result is byte-identical for any worker count and matches the
/// accelerated paths bit for bit.
#[derive(Clone, Debug)]
pub struct ReferenceExecutor {
    workers: usize,
}

impl ReferenceExecutor {
    /// An executor. `workers` is the worker ceiling; zero picks one worker
    /// per available core.
    pub fn new(workers: usize) -> Self {
        Self { workers }
    }

    /// The worker ceiling.
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Run the dispatch set over the input frame and produce the target
    /// frame. The dispatch set must cover the whole target exactly: every
    /// region inside the frame, pairwise disjoint, together covering every
    /// target pixel.
    pub fn execute(
        &self,
        input: &Frame,
        dispatches: &[KernelDispatch],
        target: &FrameSpec,
    ) -> R<Frame> {
        if dispatches.is_empty() {
            return Err("a dispatch set needs at least one dispatch".to_string());
        }
        if input.planes().len() != target.planes().len() {
            return Err(format!(
                "the input carries {} plane(s) but the target format {} lays out {}",
                input.planes().len(),
                target.format().label(),
                target.planes().len()
            ));
        }
        validate_regions(dispatches, target)?;
        let cancel = AtomicBool::new(false);
        let kernel = dispatches[0].kernel;
        if dispatches.iter().all(|dispatch| dispatch.kernel == kernel) {
            let (width, height) = (target.width(), target.height());
            return self.execute_grid(
                input,
                target,
                TileGrid::new(width, height, TileShape::new(width, height)?),
                kernel,
                &cancel,
            );
        }
        let mut out = Frame::try_blank(target.clone())?;
        // The general entry point accepts arbitrary disjoint rectangles and
        // different filters. Subsampled overlaps retain dispatch order.
        for dispatch in dispatches {
            self.render(input, &mut out, dispatch.kernel, dispatch.region, &cancel)?;
        }
        Ok(out)
    }

    fn execute_grid(
        &self,
        input: &Frame,
        target: &FrameSpec,
        grid: TileGrid,
        kernel: KernelKind,
        cancel: &AtomicBool,
    ) -> R<Frame> {
        check_cancel(cancel)?;
        let mut out = Frame::try_blank(target.clone())?;
        // Adjacent same-filter tiles share coordinates and edge handling.
        // Coalesce into row bands instead of allocating a task per tile.
        self.render(
            input,
            &mut out,
            kernel,
            TileRect {
                x: 0,
                y: 0,
                width: grid.width,
                height: grid.height,
            },
            cancel,
        )?;
        Ok(out)
    }

    fn render(
        &self,
        input: &Frame,
        out: &mut Frame,
        kernel: KernelKind,
        region: TileRect,
        cancel: &AtomicBool,
    ) -> R<()> {
        let plane0 = out.planes[0].layout;
        for (index, plane) in out.planes.iter_mut().enumerate() {
            let layout = plane.layout;
            let Some(rect) = map_plane_rect(region, &layout, &plane0) else {
                continue;
            };
            let source = &input.planes[index];
            if source.layout.channels != layout.channels {
                return Err("source and target channel counts differ".into());
            }
            let stride = layout.stride() as usize;
            let begin = rect.y as usize * stride;
            let end = begin + rect.height as usize * stride;
            let rows = &mut plane.samples[begin..end];
            let workers = self.worker_count(rect.height as usize);
            let chunk_rows = (rect.height as usize).div_ceil(workers);
            let chunk_bytes = chunk_rows * stride;
            let process = |i: usize, block: &mut [u8]| -> R<()> {
                let scale_x = source.layout.width as f64 / layout.width as f64;
                let scale_y = source.layout.height as f64 / layout.height as f64;
                let channels = layout.channels;
                let src_stride = source.layout.stride() as usize;
                for (offset, row) in block.chunks_exact_mut(stride).enumerate() {
                    if offset % BAND_ROWS as usize == 0 {
                        check_cancel(cancel)?;
                    }
                    let y = rect.y as usize + i * chunk_rows + offset;
                    let yt = axis_taps(kernel, (y as f64 + 0.5) * scale_y - 0.5);
                    for x in rect.x..rect.x + rect.width {
                        if x % 4096 == 0 {
                            check_cancel(cancel)?;
                        }
                        let xt = axis_taps(kernel, (f64::from(x) + 0.5) * scale_x - 0.5);
                        for channel in 0..channels {
                            let mut value = 0.0;
                            for ty in yt.as_slice() {
                                let sy =
                                    ty.at.clamp(0, i64::from(source.layout.height) - 1) as usize;
                                let mut horizontal = 0.0;
                                for tx in xt.as_slice() {
                                    let sx =
                                        tx.at.clamp(0, i64::from(source.layout.width) - 1) as usize;
                                    horizontal += tx.weight
                                        * f64::from(
                                            source.samples
                                                [sy * src_stride + sx * channels + channel],
                                        );
                                }
                                value += ty.weight * horizontal;
                            }
                            row[x as usize * channels + channel] =
                                (value + 0.5).floor().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
                Ok(())
            };
            if workers == 1 {
                process(0, rows)?;
            } else {
                std::thread::scope(|scope| -> R<()> {
                    let mut handles = Vec::new();
                    handles
                        .try_reserve_exact(workers)
                        .map_err(|_| "worker allocation failed")?;
                    let mut blocks = rows.chunks_mut(chunk_bytes).enumerate();
                    let (_, first) = blocks.next().ok_or("empty output band")?;
                    let process = &process;
                    for (index, block) in blocks {
                        check_cancel(cancel)?;
                        let handle = std::thread::Builder::new()
                            .spawn_scoped(scope, move || process(index, block))
                            .map_err(|error| {
                                format!("reference worker creation failed: {error}")
                            })?;
                        handles.push(handle);
                    }
                    let mut result = process(0, first);
                    for handle in handles {
                        let worker = handle
                            .join()
                            .unwrap_or_else(|_| Err("reference worker panicked".into()));
                        result = result.and(worker);
                    }
                    result
                })?;
            }
        }
        Ok(())
    }

    /// The worker count for one run: the requested ceiling or one worker
    /// per available core, clamped to the work-item count.
    fn worker_count(&self, items: usize) -> usize {
        let available = std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1);
        if self.workers == 0 {
            items.clamp(1, available)
        } else {
            items.clamp(1, self.workers)
        }
    }
}

/// Check that the dispatch set covers the whole target exactly.
fn validate_regions(dispatches: &[KernelDispatch], target: &FrameSpec) -> R<()> {
    let plane0 = target
        .planes()
        .first()
        .ok_or_else(|| "the target carries no planes".to_string())?;
    let frame_width = u64::from(plane0.width);
    let frame_height = u64::from(plane0.height);
    for dispatch in dispatches {
        let region = dispatch.region;
        if region.width == 0 || region.height == 0 {
            return Err(format!("dispatch {} carries an empty region", dispatch.id));
        }
        let right = u64::from(region.x)
            .checked_add(u64::from(region.width))
            .ok_or_else(|| format!("dispatch {} region overflows", dispatch.id))?;
        let bottom = u64::from(region.y)
            .checked_add(u64::from(region.height))
            .ok_or_else(|| format!("dispatch {} region overflows", dispatch.id))?;
        if right > frame_width || bottom > frame_height {
            return Err(format!(
                "dispatch {} extends beyond the {}x{} frame",
                dispatch.id, plane0.width, plane0.height
            ));
        }
    }
    // Arbitrary external sets do not have the streaming grid's construction
    // guarantee. Mark each pixel at most once and reject on first overlap.
    let words = usize::try_from((frame_width * frame_height).div_ceil(64))
        .map_err(|_| "coverage size overflow")?;
    let mut coverage = Vec::new();
    coverage
        .try_reserve_exact(words)
        .map_err(|_| "coverage allocation failed")?;
    coverage.resize(words, 0u64);
    let mut covered = 0u64;
    for dispatch in dispatches {
        let r = dispatch.region;
        for y in r.y..r.y + r.height {
            let start = u64::from(y) * frame_width + u64::from(r.x);
            for pixel in start..start + u64::from(r.width) {
                let word = &mut coverage[(pixel / 64) as usize];
                let bit = 1 << (pixel % 64);
                if *word & bit != 0 {
                    return Err(format!("dispatch {} overlaps another region", dispatch.id));
                }
                *word |= bit;
            }
        }
        covered += r.area();
    }
    if covered != frame_width * frame_height {
        return Err(format!(
            "the dispatch set covers {} of {} frame pixels",
            covered,
            frame_width * frame_height
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The operation surface
// ---------------------------------------------------------------------------

/// The accelerator kernel operation: the CLI and the serve bridge drive it
/// to report what this machine's engines can carry, how a compute graph
/// binds onto each of them, and to run a real reference dispatch and
/// receipt it.
///
/// Every input field is optional:
/// * `action` — "scan" (the default), "bind" or "dispatch". A scan call
///   reports the OS devices and the engine capability scan. A bind call
///   additionally lowers one compute graph onto every engine the scan
///   exposes and reports the support matrix, including the figures each
///   engine still has to measure. A dispatch call additionally runs the
///   reference executor over a real tile-kernel upscale and receipts every
///   dispatch.
/// * `width`, `height` — the source picture in pixels; 320 by 240 by
///   default. The target picture is twice the source on each axis.
/// * `kernel` — "nearest", "bilinear", "bicubic" or "lanczos3"; "lanczos3"
///   by default.
/// * `tile_width`, `tile_height` — the tile geometry the bindings and the
///   dispatch set use; the saved accelerator tile by default, clamped to
///   the target picture.
/// * `receipt_offset` selects a row-major page of tile records. `job_id`
///   identifies an active dispatch for a concurrent `cancel` request.
const RECEIPT_PAGE: u64 = 128;
const ACCEL_KERNELS_FIELDS: [&str; 8] = [
    "job_id",
    "receipt_offset",
    "action",
    "width",
    "height",
    "kernel",
    "tile_width",
    "tile_height",
];

fn parse_positive_u32_field(
    map: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> R<Option<u32>> {
    match map.get(key) {
        None => Ok(None),
        Some(serde_json::Value::Number(num)) => {
            let raw = num
                .as_u64()
                .ok_or_else(|| format!("{key} must be a positive integer"))?;
            if raw == 0 {
                return Err(format!("{key} must be at least 1"));
            }
            let val = u32::try_from(raw)
                .map_err(|_| format!("{key} exceeds 32-bit pixel geometry"))?;
            Ok(Some(val))
        }
        Some(_) => Err(format!("{key} must be a positive integer")),
    }
}

fn parse_text_field<'a>(
    map: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> R<Option<&'a str>> {
    match map.get(key) {
        None => Ok(None),
        Some(serde_json::Value::String(value)) => Ok(Some(value.as_str())),
        Some(_) => Err(format!("{key} must be a string")),
    }
}

/// Validate persisted `accel_kernels` defaults against the strict saved field
/// allowlist, geometry bounds, and lowercase kernel names.
pub fn validate_defaults(map: &serde_json::Map<String, serde_json::Value>) -> R<()> {
    const SAVED_FIELDS: [&str; 5] = ["width", "height", "kernel", "tile_width", "tile_height"];
    for key in map.keys() {
        if !SAVED_FIELDS.contains(&key.as_str()) {
            return Err(format!("accel_kernels: unknown field {key:?}"));
        }
    }
    if let Some(width) = parse_positive_u32_field(map, "width")? {
        width
            .checked_mul(2)
            .ok_or_else(|| "the target picture width overflows 32-bit pixel geometry".to_string())?;
    }
    if let Some(height) = parse_positive_u32_field(map, "height")? {
        height
            .checked_mul(2)
            .ok_or_else(|| "the target picture height overflows 32-bit pixel geometry".to_string())?;
    }
    match parse_text_field(map, "kernel")? {
        None | Some("lanczos3" | "nearest" | "bilinear" | "bicubic") => {}
        Some(other) => return Err(format!("Unknown kernel {other:?}")),
    }
    let _ = parse_positive_u32_field(map, "tile_width")?;
    let _ = parse_positive_u32_field(map, "tile_height")?;
    Ok(())
}

pub fn operation(input: &serde_json::Value) -> R<serde_json::Value> {
    let map = input
        .as_object()
        .ok_or_else(|| "accel_kernels: expected a JSON object".to_string())?;
    for key in map.keys() {
        if !ACCEL_KERNELS_FIELDS.contains(&key.as_str()) {
            return Err(format!("accel_kernels: unknown field {key:?}"));
        }
    }
    let action = match parse_text_field(map, "action")? {
        None | Some("scan") => "scan",
        Some("bind") => "bind",
        Some("dispatch") => "dispatch",
        Some("cancel") => "cancel",
        Some(other) => return Err(format!("Unknown action {other:?}")),
    };
    let optional_id = |key: &str| {
        map.get(key)
            .map(|v| {
                v.as_u64()
                    .ok_or_else(|| format!("{key} must be a non-negative integer"))
            })
            .transpose()
    };
    let job_id = optional_id("job_id")?;
    let offset = optional_id("receipt_offset")?.unwrap_or(0);
    if action == "cancel" {
        let id = job_id.ok_or("cancel requires job_id")?;
        Job::cancel(id)?;
        return Ok(
            serde_json::json!({"operation": "accel_kernels", "action": action, "job_id": id, "cancellation_requested": true}),
        );
    }
    let width = parse_positive_u32_field(map, "width")?.unwrap_or(320);
    let height = parse_positive_u32_field(map, "height")?.unwrap_or(240);
    let kernel = match parse_text_field(map, "kernel")? {
        None | Some("lanczos3") => KernelKind::Lanczos3,
        Some("nearest") => KernelKind::Nearest,
        Some("bilinear") => KernelKind::Bilinear,
        Some("bicubic") => KernelKind::Bicubic,
        Some(other) => return Err(format!("Unknown kernel {other:?}")),
    };
    let target_width = width
        .checked_mul(2)
        .ok_or_else(|| "the target picture width overflows 32-bit pixel geometry".to_string())?;
    let target_height = height
        .checked_mul(2)
        .ok_or_else(|| "the target picture height overflows 32-bit pixel geometry".to_string())?;
    let saved = crate::overrides::accelerator_options()?;
    let default_tile_w = (saved.1.min(target_width as usize)) as u32;
    let default_tile_h = (saved.1.min(target_height as usize)) as u32;
    let tile = TileShape::new(
        parse_positive_u32_field(map, "tile_width")?
            .unwrap_or(default_tile_w)
            .min(target_width),
        parse_positive_u32_field(map, "tile_height")?
            .unwrap_or(default_tile_h)
            .min(target_height),
    )?;
    let selection = disc_os_ffi::compute::JOB_DEVICE
        .with_borrow(Clone::clone)
        .or_else(|| crate::overrides::get_cli_override("accelerator").map(|(_, value)| value))
        .unwrap_or(saved.0);
    let report = if action == "dispatch" && selection == "cpu" {
        Vec::new()
    } else {
        disc_os_ffi::accel::accelerators()
    };
    let mut capabilities = capability_scan(&report);
    apply_selection(&mut capabilities, &report, &selection);
    let mut dispatch_policy = crate::memory_budget::shared_system_policy();
    crate::memory_budget::measure_accelerators_from(&mut dispatch_policy.capacity, &report);
    let mut out = serde_json::json!({
        "operation": "accel_kernels",
        "action": action,
        "platform": std::env::consts::OS,
        "budget": {
            "mode": dispatch_policy.mode.key(),
            "system_total_bytes": dispatch_policy.capacity.system_total,
            "system_ceiling_bytes": dispatch_policy.system_ceiling(),
            "accelerator_total_bytes": dispatch_policy.capacity.accelerator_total,
            "accelerator_available_bytes": dispatch_policy.capacity.accelerator_available,
            "accelerator_ceiling_bytes": dispatch_policy.accelerator_ceiling(),
            "unified": dispatch_policy.capacity.unified,
        },
        "devices": report
            .iter()
            .map(|accelerator| serde_json::json!({
                "kind": accelerator.device.kind.label(),
                "name": accelerator.device.name,
                "path": accelerator.device.path,
                "device_id": accelerator.dispatch_identity,
                "headroom_bytes": accelerator.headroom_bytes,
                "headroom_source": accelerator.headroom_source(),
                "backing": accelerator.backing.label(),
                "workgroup_source": if accelerator.workgroup.0 == 0 { "unmeasured" } else if cfg!(windows) { "feature-level limit" } else { "device attributes" },
                "device_bytes": accelerator.device_bytes,
                "available_bytes": accelerator.available_bytes,
                "shared_bytes": accelerator.shared_bytes,
                "unified": accelerator.unified,
                "vector_bytes": accelerator.vector_bytes,
                "workgroup": [
                    accelerator.workgroup.0,
                    accelerator.workgroup.1,
                    accelerator.workgroup.2,
                ],
            }))
            .collect::<Vec<_>>(),
        "engines": capabilities
            .iter()
            .map(|capability| serde_json::json!({
                "engine": capability.engine.label(),
                "device_id": capability.device_id,
                "verified": false,
                "present": capability.present,
                "enabled": capability.enabled,
                "eligible": capability.eligible(),
                "vector_bytes": capability.vector_bytes,
                "workgroup": [
                    capability.workgroup.0,
                    capability.workgroup.1,
                    capability.workgroup.2,
                ],
                "device_bytes": capability.device_bytes,
            }))
            .collect::<Vec<_>>(),
    });
    if action == "scan" {
        return Ok(out);
    }
    let graph = ComputeGraph::new(vec![GraphStage::new(kernel, target_width, target_height)?])?;
    if action == "bind" {
        let bindings = capabilities
            .iter()
            .map(|capability| {
                let engine = capability.engine;
                match bind(engine, 0, &graph, capability, tile) {
                    Ok(binding) => serde_json::json!({
                        "engine": engine.label(), "device_id": capability.device_id,
                        "bound": true, "executed": false,
                        "describe": binding.describe(), "nodes": binding.node_count(),
                    }),
                    Err(error) => serde_json::json!({
                        "engine": engine.label(), "device_id": capability.device_id,
                        "bound": false, "executed": false, "error": error.to_string(),
                    }),
                }
            })
            .collect::<Vec<_>>();
        out["tile"] = serde_json::json!({ "width": tile.width, "height": tile.height });
        out["graph"] = serde_json::json!({
            "stages": graph
                .stages()
                .iter()
                .map(|stage| serde_json::json!({
                    "kernel": stage.kernel.label(),
                    "target_width": stage.target_width,
                    "target_height": stage.target_height,
                }))
                .collect::<Vec<_>>(),
        });
        out["bindings"] = serde_json::json!(bindings);
        return Ok(out);
    }
    let source_spec = FrameSpec::new(FrameFormat::Gray8, width, height)?;
    let target = FrameSpec::new(FrameFormat::Gray8, target_width, target_height)?;
    let job = Job::begin(job_id)?;
    let grid = TileGrid::new(target_width, target_height, tile);
    if offset >= grid.count {
        return Err("receipt_offset exceeds the tile grid".into());
    }
    let page_end = offset.saturating_add(RECEIPT_PAGE).min(grid.count);
    let pair_bytes = target
        .bytes()
        .checked_mul(2)
        .ok_or("output pair size overflow")?;
    // At most two targets coexist. Workers write nonoverlapping output
    // slices directly. Only one page of JSON objects is materialized, after
    // the comparison plane is released. Include the object maps, key/value
    // storage and serialized copy in the page's peak estimate.
    let page_bytes = (page_end - offset) * 4096;
    let required_bytes = source_spec
        .bytes()
        .checked_add(
            pair_bytes.max(
                target
                    .bytes()
                    .checked_add(page_bytes)
                    .ok_or("receipt size overflow")?,
            ),
        )
        .ok_or("dispatch working set overflows 64 bits")?;
    let system_ceiling = dispatch_policy.system_ceiling();
    if required_bytes > system_ceiling {
        return Err(format!("dispatch requires {required_bytes} bytes, exceeding the {system_ceiling}-byte memory ceiling"));
    }
    let available = dispatch_policy.capacity.system_available;
    if available != 0 && required_bytes > available {
        return Err(format!("dispatch allocation failed: {required_bytes} bytes exceed measured host availability {available}"));
    }
    let _lease = crate::memory_budget::reserve_dispatch(&dispatch_policy, required_bytes, None)?;
    let source_len = usize::try_from(source_spec.bytes()).map_err(|_| {
        format!(
            "dispatch source allocation failed: {} bytes exceeds host address space",
            source_spec.bytes()
        )
    })?;
    let mut source_samples = Vec::new();
    source_samples.try_reserve_exact(source_len).map_err(|_| {
        format!(
            "dispatch source allocation failed: host could not allocate {} bytes",
            source_spec.bytes()
        )
    })?;
    for index in 0..u64::from(width) * u64::from(height) {
        if index % 65536 == 0 {
            check_cancel(&job.cancel)?;
        }
        let x = index % u64::from(width);
        let y = index / u64::from(width);
        source_samples.push(((x * 3 + y * 5) % 256) as u8);
    }
    let source = Frame::gray8(width, height, source_samples)?;
    let output =
        ReferenceExecutor::new(0).execute_grid(&source, &target, grid, kernel, &job.cancel)?;
    let comparison =
        ReferenceExecutor::new(1).execute_grid(&source, &target, grid, kernel, &job.cancel)?;
    let deterministic = output == comparison;
    drop(comparison);
    if !deterministic {
        return Err("reference workers produced different output".into());
    }
    let mut receipts = Vec::new();
    receipts
        .try_reserve_exact((page_end - offset) as usize)
        .map_err(|_| "receipt page allocation failed")?;
    for id in offset..page_end {
        check_cancel(&job.cancel)?;
        let region = grid.rect(id);
        let dispatch = KernelDispatch::new(
            id,
            kernel,
            SlotRef {
                slot: 0,
                generation: 0,
            },
            SlotRef {
                slot: 1,
                generation: 0,
            },
            region,
        )?;
        let resident = dispatch.resident_bytes(source.spec(), &target)?;
        receipts.push(serde_json::json!({
            "id": id, "kernel": kernel.label(),
            "region": { "x": region.x, "y": region.y, "width": region.width, "height": region.height },
            "resident_bytes": resident,
        }));
    }
    out["kernel"] = serde_json::json!(kernel.label());
    out["source"] = serde_json::json!({
        "format": source.spec().format().label(),
        "width": width,
        "height": height,
    });
    out["target"] = serde_json::json!({
        "format": target.format().label(),
        "width": target_width,
        "height": target_height,
    });
    out["tile"] = serde_json::json!({ "width": tile.width, "height": tile.height });
    out["receipt"] = serde_json::json!({
        "total_dispatches": grid.count,
        "receipt_offset": offset,
        "next_offset": (page_end < grid.count).then_some(page_end),
        "working_set_bytes": required_bytes,
        "output": {
            "planes": output.planes().len(),
            "bytes": output.spec().planes().iter().map(|layout| layout.bytes()).sum::<u64>(),
        },
        "deterministic": deterministic,
    });
    out["receipt"]["dispatches"] = serde_json::Value::Array(receipts);
    // Lower and execute the bound graph over bounded tiles when an eligible
    // accelerator is measured, enforcing R16 DispatchBudget, [0, 1]
    // normalization, numerical verification against the CPU reference, and
    // clean multi-engine failover before CPU fallback.
    out["execution"] = execute_bound(
        &capabilities,
        &report,
        &dispatch_policy,
        &graph,
        tile,
        &source,
        &target,
        &output,
        &job.cancel,
        |binding, kernel_kind, pixels, w, h, scale| {
            let rk = match kernel_kind {
                KernelKind::Nearest => disc_os_ffi::compute::ResampleKernel::Nearest,
                KernelKind::Bilinear => disc_os_ffi::compute::ResampleKernel::Bilinear,
                KernelKind::Bicubic => disc_os_ffi::compute::ResampleKernel::Bicubic,
                KernelKind::Lanczos3 => disc_os_ffi::compute::ResampleKernel::Lanczos3,
            };
            disc_os_ffi::compute::dispatch_bound_kernel(
                binding.launch(kernel_kind)?,
                rk,
                pixels,
                w,
                h,
                scale,
            )
        },
    );
    check_cancel(&job.cancel)?;
    Ok(out)
}

