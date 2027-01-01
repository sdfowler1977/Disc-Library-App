//! Tile-batching compute scheduler for NPU, GPU and CPU execution.
//!
//! The scheduler splits work tensors into owned tiles, carries INT8 and
//! FP16 quantization descriptors, routes each job across the NPU,
//! GPU, Vulkan and CPU engines, sizes batches against the R16 memory
//! budgets, and falls back to deterministic CPU execution when an engine is
//! absent, unsupported or failed.
//!
//! Tile splitting is owned: every tile carries its own copy of its window,
//! halo included, so no tile borrows from a source buffer that may outlive
//! the split. Reassembly writes each tile's core back by region, so the
//! assembled bytes never depend on the order the tiles arrive in.
//!
//! Routing is a pure function of the device profiles, the R16 budget policy
//! and the request: the same inputs always produce the same decision, and
//! the same failure always produces the same CPU fallback. The CPU baseline
//! is mandatory: routing synthesizes the CPU profile when no device report
//! names one, and CPU execution is bounded multicore with results assembled
//! in input order.
//!
//! The device profiles come from the operating system's accelerator report:
//! the adapters it names, the memory it measures, the compute preference it
//! ranks them under, and the machine-learning operator dispatch targets it
//! publishes. The report is read through the operating-system bindings, so
//! an accelerator the system does not report is absent and routing falls
//! through to the CPU baseline.
//!
//! Pure policy, arithmetic and owned-buffer computation over that report:
//! no rendering, no clock, no entropy, no external program and no unsafe
//! code.

use crate::memory_budget::BudgetPolicy;
use disc_os_ffi::accel::{
    Accelerator as OsAccelerator, ComputePreference as OsPreference, Kind as OsKind,
};

/// The module result alias.
pub type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// Element formats and 16-bit float conversion
// ---------------------------------------------------------------------------

/// The numeric format a tensor carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementFormat {
    /// Signed 8-bit integer codes under a quantization scale.
    Int8,
    /// 16-bit IEEE floating point.
    Float16,
}

/// The device format-mask bit that carries `Int8`.
pub const FORMAT_INT8: u8 = 1 << 0;
/// The device format-mask bit that carries `Float16`.
pub const FORMAT_FLOAT16: u8 = 1 << 1;
/// Every format an engine may carry.
pub const FORMAT_ALL: u8 = FORMAT_INT8 | FORMAT_FLOAT16;

impl ElementFormat {
    /// The bytes one element occupies.
    pub fn bytes_per_element(self) -> u64 {
        match self {
            ElementFormat::Int8 => 1,
            ElementFormat::Float16 => 2,
        }
    }

    /// The user-facing format label.
    pub fn label(self) -> &'static str {
        match self {
            ElementFormat::Int8 => "INT8",
            ElementFormat::Float16 => "FP16",
        }
    }

    /// The device format-mask bit that selects this format.
    pub fn mask_bit(self) -> u8 {
        match self {
            ElementFormat::Int8 => FORMAT_INT8,
            ElementFormat::Float16 => FORMAT_FLOAT16,
        }
    }
}

/// Encode a 32-bit float as 16-bit IEEE floating point bits.
///
/// Round to nearest, ties to even. Values beyond the 16-bit range become
/// infinity; values below half of the smallest subnormal become zero. NaN
/// keeps its sign and payload, with the quiet bit set.
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let source_exponent = ((bits >> 23) & 0xFF) as i32;
    let source_fraction = bits & 0x007F_FFFF;

    if source_exponent == 0xFF {
        if source_fraction == 0 {
            return sign | 0x7C00;
        }
        let payload = (((source_fraction >> 13) & 0x03FF) | 0x0200) as u16;
        return sign | 0x7C00 | payload;
    }
    if source_exponent == 0 && source_fraction == 0 {
        return sign;
    }

    // Represent the value as significand * 2^(exponent - 23) with the
    // implicit leading bit folded into the significand. A subnormal 32-bit
    // float carries an exponent of -126 rather than -127, so it is
    // normalized first.
    let (exponent, significand) = if source_exponent == 0 {
        let lead = 31 - source_fraction.leading_zeros();
        let sig = (source_fraction << (23 - lead)) as i64;
        (lead as i32 - 149, sig)
    } else {
        let sig = (source_fraction | (1 << 23)) as i64;
        (source_exponent - 127, sig)
    };

    if exponent >= -14 {
        // A normal 16-bit result keeps 10 mantissa bits: drop 13 bits with
        // round-half-to-even, and a carry out of the significand bumps the
        // exponent.
        let shift = 13u32;
        let mut kept = significand >> shift;
        let remainder = significand & ((1i64 << shift) - 1);
        let half = 1i64 << (shift - 1);
        if remainder > half || (remainder == half && kept & 1 == 1) {
            kept += 1;
        }
        let mut biased = exponent + 15;
        if kept == 1 << 11 {
            kept = 1 << 10;
            biased += 1;
        }
        if biased >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((biased as u16) << 10) | ((kept & 0x03FF) as u16);
    }

    // A subnormal 16-bit result or zero: m * 2^-24. Below an exponent of
    // -26 every value is under half of the smallest subnormal and becomes
    // a signed zero without any shift.
    if exponent < -26 {
        return sign;
    }
    let shift = (-exponent - 1) as u32;
    let mut mantissa = significand >> shift;
    let remainder = significand & ((1i64 << shift) - 1);
    let half = 1i64 << (shift - 1);
    if remainder > half || (remainder == half && mantissa & 1 == 1) {
        mantissa += 1;
    }
    if mantissa >= 1024 {
        // Rounding up reached the smallest normal.
        return sign | (1u16 << 10);
    }
    sign | (mantissa as u16)
}

/// Decode 16-bit IEEE floating point bits as a 32-bit float.
///
/// Subnormals normalize into the 32-bit normal range. A NaN keeps its sign
/// and payload, with the quiet bit set.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exponent = ((bits >> 10) & 0x1F) as u32;
    let fraction = (bits & 0x03FF) as u32;
    match exponent {
        0 => {
            if fraction == 0 {
                return f32::from_bits(sign);
            }
            // A subnormal 16-bit float: fraction * 2^-24. Normalize the
            // leading one into the 32-bit implicit-bit position.
            let lead = 31 - fraction.leading_zeros();
            let mantissa = (fraction & ((1u32 << lead) - 1)) << (23 - lead);
            let biased = lead + 103;
            f32::from_bits(sign | (biased << 23) | mantissa)
        }
        0x1F => {
            if fraction == 0 {
                return f32::from_bits(sign | 0x7F80_0000);
            }
            f32::from_bits(sign | 0x7F80_0000 | ((fraction << 13) | (1 << 22)))
        }
        _ => {
            let biased = exponent + 112;
            f32::from_bits(sign | (biased << 23) | (fraction << 13))
        }
    }
}

// ---------------------------------------------------------------------------
// Quantization descriptors
// ---------------------------------------------------------------------------

/// A quantization descriptor: how a tensor's numbers are encoded.
///
/// An INT8 descriptor maps real values to signed 8-bit codes through a
/// per-channel scale and zero point: the code is `round(value / scale) +
/// zero_point`, clamped to the code range, and dequantization is `(code -
/// zero_point) * scale`. A FLOAT16 descriptor carries IEEE binary16 values
/// with no codes: its scale is one and its zero point zero.
///
/// Descriptors validate at construction; an invalid scale, zero point or
/// channel layout is refused rather than carried.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantizationDescriptor {
    format: ElementFormat,
    scales: Vec<f32>,
    zero_points: Vec<i32>,
}

fn check_scale(scale: f32) -> R<()> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(format!("scale {scale} must be a positive finite value"));
    }
    Ok(())
}

fn check_zero_point(zero_point: i32) -> R<()> {
    if !(-128..=127).contains(&zero_point) {
        return Err(format!("zero point {zero_point} is outside the code range"));
    }
    Ok(())
}

impl QuantizationDescriptor {
    /// A per-tensor INT8 descriptor with a zero point of zero.
    pub fn int8(scale: f32) -> R<Self> {
        Self::int8_with_zero_point(scale, 0)
    }

    /// A per-tensor INT8 descriptor with an explicit zero point.
    pub fn int8_with_zero_point(scale: f32, zero_point: i32) -> R<Self> {
        check_scale(scale)?;
        check_zero_point(zero_point)?;
        Ok(Self {
            format: ElementFormat::Int8,
            scales: vec![scale],
            zero_points: vec![zero_point],
        })
    }

    /// A per-channel INT8 descriptor. Scales and zero points carry one
    /// entry per channel and must be parallel and non-empty.
    pub fn int8_per_channel(scales: &[f32], zero_points: &[i32]) -> R<Self> {
        if scales.is_empty() {
            return Err("a per-channel descriptor needs at least one channel".to_string());
        }
        if scales.len() != zero_points.len() {
            return Err(format!(
                "{} scales but {} zero points",
                scales.len(),
                zero_points.len()
            ));
        }
        for &scale in scales {
            check_scale(scale)?;
        }
        for &zero_point in zero_points {
            check_zero_point(zero_point)?;
        }
        Ok(Self {
            format: ElementFormat::Int8,
            scales: scales.to_vec(),
            zero_points: zero_points.to_vec(),
        })
    }

    /// A FLOAT16 descriptor. Always valid: binary16 carries no codes.
    pub fn float16() -> Self {
        Self {
            format: ElementFormat::Float16,
            scales: vec![1.0],
            zero_points: vec![0],
        }
    }

    /// The element format.
    pub fn format(&self) -> ElementFormat {
        self.format
    }

    /// The bytes one element occupies.
    pub fn bytes_per_element(&self) -> u64 {
        self.format.bytes_per_element()
    }

    /// The channel count. One channel means per-tensor quantization.
    pub fn channels(&self) -> usize {
        self.scales.len()
    }

    /// Whether the descriptor quantizes per tensor rather than per channel.
    pub fn is_per_tensor(&self) -> bool {
        self.scales.len() == 1
    }

    /// The scale of one channel.
    pub fn scale(&self, channel: usize) -> R<f32> {
        self.scales
            .get(channel)
            .copied()
            .ok_or_else(|| channel_error(channel, self.scales.len()))
    }

    /// The zero point of one channel.
    pub fn zero_point(&self, channel: usize) -> R<i32> {
        self.zero_points
            .get(channel)
            .copied()
            .ok_or_else(|| channel_error(channel, self.zero_points.len()))
    }

    /// Encode one value as an INT8 code: round to nearest with ties away
    /// from zero, then clamp to the code range. A FLOAT16 descriptor
    /// carries no codes and refuses. NaN refuses; infinities clamp.
    pub fn quantize(&self, value: f32, channel: usize) -> R<i8> {
        if self.format != ElementFormat::Int8 {
            return Err("a float16 descriptor carries no integer codes".to_string());
        }
        let scale = self.scale(channel)?;
        let zero_point = self.zero_point(channel)?;
        let scaled = value / scale + zero_point as f32;
        if scaled.is_nan() {
            return Err("a NaN value cannot be quantized to an integer code".to_string());
        }
        Ok(scaled.round().clamp(-128.0, 127.0) as i8)
    }

    /// Decode one INT8 code back to the real value it stands for.
    pub fn dequantize(&self, code: i8, channel: usize) -> R<f32> {
        if self.format != ElementFormat::Int8 {
            return Err("a float16 descriptor carries no integer codes".to_string());
        }
        let scale = self.scale(channel)?;
        let zero_point = self.zero_point(channel)?;
        Ok((code as f32 - zero_point as f32) * scale)
    }
}

fn channel_error(channel: usize, count: usize) -> String {
    format!("channel {channel} is outside the {count} channels")
}

// ---------------------------------------------------------------------------
// Tensor shapes and specs
// ---------------------------------------------------------------------------

/// The shape of a work tensor: a row-major list of dimension lengths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorShape {
    /// Dimension lengths, outermost first. An empty shape is a scalar.
    pub dims: Vec<u32>,
}

impl TensorShape {
    /// A shape from dimension lengths.
    pub fn new(dims: Vec<u32>) -> Self {
        Self { dims }
    }

    /// The number of dimensions.
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// The element count. The product is checked; overflow is an error
    /// rather than a wrapped count. An empty shape holds one element.
    pub fn elements(&self) -> R<u64> {
        let mut total: u64 = 1;
        for &dim in &self.dims {
            total = total.checked_mul(u64::from(dim)).ok_or_else(|| {
                "tensor element count overflows 64 bits".to_string()
            })?;
        }
        Ok(total)
    }

    /// The tiling geometry: leading slices, plane width and plane height.
    ///
    /// Tile splitting works on the last two dimensions. The leading
    /// dimensions fold into the slice count, one tile grid per slice. A
    /// scalar shape is one slice of one element; a rank-one shape is one
    /// slice of its single dimension. The invariant `slices * width *
    /// height == elements` always holds.
    pub fn tiling(&self) -> R<(u64, u32, u32)> {
        let rank = self.dims.len();
        let slices = match rank {
            0 | 1 => 1,
            _ => {
                let mut product: u64 = 1;
                for &dim in &self.dims[..rank - 2] {
                    product = product
                        .checked_mul(u64::from(dim))
                        .ok_or_else(|| "slice count overflows 64 bits".to_string())?;
                }
                product
            }
        };
        let (width, height) = match rank {
            0 => (1, 1),
            1 => (self.dims[0], 1),
            _ => (self.dims[rank - 2], self.dims[rank - 1]),
        };
        Ok((slices, width, height))
    }
}

/// A work tensor: a shape plus the quantization its bytes carry.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorSpec {
    /// The tensor shape.
    pub shape: TensorShape,
    /// The quantization descriptor of the tensor.
    pub quant: QuantizationDescriptor,
}

impl TensorSpec {
    /// A spec from a shape and a quantization descriptor.
    pub fn new(shape: TensorShape, quant: QuantizationDescriptor) -> Self {
        Self { shape, quant }
    }

    /// The element count of the tensor.
    pub fn elements(&self) -> R<u64> {
        self.shape.elements()
    }

    /// The byte count of the tensor: elements times the element width.
    /// The product is checked; overflow is an error.
    pub fn bytes(&self) -> R<u64> {
        let elements = self.elements()?;
        elements
            .checked_mul(self.quant.bytes_per_element())
            .ok_or_else(|| "tensor byte count overflows 64 bits".to_string())
    }
}

// ---------------------------------------------------------------------------
// Owned tile splitting
// ---------------------------------------------------------------------------

/// The core tile geometry: a width and a height in elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileShape {
    /// The core width in elements.
    pub width: u32,
    /// The core height in elements.
    pub height: u32,
}

impl TileShape {
    /// A tile shape. Both extents must be at least one element.
    pub fn new(width: u32, height: u32) -> R<Self> {
        if width == 0 || height == 0 {
            return Err("a tile needs at least one element in both extents".to_string());
        }
        Ok(Self { width, height })
    }
}

/// One tile's placement: where its core sits in the plane and which owned
/// window, halo included, the tile carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRegion {
    /// The row-major tile index across the whole split.
    pub index: u64,
    /// The leading slice this tile covers.
    pub slice: u64,
    /// The tile grid column and row.
    pub column: u32,
    pub row: u32,
    /// The core origin and extent in plane elements.
    pub core_x: u32,
    pub core_y: u32,
    pub core_width: u32,
    pub core_height: u32,
    /// The halo extent the tile carries, after clamping at the plane edge.
    pub halo: u32,
    /// The owned window origin and extent in plane elements: the core grown
    /// by the clamped halo. The core always sits inside the owned window.
    pub owned_x: u32,
    pub owned_y: u32,
    pub owned_width: u32,
    pub owned_height: u32,
}

impl TileRegion {
    /// The core bytes at the given element width.
    pub fn core_bytes(&self, bytes_per_element: u64) -> u64 {
        u64::from(self.core_width) * u64::from(self.core_height) * bytes_per_element
    }

    /// The owned bytes at the given element width.
    pub fn owned_bytes(&self, bytes_per_element: u64) -> u64 {
        u64::from(self.owned_width) * u64::from(self.owned_height) * bytes_per_element
    }
}

/// A tile that owns its data: the owned window, copied out of the source,
/// halo included. Nothing in a tile borrows from the source buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedTile {
    /// Where the tile sits and which window it carries.
    pub region: TileRegion,
    /// The owned window, row-major, at the tensor's element width.
    pub bytes: Vec<u8>,
}

/// Tile grid accounting for one split.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileSplitPlan {
    /// The tile shape every core uses.
    pub tile: TileShape,
    /// The halo extent requested on all four sides.
    pub halo: u32,
    /// The tile grid columns and rows.
    pub columns: u32,
    pub rows: u32,
    /// The leading slices the split covers.
    pub slices: u64,
    /// The total tile count: slices times columns times rows.
    pub tile_count: u64,
    /// The core bytes across every tile: the tensor's own byte count.
    pub core_bytes: u64,
    /// The owned bytes across every tile: the tensor plus the duplicated
    /// halo.
    pub owned_bytes: u64,
}

/// The full result of splitting one tensor: the plan plus the owned tiles.
#[derive(Clone, Debug, PartialEq)]
pub struct TileSplit {
    /// The tile grid, halo and byte accounting.
    pub plan: TileSplitPlan,
    /// The owned tiles in row-major order: slice, then row, then column.
    pub tiles: Vec<OwnedTile>,
}

/// Split a tensor buffer into owned tiles.
///
/// The buffer must carry exactly the tensor's bytes. Every core tile covers
/// the plane exactly once; the owned window of each tile is its core grown
/// by the halo and clamped to the plane, so border tiles carry less halo
/// than interior ones. An empty tensor splits into zero tiles.
pub fn split_owned(data: &[u8], spec: &TensorSpec, tile: TileShape, halo: u32) -> R<TileSplit> {
    let bytes_per_element = spec.quant.bytes_per_element();
    let expected = spec.bytes()?;
    if data.len() as u64 != expected {
        return Err(format!(
            "buffer holds {} bytes but the tensor expects {expected}",
            data.len()
        ));
    }
    let (slices, width, height) = spec.shape.tiling()?;
    let columns = if width == 0 {
        0
    } else {
        width.div_ceil(tile.width)
    };
    let rows = if height == 0 {
        0
    } else {
        height.div_ceil(tile.height)
    };
    let tile_count = slices
        .checked_mul(u64::from(columns))
        .and_then(|count| count.checked_mul(u64::from(rows)))
        .ok_or_else(|| "tile count overflows 64 bits".to_string())?;

    let plane_elements = u64::from(width) * u64::from(height);
    let mut tiles: Vec<OwnedTile> = Vec::new();
    let mut owned_bytes: u64 = 0;
    let mut index: u64 = 0;
    for slice in 0..slices {
        let slice_base = slice * plane_elements;
        for row in 0..rows {
            let core_y = row * tile.height;
            let core_height = tile.height.min(height - core_y);
            let halo_top = halo.min(core_y);
            let halo_bottom = halo.min(height - (core_y + core_height));
            let owned_y = core_y - halo_top;
            let owned_height = core_height + halo_top + halo_bottom;
            for column in 0..columns {
                let core_x = column * tile.width;
                let core_width = tile.width.min(width - core_x);
                let halo_left = halo.min(core_x);
                let halo_right = halo.min(width - (core_x + core_width));
                let owned_x = core_x - halo_left;
                let owned_width = core_width + halo_left + halo_right;
                let region = TileRegion {
                    index,
                    slice,
                    column,
                    row,
                    core_x,
                    core_y,
                    core_width,
                    core_height,
                    halo,
                    owned_x,
                    owned_y,
                    owned_width,
                    owned_height,
                };
                // Copy the owned window out of the source, row by row.
                // Every index stays under `expected`, which equals the
                // buffer length, so the usize conversions are lossless.
                let mut bytes = Vec::with_capacity(region.owned_bytes(bytes_per_element) as usize);
                for y in owned_y..owned_y + owned_height {
                    let row_start =
                        (slice_base + u64::from(y) * u64::from(width) + u64::from(owned_x))
                            as usize
                            * bytes_per_element as usize;
                    let row_len = u64::from(owned_width) * bytes_per_element;
                    bytes.extend_from_slice(&data[row_start..row_start + row_len as usize]);
                }
                owned_bytes += region.owned_bytes(bytes_per_element);
                tiles.push(OwnedTile { region, bytes });
                index += 1;
            }
        }
    }

    let plan = TileSplitPlan {
        tile,
        halo,
        columns,
        rows,
        slices,
        tile_count,
        core_bytes: expected,
        owned_bytes,
    };
    Ok(TileSplit { plan, tiles })
}

/// Reassemble a split back into tensor bytes, in the tensor's own
/// quantization.
///
/// Each tile contributes its core window; halo copies are dropped. Every
/// element must be covered exactly once, so a split with a gap or an
/// overlapping core is refused rather than silently merged. The result does
/// not depend on the order the tiles appear in.
pub fn reassemble(split: &TileSplit, spec: &TensorSpec) -> R<Vec<u8>> {
    assemble_tiles(&split.tiles, spec, &spec.quant)
}

/// Assemble tiles into a tensor buffer whose elements are encoded by
/// `out`. The tile byte buffers are checked against the output element
/// width, not the source one, so a split whose tiles were converted to
/// another quantization assembles into the target format.
fn assemble_tiles(tiles: &[OwnedTile], spec: &TensorSpec, out: &QuantizationDescriptor) -> R<Vec<u8>> {
    let elements = spec.elements()?;
    let out_bpe = out.bytes_per_element() as usize;
    let (slices, width, height) = spec.shape.tiling()?;
    let plane_elements = u64::from(width) * u64::from(height);

    let mut output = vec![0u8; elements as usize * out_bpe];
    // One coverage byte per element: zero means a gap, two means an
    // overlap. Halos may overlap freely; only cores are counted.
    let mut covered = vec![0u8; elements as usize];

    for tile in tiles {
        let region = &tile.region;
        if region.slice >= slices {
            return Err(format!(
                "tile {} references slice {} outside the {slices} slices",
                region.index, region.slice
            ));
        }
        let core_right = region
            .core_x
            .checked_add(region.core_width)
            .is_some_and(|right| right <= width);
        let core_bottom = region
            .core_y
            .checked_add(region.core_height)
            .is_some_and(|bottom| bottom <= height);
        if !core_right || !core_bottom {
            return Err(format!(
                "tile {} places its core outside the {width}x{height} plane",
                region.index
            ));
        }
        let window_bytes =
            region.owned_width as usize * region.owned_height as usize * out_bpe;
        if tile.bytes.len() != window_bytes {
            return Err(format!(
                "tile {} carries {} bytes but its owned window holds {window_bytes}",
                region.index,
                tile.bytes.len()
            ));
        }
        for y in 0..region.core_height {
            let plane_y = region.core_y + y;
            let owned_row = plane_y - region.owned_y;
            for x in 0..region.core_width {
                let plane_x = region.core_x + x;
                let owned_x = plane_x - region.owned_x;
                let plane_index =
                    region.slice * plane_elements + u64::from(plane_y) * u64::from(width)
                        + u64::from(plane_x);
                let source = (owned_row as usize * region.owned_width as usize + owned_x as usize)
                    * out_bpe;
                let target = plane_index as usize * out_bpe;
                output[target..target + out_bpe]
                    .copy_from_slice(&tile.bytes[source..source + out_bpe]);
                covered[plane_index as usize] = covered[plane_index as usize].saturating_add(1);
            }
        }
    }

    if let Some(index) = covered.iter().position(|&count| count == 0) {
        return Err(format!("element {index} is covered by no tile"));
    }
    if let Some(index) = covered.iter().position(|&count| count > 1) {
        return Err(format!("element {index} is covered by more than one tile"));
    }
    Ok(output)
}

// ---------------------------------------------------------------------------
// Quantization conversion
// ---------------------------------------------------------------------------

fn decode_element(quant: &QuantizationDescriptor, bytes: &[u8], channel: usize) -> R<f32> {
    match quant.format() {
        ElementFormat::Int8 => quant.dequantize(bytes[0] as i8, channel),
        ElementFormat::Float16 => {
            let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
            Ok(f16_bits_to_f32(bits))
        }
    }
}

fn encode_element(quant: &QuantizationDescriptor, value: f32, channel: usize) -> R<Vec<u8>> {
    match quant.format() {
        ElementFormat::Int8 => Ok(vec![quant.quantize(value, channel)? as u8]),
        ElementFormat::Float16 => Ok(f32_to_f16_bits(value).to_le_bytes().to_vec()),
    }
}

/// Convert a whole tensor buffer from one quantization to another.
///
/// This is the reference path the CPU fallback must match bit for bit: the
/// channel of an element is its plane column modulo the channel count, on
/// both the source and the target side. INT8 codes decode through their
/// scale and zero point, FLOAT16 bits decode through IEEE binary16, and
/// every value re-encodes through the target descriptor.
pub fn convert_tensor(
    input: &TensorSpec,
    data: &[u8],
    to: &QuantizationDescriptor,
) -> R<Vec<u8>> {
    let elements = input.shape.elements()?;
    let (_, width, _) = input.shape.tiling()?;
    let source_bpe = input.quant.bytes_per_element();
    let target_bpe = to.bytes_per_element();
    if data.len() as u64 != elements * source_bpe {
        return Err(format!(
            "buffer holds {} bytes but the tensor expects {}",
            data.len(),
            elements * source_bpe
        ));
    }
    let mut output = Vec::with_capacity(elements as usize * target_bpe as usize);
    for index in 0..elements {
        let column = index % u64::from(width);
        let channel = column as usize;
        let value = decode_element(
            &input.quant,
            &data[index as usize * source_bpe as usize..],
            channel % input.quant.channels(),
        )?;
        output.extend_from_slice(&encode_element(
            to,
            value,
            channel % to.channels(),
        )?);
    }
    Ok(output)
}

/// Convert one tile's owned window from one quantization to another, cell
/// by cell. Every cell keeps its own plane position, so the halo copies -
/// duplicates of neighbouring cells - convert to exactly the values those
/// neighbours produce for them; reassembly reads only the cores, so the
/// halo cells ride through the window without being interpreted.
fn convert_tile(
    from: &QuantizationDescriptor,
    tile: &OwnedTile,
    to: &QuantizationDescriptor,
) -> R<Vec<u8>> {
    let region = &tile.region;
    let source_bpe = from.bytes_per_element() as usize;
    let target_bpe = to.bytes_per_element() as usize;
    let mut output = Vec::with_capacity(
        region.owned_width as usize * region.owned_height as usize * target_bpe,
    );
    for y in 0..region.owned_height {
        for x in 0..region.owned_width {
            let source =
                (y as usize * region.owned_width as usize + x as usize) * source_bpe;
            let column = region.owned_x + x;
            let value = decode_element(
                from,
                &tile.bytes[source..source + source_bpe],
                column as usize % from.channels(),
            )?;
            output.extend_from_slice(&encode_element(to, value, column as usize % to.channels())?);
        }
    }
    Ok(output)
}

/// Split one sample, convert every tile through the CPU, and reassemble.
///
/// The tile geometry never changes an element's value: cores tile the plane
/// exactly once and conversion is element-wise, so the result matches
/// `convert_tensor` on the same sample bit for bit.
fn convert_sample_owned(
    input: &TensorSpec,
    tile: TileShape,
    halo: u32,
    sample: &[u8],
    to: &QuantizationDescriptor,
) -> R<Vec<u8>> {
    let split = split_owned(sample, input, tile, halo)?;
    let mut converted: Vec<OwnedTile> = Vec::with_capacity(split.tiles.len());
    for tile in &split.tiles {
        let bytes = convert_tile(&input.quant, tile, to)?;
        converted.push(OwnedTile {
            region: tile.region,
            bytes,
        });
    }
    assemble_tiles(&converted, input, to)
}

// ---------------------------------------------------------------------------
// Dispatch routing
// ---------------------------------------------------------------------------

/// One of the execution engines the scheduler routes across. The variant
/// order is the default dispatch preference: the NPU first, the CPU
/// baseline last.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Engine {
    /// The neural processor: quantized graph execution.
    Npu,
    /// The graphics-compute path.
    Gpu,
    /// The Vulkan compute path.
    Vulkan,
    /// Graphics compute through the platform's actual device backend.
    Graphics,
    /// The general-purpose CPU baseline.
    Cpu,
}

impl Engine {
    /// The user-facing engine label.
    pub fn label(self) -> &'static str {
        match self {
            Engine::Npu => "NPU",
            Engine::Gpu => "GPU",
            Engine::Vulkan => "Vulkan",
            Engine::Graphics => "GPU compute",
            Engine::Cpu => "CPU",
        }
    }
}

/// Which memory pool an engine's budget draws from (R16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryPool {
    /// System memory, under the system ceiling.
    System,
    /// Device-local memory, under the accelerator ceiling.
    Accelerator,
    /// One coherent pool shared by CPU and accelerator, counted once.
    Unified,
}

/// What one discovered device reports to the router.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceProfile {
    pub device_id: Option<String>,
    /// The engine the device offers.
    pub engine: Engine,
    /// Whether the device was discovered on this system.
    pub present: bool,
    /// Whether the user has left the device enabled.
    pub enabled: bool,
    /// The format mask: `FORMAT_INT8` and `FORMAT_FLOAT16` bits.
    pub format_mask: u8,
    /// The memory pool the device draws from.
    pub pool: MemoryPool,
    /// Measured device-local memory in bytes. Zero when the device is
    /// system-backed or unmeasured; a non-zero figure additionally caps
    /// the budget the pool ceiling would allow.
    pub device_bytes: u64,
}

impl DeviceProfile {
    /// The CPU baseline profile: present, enabled, every format, system
    /// memory. This is the profile routing synthesizes when no device
    /// report names a CPU: the multicore CPU baseline is mandatory and
    /// routing must always have a last resort.
    pub fn cpu() -> Self {
        Self {
            device_id: None,
            engine: Engine::Cpu,
            present: true,
            enabled: true,
            format_mask: FORMAT_ALL,
            pool: MemoryPool::System,
            device_bytes: 0,
        }
    }

    /// An accelerator profile. A coherent device sets `unified`, which
    /// counts its memory once as the shared pool rather than independently
    /// as device and system memory.
    pub fn accelerator(engine: Engine, format_mask: u8, device_bytes: u64, unified: bool) -> Self {
        Self {
            device_id: None,
            engine,
            present: true,
            enabled: true,
            format_mask,
            pool: if unified {
                MemoryPool::Unified
            } else {
                MemoryPool::Accelerator
            },
            device_bytes,
        }
    }

    /// Whether the device carries the given format.
    pub fn supports(&self, format: ElementFormat) -> bool {
        self.format_mask & format.mask_bit() != 0
    }
}

// ---------------------------------------------------------------------------
// The operating system's accelerator report
// ---------------------------------------------------------------------------

/// The accelerators the operating system reports.
///
/// The report is read through the operating-system bindings: it names the
/// devices, the memory the system measures, the compute preference it ranks
/// them under, and the machine-learning operator dispatch targets it
/// publishes. A machine that reports no accelerator still gets the CPU
/// baseline.
pub fn os_accelerators() -> Vec<OsAccelerator> {
    disc_os_ffi::accel::accelerators()
}

/// The engine an operating-system accelerator drives, when the product has
/// one for it.
///
/// A neural-processor device makes the quantized neural path available. A
/// graphics device the system exposes for compute work makes the
/// graphics-compute path available. A graphics device the system does not
/// expose for compute work makes no engine: the report is never stretched
/// to claim a path the system does not offer.
pub fn engine_for(accelerator: &OsAccelerator) -> Option<Engine> {
    match accelerator.device.kind {
        OsKind::Npu => Some(Engine::Npu),
        OsKind::Gpu if accelerator.compute => Some(graphics_engine()),
        OsKind::Gpu => None,
    }
}

/// The graphics-compute engine the platform provides.
fn graphics_engine() -> Engine {
    #[cfg(windows)]
    {
        Engine::Gpu
    }
    #[cfg(not(windows))]
    {
        Engine::Graphics
    }
}

/// The formats an engine carries.
fn formats_for(engine: Engine) -> u8 {
    match engine {
        // The neural path executes quantized graphs.
        Engine::Npu => FORMAT_INT8,
        // The graphics-compute paths carry half-precision and quantized
        // tensors.
        _ => FORMAT_ALL,
    }
}

/// The router's device profiles, built from the operating system's
/// accelerator report.
///
/// The system's compute preference sets the order: the adapter it ranks
/// first for compute work comes first, so a discrete graphics adapter
/// governs the graphics-compute engine ahead of an integrated one. The
/// router checks every profile in preference order, including additional
/// devices of a class when an earlier candidate cannot admit a sample.
pub fn device_profiles(report: &[OsAccelerator]) -> Vec<DeviceProfile> {
    let mut ordered: Vec<&OsAccelerator> = report.iter().collect();
    ordered.sort_by_key(|accelerator| match accelerator.preference {
        OsPreference::HighPerformance => 0,
        OsPreference::Unspecified => 1,
        OsPreference::MinimumPower => 2,
    });
    ordered
        .into_iter()
        .filter_map(|accelerator| {
            let engine = engine_for(accelerator)?;
            if accelerator.backing == disc_os_ffi::accel::MemoryBacking::Unknown {
                return None;
            }
            let mut profile = DeviceProfile::accelerator(
                engine,
                formats_for(engine),
                accelerator.device_bytes,
                accelerator.unified,
            );
            profile.device_id = accelerator.dispatch_id();
            Some(profile)
        })
        .collect()
}

/// One job the scheduler must route and size.
#[derive(Clone, Debug, PartialEq)]
pub struct ComputeRequest {
    /// The caller-chosen job identifier, carried through to the plan.
    pub id: u64,
    /// The input tensor.
    pub input: TensorSpec,
    /// The output tensor.
    pub output: TensorSpec,
    /// The largest batch the caller is willing to run.
    pub max_batch: u32,
    /// An engine the caller prefers. Honored when the engine is eligible;
    /// routing still falls through to the default order when it is not.
    pub preferred: Option<Engine>,
}

impl ComputeRequest {
    /// The bytes one sample holds: the input tensor plus the output tensor.
    pub fn per_sample_bytes(&self) -> R<u64> {
        let input = self.input.bytes()?;
        let output = self.output.bytes()?;
        input
            .checked_add(output)
            .ok_or_else(|| "per-sample footprint overflows 64 bits".to_string())
    }
}

/// Why an engine was passed over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkipReason {
    /// The device was not discovered.
    NotPresent,
    /// The user disabled the device.
    Disabled,
    /// The device does not carry the job's input or output format.
    FormatUnsupported,
    /// Even one sample does not fit the device's budget.
    OverBudget,
    /// The engine was excluded before the scan, as the source of a
    /// relocation.
    Excluded,
}

impl SkipReason {
    /// The user-facing reason label.
    pub fn label(self) -> &'static str {
        match self {
            SkipReason::NotPresent => "not present",
            SkipReason::Disabled => "disabled",
            SkipReason::FormatUnsupported => "format unsupported",
            SkipReason::OverBudget => "over budget",
            SkipReason::Excluded => "excluded",
        }
    }
}

/// One engine the route passed over, with the reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Skipped {
    /// The engine passed over.
    pub engine: Engine,
    /// Why it was passed over.
    pub reason: SkipReason,
}

/// What moved a job off an engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelocationCause {
    /// The engine reported an execution failure.
    ExecutionFailed,
    /// The engine was withdrawn after the route was made.
    Withdrawn,
}

impl RelocationCause {
    /// The user-facing cause label.
    pub fn label(self) -> &'static str {
        match self {
            RelocationCause::ExecutionFailed => "execution failed",
            RelocationCause::Withdrawn => "withdrawn",
        }
    }
}

/// Why a job left its first-choice engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Relocation {
    /// The engine the job was first routed to.
    pub from: Engine,
    /// The engine the job moved to.
    pub to: Engine,
    /// What moved it.
    pub cause: RelocationCause,
}

/// The outcome of routing: the engine, the batch the budget allows, and
/// every engine the route passed over.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteDecision {
    pub device_id: Option<String>,
    /// The chosen engine.
    pub engine: Engine,
    /// The batch size the budget allows, at least one.
    pub batch: u32,
    /// The bytes one sample holds.
    pub per_sample_bytes: u64,
    /// The budget the batch was sized against.
    pub budget_bytes: u64,
    /// The engines the route passed over, in engine order.
    pub skipped: Vec<Skipped>,
    /// Whether the caller's preferred engine was honored over the default
    /// order. False when the preference matched the default choice or was
    /// not eligible.
    pub preferred_honored: bool,
    /// The move off a failed or withdrawn engine, when the route is a
    /// fallback.
    pub relocated: Option<Relocation>,
}

impl RouteDecision {
    /// A diagnostics line for the decision.
    pub fn describe(&self) -> String {
        let mut line = format!(
            "{} batch {} ({} bytes per sample, {} bytes budget)",
            self.engine.label(),
            self.batch,
            self.per_sample_bytes,
            self.budget_bytes
        );
        if let Some(relocation) = self.relocated {
            line.push_str(&format!(
                "; relocated from {} ({})",
                relocation.from.label(),
                relocation.cause.label()
            ));
        }
        for skipped in &self.skipped {
            line.push_str(&format!(
                "; skipped {} ({})",
                skipped.engine.label(),
                skipped.reason.label()
            ));
        }
        line
    }
}

/// Routing could not place the job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RouteError {
    /// The request is malformed.
    Invalid(String),
    /// No engine can carry the job; every engine's reason is recorded.
    NoEligibleEngine {
        /// Why each engine was passed over.
        skipped: Vec<Skipped>,
    },
}

impl std::fmt::Display for RouteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RouteError::Invalid(reason) => write!(f, "invalid compute request: {reason}"),
            RouteError::NoEligibleEngine { skipped } => {
                let reasons: Vec<String> = skipped
                    .iter()
                    .map(|skip| {
                        format!("{} ({})", skip.engine.label(), skip.reason.label())
                    })
                    .collect();
                write!(f, "no eligible engine: {}", reasons.join(", "))
            }
        }
    }
}

impl std::error::Error for RouteError {}

/// The largest batch whose samples all fit the budget.
///
/// `None` when even one sample does not fit. A zero-byte sample always
/// fits: the batch is the caller's maximum.
pub fn largest_batch(per_sample_bytes: u64, budget_bytes: u64, max_batch: u32) -> Option<u32> {
    if per_sample_bytes == 0 {
        return Some(max_batch);
    }
    let fits = budget_bytes / per_sample_bytes;
    if fits == 0 {
        return None;
    }
    Some(fits.min(u64::from(max_batch)) as u32)
}

/// The dispatch router: device profiles plus the R16 budget policy.
///
/// Routing is a pure function of those inputs and the request. Engines are
/// considered in their fixed order - NPU, GPU, Vulkan, CPU -
/// and an engine is eligible when it is present, enabled, carries both the
/// job's input and output formats, and its budget holds at least one
/// sample. The same inputs always produce the same decision.
#[derive(Clone, Debug)]
pub struct ComputeRouter {
    devices: Vec<DeviceProfile>,
    policy: BudgetPolicy,
}

impl ComputeRouter {
    /// Build a router. The first profile reported for an engine governs
    /// that engine; later duplicates are ignored.
    pub fn new(devices: Vec<DeviceProfile>, policy: BudgetPolicy) -> Self {
        Self { devices, policy }
    }

    /// Build a router over the accelerators the operating system reports.
    pub fn from_os_report(report: &[OsAccelerator], policy: BudgetPolicy) -> Self {
        Self::new(device_profiles(report), policy)
    }

    /// The device profiles.
    pub fn devices(&self) -> &[DeviceProfile] {
        &self.devices
    }

    /// The R16 budget policy.
    pub fn policy(&self) -> &BudgetPolicy {
        &self.policy
    }

    /// The budget an engine's batch is sized against: the ceiling of the
    /// pool the engine draws from, additionally bounded by the mode-governed
    /// per-device share (`device_ceiling(measured)`: 50% in Standard,
    /// reserve-preserving in Performance, full measured memory in YOLO). A
    /// coherent pool is counted once, as the single combined ceiling. When
    /// the accelerator pool aggregate is genuinely unmeasured
    /// (`accelerator_total == 0`) but the device itself reports memory, the
    /// device's own mode-governed share stands in so an unmeasured aggregate
    /// never starves a real device while still enforcing R16's 50% Standard
    /// ceiling and Performance reserve.
    fn engine_budget(&self, profile: &DeviceProfile) -> u64 {
        let pool_ceiling = match profile.pool {
            MemoryPool::System => self.policy.system_ceiling(),
            MemoryPool::Accelerator => self.policy.accelerator_ceiling(),
            MemoryPool::Unified => self.policy.system_ceiling(),
        };
        match profile.device_bytes {
            0 => pool_ceiling,
            measured => {
                let device_share = self.policy.device_ceiling(measured);
                if profile.pool == MemoryPool::Accelerator
                    && self.policy.capacity.accelerator_total == 0
                {
                    device_share
                } else {
                    pool_ceiling.min(device_share)
                }
            }
        }
    }

    /// Route one job. Deterministic: the same devices, policy and request
    /// always produce the same decision.
    pub fn route(&self, request: &ComputeRequest) -> Result<RouteDecision, RouteError> {
        self.route_inner(request, None)
    }

    /// Route only to a named physical accelerator.
    pub fn route_for_device(
        &self,
        request: &ComputeRequest,
        id: &str,
    ) -> Result<RouteDecision, RouteError> {
        let profiles = self
            .devices
            .iter()
            .filter(|p| p.device_id.as_deref() == Some(id))
            .cloned()
            .collect();
        Self::new(profiles, self.policy.clone()).route(request)
    }

    /// Route one job after the named engine failed or was withdrawn. The
    /// failed engine is excluded; every other rule is identical, so the
    /// same failure always produces the same decision - the deterministic
    /// CPU fallback.
    pub fn route_after_failure(
        &self,
        request: &ComputeRequest,
        failed: Engine,
        cause: RelocationCause,
    ) -> Result<RouteDecision, RouteError> {
        let mut decision = self.route_inner(request, Some(failed))?;
        decision.relocated = Some(Relocation {
            from: failed,
            to: decision.engine,
            cause,
        });
        Ok(decision)
    }

    fn route_inner(
        &self,
        request: &ComputeRequest,
        excluded: Option<Engine>,
    ) -> Result<RouteDecision, RouteError> {
        if request.max_batch == 0 {
            return Err(RouteError::Invalid(
                "a request needs a batch of at least one".to_string(),
            ));
        }
        let per_sample = request
            .per_sample_bytes()
            .map_err(RouteError::Invalid)?;

        let mut skipped: Vec<Skipped> = Vec::new();
        let mut candidates = Vec::new();
        let cpu = DeviceProfile::cpu();
        for engine in [
            Engine::Npu,
            Engine::Gpu,
            Engine::Vulkan,
            Engine::Graphics,
            Engine::Cpu,
        ] {
            if excluded == Some(engine) {
                skipped.push(Skipped {
                    engine,
                    reason: SkipReason::Excluded,
                });
                continue;
            }
            let mut profiles = self
                .devices
                .iter()
                .filter(|p| p.engine == engine)
                .peekable();
            let absent = profiles.peek().is_none();
            // Legacy inventories use the explicit graphics API profile instead.
            if absent && engine == Engine::Graphics {
                continue;
            }
            if absent && engine != Engine::Cpu {
                skipped.push(Skipped {
                    engine,
                    reason: SkipReason::NotPresent,
                });
                continue;
            }
            for profile in profiles.chain((absent && engine == Engine::Cpu).then_some(&cpu)) {
                let budget = self.engine_budget(profile);
                let reason = if !profile.present {
                    SkipReason::NotPresent
                } else if !profile.enabled {
                    SkipReason::Disabled
                } else if !profile.supports(request.input.quant.format())
                    || !profile.supports(request.output.quant.format())
                {
                    SkipReason::FormatUnsupported
                } else if let Some(batch) = largest_batch(per_sample, budget, request.max_batch) {
                    candidates.push((engine, batch, budget, profile.device_id.clone()));
                    continue;
                } else {
                    SkipReason::OverBudget
                };
                skipped.push(Skipped { engine, reason });
            }
        }

        if candidates.is_empty() {
            return Err(RouteError::NoEligibleEngine { skipped });
        }

        let selected = match request.preferred {
            Some(preferred)
                if candidates
                    .iter()
                    .any(|(engine, ..)| *engine == preferred) =>
            {
                candidates
                    .iter()
                    .position(|(engine, ..)| *engine == preferred)
                    .unwrap_or(0)
            }
            _ => 0,
        };
        let (engine, batch, budget, device_id) = candidates.swap_remove(selected);
        Ok(RouteDecision {
            device_id,
            engine,
            batch,
            per_sample_bytes: per_sample,
            budget_bytes: budget,
            skipped,
            preferred_honored: selected != 0,
            relocated: None,
        })
    }
}

// ---------------------------------------------------------------------------
// Scheduling and CPU fallback execution
// ---------------------------------------------------------------------------

/// Tile grid accounting for one tensor, without the data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TilePlan {
    /// The tile shape.
    pub tile: TileShape,
    /// The halo extent on all four sides.
    pub halo: u32,
    /// The tile grid columns and rows.
    pub columns: u32,
    pub rows: u32,
    /// The leading slices.
    pub slices: u64,
    /// The tiles per sample.
    pub tiles_per_sample: u64,
    /// The core bytes per sample: the sample tensor's own bytes.
    pub core_bytes: u64,
    /// The owned bytes per sample: the sample plus the duplicated halo.
    pub owned_bytes: u64,
}

/// The execution plan for one routed job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPlan {
    pub device_id: Option<String>,
    /// The job the plan carries.
    pub job: u64,
    /// The routed engine.
    pub engine: Engine,
    /// The batch the budget allows.
    pub batch: u32,
    /// The bytes one sample holds.
    pub per_sample_bytes: u64,
    /// The budget the batch was sized against.
    pub budget_bytes: u64,
    /// The tile grid every sample is split into.
    pub tiles: TilePlan,
    /// The total tile dispatches: batch times tiles per sample.
    pub total_dispatches: u64,
    /// The move off a failed or withdrawn engine, when the plan is a
    /// fallback.
    pub relocated: Option<Relocation>,
}

impl ExecutionPlan {
    /// A diagnostics line for the plan.
    pub fn describe(&self) -> String {
        let relocation = match self.relocated {
            Some(relocation) => format!("; relocated from {}", relocation.from.label()),
            None => String::new(),
        };
        format!(
            "job {} on {} batch {} across {} tile dispatches ({}x{} tiles, halo {}, {} bytes per sample, {} bytes budget){relocation}",
            self.job,
            self.engine.label(),
            self.batch,
            self.total_dispatches,
            self.tiles.columns,
            self.tiles.rows,
            self.tiles.halo,
            self.per_sample_bytes,
            self.budget_bytes,
        )
    }
}

/// Why a plan could not be made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    /// Routing could not place the job.
    Route(RouteError),
    /// The tensor shape could not be turned into a tile grid.
    Shape(String),
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::Route(error) => write!(f, "{error}"),
            PlanError::Shape(reason) => write!(f, "tile plan: {reason}"),
        }
    }
}

impl std::error::Error for PlanError {}

/// The number of workers the CPU fallback spreads over: one per available
/// core, never more than there are samples, never fewer than one.
fn worker_count(samples: usize) -> usize {
    let available = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    samples.clamp(1, available)
}

/// The tile-batching compute scheduler: routes jobs across engines, sizes
/// batches against the R16 budgets, plans tile grids, and runs the
/// deterministic CPU fallback over owned tiles.
#[derive(Clone, Debug)]
pub struct Scheduler {
    router: ComputeRouter,
    tile: TileShape,
    halo: u32,
}

impl Scheduler {
    /// Build a scheduler with one tile geometry and halo for every job.
    pub fn new(router: ComputeRouter, tile: TileShape, halo: u32) -> Self {
        Self {
            router,
            tile,
            halo,
        }
    }

    /// Build a scheduler over the accelerators the operating system reports.
    pub fn from_os_report(
        report: &[OsAccelerator],
        policy: BudgetPolicy,
        tile: TileShape,
        halo: u32,
    ) -> Self {
        Self::new(ComputeRouter::from_os_report(report, policy), tile, halo)
    }

    /// Build a scheduler over the accelerators this machine reports.
    pub fn from_operating_system(policy: BudgetPolicy, tile: TileShape, halo: u32) -> Self {
        Self::from_os_report(&os_accelerators(), policy, tile, halo)
    }

    /// The router the scheduler plans with.
    pub fn router(&self) -> &ComputeRouter {
        &self.router
    }

    /// The tile grid one tensor splits into, without the data. The owned
    /// byte accounting matches what `split_owned` produces: the halo
    /// duplication is counted per axis and the axes are separable.
    pub fn tile_plan(&self, spec: &TensorSpec) -> Result<TilePlan, PlanError> {
        let (slices, width, height) = spec.shape.tiling().map_err(PlanError::Shape)?;
        let columns = if width == 0 {
            0
        } else {
            width.div_ceil(self.tile.width)
        };
        let rows = if height == 0 {
            0
        } else {
            height.div_ceil(self.tile.height)
        };
        let tiles_per_sample = slices
            .checked_mul(u64::from(columns))
            .and_then(|count| count.checked_mul(u64::from(rows)))
            .ok_or_else(|| PlanError::Shape("tile count overflows 64 bits".to_string()))?;
        let owned_width_sum: u64 = (0..columns)
            .map(|column| {
                let core_x = column * self.tile.width;
                let core_width = self.tile.width.min(width - core_x);
                let left = self.halo.min(core_x);
                let right = self.halo.min(width - (core_x + core_width));
                u64::from(core_width + left + right)
            })
            .sum();
        let owned_height_sum: u64 = (0..rows)
            .map(|row| {
                let core_y = row * self.tile.height;
                let core_height = self.tile.height.min(height - core_y);
                let top = self.halo.min(core_y);
                let bottom = self.halo.min(height - (core_y + core_height));
                u64::from(core_height + top + bottom)
            })
            .sum();
        let owned_bytes = owned_width_sum
            .checked_mul(owned_height_sum)
            .and_then(|area| area.checked_mul(spec.quant.bytes_per_element()))
            .ok_or_else(|| PlanError::Shape("owned bytes overflow 64 bits".to_string()))?;
        let core_bytes = spec.bytes().map_err(PlanError::Shape)?;
        Ok(TilePlan {
            tile: self.tile,
            halo: self.halo,
            columns,
            rows,
            slices,
            tiles_per_sample,
            core_bytes,
            owned_bytes,
        })
    }

    /// Route one job and plan its tile grid.
    pub fn plan(&self, request: &ComputeRequest) -> Result<ExecutionPlan, PlanError> {
        let decision = self.router.route(request).map_err(PlanError::Route)?;
        self.plan_from(&decision, request)
    }

    /// Route one job after an engine failure or withdrawal, then plan its
    /// tile grid. The relocation is recorded in the plan.
    pub fn plan_after_failure(
        &self,
        request: &ComputeRequest,
        failed: Engine,
        cause: RelocationCause,
    ) -> Result<ExecutionPlan, PlanError> {
        let decision = self
            .router
            .route_after_failure(request, failed, cause)
            .map_err(PlanError::Route)?;
        self.plan_from(&decision, request)
    }

    fn plan_from(
        &self,
        decision: &RouteDecision,
        request: &ComputeRequest,
    ) -> Result<ExecutionPlan, PlanError> {
        let tiles = self.tile_plan(&request.input)?;
        let total_dispatches = u64::from(decision.batch)
            .checked_mul(tiles.tiles_per_sample)
            .ok_or_else(|| {
                PlanError::Shape("tile dispatch count overflows 64 bits".to_string())
            })?;
        Ok(ExecutionPlan {
            device_id: decision.device_id.clone(),
            job: request.id,
            engine: decision.engine,
            batch: decision.batch,
            per_sample_bytes: decision.per_sample_bytes,
            budget_bytes: decision.budget_bytes,
            tiles,
            total_dispatches,
            relocated: decision.relocated,
        })
    }

    /// Run the deterministic CPU fallback over a batch of samples.
    ///
    /// Every sample is split into owned tiles, each tile's core is
    /// converted from the request's input quantization to the target, and
    /// the tiles are reassembled. Work is spread over at most one worker
    /// per available core and results are assembled in input order, so the
    /// same inputs always produce byte-identical outputs - and those
    /// outputs match `convert_tensor` on the same sample bit for bit.
    pub fn run_cpu_fallback(
        &self,
        request: &ComputeRequest,
        samples: &[Vec<u8>],
        to: &QuantizationDescriptor,
    ) -> R<Vec<Vec<u8>>> {
        let expected = request.input.bytes()?;
        for (index, sample) in samples.iter().enumerate() {
            if sample.len() as u64 != expected {
                return Err(format!(
                    "sample {index} carries {} bytes but the input tensor holds {expected}",
                    sample.len()
                ));
            }
        }
        let input = &request.input;
        let tile = self.tile;
        let halo = self.halo;
        if worker_count(samples.len()) <= 1 {
            return samples
                .iter()
                .map(|sample| convert_sample_owned(input, tile, halo, sample, to))
                .collect();
        }
        // Bounded multicore: contiguous sample ranges, one worker each,
        // results assembled in input order.
        let mut results: Vec<Vec<u8>> = Vec::with_capacity(samples.len());
        let chunk = samples.len().div_ceil(worker_count(samples.len()));
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut start = 0usize;
            while start < samples.len() {
                let end = (start + chunk).min(samples.len());
                handles.push(scope.spawn(move || -> R<Vec<Vec<u8>>> {
                    samples[start..end]
                        .iter()
                        .map(|sample| convert_sample_owned(input, tile, halo, sample, to))
                        .collect()
                }));
                start = end;
            }
            for handle in handles {
                // The join carries the worker's own result, so a panicked
                // worker and a failed conversion are reported apart.
                let worker = handle
                    .join()
                    .map_err(|_| "a compute worker panicked".to_string())?;
                results.extend(worker?);
            }
            Ok::<(), String>(())
        })?;
        Ok(results)
    }
}

// ---------------------------------------------------------------------------
// The operation surface
// ---------------------------------------------------------------------------

/// The workload scheduler operation: the CLI and the serve bridge drive it
/// to report how the machine places compute across its accelerators.
///
/// The input names the representative plane the scheduler is asked to place;
/// every field is optional:
/// * `action` — "schedule" (the default) or "status". A schedule call places
///   one representative job and reports where it lands under the saved
///   preference and under every engine the router holds; a status call
///   reports the machine as it stands, without placing a job.
/// * `width`, `height` — the plane size in pixels; 1920 by 1080 by default.
/// * `channels` — the plane's channels; 3 by default.
/// * `preferred` — "auto" (the default; the saved accelerator setting),
///   "npu", "gpu" or "cpu".
///
const WORKLOAD_SCHEDULER_FIELDS: [&str; 5] = [
    "action",
    "width",
    "height",
    "channels",
    "preferred",
];

fn scheduler_text<'a>(
    map: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> R<Option<&'a str>> {
    match map.get(key) {
        None => Ok(None),
        Some(serde_json::Value::String(value)) => Ok(Some(value.as_str())),
        Some(_) => Err(format!("{key} must be a string")),
    }
}

fn scheduler_positive_u32(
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
            let parsed = u32::try_from(raw)
                .map_err(|_| format!("{key} exceeds 32-bit geometry"))?;
            Ok(Some(parsed))
        }
        Some(_) => Err(format!("{key} must be a positive integer")),
    }
}

/// Validate persisted `workload_scheduler` defaults against the strict saved
/// field allowlist and lowercase accelerator modes.
pub fn validate_defaults(map: &serde_json::Map<String, serde_json::Value>) -> R<()> {
    const SAVED_FIELDS: [&str; 4] = ["width", "height", "channels", "preferred"];
    for key in map.keys() {
        if !SAVED_FIELDS.contains(&key.as_str()) {
            return Err(format!("workload_scheduler: unknown field {key:?}"));
        }
    }
    let _ = scheduler_positive_u32(map, "width")?;
    let _ = scheduler_positive_u32(map, "height")?;
    let _ = scheduler_positive_u32(map, "channels")?;
    match scheduler_text(map, "preferred")? {
        None | Some("auto" | "npu" | "gpu" | "cpu") => Ok(()),
        Some(other) => Err(format!("Unknown accelerator {other:?}")),
    }
}

#[cfg(not(test))]
fn signal_probe() -> disc_os_ffi::signal::Report {
    disc_os_ffi::signal::probe()
}

#[cfg(test)]
fn signal_probe() -> disc_os_ffi::signal::Report {
    tests::test_signal_probe()
}

/// The report carries the accelerators the operating system exposes, the
/// compute and signal paths the platform reports, the saved scheduler
/// configuration, and — for a schedule call — the placement of the
/// representative job, so the queue across NPU, GPU and CPU is visible.
pub fn operation(input: &serde_json::Value) -> R<serde_json::Value> {
    let map = input
        .as_object()
        .ok_or_else(|| "workload_scheduler: expected a JSON object".to_string())?;
    for key in map.keys() {
        if !WORKLOAD_SCHEDULER_FIELDS.contains(&key.as_str()) {
            return Err(format!("workload_scheduler: unknown field {key:?}"));
        }
    }
    let action = match scheduler_text(map, "action")? {
        None | Some("schedule") => "schedule",
        Some("status") => "status",
        Some(other) => return Err(format!("Unknown action {other:?}")),
    };
    let width = scheduler_positive_u32(map, "width")?.unwrap_or(1920);
    let height = scheduler_positive_u32(map, "height")?.unwrap_or(1080);
    let channels = scheduler_positive_u32(map, "channels")?.unwrap_or(3);
    let saved = crate::overrides::accelerator_options()?;
    let selected = crate::overrides::get_cli_override("accelerator")
        .map(|(_, value)| value)
        .unwrap_or(saved.0);
    let requested = match scheduler_text(map, "preferred")? {
        None | Some("auto") => match selected.split(':').next() {
            Some(name @ ("npu" | "gpu" | "cpu")) => name,
            _ => "auto",
        },
        Some(name @ ("npu" | "gpu" | "cpu")) => name,
        Some(other) => return Err(format!("Unknown accelerator {other:?}")),
    };
    let (tile, halo) = scheduler_geometry(saved.1, saved.2, width, height)?;
    let policy = crate::memory_budget::shared_policy();
    let system_ceiling = policy.system_ceiling();
    let report = disc_os_ffi::compute::probe();
    let signal = signal_probe();
    let accelerators = disc_os_ffi::accel::accelerators();
    let capacity = policy.capacity;
    let mut out = serde_json::json!({
        "operation": "workload_scheduler",
        "action": action,
        "requested": requested,
        "configuration": {
            "tile": tile.width,
            "halo": halo,
            "budget_ms": saved.3,
        },
        "devices": {
            "accelerators": accelerators
                .iter()
                .map(|accelerator| serde_json::json!({
                    "kind": accelerator.device.kind.label(),
                    "name": accelerator.device.name,
                    "path": accelerator.device.path,
                    "device_id": accelerator.dispatch_identity,
                    "headroom_bytes": accelerator.headroom_bytes,
                    "headroom_source": accelerator.headroom_source(),
                    "backing": accelerator.backing.label(),
                    "device_bytes": accelerator.device_bytes,
                    "available_bytes": accelerator.available_bytes,
                    "shared_bytes": accelerator.shared_bytes,
                    "vector_bytes": accelerator.vector_bytes,
                    "workgroup": [
                        accelerator.workgroup.0,
                        accelerator.workgroup.1,
                        accelerator.workgroup.2,
                    ],
                    "unified": accelerator.unified,
                    "compute": accelerator.compute,
                    "preference": match accelerator.preference {
                        disc_os_ffi::accel::ComputePreference::HighPerformance => "high_performance",
                        disc_os_ffi::accel::ComputePreference::MinimumPower => "minimum_power",
                        disc_os_ffi::accel::ComputePreference::Unspecified => "unspecified",
                    },
                    "ml_engines": accelerator.ml.as_ref().map_or(0, |ml| ml.engines.len() as u64),
                }))
                .collect::<Vec<_>>(),
            "compute": {
                "adapters": report.adapters,
                "device_count": report.devices.len() as u64,
                "npu": report.npu.as_ref().err().cloned(),
                "gpu": report.gpu.as_ref().err().cloned(),
                "direct_ml": report.direct_ml.as_ref().err().cloned(),
            },
            "dsp": {
                "request": signal.request,
                "file": signal.file.as_ref().err().cloned(),
                "library": signal.library.as_ref().err().cloned(),
                "shell": signal.shell.as_ref().err().cloned(),
                "session": signal.session.as_ref().err().cloned(),
                "queue": signal.queue.as_ref().err().cloned(),
                "transport": signal.transport.as_ref().err().cloned(),
                "unsigned": signal.unsigned.as_ref().err().cloned(),
            },
        },
        "workload": {
            "width": width,
            "height": height,
            "channels": channels,
            "format": ElementFormat::Float16.label(),
        },
        "budget": {
            "mode": policy.mode.key(),
            "system_total_bytes": capacity.system_total,
            "system_available_bytes": capacity.system_available,
            "system_ceiling_bytes": system_ceiling,
            "accelerator_total_bytes": capacity.accelerator_total,
            "accelerator_available_bytes": capacity.accelerator_available,
            "accelerator_ceiling_bytes": policy.accelerator_ceiling(),
            "unified": capacity.unified,
        },
    });
    if action == "status" {
        return Ok(out);
    }
    let gpu_engine = graphics_engine();
    let mut profiles =
        scheduler_device_profiles(&accelerators, report.npu.is_ok(), report.gpu.is_ok());
    for profile in profiles.iter_mut().filter(|p| p.engine != Engine::Cpu) {
        let Some(id) = profile.device_id.as_deref() else {
            profile.enabled = false;
            continue;
        };
        let verified = report.devices.iter().any(|device| {
            let pin = format!("{}:{}", device.backend, device.id);
            accelerators.iter().any(|a| {
                a.dispatch_identity.as_deref() == Some(id)
                    && a.dispatch_id_matches(&pin)
                    && (!selected.contains(':') || a.dispatch_id_matches(&selected))
            })
        });
        profile.enabled &= verified && !matches!(selected.as_str(), "cpu" | "dsp");
    }
    let scheduler = Scheduler::new(ComputeRouter::new(profiles, policy), tile, halo);
    let spec = TensorSpec::new(
        TensorShape::new(vec![channels, width, height]),
        QuantizationDescriptor::float16(),
    );
    let preferred = match requested {
        "npu" => Some(Engine::Npu),
        "gpu" => Some(gpu_engine),
        "cpu" => Some(Engine::Cpu),
        _ => None,
    };
    let request = ComputeRequest {
        id: 0,
        input: spec.clone(),
        output: spec,
        max_batch: 1,
        preferred,
    };
    let decision = scheduler
        .router()
        .route(&request)
        .map_err(|error| error.to_string())?;
    let plan = scheduler
        .plan(&request)
        .map_err(|error| error.to_string())?;
    let mut placements = Vec::new();
    for engine in [Engine::Npu, gpu_engine, Engine::Cpu] {
        let placed = ComputeRequest {
            id: 0,
            input: request.input.clone(),
            output: request.output.clone(),
            max_batch: 1,
            preferred: Some(engine),
        };
        let placement_decision = match scheduler.router().route(&placed) {
            Ok(decision) => decision,
            Err(error) => {
                placements.push(serde_json::json!({
                    "preferred": engine.label(),
                    "placed": false,
                    "error": error.to_string(),
                }));
                continue;
            }
        };
        let placement_plan = scheduler
            .plan(&placed)
            .map_err(|error| error.to_string())?;
        placements.push(serde_json::json!({
            "preferred": engine.label(),
            "placed": true,
            "engine": placement_decision.engine.label(),
            "device_id": placement_decision.device_id,
            "batch": placement_decision.batch,
            "total_dispatches": placement_plan.total_dispatches,
            "preferred_honored": placement_decision.engine == engine,
            "skipped": placement_decision
                .skipped
                .iter()
                .map(|skipped| serde_json::json!({
                    "engine": skipped.engine.label(),
                    "reason": skipped.reason.label(),
                }))
                .collect::<Vec<_>>(),
        }));
    }
    let honored = preferred.is_some_and(|pref| pref == decision.engine);
    out["selected"] = serde_json::json!(decision.engine.label());
    out["schedule"] = serde_json::json!({
        "engine": plan.engine.label(),
        "device_id": plan.device_id,
        "batch": plan.batch,
        "per_sample_bytes": plan.per_sample_bytes,
        "budget_bytes": plan.budget_bytes,
        "tiles": {
            "slices": plan.tiles.slices,
            "columns": plan.tiles.columns,
            "rows": plan.tiles.rows,
            "tiles_per_sample": plan.tiles.tiles_per_sample,
            "tile": {
                "width": plan.tiles.tile.width,
                "height": plan.tiles.tile.height,
            },
            "halo": plan.tiles.halo,
        },
        "total_dispatches": plan.total_dispatches,
        "relocated": plan.relocated.map(|relocation| serde_json::json!({
            "from": relocation.from.label(),
            "to": relocation.to.label(),
            "cause": format!("{:?}", relocation.cause),
        })),
        "preferred_honored": honored,
        "skipped": decision
            .skipped
            .iter()
            .map(|skipped| serde_json::json!({
                "engine": skipped.engine.label(),
                "reason": skipped.reason.label(),
            }))
            .collect::<Vec<_>>(),
        "describe": plan.describe(),
    });
    out["placements"] = serde_json::json!(placements);
    Ok(out)
}

/// The picture graph submits half-precision tensors, including the neural
/// path. The separate quantized graph router keeps its INT8 contract.
fn scheduler_device_profiles(
    accelerators: &[OsAccelerator],
    npu_ok: bool,
    gpu_ok: bool,
) -> Vec<DeviceProfile> {
    let mut profiles = device_profiles(accelerators);
    profiles.retain(|p| {
        if p.engine == Engine::Npu {
            npu_ok
        } else {
            gpu_ok
        }
    });
    for profile in &mut profiles {
        profile.format_mask = FORMAT_FLOAT16;
    }
    profiles.push(DeviceProfile::cpu());
    profiles
}

/// The tile and halo the scheduler plans with, clamped to the plane.
fn scheduler_geometry(tile: usize, halo: usize, width: u32, height: u32) -> R<(TileShape, u32)> {
    let tile = TileShape::new(
        tile.min(width as usize) as u32,
        tile.min(height as usize) as u32,
    )?;
    let halo = u32::try_from(halo.min(width.max(height) as usize))
        .map_err(|_| "halo exceeds scheduler geometry".to_string())?;
    Ok((tile, halo))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_budget::{BudgetPolicy, MemoryCapacity, ResourceMode};
    use disc_os_ffi::accel::Device as OsDevice;

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    /// A Standard-mode policy over a 32GB system and an 8GB accelerator:
    /// the system ceiling is 16GB and the accelerator ceiling is 4GB.
    fn standard_policy() -> BudgetPolicy {
        BudgetPolicy::new(
            ResourceMode::Standard,
            MemoryCapacity::new(32u64 << 30, 16u64 << 30, 8u64 << 30, 4u64 << 30, false),
        )
    }

    fn int8_spec(width: u32, height: u32, scale: f32) -> TensorSpec {
        TensorSpec::new(
            TensorShape::new(vec![width, height]),
            QuantizationDescriptor::int8(scale).unwrap(),
        )
    }

    fn fp16_spec(width: u32, height: u32) -> TensorSpec {
        TensorSpec::new(
            TensorShape::new(vec![width, height]),
            QuantizationDescriptor::float16(),
        )
    }

    /// A deterministic filler plane: every byte is distinct within a plane.
    fn plane(width: u32, height: u32) -> Vec<u8> {
        let mut data = Vec::new();
        for y in 0..height {
            for x in 0..width {
                data.push(((x * 7 + y * 13) % 251) as u8);
            }
        }
        data
    }

    /// A deterministic filler plane of INT8 codes spanning most of the
    /// signed 8-bit range.
    fn coded_plane(width: u32, height: u32) -> Vec<u8> {
        let mut data = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let code = ((x * 31 + y * 17) % 251) as i16 - 125;
                data.push(code as i8 as u8);
            }
        }
        data
    }

    /// One accelerator per non-CPU engine, all formats, generous memory.
    fn all_devices() -> Vec<DeviceProfile> {
        vec![
            DeviceProfile::accelerator(Engine::Npu, FORMAT_ALL, 8u64 << 30, false),
            DeviceProfile::accelerator(Engine::Gpu, FORMAT_ALL, 8u64 << 30, false),
            DeviceProfile::accelerator(Engine::Vulkan, FORMAT_ALL, 4u64 << 30, false),
        ]
    }

    fn request(input: TensorSpec, output: TensorSpec) -> ComputeRequest {
        ComputeRequest {
            id: 7,
            input,
            output,
            max_batch: 8,
            preferred: None,
        }
    }

    // -----------------------------------------------------------------------
    // The operating system's accelerator report
    // -----------------------------------------------------------------------

    /// One accelerator as the operating system reports it.
    fn os_accelerator(
        kind: OsKind,
        preference: OsPreference,
        compute: bool,
        device_bytes: u64,
    ) -> OsAccelerator {
        OsAccelerator {
            device: OsDevice {
                kind,
                name: "adapter".to_string(),
                path: "node".to_string(),
            },
            vendor_id: 0,
            device_id: 0,
            dispatch_identity: None,
            device_bytes,
            available_bytes: 0,
            headroom_bytes: None,
            backing: disc_os_ffi::accel::MemoryBacking::Device,
            shared_bytes: 0,
            vector_bytes: 0,
            workgroup: (0, 0, 0),
            unified: false,
            compute,
            preference,
            ml: None,
        }
    }

    #[test]
    fn the_report_maps_onto_the_product_engines() {
        let npu = os_accelerator(OsKind::Npu, OsPreference::HighPerformance, false, 8u64 << 30);
        assert_eq!(engine_for(&npu), Some(Engine::Npu));
        let gpu = os_accelerator(OsKind::Gpu, OsPreference::HighPerformance, true, 8u64 << 30);
        assert_eq!(engine_for(&gpu), Some(graphics_engine()));
        // A graphics device the system does not expose for compute work
        // makes no engine.
        let idle = os_accelerator(OsKind::Gpu, OsPreference::HighPerformance, false, 8u64 << 30);
        assert_eq!(engine_for(&idle), None);
    }

    #[test]
    fn the_neural_path_carries_quantized_tensors_only() {
        let npu = os_accelerator(OsKind::Npu, OsPreference::Unspecified, false, 8u64 << 30);
        let gpu = os_accelerator(OsKind::Gpu, OsPreference::Unspecified, true, 8u64 << 30);
        let profiles = device_profiles(&[npu, gpu]);
        assert_eq!(profiles.len(), 2);
        assert_eq!(profiles[0].engine, Engine::Npu);
        assert_eq!(profiles[0].format_mask, FORMAT_INT8);
        assert_eq!(profiles[1].engine, graphics_engine());
        assert_eq!(profiles[1].format_mask, FORMAT_ALL);
    }

    #[test]
    fn the_compute_preference_decides_which_adapter_governs_the_engine() {
        let integrated = os_accelerator(OsKind::Gpu, OsPreference::MinimumPower, true, 1u64 << 30);
        let discrete = os_accelerator(OsKind::Gpu, OsPreference::HighPerformance, true, 8u64 << 30);
        // The report lists the integrated adapter first; the system's
        // compute preference puts the discrete adapter ahead of it, and the
        // first profile reported for an engine governs that engine.
        let profiles = device_profiles(&[integrated, discrete]);
        assert_eq!(profiles.len(), 2);
        assert_eq!(profiles[0].device_bytes, 8u64 << 30);
        let router = ComputeRouter::new(profiles, standard_policy());
        let decision = router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap();
        // The accelerator ceiling is half of the measured 8GB.
        assert_eq!(decision.budget_bytes, 4u64 << 30);
    }

    #[test]
    fn the_router_routes_over_the_operating_system_report() {
        let npu = os_accelerator(OsKind::Npu, OsPreference::HighPerformance, false, 8u64 << 30);
        let gpu = os_accelerator(OsKind::Gpu, OsPreference::HighPerformance, true, 8u64 << 30);
        let router = ComputeRouter::from_os_report(&[npu, gpu], standard_policy());
        // The neural path carries quantized tensors only, so a
        // half-precision output falls through to the graphics-compute path.
        let half = router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap();
        assert_eq!(half.engine, graphics_engine());
        let quantized = router
            .route(&request(int8_spec(8, 6, 0.5), int8_spec(8, 6, 0.25)))
            .unwrap();
        assert_eq!(quantized.engine, Engine::Npu);
    }

    #[test]
    fn a_machine_without_accelerators_keeps_the_cpu_baseline() {
        let router = ComputeRouter::from_os_report(&[], standard_policy());
        let decision = router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap();
        assert_eq!(decision.engine, Engine::Cpu);
        assert!(decision.skipped.iter().any(|skipped| {
            skipped.engine == Engine::Npu && skipped.reason == SkipReason::NotPresent
        }));
    }

    #[test]
    fn a_shared_memory_pool_is_counted_once() {
        let mut npu = os_accelerator(OsKind::Npu, OsPreference::HighPerformance, false, 0);
        npu.unified = true;
        let profiles = device_profiles(&[npu]);
        assert_eq!(profiles[0].pool, MemoryPool::Unified);
        assert_eq!(profiles[0].device_bytes, 0);
    }

    #[test]
    fn a_standard_policy_routes_a_reported_accelerator_instead_of_skipping_it_over_budget() {
        // The operating system reports an 8 GB discrete accelerator, but the
        // policy's accelerator aggregate is unmeasured (`accelerator_total == 0`).
        // The device's own mode-governed share stands in: 4 GiB (50%) in
        // Standard, 6 GiB (with 2 GiB reserve) in Performance, and 8 GiB in YOLO.
        let gpu = os_accelerator(OsKind::Gpu, OsPreference::HighPerformance, true, 8u64 << 30);
        let unmeasured = MemoryCapacity::new(32u64 << 30, 16u64 << 30, 0, 0, false);
        let req = request(int8_spec(8, 6, 0.5), fp16_spec(8, 6));

        let std_router =
            ComputeRouter::from_os_report(std::slice::from_ref(&gpu), BudgetPolicy::new(ResourceMode::Standard, unmeasured));
        let std_decision = std_router.route(&req).unwrap();
        assert_eq!(std_decision.engine, graphics_engine());
        assert_eq!(std_decision.budget_bytes, 4u64 << 30);
        assert!(!std_decision.skipped.iter().any(|skip| {
            skip.engine == graphics_engine() && skip.reason == SkipReason::OverBudget
        }));

        let perf_router = ComputeRouter::from_os_report(
            std::slice::from_ref(&gpu),
            BudgetPolicy::new(ResourceMode::Performance, unmeasured),
        );
        let perf_decision = perf_router.route(&req).unwrap();
        assert_eq!(perf_decision.engine, graphics_engine());
        assert_eq!(perf_decision.budget_bytes, 6u64 << 30);

        let yolo_router = ComputeRouter::from_os_report(
            std::slice::from_ref(&gpu),
            BudgetPolicy::new(ResourceMode::Yolo, unmeasured),
        );
        let yolo_decision = yolo_router.route(&req).unwrap();
        assert_eq!(yolo_decision.engine, graphics_engine());
        assert_eq!(yolo_decision.budget_bytes, 8u64 << 30);
    }

    #[test]
    fn multi_gpu_host_honors_per_device_50_percent_standard_cap_and_performance_reserve() {
        // Dual 24 GiB RTX 3090 workstation: aggregate accelerator_total = 48 GiB.
        // Each 24 GiB GPU must still be capped at 12 GiB (50%) in Standard and
        // 22 GiB (2 GiB reserve) in Performance, lifting to 24 GiB in YOLO.
        let gpu0 = os_accelerator(OsKind::Gpu, OsPreference::HighPerformance, true, 24u64 << 30);
        let gpu1 = os_accelerator(OsKind::Gpu, OsPreference::HighPerformance, true, 24u64 << 30);
        let dual_cap = MemoryCapacity::new(128u64 << 30, 96u64 << 30, 48u64 << 30, 40u64 << 30, false);
        let req = request(int8_spec(8, 6, 0.5), fp16_spec(8, 6));

        let std_decision = ComputeRouter::from_os_report(
            &[gpu0.clone(), gpu1.clone()],
            BudgetPolicy::new(ResourceMode::Standard, dual_cap),
        )
        .route(&req)
        .unwrap();
        assert_eq!(std_decision.engine, graphics_engine());
        assert_eq!(std_decision.budget_bytes, 12u64 << 30);

        let perf_decision = ComputeRouter::from_os_report(
            &[gpu0.clone(), gpu1.clone()],
            BudgetPolicy::new(ResourceMode::Performance, dual_cap),
        )
        .route(&req)
        .unwrap();
        assert_eq!(perf_decision.budget_bytes, 22u64 << 30);

        let yolo_decision = ComputeRouter::from_os_report(
            &[gpu0, gpu1],
            BudgetPolicy::new(ResourceMode::Yolo, dual_cap),
        )
        .route(&req)
        .unwrap();
        assert_eq!(yolo_decision.budget_bytes, 24u64 << 30);

        // Genuine tiny measured accelerator pool (1 byte -> 1 / 2 == 0 in
        // Standard) must NOT be conflated with an unmeasured aggregate.
        let tiny_measured = MemoryCapacity::new(32u64 << 30, 16u64 << 30, 1, 1, false);
        let gpu_big = os_accelerator(OsKind::Gpu, OsPreference::HighPerformance, true, 8u64 << 30);
        let tiny_decision = ComputeRouter::from_os_report(
            &[gpu_big],
            BudgetPolicy::new(ResourceMode::Standard, tiny_measured),
        )
        .route(&req)
        .unwrap();
        assert_eq!(tiny_decision.engine, Engine::Cpu);
        assert!(tiny_decision.skipped.iter().any(|skip| {
            skip.engine == graphics_engine() && skip.reason == SkipReason::OverBudget
        }));
    }

    #[test]
    fn hybrid_topology_keeps_discrete_gpu_on_accelerator_pool_not_unified() {
        let mut igpu = os_accelerator(OsKind::Gpu, OsPreference::MinimumPower, true, 0);
        igpu.unified = true;
        igpu.shared_bytes = 32u64 << 30;
        let dgpu = os_accelerator(OsKind::Gpu, OsPreference::HighPerformance, true, 16u64 << 30);
        let mut npu = os_accelerator(OsKind::Npu, OsPreference::Unspecified, false, 0);
        npu.unified = true;
        npu.shared_bytes = 32u64 << 30;

        let profiles = scheduler_device_profiles(&[igpu, dgpu, npu], true, true);
        let npu_profile = profiles
            .iter()
            .find(|p| p.engine == Engine::Npu)
            .expect("NPU profile");
        let gpu_profile = profiles
            .iter()
            .find(|p| p.engine == graphics_engine())
            .expect("GPU profile");
        assert_eq!(npu_profile.pool, MemoryPool::Unified);
        assert_eq!(gpu_profile.pool, MemoryPool::Accelerator);
        assert_eq!(gpu_profile.device_bytes, 16u64 << 30);
    }

    #[test]
    fn yolo_lifts_the_accelerator_share_to_the_full_device_memory() {
        // The same reported 8 GB accelerator under Standard and YOLO.
        // Standard keeps the accelerator within half its measured memory;
        // YOLO lifts the software share so the batch is sized against the
        // full measured device memory.
        let report = [os_accelerator(
            OsKind::Gpu,
            OsPreference::HighPerformance,
            true,
            8u64 << 30,
        )];
        let capacity = MemoryCapacity::new(32u64 << 30, 16u64 << 30, 8u64 << 30, 4u64 << 30, false);
        let standard =
            ComputeRouter::from_os_report(&report, BudgetPolicy::new(ResourceMode::Standard, capacity));
        let yolo =
            ComputeRouter::from_os_report(&report, BudgetPolicy::new(ResourceMode::Yolo, capacity));
        let req = request(int8_spec(8, 6, 0.5), fp16_spec(8, 6));
        assert_eq!(standard.route(&req).unwrap().budget_bytes, 4u64 << 30);
        assert_eq!(yolo.route(&req).unwrap().budget_bytes, 8u64 << 30);
    }

    #[test]
    fn the_operating_system_report_reads_without_failing() {
        let report = os_accelerators();
        for accelerator in &report {
            // Every reported accelerator names a device and a class.
            assert!(!accelerator.device.path.is_empty());
        }
    }

    // -----------------------------------------------------------------------
    // Element formats
    // -----------------------------------------------------------------------

    #[test]
    fn formats_report_their_sizes_and_labels() {
        assert_eq!(ElementFormat::Int8.bytes_per_element(), 1);
        assert_eq!(ElementFormat::Float16.bytes_per_element(), 2);
        assert_eq!(ElementFormat::Int8.label(), "INT8");
        assert_eq!(ElementFormat::Float16.label(), "FP16");
        assert_eq!(ElementFormat::Int8.mask_bit(), FORMAT_INT8);
        assert_eq!(ElementFormat::Float16.mask_bit(), FORMAT_FLOAT16);
        assert_eq!(FORMAT_ALL, FORMAT_INT8 | FORMAT_FLOAT16);
    }

    #[test]
    fn engines_carry_labels_and_a_fixed_preference_order() {
        assert_eq!(Engine::Npu.label(), "NPU");
        assert_eq!(Engine::Gpu.label(), "GPU");
        assert_eq!(Engine::Vulkan.label(), "Vulkan");
        assert_eq!(Engine::Cpu.label(), "CPU");
        // The variant order is the default dispatch preference.
        assert!(Engine::Npu < Engine::Gpu);
        assert!(Engine::Gpu < Engine::Vulkan);
        assert!(Engine::Vulkan < Engine::Cpu);
    }

    // -----------------------------------------------------------------------
    // IEEE binary16 conversion
    // -----------------------------------------------------------------------

    #[test]
    fn float16_encodes_known_values() {
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xBC00);
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(2.0), 0x4000);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF); // the largest finite
        assert_eq!(f32_to_f16_bits(65520.0), 0x7C00); // the overflow tie
        assert_eq!(f32_to_f16_bits(70000.0), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        assert_eq!(f32_to_f16_bits(2f32.powi(-24)), 0x0001); // smallest subnormal
        assert_eq!(f32_to_f16_bits(2f32.powi(-14)), 0x0400); // smallest normal
        assert_eq!(f32_to_f16_bits(2f32.powi(-25)), 0x0000); // the underflow tie
        assert_eq!(f32_to_f16_bits(1.5 * 2f32.powi(-25)), 0x0001);
        assert_eq!(f32_to_f16_bits(f32::NAN), 0x7E00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        assert!(f32_to_f16_bits(f32::NAN) & 0x7C00 == 0x7C00); // NaN stays NaN
        assert!(f32_to_f16_bits(f32::NAN) & 0x0200 == 0x0200); // and stays quiet
    }

    #[test]
    fn float16_rounds_ties_to_even() {
        // Exactly half an ulp above 1.0: the even neighbour is 1.0.
        assert_eq!(f32_to_f16_bits(1.0 + 2f32.powi(-11)), 0x3C00);
        // Exactly half an ulp above 1.0 + 2^-10: the even neighbour is the
        // step above it.
        assert_eq!(f32_to_f16_bits(1.0 + 3.0 * 2f32.powi(-11)), 0x3C02);
        // Just past the tie: rounds up.
        assert_eq!(
            f32_to_f16_bits(1.0 + 3.0 * 2f32.powi(-11) + 2f32.powi(-23)),
            0x3C02
        );
    }

    #[test]
    fn float16_decodes_known_values() {
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f16_bits_to_f32(0xBC00), -1.0);
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert!(f16_bits_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_bits_to_f32(0x4000), 2.0);
        assert_eq!(f16_bits_to_f32(0x7BFF), 65504.0);
        assert_eq!(f16_bits_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_bits_to_f32(0x03FF), 1023.0 * 2f32.powi(-24));
        assert_eq!(f16_bits_to_f32(0x0400), 2f32.powi(-14));
        assert!(f16_bits_to_f32(0x7C00).is_infinite());
        assert!(f16_bits_to_f32(0xFC00).is_infinite() && f16_bits_to_f32(0xFC00) < 0.0);
        assert!(f16_bits_to_f32(0x7E00).is_nan());
        assert!(f16_bits_to_f32(0xFE00).is_nan());
    }

    #[test]
    fn float16_round_trips_every_pattern() {
        for bits in 0u32..=0xFFFF {
            let bits = bits as u16;
            let value = f16_bits_to_f32(bits);
            let encoded = f32_to_f16_bits(value);
            let exponent = (bits >> 10) & 0x1F;
            let fraction = bits & 0x03FF;
            if exponent == 0x1F && fraction != 0 && fraction & 0x0200 == 0 {
                // A signalling NaN comes back quiet, payload and sign intact.
                assert_eq!(
                    encoded,
                    (bits & 0x8000) | 0x7C00 | (fraction | 0x0200),
                    "bits {bits:#06x}"
                );
            } else {
                assert_eq!(encoded, bits, "bits {bits:#06x}");
            }
        }
    }

    // -----------------------------------------------------------------------
    // Quantization descriptors
    // -----------------------------------------------------------------------

    #[test]
    fn descriptors_reject_invalid_scales_and_zero_points() {
        assert!(QuantizationDescriptor::int8(0.0).is_err());
        assert!(QuantizationDescriptor::int8(-1.0).is_err());
        assert!(QuantizationDescriptor::int8(f32::NAN).is_err());
        assert!(QuantizationDescriptor::int8(f32::INFINITY).is_err());
        assert!(QuantizationDescriptor::int8_with_zero_point(0.5, 128).is_err());
        assert!(QuantizationDescriptor::int8_with_zero_point(0.5, -129).is_err());
        assert!(QuantizationDescriptor::int8_per_channel(&[], &[0]).is_err());
        assert!(QuantizationDescriptor::int8_per_channel(&[0.5, 1.0], &[0]).is_err());
        assert!(QuantizationDescriptor::int8_per_channel(&[0.5, 0.0], &[0, 0]).is_err());
    }

    #[test]
    fn int8_quantize_and_dequantize_round_trip() {
        let d = QuantizationDescriptor::int8(0.25).unwrap();
        assert!(d.is_per_tensor());
        assert_eq!(d.channels(), 1);
        assert_eq!(d.format(), ElementFormat::Int8);
        assert_eq!(d.bytes_per_element(), 1);
        assert_eq!(d.scale(0).unwrap(), 0.25);
        assert_eq!(d.zero_point(0).unwrap(), 0);
        assert!(d.scale(1).is_err());
        assert!(d.zero_point(1).is_err());
        assert_eq!(d.quantize(1.0, 0).unwrap(), 4);
        assert_eq!(d.dequantize(4, 0).unwrap(), 1.0);
        assert_eq!(d.quantize(-2.5, 0).unwrap(), -10);
        assert_eq!(d.dequantize(-10, 0).unwrap(), -2.5);
        assert_eq!(d.quantize(0.0, 0).unwrap(), 0);
        assert_eq!(d.dequantize(0, 0).unwrap(), 0.0);
        assert!(d.quantize(f32::NAN, 0).is_err());
        assert_eq!(d.quantize(f32::INFINITY, 0).unwrap(), 127);
        assert_eq!(d.quantize(f32::NEG_INFINITY, 0).unwrap(), -128);
    }

    #[test]
    fn int8_quantize_clamps_to_the_code_range() {
        let d = QuantizationDescriptor::int8(0.25).unwrap();
        assert_eq!(d.quantize(100.0, 0).unwrap(), 127);
        assert_eq!(d.quantize(-100.0, 0).unwrap(), -128);
        assert_eq!(d.dequantize(127, 0).unwrap(), 31.75);
        assert_eq!(d.dequantize(-128, 0).unwrap(), -32.0);
    }

    #[test]
    fn int8_quantize_breaks_ties_away_from_zero() {
        let d = QuantizationDescriptor::int8(1.0).unwrap();
        assert_eq!(d.quantize(2.5, 0).unwrap(), 3);
        assert_eq!(d.quantize(-2.5, 0).unwrap(), -3);
        assert_eq!(d.quantize(0.5, 0).unwrap(), 1);
        assert_eq!(d.quantize(-0.5, 0).unwrap(), -1);
        assert_eq!(d.quantize(2.4, 0).unwrap(), 2);
        assert_eq!(d.quantize(-2.4, 0).unwrap(), -2);
    }

    #[test]
    fn int8_zero_point_shifts_the_codes() {
        let d = QuantizationDescriptor::int8_with_zero_point(0.5, 10).unwrap();
        assert_eq!(d.zero_point(0).unwrap(), 10);
        assert_eq!(d.quantize(5.0, 0).unwrap(), 20);
        assert_eq!(d.quantize(0.0, 0).unwrap(), 10);
        assert_eq!(d.dequantize(20, 0).unwrap(), 5.0);
        assert_eq!(d.dequantize(10, 0).unwrap(), 0.0);
    }

    #[test]
    fn per_channel_descriptors_select_their_scale() {
        let d = QuantizationDescriptor::int8_per_channel(&[0.5, 1.0], &[0, 0]).unwrap();
        assert!(!d.is_per_tensor());
        assert_eq!(d.channels(), 2);
        assert_eq!(d.scale(0).unwrap(), 0.5);
        assert_eq!(d.scale(1).unwrap(), 1.0);
        assert_eq!(d.zero_point(1).unwrap(), 0);
        assert_eq!(d.quantize(1.0, 0).unwrap(), 2);
        assert_eq!(d.quantize(1.0, 1).unwrap(), 1);
        assert_eq!(d.dequantize(2, 0).unwrap(), 1.0);
        assert!(d.scale(2).is_err());
        assert!(d.zero_point(2).is_err());
        assert!(d.quantize(1.0, 2).is_err());
    }

    #[test]
    fn float16_descriptors_refuse_codes() {
        let d = QuantizationDescriptor::float16();
        assert_eq!(d.format(), ElementFormat::Float16);
        assert_eq!(d.bytes_per_element(), 2);
        assert_eq!(d.channels(), 1);
        assert!(d.is_per_tensor());
        assert_eq!(d.scale(0).unwrap(), 1.0);
        assert_eq!(d.zero_point(0).unwrap(), 0);
        assert!(d.quantize(1.0, 0).is_err());
        assert!(d.dequantize(1, 0).is_err());
    }

    // -----------------------------------------------------------------------
    // Shapes and specs
    // -----------------------------------------------------------------------

    #[test]
    fn shapes_count_elements_and_tiling() {
        assert_eq!(TensorShape::new(vec![]).elements().unwrap(), 1);
        assert_eq!(TensorShape::new(vec![4]).elements().unwrap(), 4);
        assert_eq!(TensorShape::new(vec![2, 3]).elements().unwrap(), 6);
        assert_eq!(TensorShape::new(vec![2, 3, 4]).elements().unwrap(), 24);
        assert_eq!(TensorShape::new(vec![0, 5]).elements().unwrap(), 0);
        assert_eq!(TensorShape::new(vec![2, 3]).rank(), 2);
        assert_eq!(TensorShape::new(vec![]).tiling().unwrap(), (1, 1, 1));
        assert_eq!(TensorShape::new(vec![5]).tiling().unwrap(), (1, 5, 1));
        assert_eq!(TensorShape::new(vec![2, 3]).tiling().unwrap(), (1, 2, 3));
        assert_eq!(TensorShape::new(vec![4, 2, 3]).tiling().unwrap(), (4, 2, 3));
        assert_eq!(TensorShape::new(vec![2, 3, 4]).tiling().unwrap(), (2, 3, 4));
        // The tiling invariant holds for every shape.
        for dims in [vec![], vec![5], vec![2, 3], vec![4, 2, 3], vec![2, 3, 4], vec![3, 0, 4]] {
            let shape = TensorShape::new(dims);
            let (slices, width, height) = shape.tiling().unwrap();
            assert_eq!(
                slices * u64::from(width) * u64::from(height),
                shape.elements().unwrap()
            );
        }
    }

    #[test]
    fn shape_element_count_overflow_is_refused() {
        let shape = TensorShape::new(vec![1 << 22, 1 << 22, 1 << 22]);
        assert!(shape.elements().is_err());
    }

    #[test]
    fn spec_bytes_are_checked() {
        assert_eq!(int8_spec(8, 6, 0.5).bytes().unwrap(), 48);
        assert_eq!(fp16_spec(8, 6).bytes().unwrap(), 96);
        // A shape whose elements fit 64 bits but whose bytes do not.
        let huge = TensorSpec::new(
            TensorShape::new(vec![u32::MAX, 1 << 31, 2]),
            QuantizationDescriptor::float16(),
        );
        assert_eq!(
            huge.elements().unwrap(),
            ((1u64 << 32) - 1) * (1u64 << 31) * 2
        );
        assert!(huge.bytes().is_err());
    }

    // -----------------------------------------------------------------------
    // Owned tile splitting
    // -----------------------------------------------------------------------

    #[test]
    fn tile_shapes_reject_zero_extents() {
        assert!(TileShape::new(0, 2).is_err());
        assert!(TileShape::new(2, 0).is_err());
        assert!(TileShape::new(2, 2).is_ok());
    }

    #[test]
    fn split_covers_the_plane_exactly() {
        let spec = int8_spec(8, 6, 0.5);
        let data = plane(8, 6);
        let split = split_owned(&data, &spec, TileShape::new(4, 2).unwrap(), 0).unwrap();
        assert_eq!(split.plan.columns, 2);
        assert_eq!(split.plan.rows, 3);
        assert_eq!(split.plan.slices, 1);
        assert_eq!(split.plan.tile_count, 6);
        assert_eq!(split.plan.core_bytes, 48);
        assert_eq!(split.plan.owned_bytes, 48);
        assert_eq!(split.tiles.len(), 6);
        // Row-major order: slice, then row, then column.
        for (position, tile) in split.tiles.iter().enumerate() {
            assert_eq!(tile.region.index, position as u64);
            assert_eq!(tile.region.slice, 0);
            assert_eq!(tile.region.row, position as u32 / 2);
            assert_eq!(tile.region.column, position as u32 % 2);
        }
        // The first tile carries the top-left 4x2 corner.
        let first = &split.tiles[0];
        assert_eq!(
            (
                first.region.core_x,
                first.region.core_y,
                first.region.core_width,
                first.region.core_height
            ),
            (0, 0, 4, 2)
        );
        assert_eq!(first.region.halo, 0);
        assert_eq!(first.region.owned_width, 4);
        assert_eq!(first.region.owned_height, 2);
        let mut expected = Vec::new();
        expected.extend_from_slice(&data[0..4]);
        expected.extend_from_slice(&data[8..12]);
        assert_eq!(first.bytes, expected);
        // Reassembly restores the source.
        assert_eq!(reassemble(&split, &spec).unwrap(), data);
    }

    #[test]
    fn split_handles_remainder_tiles() {
        let spec = int8_spec(7, 5, 0.5);
        let data = plane(7, 5);
        let split = split_owned(&data, &spec, TileShape::new(4, 2).unwrap(), 0).unwrap();
        assert_eq!(split.plan.columns, 2);
        assert_eq!(split.plan.rows, 3);
        assert_eq!(split.plan.tile_count, 6);
        let last = split.tiles.last().unwrap();
        assert_eq!(
            (
                last.region.core_x,
                last.region.core_y,
                last.region.core_width,
                last.region.core_height
            ),
            (4, 4, 3, 1)
        );
        assert_eq!(reassemble(&split, &spec).unwrap(), data);
    }

    #[test]
    fn split_halo_copies_the_border_and_clamps_at_the_edge() {
        let spec = int8_spec(12, 12, 0.5);
        let data = plane(12, 12);
        let split = split_owned(&data, &spec, TileShape::new(4, 4).unwrap(), 1).unwrap();
        assert_eq!(split.plan.columns, 3);
        assert_eq!(split.plan.rows, 3);
        assert_eq!(split.plan.tile_count, 9);
        assert_eq!(split.plan.core_bytes, 144);
        assert_eq!(split.plan.owned_bytes, 256);
        // The interior tile: the core grows by one on every side.
        let middle = &split.tiles[4]; // row 1, column 1
        assert_eq!((middle.region.core_x, middle.region.core_y), (4, 4));
        assert_eq!(
            (
                middle.region.owned_x,
                middle.region.owned_y,
                middle.region.owned_width,
                middle.region.owned_height
            ),
            (3, 3, 6, 6)
        );
        // The interior tile's owned rows are plane rows 3..9, columns 3..9.
        let mut expected = Vec::new();
        for row in 3..9 {
            expected.extend_from_slice(&data[row * 12 + 3..row * 12 + 9]);
        }
        assert_eq!(middle.bytes, expected);
        // The top-left corner tile: the halo clamps at two plane edges.
        let corner = &split.tiles[0];
        assert_eq!(
            (
                corner.region.owned_x,
                corner.region.owned_y,
                corner.region.owned_width,
                corner.region.owned_height
            ),
            (0, 0, 5, 5)
        );
        // The bottom-right corner tile clamps the other two edges.
        let far_corner = &split.tiles[8];
        assert_eq!(
            (
                far_corner.region.owned_x,
                far_corner.region.owned_y,
                far_corner.region.owned_width,
                far_corner.region.owned_height
            ),
            (7, 7, 5, 5)
        );
        // Reassembly drops the halo and restores the source.
        assert_eq!(reassemble(&split, &spec).unwrap(), data);
    }

    #[test]
    fn a_halo_larger_than_the_plane_clamps_to_the_whole_plane() {
        let spec = int8_spec(8, 6, 0.5);
        let data = plane(8, 6);
        let split = split_owned(&data, &spec, TileShape::new(4, 2).unwrap(), 100).unwrap();
        let first = &split.tiles[0];
        assert_eq!(
            (
                first.region.owned_x,
                first.region.owned_y,
                first.region.owned_width,
                first.region.owned_height
            ),
            (0, 0, 8, 6)
        );
        assert_eq!(first.bytes, data);
        assert_eq!(reassemble(&split, &spec).unwrap(), data);
    }

    #[test]
    fn tiles_own_their_bytes() {
        let spec = int8_spec(8, 6, 0.5);
        let data = plane(8, 6);
        let split = split_owned(&data, &spec, TileShape::new(4, 2).unwrap(), 1).unwrap();
        // Overwriting the source after the split must not touch any tile.
        let mut mutable = data.clone();
        mutable.fill(0xFF);
        for tile in &split.tiles {
            assert_ne!(tile.bytes, vec![0xFFu8; tile.bytes.len()]);
        }
        assert_eq!(reassemble(&split, &spec).unwrap(), data);
    }

    #[test]
    fn an_empty_tensor_splits_into_no_tiles() {
        let spec = TensorSpec::new(
            TensorShape::new(vec![0, 4]),
            QuantizationDescriptor::int8(0.5).unwrap(),
        );
        let split = split_owned(&[], &spec, TileShape::new(4, 2).unwrap(), 1).unwrap();
        assert_eq!(split.plan.tile_count, 0);
        assert_eq!(split.plan.columns, 0);
        assert!(split.tiles.is_empty());
        assert_eq!(reassemble(&split, &spec).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn split_rejects_a_wrong_length_buffer() {
        let spec = int8_spec(8, 6, 0.5);
        let data = plane(8, 6);
        let err = split_owned(&data[..47], &spec, TileShape::new(4, 2).unwrap(), 0).unwrap_err();
        assert!(err.contains("47"), "{err}");
        assert!(err.contains("48"), "{err}");
    }

    #[test]
    fn split_covers_every_leading_slice() {
        let spec = TensorSpec::new(
            TensorShape::new(vec![2, 4, 6]),
            QuantizationDescriptor::int8(0.5).unwrap(),
        );
        let data = plane(24, 2); // 48 bytes: two 4x6 planes
        let split = split_owned(&data, &spec, TileShape::new(2, 3).unwrap(), 0).unwrap();
        assert_eq!(split.plan.slices, 2);
        assert_eq!(split.plan.columns, 2);
        assert_eq!(split.plan.rows, 2);
        assert_eq!(split.plan.tile_count, 8);
        // Tile 4 is the first tile of the second slice.
        let tile = &split.tiles[4];
        assert_eq!(tile.region.slice, 1);
        assert_eq!(tile.region.index, 4);
        assert_eq!(
            (
                tile.region.core_x,
                tile.region.core_y,
                tile.region.core_width,
                tile.region.core_height
            ),
            (0, 0, 2, 3)
        );
        let expected: Vec<u8> = [24, 25, 28, 29, 32, 33].iter().map(|&i| data[i]).collect();
        assert_eq!(tile.bytes, expected);
        assert_eq!(reassemble(&split, &spec).unwrap(), data);
    }

    // -----------------------------------------------------------------------
    // Reassembly
    // -----------------------------------------------------------------------

    #[test]
    fn reassemble_does_not_depend_on_tile_order() {
        let spec = int8_spec(12, 12, 0.5);
        let data = plane(12, 12);
        let split = split_owned(&data, &spec, TileShape::new(4, 4).unwrap(), 1).unwrap();
        let mut reversed = split.tiles.clone();
        reversed.reverse();
        let flipped = TileSplit {
            plan: split.plan.clone(),
            tiles: reversed,
        };
        assert_eq!(reassemble(&flipped, &spec).unwrap(), data);
    }

    #[test]
    fn reassemble_rejects_a_gap() {
        let spec = int8_spec(8, 6, 0.5);
        let data = plane(8, 6);
        let split = split_owned(&data, &spec, TileShape::new(4, 2).unwrap(), 0).unwrap();
        let mut tiles = split.tiles.clone();
        tiles.remove(3);
        let gapped = TileSplit {
            plan: split.plan,
            tiles,
        };
        let err = reassemble(&gapped, &spec).unwrap_err();
        assert!(err.contains("covered by no tile"), "{err}");
    }

    #[test]
    fn reassemble_rejects_overlapping_cores() {
        let spec = int8_spec(8, 6, 0.5);
        let data = plane(8, 6);
        let split = split_owned(&data, &spec, TileShape::new(4, 2).unwrap(), 0).unwrap();
        let mut tiles = split.tiles.clone();
        tiles.push(tiles[0].clone());
        let overlapped = TileSplit {
            plan: split.plan,
            tiles,
        };
        let err = reassemble(&overlapped, &spec).unwrap_err();
        assert!(err.contains("covered by more than one tile"), "{err}");
    }

    #[test]
    fn reassemble_rejects_a_wrong_length_tile() {
        let spec = int8_spec(12, 12, 0.5);
        let data = plane(12, 12);
        let split = split_owned(&data, &spec, TileShape::new(4, 4).unwrap(), 1).unwrap();
        let mut tiles = split.tiles.clone();
        let shorten = tiles[0].bytes.len() - 1;
        tiles[0].bytes.truncate(shorten);
        let clipped = TileSplit {
            plan: split.plan,
            tiles,
        };
        let err = reassemble(&clipped, &spec).unwrap_err();
        assert!(err.contains("carries"), "{err}");
    }

    // -----------------------------------------------------------------------
    // Dispatch routing
    // -----------------------------------------------------------------------

    #[test]
    fn routing_picks_the_default_first_engine_within_budget() {
        let router = ComputeRouter::new(all_devices(), standard_policy());
        let decision = router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap();
        assert_eq!(decision.engine, Engine::Npu);
        assert_eq!(decision.batch, 8);
        assert_eq!(decision.per_sample_bytes, 144);
        // The accelerator ceiling is half of the measured 8GB.
        assert_eq!(decision.budget_bytes, 4u64 << 30);
        assert!(decision.skipped.is_empty());
        assert!(!decision.preferred_honored);
        assert!(decision.relocated.is_none());
    }

    #[test]
    fn routing_falls_through_absent_and_disabled_engines() {
        let mut devices = all_devices();
        devices[0].present = false;
        let router = ComputeRouter::new(devices.clone(), standard_policy());
        let decision = router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap();
        assert_eq!(decision.engine, Engine::Gpu);
        assert_eq!(
            decision.skipped,
            vec![Skipped {
                engine: Engine::Npu,
                reason: SkipReason::NotPresent
            }]
        );

        devices[0].present = true;
        devices[0].enabled = false;
        let router = ComputeRouter::new(devices.clone(), standard_policy());
        let decision = router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap();
        assert_eq!(decision.engine, Engine::Gpu);
        assert_eq!(
            decision.skipped,
            vec![Skipped {
                engine: Engine::Npu,
                reason: SkipReason::Disabled
            }]
        );

        // No accelerator left: the synthesized CPU baseline takes the job.
        devices[0].present = false;
        devices[1].present = false;
        devices[2].enabled = false;
        let router = ComputeRouter::new(devices, standard_policy());
        let decision = router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap();
        assert_eq!(decision.engine, Engine::Cpu);
        assert_eq!(
            decision.skipped,
            vec![
                Skipped {
                    engine: Engine::Npu,
                    reason: SkipReason::NotPresent
                },
                Skipped {
                    engine: Engine::Gpu,
                    reason: SkipReason::NotPresent
                },
                Skipped {
                    engine: Engine::Vulkan,
                    reason: SkipReason::Disabled
                },
            ]
        );
    }

    #[test]
    fn routing_skips_engines_that_carry_the_wrong_format() {
        // The NPU carries INT8 only; an FP16 job passes it over.
        let mut devices = all_devices();
        devices[0].format_mask = FORMAT_INT8;
        let router = ComputeRouter::new(devices.clone(), standard_policy());
        let decision = router
            .route(&request(fp16_spec(8, 6), fp16_spec(8, 6)))
            .unwrap();
        assert_eq!(decision.engine, Engine::Gpu);
        assert_eq!(
            decision.skipped,
            vec![Skipped {
                engine: Engine::Npu,
                reason: SkipReason::FormatUnsupported
            }]
        );
        // The same holds when only the output format is missing.
        let router = ComputeRouter::new(devices, standard_policy());
        let decision = router
            .route(&request(fp16_spec(8, 6), int8_spec(8, 6, 0.5)))
            .unwrap();
        assert_eq!(decision.engine, Engine::Gpu);
        assert_eq!(decision.skipped.len(), 1);
        assert_eq!(decision.skipped[0].reason, SkipReason::FormatUnsupported);
    }

    #[test]
    fn routing_sizes_the_batch_against_the_device_budget() {
        // The measured device memory caps the budget below the pool ceiling:
        // Standard mode applies R16's 50% share (1000 / 2 = 500 bytes -> 3 samples),
        // while YOLO lifts the share to the full measured 1000 bytes (6 samples).
        let mut devices = all_devices();
        devices[0].device_bytes = 1000;
        let router = ComputeRouter::new(devices.clone(), standard_policy());
        let decision = router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap();
        assert_eq!(decision.engine, Engine::Npu);
        assert_eq!(decision.budget_bytes, 500);
        // floor(500 / 144) = 3 samples fit in Standard mode.
        assert_eq!(decision.batch, 3);

        let yolo_policy = BudgetPolicy::new(
            ResourceMode::Yolo,
            MemoryCapacity::new(32u64 << 30, 16u64 << 30, 8u64 << 30, 4u64 << 30, false),
        );
        let yolo_decision = ComputeRouter::new(devices, yolo_policy)
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap();
        assert_eq!(yolo_decision.engine, Engine::Npu);
        assert_eq!(yolo_decision.budget_bytes, 1000);
        // floor(1000 / 144) = 6 samples fit in YOLO mode.
        assert_eq!(yolo_decision.batch, 6);
    }

    #[test]
    fn routing_skips_an_engine_whose_budget_holds_no_sample() {
        let mut devices = all_devices();
        devices[0].device_bytes = 100; // under one 144-byte sample
        let router = ComputeRouter::new(devices, standard_policy());
        let decision = router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap();
        assert_eq!(decision.engine, Engine::Gpu);
        assert_eq!(
            decision.skipped,
            vec![Skipped {
                engine: Engine::Npu,
                reason: SkipReason::OverBudget
            }]
        );
    }

    #[test]
    fn routing_reports_when_no_engine_can_carry_the_job() {
        let devices = vec![
            DeviceProfile::accelerator(Engine::Npu, FORMAT_ALL, 100, false),
            DeviceProfile::accelerator(Engine::Gpu, FORMAT_ALL, 100, false),
            DeviceProfile::accelerator(Engine::Vulkan, FORMAT_ALL, 100, false),
            {
                let mut cpu = DeviceProfile::cpu();
                cpu.device_bytes = 100;
                cpu
            },
        ];
        let router = ComputeRouter::new(devices, standard_policy());
        match router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap_err()
        {
            RouteError::NoEligibleEngine { skipped } => {
                assert_eq!(skipped.len(), 4);
                assert!(skipped.iter().all(|skip| skip.reason == SkipReason::OverBudget));
            }
            other => panic!("expected NoEligibleEngine, got {other}"),
        }
    }

    #[test]
    fn a_coherent_pool_counts_its_memory_once() {
        let policy = BudgetPolicy::new(
            ResourceMode::Standard,
            MemoryCapacity::new(32u64 << 30, 16u64 << 30, 8u64 << 30, 4u64 << 30, true),
        );
        let npu = DeviceProfile::accelerator(Engine::Npu, FORMAT_ALL, 0, true);
        let router = ComputeRouter::new(vec![npu], policy);
        let decision = router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap();
        assert_eq!(decision.engine, Engine::Npu);
        // The coherent pool budgets as the single system ceiling, 16GB.
        assert_eq!(decision.budget_bytes, 16u64 << 30);
    }

    #[test]
    fn hybrid_shared_device_cannot_borrow_discrete_heap() {
        for mode in [
            ResourceMode::Standard,
            ResourceMode::Performance,
            ResourceMode::Yolo,
        ] {
            let capacity =
                MemoryCapacity::new(32u64 << 30, 32u64 << 30, 16u64 << 30, 16u64 << 30, false);
            let policy = BudgetPolicy::new(mode, capacity);
            let mut shared = DeviceProfile::accelerator(Engine::Npu, FORMAT_ALL, 0, true);
            shared.device_id = Some("npu:shared".into());
            let mut local =
                DeviceProfile::accelerator(Engine::Gpu, FORMAT_ALL, 16u64 << 30, false);
            local.device_id = Some("gpu:local".into());
            for devices in [
                vec![shared.clone(), local.clone()],
                vec![local.clone(), shared.clone()],
            ] {
                let router = ComputeRouter::new(devices, policy.clone());
                let request = request(int8_spec(8, 6, 0.5), fp16_spec(8, 6));
                let shared_decision = router.route_for_device(&request, "npu:shared").unwrap();
                let local_decision = router.route_for_device(&request, "gpu:local").unwrap();
                assert_eq!(shared_decision.device_id.as_deref(), Some("npu:shared"));
                assert_eq!(shared_decision.budget_bytes, policy.system_ceiling());
                assert_eq!(
                    local_decision.budget_bytes,
                    policy.device_ceiling(16u64 << 30)
                );
            }
        }
    }

    #[test]
    fn physical_pin_never_uses_another_device_or_format() {
        let capacity =
            MemoryCapacity::new(32u64 << 30, 32u64 << 30, 24u64 << 30, 24u64 << 30, false);
        let policy = BudgetPolicy::new(ResourceMode::Standard, capacity);
        let mut small =
            DeviceProfile::accelerator(Engine::Gpu, FORMAT_FLOAT16, 8u64 << 30, false);
        small.device_id = Some("gpu:small".into());
        let mut large =
            DeviceProfile::accelerator(Engine::Gpu, FORMAT_FLOAT16, 16u64 << 30, false);
        large.device_id = Some("gpu:large".into());
        let mut quantized = DeviceProfile::accelerator(Engine::Npu, FORMAT_INT8, 0, true);
        quantized.device_id = Some("npu:quantized".into());
        let mut req = request(fp16_spec(1, 1), fp16_spec(1, 1));
        for order in [
            vec![small.clone(), large.clone(), quantized.clone()],
            vec![quantized.clone(), large.clone(), small.clone()],
        ] {
            req.preferred = Some(Engine::Gpu);
            let router = ComputeRouter::new(order, policy.clone());
            let first = router.route_for_device(&req, "gpu:small").unwrap();
            let second = router.route_for_device(&req, "gpu:large").unwrap();
            assert_eq!(first.device_id.as_deref(), Some("gpu:small"));
            assert_eq!(first.budget_bytes, 4u64 << 30);
            assert_eq!(second.device_id.as_deref(), Some("gpu:large"));
            assert_eq!(second.budget_bytes, 8u64 << 30);
            assert_eq!(
                router
                    .route_for_device(&req, "npu:quantized")
                    .unwrap()
                    .engine,
                Engine::Cpu
            );
            assert_eq!(
                router.route_for_device(&req, "gpu:missing").unwrap().engine,
                Engine::Cpu
            );
            req.preferred = Some(Engine::Cpu);
            assert_eq!(router.route(&req).unwrap().engine, Engine::Cpu);
        }
    }

    #[test]
    fn performance_mode_raises_the_budget_ceiling() {
        let policy = BudgetPolicy::new(
            ResourceMode::Performance,
            MemoryCapacity::new(32u64 << 30, 16u64 << 30, 8u64 << 30, 4u64 << 30, false),
        );
        let expected = policy.accelerator_ceiling();
        let npu = DeviceProfile::accelerator(Engine::Npu, FORMAT_ALL, 0, false);
        let router = ComputeRouter::new(vec![npu], policy);
        let decision = router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap();
        assert_eq!(decision.engine, Engine::Npu);
        assert_eq!(decision.budget_bytes, expected);
        // Performance keeps the reservation but never sits below Standard.
        assert!(expected > 4u64 << 30, "{expected}");
    }

    #[test]
    fn a_preferred_engine_is_honored_when_eligible() {
        let router = ComputeRouter::new(all_devices(), standard_policy());
        let mut req = request(int8_spec(8, 6, 0.5), fp16_spec(8, 6));
        req.preferred = Some(Engine::Vulkan);
        let decision = router.route(&req).unwrap();
        assert_eq!(decision.engine, Engine::Vulkan);
        assert!(decision.preferred_honored);
        // Every accelerator is present, so the route skips nothing.
        assert!(decision.skipped.is_empty());
    }

    #[test]
    fn a_preference_matching_the_default_is_not_counted_as_honored() {
        let router = ComputeRouter::new(all_devices(), standard_policy());
        let mut req = request(int8_spec(8, 6, 0.5), fp16_spec(8, 6));
        req.preferred = Some(Engine::Npu);
        let decision = router.route(&req).unwrap();
        assert_eq!(decision.engine, Engine::Npu);
        assert!(!decision.preferred_honored);
        assert!(decision.skipped.is_empty());
    }

    #[test]
    fn an_ineligible_preference_falls_through_to_the_default_order() {
        let mut devices = all_devices();
        devices[0].present = false;
        let router = ComputeRouter::new(devices, standard_policy());
        let mut req = request(int8_spec(8, 6, 0.5), fp16_spec(8, 6));
        req.preferred = Some(Engine::Npu);
        let decision = router.route(&req).unwrap();
        assert_eq!(decision.engine, Engine::Gpu);
        assert!(!decision.preferred_honored);
        assert_eq!(
            decision.skipped,
            vec![Skipped {
                engine: Engine::Npu,
                reason: SkipReason::NotPresent
            }]
        );
    }

    #[test]
    fn routing_synthesizes_the_cpu_baseline_when_no_device_reports_one() {
        let router = ComputeRouter::new(vec![], standard_policy());
        let decision = router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap();
        assert_eq!(decision.engine, Engine::Cpu);
        assert_eq!(decision.batch, 8);
        // The system ceiling is half of the measured 32GB.
        assert_eq!(decision.budget_bytes, 16u64 << 30);
        assert_eq!(
            decision.skipped,
            vec![
                Skipped {
                    engine: Engine::Npu,
                    reason: SkipReason::NotPresent
                },
                Skipped {
                    engine: Engine::Gpu,
                    reason: SkipReason::NotPresent
                },
                Skipped {
                    engine: Engine::Vulkan,
                    reason: SkipReason::NotPresent
                },
            ]
        );
    }

    #[test]
    fn the_cpu_baseline_is_mandatory_and_can_be_the_only_choice() {
        // An explicit CPU profile stands in like the synthesized one.
        let router = ComputeRouter::new(vec![DeviceProfile::cpu()], standard_policy());
        let decision = router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap();
        assert_eq!(decision.engine, Engine::Cpu);
        // Withdraw the CPU as well: routing has no last resort.
        let mut cpu = DeviceProfile::cpu();
        cpu.present = false;
        let router = ComputeRouter::new(vec![cpu], standard_policy());
        match router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap_err()
        {
            RouteError::NoEligibleEngine { skipped } => {
                assert_eq!(skipped.len(), 4);
                assert!(skipped.iter().all(|skip| skip.reason == SkipReason::NotPresent));
            }
            other => panic!("expected NoEligibleEngine, got {other}"),
        }
    }

    #[test]
    fn incompatible_first_profile_does_not_hide_other_devices() {
        let devices = vec![
            DeviceProfile::accelerator(Engine::Npu, FORMAT_INT8, 8u64 << 30, false),
            DeviceProfile::accelerator(Engine::Npu, FORMAT_ALL, 8u64 << 30, false),
            DeviceProfile::accelerator(Engine::Gpu, FORMAT_ALL, 8u64 << 30, false),
        ];
        let router = ComputeRouter::new(devices, standard_policy());
        let decision = router
            .route(&request(fp16_spec(8, 6), fp16_spec(8, 6)))
            .unwrap();
        // Format refusal belongs to the first device, not the whole class.
        assert_eq!(decision.engine, Engine::Npu);
        assert_eq!(
            decision.skipped,
            vec![
                Skipped {
                    engine: Engine::Npu,
                    reason: SkipReason::FormatUnsupported
                },
                Skipped {
                    engine: Engine::Vulkan,
                    reason: SkipReason::NotPresent
                },
            ]
        );
    }

    #[test]
    fn routing_after_failure_records_the_relocation_and_is_deterministic() {
        let router = ComputeRouter::new(all_devices(), standard_policy());
        let req = request(int8_spec(8, 6, 0.5), fp16_spec(8, 6));
        let first = router.route(&req).unwrap();
        assert_eq!(first.engine, Engine::Npu);
        assert!(first.relocated.is_none());
        let fallback = router
            .route_after_failure(&req, Engine::Npu, RelocationCause::ExecutionFailed)
            .unwrap();
        assert_eq!(fallback.engine, Engine::Gpu);
        assert_eq!(
            fallback.relocated,
            Some(Relocation {
                from: Engine::Npu,
                to: Engine::Gpu,
                cause: RelocationCause::ExecutionFailed
            })
        );
        assert_eq!(
            fallback.skipped,
            vec![Skipped {
                engine: Engine::Npu,
                reason: SkipReason::Excluded
            }]
        );
        // The same failure always produces the same decision.
        let again = router
            .route_after_failure(&req, Engine::Npu, RelocationCause::ExecutionFailed)
            .unwrap();
        assert_eq!(fallback, again);
        assert!(fallback
            .describe()
            .contains("relocated from NPU (execution failed)"));
    }

    #[test]
    fn routing_after_failure_can_leave_no_eligible_engine() {
        let mut cpu = DeviceProfile::cpu();
        cpu.present = false;
        let devices = vec![
            DeviceProfile::accelerator(Engine::Npu, FORMAT_ALL, 8u64 << 30, false),
            cpu,
        ];
        let router = ComputeRouter::new(devices, standard_policy());
        let req = request(int8_spec(8, 6, 0.5), fp16_spec(8, 6));
        match router
            .route_after_failure(&req, Engine::Npu, RelocationCause::Withdrawn)
            .unwrap_err()
        {
            RouteError::NoEligibleEngine { skipped } => {
                assert_eq!(
                    skipped,
                    vec![
                        Skipped {
                            engine: Engine::Npu,
                            reason: SkipReason::Excluded
                        },
                        Skipped {
                            engine: Engine::Gpu,
                            reason: SkipReason::NotPresent
                        },
                        Skipped {
                            engine: Engine::Vulkan,
                            reason: SkipReason::NotPresent
                        },
                        Skipped {
                            engine: Engine::Cpu,
                            reason: SkipReason::NotPresent
                        },
                    ]
                );
            }
            other => panic!("expected NoEligibleEngine, got {other}"),
        }
    }

    #[test]
    fn a_request_needs_a_batch_of_at_least_one() {
        let router = ComputeRouter::new(all_devices(), standard_policy());
        let mut req = request(int8_spec(8, 6, 0.5), fp16_spec(8, 6));
        req.max_batch = 0;
        match router.route(&req).unwrap_err() {
            RouteError::Invalid(reason) => assert!(reason.contains("batch"), "{reason}"),
            other => panic!("expected Invalid, got {other}"),
        }
    }

    #[test]
    fn largest_batch_follows_the_budget_arithmetic() {
        assert_eq!(largest_batch(100, 1000, 8), Some(8));
        assert_eq!(largest_batch(300, 1000, 8), Some(3));
        assert_eq!(largest_batch(1001, 1000, 8), None);
        assert_eq!(largest_batch(0, 0, 8), Some(8));
        assert_eq!(largest_batch(100, 0, 8), None);
        assert_eq!(largest_batch(144, 4u64 << 30, 8), Some(8));
    }

    #[test]
    fn a_decision_describes_itself() {
        let mut devices = all_devices();
        devices[0].present = false;
        let router = ComputeRouter::new(devices, standard_policy());
        let decision = router
            .route(&request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
            .unwrap();
        let text = decision.describe();
        assert!(text.contains("GPU batch 8"), "{text}");
        assert!(text.contains("144 bytes per sample"), "{text}");
        assert!(text.contains("4294967296 bytes budget"), "{text}");
        assert!(text.contains("skipped NPU (not present)"), "{text}");
    }

    // -----------------------------------------------------------------------
    // Scheduling and planning
    // -----------------------------------------------------------------------

    #[test]
    fn the_tile_plan_matches_the_split_accounting() {
        let spec = int8_spec(12, 12, 0.5);
        let router = ComputeRouter::new(vec![], standard_policy());
        let scheduler = Scheduler::new(router, TileShape::new(4, 4).unwrap(), 1);
        let plan = scheduler.tile_plan(&spec).unwrap();
        assert_eq!(plan.columns, 3);
        assert_eq!(plan.rows, 3);
        assert_eq!(plan.slices, 1);
        assert_eq!(plan.tiles_per_sample, 9);
        assert_eq!(plan.tile, TileShape::new(4, 4).unwrap());
        assert_eq!(plan.halo, 1);
        assert_eq!(plan.core_bytes, 144);
        // Every axis pair grows by two halo columns; 16 x 16 owned elements.
        assert_eq!(plan.owned_bytes, 256);
        // The accounting matches what the real split produces.
        let data = plane(12, 12);
        let split = split_owned(&data, &spec, plan.tile, plan.halo).unwrap();
        assert_eq!(split.plan.tile_count, plan.tiles_per_sample);
        assert_eq!(split.plan.owned_bytes, plan.owned_bytes);
        assert_eq!(split.plan.core_bytes, plan.core_bytes);
        let owned_total: u64 = split.tiles.iter().map(|tile| tile.bytes.len() as u64).sum();
        assert_eq!(owned_total, plan.owned_bytes);
    }

    #[test]
    fn a_plan_reports_the_dispatch_count() {
        let router = ComputeRouter::new(all_devices(), standard_policy());
        let scheduler = Scheduler::new(router, TileShape::new(2, 3).unwrap(), 0);
        let req = request(int8_spec(8, 6, 0.5), fp16_spec(8, 6));
        let plan = scheduler.plan(&req).unwrap();
        assert_eq!(plan.job, 7);
        assert_eq!(plan.engine, Engine::Npu);
        assert_eq!(plan.batch, 8);
        assert_eq!(plan.per_sample_bytes, 144);
        assert_eq!(plan.budget_bytes, 4u64 << 30);
        // An 8x6 plane splits into 4x2 tiles: 4 columns, 2 rows, 8 tiles.
        assert_eq!(plan.tiles.columns, 4);
        assert_eq!(plan.tiles.rows, 2);
        assert_eq!(plan.tiles.slices, 1);
        assert_eq!(plan.tiles.tiles_per_sample, 8);
        assert_eq!(plan.tiles.core_bytes, 48);
        assert_eq!(plan.tiles.owned_bytes, 48);
        assert_eq!(plan.total_dispatches, 64);
        assert!(plan.relocated.is_none());
        let text = plan.describe();
        assert!(text.contains("job 7 on NPU"), "{text}");
        assert!(text.contains("64 tile dispatches"), "{text}");
    }

    #[test]
    fn a_planned_fallback_records_the_relocation() {
        let router = ComputeRouter::new(all_devices(), standard_policy());
        let scheduler = Scheduler::new(router, TileShape::new(2, 3).unwrap(), 0);
        let req = request(int8_spec(8, 6, 0.5), fp16_spec(8, 6));
        let plan = scheduler
            .plan_after_failure(&req, Engine::Npu, RelocationCause::Withdrawn)
            .unwrap();
        assert_eq!(plan.engine, Engine::Gpu);
        assert_eq!(plan.batch, 8);
        assert_eq!(
            plan.relocated,
            Some(Relocation {
                from: Engine::Npu,
                to: Engine::Gpu,
                cause: RelocationCause::Withdrawn
            })
        );
        assert_eq!(plan.total_dispatches, 64);
        let text = plan.describe();
        assert!(text.contains("relocated from NPU"), "{text}");
    }

    #[test]
    fn a_tile_plan_that_overflows_is_refused() {
        // A 16M x 16M plane with 4096x4096 tiles and a huge halo: the owned
        // byte product reaches 2^72 and must be refused, not wrapped.
        let spec = TensorSpec::new(
            TensorShape::new(vec![1 << 24, 1 << 24]),
            QuantizationDescriptor::int8(0.5).unwrap(),
        );
        let router = ComputeRouter::new(vec![], standard_policy());
        let scheduler = Scheduler::new(router, TileShape::new(4096, 4096).unwrap(), 1 << 24);
        match scheduler.tile_plan(&spec).unwrap_err() {
            PlanError::Shape(reason) => assert!(reason.contains("overflow"), "{reason}"),
            other => panic!("expected a shape error, got {other}"),
        }
    }

    // -----------------------------------------------------------------------
    // Quantization conversion and the CPU fallback
    // -----------------------------------------------------------------------

    #[test]
    fn convert_tensor_moves_int8_codes_through_float16() {
        let spec = int8_spec(2, 1, 0.5);
        let data = vec![4u8, 250u8]; // codes 4 and -6
        let to = QuantizationDescriptor::float16();
        let out = convert_tensor(&spec, &data, &to).unwrap();
        // Code 4 -> 2.0 -> 0x4000; code -6 -> -3.0 -> 0xC200, little-endian.
        assert_eq!(out, vec![0x00, 0x40, 0x00, 0xC2]);
    }

    #[test]
    fn convert_tensor_moves_float16_values_to_int8_codes() {
        let spec = fp16_spec(2, 1);
        let data = vec![0x00, 0x40, 0x00, 0xC2]; // 2.0 and -3.0
        let to = QuantizationDescriptor::int8(0.5).unwrap();
        let out = convert_tensor(&spec, &data, &to).unwrap();
        // 2.0 -> code 4; -3.0 -> code -6.
        assert_eq!(out, vec![4u8, 250u8]);
    }

    #[test]
    fn convert_tensor_maps_channels_by_plane_column() {
        let from = QuantizationDescriptor::int8_per_channel(&[0.5, 1.0], &[0, 0]).unwrap();
        // A rank-one plane of width four: columns 0..3 walk channels 0, 1.
        let spec = TensorSpec::new(TensorShape::new(vec![4]), from);
        let data = vec![2u8, 1, 4, 2];
        let to = QuantizationDescriptor::int8_per_channel(&[0.25, 2.0], &[0, 0]).unwrap();
        let out = convert_tensor(&spec, &data, &to).unwrap();
        // Column 0 -> channel 0: 2 * 0.5 = 1.0 -> 1.0 / 0.25 = 4.
        // Column 1 -> channel 1: 1 * 1.0 = 1.0 -> 1.0 / 2.0 = 0.5 -> 1.
        // Column 2 -> channel 0: 4 * 0.5 = 2.0 -> 2.0 / 0.25 = 8.
        // Column 3 -> channel 1: 2 * 1.0 = 2.0 -> 2.0 / 2.0 = 1.
        assert_eq!(out, vec![4u8, 1, 8, 1]);
    }

    #[test]
    fn convert_tensor_rejects_a_wrong_length_buffer() {
        let spec = int8_spec(2, 1, 0.5);
        let data = vec![1u8, 2, 3];
        let to = QuantizationDescriptor::float16();
        let err = convert_tensor(&spec, &data, &to).unwrap_err();
        assert!(err.contains("3"), "{err}");
        assert!(err.contains("2"), "{err}");
    }

    #[test]
    fn the_cpu_fallback_matches_the_reference_conversion() {
        let input = int8_spec(8, 6, 0.5);
        let to = QuantizationDescriptor::float16();
        let router = ComputeRouter::new(vec![], standard_policy());
        let scheduler = Scheduler::new(router, TileShape::new(2, 3).unwrap(), 1);
        let req = ComputeRequest {
            id: 1,
            input: input.clone(),
            output: fp16_spec(8, 6),
            max_batch: 4,
            preferred: None,
        };
        let mut samples = vec![coded_plane(8, 6)];
        samples.push(
            coded_plane(8, 6)
                .into_iter()
                .map(|byte| byte.wrapping_add(7))
                .collect(),
        );
        let first = scheduler.run_cpu_fallback(&req, &samples, &to).unwrap();
        assert_eq!(first.len(), 2);
        // The tiled path matches the reference path bit for bit, sample by
        // sample, in input order.
        for (index, sample) in samples.iter().enumerate() {
            assert_eq!(
                first[index],
                convert_tensor(&input, sample, &to).unwrap(),
                "sample {index}"
            );
        }
        // Deterministic: a second run is byte-identical.
        let second = scheduler.run_cpu_fallback(&req, &samples, &to).unwrap();
        assert_eq!(first, second);
    }

    #[test]
    fn the_cpu_fallback_matches_the_reference_conversion_per_channel() {
        let from = QuantizationDescriptor::int8_per_channel(&[0.5, 1.0], &[3, -4]).unwrap();
        let input = TensorSpec::new(TensorShape::new(vec![4, 8]), from);
        let to = QuantizationDescriptor::int8_per_channel(&[0.25, 2.0], &[0, 0]).unwrap();
        let router = ComputeRouter::new(vec![], standard_policy());
        let scheduler = Scheduler::new(router, TileShape::new(3, 2).unwrap(), 2);
        let req = ComputeRequest {
            id: 2,
            input: input.clone(),
            output: TensorSpec::new(TensorShape::new(vec![4, 8]), to.clone()),
            max_batch: 4,
            preferred: None,
        };
        let samples = vec![coded_plane(8, 4)];
        let out = scheduler.run_cpu_fallback(&req, &samples, &to).unwrap();
        assert_eq!(out[0], convert_tensor(&input, &samples[0], &to).unwrap());
    }

    #[test]
    fn the_cpu_fallback_refuses_a_wrong_length_sample() {
        let input = int8_spec(8, 6, 0.5);
        let to = QuantizationDescriptor::float16();
        let router = ComputeRouter::new(vec![], standard_policy());
        let scheduler = Scheduler::new(router, TileShape::new(2, 3).unwrap(), 1);
        let req = ComputeRequest {
            id: 3,
            input: input.clone(),
            output: fp16_spec(8, 6),
            max_batch: 4,
            preferred: None,
        };
        let err = scheduler
            .run_cpu_fallback(&req, &[vec![0u8; 10]], &to)
            .unwrap_err();
        assert!(err.contains("sample 0"), "{err}");
        assert!(err.contains("48"), "{err}");
    }

    #[test]
    fn the_cpu_fallback_of_no_samples_is_no_output() {
        let input = int8_spec(8, 6, 0.5);
        let to = QuantizationDescriptor::float16();
        let router = ComputeRouter::new(vec![], standard_policy());
        let scheduler = Scheduler::new(router, TileShape::new(2, 3).unwrap(), 1);
        let req = ComputeRequest {
            id: 4,
            input: input.clone(),
            output: fp16_spec(8, 6),
            max_batch: 4,
            preferred: None,
        };
        let out = scheduler.run_cpu_fallback(&req, &[], &to).unwrap();
        assert!(out.is_empty());
    }

    // -----------------------------------------------------------------------
    // Module conventions
    // -----------------------------------------------------------------------

    #[test]
    fn the_module_starts_no_external_program_and_holds_no_unsafe() {
        // The module is one file, so the scan list is the file itself.
        // The test module is cut off first: it names the very needles it
        // looks for, and those names are test text, not product code.
        let source = include_str!("npu_scheduler.rs");
        let product = source.split("#[cfg(test)]").next().unwrap();
        for needle in [
            "Command",
            "process::Command",
            "unsafe {",
            "unsafe fn",
            "unsafe impl",
            "unsafe extern",
        ] {
            assert!(!product.contains(needle), "{needle} must not appear");
        }
    }

    #[test]
    fn product_text_carries_no_hype_naming_tokens() {
        let source = include_str!("npu_scheduler.rs");
        let product = source.split("#[cfg(test)]").next().unwrap().to_lowercase();
        for token in [
            "native",
            "sota",
            "frontier",
            "elite",
            "ultimate",
            "advanced",
            "enhanced",
            "next-gen",
            "smart",
            "premium",
            "turbo",
            "robust",
            "seamless",
        ] {
            assert!(!product.contains(token), "the naming token {token:?} must not appear");
        }
    }

    #[test]
    fn product_names_carry_no_version_labels() {
        let source = include_str!("npu_scheduler.rs");
        let product = source.split("#[cfg(test)]").next().unwrap();
        for word in product.split(|c: char| !c.is_ascii_alphanumeric()) {
            let low = word.to_ascii_lowercase();
            let labeled = low.len() >= 2
                && low.starts_with('v')
                && low[1..].bytes().all(|c| c.is_ascii_digit());
            assert!(!labeled, "the version label {word:?} must not appear");
        }
    }

    #[test]
    fn the_module_depends_on_no_third_party_crate() {
        let source = include_str!("npu_scheduler.rs");
        let product = source.split("#[cfg(test)]").next().unwrap();
        for line in product.lines() {
            let trimmed = line.trim_start();
            if let Some(rest) = trimmed.strip_prefix("use ") {
                // The operating system's accelerator report is read through
                // the product's own operating-system crate, which lives in
                // this repository. No crate from outside it may be named.
                assert!(
                    rest.starts_with("std::")
                        || rest.starts_with("crate::")
                        || rest.starts_with("disc_os_ffi::"),
                    "the import {rest:?} must come from std, the crate itself or the product's operating-system crate"
                );
            }
        }
        assert!(!product.contains("extern crate"));
    }

    #[test]
    fn scheduler_respects_standard_performance_and_yolo_policies() {
        let host = MemoryCapacity::new(128 << 30, 120 << 30, 0, 0, false);
        let tile = TileShape::new(256, 256).unwrap();

        // ~90.5 GiB per-sample workload (3 x 90000 x 90000 FP16 input+output = 97.2 GB):
        // refused by Standard (64 GiB), admitted by Performance (126 GiB) and YOLO (unbounded).
        let mid_spec = TensorSpec::new(
            TensorShape::new(vec![3, 90_000, 90_000]),
            QuantizationDescriptor::float16(),
        );
        let mid_req = ComputeRequest {
            id: 1,
            input: mid_spec.clone(),
            output: mid_spec,
            max_batch: 1,
            preferred: None,
        };

        // 480 GB per-sample workload (3 x 200000 x 200000 FP16 input+output):
        // refused by Standard and Performance, admitted by YOLO.
        let huge_spec = TensorSpec::new(
            TensorShape::new(vec![3, 200_000, 200_000]),
            QuantizationDescriptor::float16(),
        );
        let huge_req = ComputeRequest {
            id: 2,
            input: huge_spec.clone(),
            output: huge_spec,
            max_batch: 1,
            preferred: None,
        };

        let std_sched = Scheduler::new(
            ComputeRouter::new(vec![DeviceProfile::cpu()], BudgetPolicy::new(ResourceMode::Standard, host)),
            tile,
            4,
        );
        assert!(std_sched.plan(&mid_req).is_err(), "Standard 50% ceiling must refuse mid workload");
        let std_huge = std_sched.plan(&huge_req).unwrap_err().to_string();
        assert!(std_huge.contains("over budget"), "{std_huge}");

        let perf_sched = Scheduler::new(
            ComputeRouter::new(vec![DeviceProfile::cpu()], BudgetPolicy::new(ResourceMode::Performance, host)),
            tile,
            4,
        );
        let perf_mid = perf_sched.plan(&mid_req).expect("Performance must admit mid workload");
        assert_eq!(perf_mid.engine, Engine::Cpu);
        assert!(perf_sched.plan(&huge_req).is_err(), "Performance ceiling must still refuse 480 GB workload");

        let yolo_sched = Scheduler::new(
            ComputeRouter::new(vec![DeviceProfile::cpu()], BudgetPolicy::new(ResourceMode::Yolo, host)),
            tile,
            4,
        );
        let yolo_mid = yolo_sched.plan(&mid_req).expect("YOLO must admit mid workload");
        assert_eq!(yolo_mid.engine, Engine::Cpu);
        let yolo_huge = yolo_sched.plan(&huge_req).expect("YOLO must admit 200000x200000 workload");
        assert_eq!(yolo_huge.engine, Engine::Cpu);
        assert_eq!(yolo_huge.budget_bytes, crate::memory_budget::UNBOUNDED_CEILING);
        assert!(yolo_huge.total_dispatches > 0);
    }

    #[test]
    fn validate_defaults_and_operation_refuse_null_action_and_invalid_fields() {
        let null_action = operation(&serde_json::json!({ "action": null })).unwrap_err();
        assert!(null_action.contains("action must be a string"), "{null_action}");

        let ok_empty = serde_json::Map::new();
        validate_defaults(&ok_empty).expect("empty defaults are valid");
        for pref in ["auto", "npu", "gpu", "cpu"] {
            let valid = serde_json::json!({
                "width": 640,
                "height": 360,
                "channels": 3,
                "preferred": pref,
            });
            validate_defaults(valid.as_object().unwrap()).expect("valid defaults pass");
        }

        for bad in [
            serde_json::json!({ "bogus": 1 }),
            serde_json::json!({ "action": "status" }),
            serde_json::json!({ "mode": "YOLO" }),
            serde_json::json!({ "ceiling_bytes": "abc" }),
            serde_json::json!({ "tile_width": -1 }),
            serde_json::json!({ "width": "abc" }),
            serde_json::json!({ "width": 0 }),
            serde_json::json!({ "width": -1 }),
            serde_json::json!({ "width": null }),
            serde_json::json!({ "height": "abc" }),
            serde_json::json!({ "height": 0 }),
            serde_json::json!({ "height": null }),
            serde_json::json!({ "channels": 0 }),
            serde_json::json!({ "channels": -1 }),
            serde_json::json!({ "channels": null }),
            serde_json::json!({ "preferred": "CPU" }),
            serde_json::json!({ "preferred": "NPU" }),
            serde_json::json!({ "preferred": "GPU" }),
            serde_json::json!({ "preferred": "AUTO" }),
            serde_json::json!({ "preferred": "YOLO" }),
            serde_json::json!({ "preferred": "dsp" }),
            serde_json::json!({ "preferred": 123 }),
            serde_json::json!({ "preferred": null }),
        ] {
            assert!(
                validate_defaults(bad.as_object().unwrap()).is_err(),
                "expected validate_defaults to reject {bad}"
            );
        }
    }

    #[test]
    fn scheduler_dsp_sim_child_worker() {
        let Ok(mode) = std::env::var("DISC_TEST_SCHED_DSP_MODE") else {
            return;
        };
        let out_path = std::env::var("DISC_TEST_SCHED_DSP_OUT").expect("out path");
        match mode.as_str() {
            "hang" => loop {
                std::thread::park();
            },
            "healthy" => {
                let report = disc_os_ffi::signal::Report {
                    request: disc_os_ffi::signal::CDSP_UNSIGNED_MODULE_REQUEST,
                    file: Ok("simulated/libcdsprpc.dll".to_string()),
                    library: Ok("simulated/libcdsprpc.dll".to_string()),
                    shell: Ok("installed CDSP unsigned shell present".to_string()),
                    session: Ok("OEM unsigned CDSP request accepted".to_string()),
                    queue: Ok("DSP queue request and completion verified".to_string()),
                    transport: Ok("queue".to_string()),
                    unsigned: Ok("OEM CDSP skeleton returned verified probe output".to_string()),
                };
                std::fs::write(out_path, disc_os_ffi::signal::encode_report(&report)).unwrap();
            }
            other => panic!("unexpected mode: {other}"),
        }
    }

    type TestSignalProbeFn = dyn Fn() -> disc_os_ffi::signal::Report + Send + Sync;
    static TEST_SIGNAL_PROBE: std::sync::Mutex<Option<std::sync::Arc<TestSignalProbeFn>>> =
        std::sync::Mutex::new(None);

    pub(super) fn test_signal_probe() -> disc_os_ffi::signal::Report {
        let hook = TEST_SIGNAL_PROBE
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        match hook {
            Some(f) => f(),
            None => disc_os_ffi::signal::probe(),
        }
    }

    struct TestSignalProbeGuard;
    impl Drop for TestSignalProbeGuard {
        fn drop(&mut self) {
            *TEST_SIGNAL_PROBE.lock().unwrap_or_else(|p| p.into_inner()) = None;
        }
    }

    #[test]
    fn workload_scheduler_isolates_hanging_dsp_probe_and_recovers_when_healthy() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        let healthy = Arc::new(AtomicBool::new(false));
        let healthy_hook = Arc::clone(&healthy);
        let coord = Arc::new(disc_os_ffi::signal::ProbeCoordinator::new());
        let coord_hook = Arc::clone(&coord);
        let seq = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seq_hook = Arc::clone(&seq);

        *TEST_SIGNAL_PROBE.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::new(move || {
            let is_healthy = healthy_hook.load(Ordering::SeqCst);
            let fp = u64::from(is_healthy);
            let cfg = disc_os_ffi::signal::ProbeConfig {
                timeout: Duration::from_millis(200),
                failure_cooldown: Duration::from_secs(10),
            };
            coord_hook.probe_with(cfg, fp, false, |timeout| {
                let id = seq_hook.fetch_add(1, Ordering::SeqCst);
                let out_path = std::env::temp_dir().join(format!(
                    "disc-sched-dsp-test-{}-{id}.txt",
                    std::process::id()
                ));
                let exe = std::env::current_exe().expect("test binary");
                let mut cmd = std::process::Command::new(exe);
                cmd.arg("--exact")
                    .arg("npu_scheduler::tests::scheduler_dsp_sim_child_worker")
                    .arg("--nocapture")
                    .env(
                        "DISC_TEST_SCHED_DSP_MODE",
                        if is_healthy { "healthy" } else { "hang" },
                    )
                    .env("DISC_TEST_SCHED_DSP_OUT", &out_path);
                let res =
                    disc_os_ffi::signal::run_isolated_child_probe(&mut cmd, &out_path, timeout);
                let _ = std::fs::remove_file(&out_path);
                match res {
                    Ok(report) => report,
                    Err(err) => disc_os_ffi::signal::Report::unavailable(err),
                }
            })
        }));
        let _guard = TestSignalProbeGuard;

        let started = Instant::now();
        let status = operation(&serde_json::json!({ "action": "status" }))
            .expect("workload_scheduler status must remain usable when DSP hangs");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "workload_scheduler hung on wedged DSP loader"
        );
        assert!(
            status["devices"]["dsp"]["unsigned"]
                .as_str()
                .is_some_and(|e| e.contains("timed out") && e.contains("DSP unavailable")),
            "expected scoped DSP timeout in workload_scheduler: {status}"
        );

        // Recovery after driver becomes healthy.
        healthy.store(true, Ordering::SeqCst);
        let recovered = operation(&serde_json::json!({ "action": "status" }))
            .expect("workload_scheduler status after DSP recovery");
        assert!(
            recovered["devices"]["dsp"]["unsigned"].is_null(),
            "expected healthy DSP after recovery: {recovered}"
        );
    }
}
