//! Shared frame geometry and pixel operations for both capture modes.
//!
//! Everything here is a pure function over BGRA byte buffers, so analysis,
//! cropping and overlay reconstruction are testable without a display. No
//! FFI and no unsafe live in this module: the OS side is isolated in
//! crates/disc-os-ffi and the orchestration in src/screen_capture.rs.

use disc_library::memory_budget::{SharedBuffer, WorkingSet};
use disc_library::studio_compositor::surface::ReservedBuffer;

pub type R<T> = Result<T, String>;

/// A rectangle in frame or screen coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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

    /// Drop odd width/height bits; every encoder plane needs even extents.
    pub fn even(&self) -> Self {
        Self {
            x: self.x,
            y: self.y,
            width: self.width & !1,
            height: self.height & !1,
        }
    }

    pub fn contains(&self, x: i32, y: i32) -> bool {
        x >= self.x
            && y >= self.y
            && (x - self.x) < self.width as i32
            && (y - self.y) < self.height as i32
    }

    pub fn intersection(&self, other: &Self) -> Option<Self> {
        let x = self.x.max(other.x);
        let y = self.y.max(other.y);
        let right = (self.x + self.width as i32).min(other.x + other.width as i32);
        let bottom = (self.y + self.height as i32).min(other.y + other.height as i32);
        if right > x && bottom > y {
            Some(Self::new(x, y, (right - x) as u32, (bottom - y) as u32))
        } else {
            None
        }
    }

    pub fn clamp_to(&self, bounds: &Self) -> Option<Self> {
        self.intersection(bounds)
    }

    pub fn area(&self) -> u64 {
        self.width as u64 * self.height as u64
    }

    pub fn inset(&self, amount: u32) -> Self {
        Self {
            x: self.x + amount as i32,
            y: self.y + amount as i32,
            width: self.width.saturating_sub(2 * amount),
            height: self.height.saturating_sub(2 * amount),
        }
    }
}

/// One top-down video frame with a presentation timestamp.
/// Carries 8-bit BGRA for display/preview consumers and optional 16-bit
/// straight RGBA (`0..=65535`) so live compositing and 10-bit/HDR encoders
/// preserve full precision end-to-end without 8-bit truncation.
///
/// Pixel planes are stored in `SharedBuffer` handles so cloning a leased frame
/// shares its immutable backing pixels and live `WorkingSet` reservations
/// without duplicating heap memory.
#[derive(Clone, Debug)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub pts_ms: u64,
    pub bgra: SharedBuffer<u8>,
    pub rgba16: Option<SharedBuffer<[u16; 4]>>,
}

impl PartialEq for Frame {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.pts_ms == other.pts_ms
            && self.bgra == other.bgra
            && self.rgba16 == other.rgba16
    }
}

impl Eq for Frame {}

impl Frame {
    /// A zero-filled frame of the given size.
    pub fn new(width: u32, height: u32, pts_ms: u64) -> Self {
        Self {
            width,
            height,
            pts_ms,
            bgra: SharedBuffer::from_vec(vec![0u8; width as usize * height as usize * 4]),
            rgba16: None,
        }
    }

    /// A frame filled with one solid BGRA colour.
    pub fn solid(color: [u8; 4], width: u32, height: u32, pts_ms: u64) -> Self {
        let mut bgra = vec![0u8; width as usize * height as usize * 4];
        for pixel in bgra.chunks_exact_mut(4) {
            pixel.copy_from_slice(&color);
        }
        Self {
            width,
            height,
            pts_ms,
            bgra: SharedBuffer::from_vec(bgra),
            rgba16: None,
        }
    }

    /// Wrap an existing buffer, refusing a length that does not match the size.
    pub fn from_bgra(width: u32, height: u32, pts_ms: u64, bgra: Vec<u8>) -> R<Self> {
        let expected = width as usize * height as usize * 4;
        if bgra.len() != expected {
            return Err(format!(
                "frame buffer holds {} bytes, expected {expected} for {width}x{height}",
                bgra.len()
            ));
        }
        Ok(Self {
            width,
            height,
            pts_ms,
            bgra: SharedBuffer::from_vec(bgra),
            rgba16: None,
        })
    }

    /// Wrap a working-set-budgeted BGRA buffer, retaining its `WorkingSet`
    /// reservation for the lifetime of this frame and any shared clones.
    pub fn from_reserved_bgra(
        width: u32,
        height: u32,
        pts_ms: u64,
        bgra: ReservedBuffer<u8>,
    ) -> R<Self> {
        let expected = width as usize * height as usize * 4;
        if bgra.len() != expected {
            return Err(format!(
                "frame buffer holds {} bytes, expected {expected} for {width}x{height}",
                bgra.len()
            ));
        }
        let (data, memory) = bgra.into_parts();
        Ok(Self {
            width,
            height,
            pts_ms,
            bgra: SharedBuffer::try_from_reserved(data, memory)?,
            rgba16: None,
        })
    }

    /// Build a frame from 16-bit straight RGBA samples (`0..=65535` per
    /// channel), deriving an 8-bit BGRA preview buffer alongside the lossless
    /// 16-bit plane.
    pub fn from_rgba16(
        width: u32,
        height: u32,
        pts_ms: u64,
        rgba16: Vec<[u16; 4]>,
    ) -> R<Self> {
        let expected = width as usize * height as usize;
        if rgba16.len() != expected {
            return Err(format!(
                "16-bit frame buffer holds {} pixels, expected {expected} for {width}x{height}",
                rgba16.len()
            ));
        }
        let mut bgra = Vec::with_capacity(expected * 4);
        for &[r, g, b, a] in &rgba16 {
            let to8 = |v: u16| ((u32::from(v) * 255 + 32_767) / 65_535) as u8;
            bgra.extend_from_slice(&[to8(b), to8(g), to8(r), to8(a)]);
        }
        Ok(Self {
            width,
            height,
            pts_ms,
            bgra: SharedBuffer::from_vec(bgra),
            rgba16: Some(SharedBuffer::from_vec(rgba16)),
        })
    }

    /// Attach a 16-bit straight RGBA plane to this frame after validating its length.
    pub fn with_rgba16(mut self, rgba16: Vec<[u16; 4]>) -> R<Self> {
        let expected = self.width as usize * self.height as usize;
        if rgba16.len() != expected {
            return Err(format!(
                "16-bit frame buffer holds {} pixels, expected {expected} for {}x{}",
                rgba16.len(),
                self.width,
                self.height
            ));
        }
        self.rgba16 = Some(SharedBuffer::from_vec(rgba16));
        Ok(self)
    }

    /// Attach a working-set-budgeted 16-bit straight RGBA plane to this frame,
    /// retaining its `WorkingSet` reservation for the lifetime of this frame
    /// and any shared clones.
    pub fn with_reserved_rgba16(mut self, rgba16: ReservedBuffer<[u16; 4]>) -> R<Self> {
        let expected = self.width as usize * self.height as usize;
        if rgba16.len() != expected {
            return Err(format!(
                "16-bit frame buffer holds {} pixels, expected {expected} for {}x{}",
                rgba16.len(),
                self.width,
                self.height
            ));
        }
        let (data, memory) = rgba16.into_parts();
        self.rgba16 = Some(SharedBuffer::try_from_reserved(data, memory)?);
        Ok(self)
    }

    /// Total bytes currently held in the shared working-set ledger by this frame.
    pub fn reserved_bytes(&self) -> u64 {
        self.bgra
            .reserved_bytes()
            .saturating_add(self.rgba16.as_ref().map_or(0, SharedBuffer::reserved_bytes))
    }

    /// Produce an independent copy of this frame (both 8-bit BGRA and optional
    /// 16-bit RGBA planes), reserving `WorkingSet` memory before allocating
    /// whenever a plane is leased.
    pub fn try_clone_unique(&self) -> R<Self> {
        let bgra = self.bgra.try_clone_unique()?;
        let rgba16 = self
            .rgba16
            .as_ref()
            .map(SharedBuffer::try_clone_unique)
            .transpose()?;
        Ok(Self {
            width: self.width,
            height: self.height,
            pts_ms: self.pts_ms,
            bgra,
            rgba16,
        })
    }

    /// Obtain mutable access to the 8-bit BGRA plane, reserving a budgeted copy
    /// before duplicating if shared and leased.
    pub fn try_bgra_mut(&mut self) -> R<&mut [u8]> {
        self.bgra.try_make_mut()
    }

    /// Obtain mutable access to the optional 16-bit RGBA plane, reserving a
    /// budgeted copy before duplicating if shared and leased.
    pub fn try_rgba16_mut(&mut self) -> R<Option<&mut [[u16; 4]]>> {
        self.rgba16
            .as_mut()
            .map(SharedBuffer::try_make_mut)
            .transpose()
    }

    /// The 16-bit straight RGBA pixel at `(x, y)` (lossless when `rgba16` is
    /// present, or uniformly expanded from 8-bit BGRA otherwise).
    pub fn pixel16(&self, x: u32, y: u32) -> [u16; 4] {
        let idx = y as usize * self.width as usize + x as usize;
        if let Some(ref high) = self.rgba16 {
            return high[idx];
        }
        let p = self.pixel(x, y);
        [
            u16::from(p[2]) * 257,
            u16::from(p[1]) * 257,
            u16::from(p[0]) * 257,
            u16::from(p[3]) * 257,
        ]
    }

    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let offset = (y as usize * self.width as usize + x as usize) * 4;
        [
            self.bgra[offset],
            self.bgra[offset + 1],
            self.bgra[offset + 2],
            self.bgra[offset + 3],
        ]
    }

    /// Fallible pixel update that reserves a budgeted duplicate before
    /// mutating a shared leased frame.
    pub fn try_set_pixel(&mut self, x: u32, y: u32, color: [u8; 4]) -> R<()> {
        let offset = (y as usize * self.width as usize + x as usize) * 4;
        let bgra = self.bgra.try_make_mut()?;
        bgra[offset..offset + 4].copy_from_slice(&color);
        Ok(())
    }

    pub fn set_pixel(&mut self, x: u32, y: u32, color: [u8; 4]) {
        self.try_set_pixel(x, y, color)
            .expect("cannot duplicate shared leased frame buffer without available memory budget");
    }

    pub fn crop(&self, rect: Rect) -> R<Frame> {
        if rect.width == 0 || rect.height == 0 {
            return Err("crop rectangle is empty".to_string());
        }
        if rect.x < 0
            || rect.y < 0
            || rect.x + rect.width as i32 > self.width as i32
            || rect.y + rect.height as i32 > self.height as i32
        {
            return Err(format!(
                "crop {}+{}+{}x{} escapes {}x{} frame",
                rect.x, rect.y, rect.width, rect.height, self.width, self.height
            ));
        }
        let bgra_bytes = rect.area() as usize * 4;
        let bgra_memory = if self.bgra.is_leased() {
            Some(WorkingSet::reserve(bgra_bytes)?)
        } else {
            None
        };
        let mut out = Vec::new();
        out.try_reserve_exact(bgra_bytes)
            .map_err(|e| format!("Cannot allocate cropped frame: {e}"))?;
        for row in 0..rect.height {
            let start = ((rect.y + row as i32) as usize * self.width as usize + rect.x as usize) * 4;
            out.extend_from_slice(&self.bgra[start..start + rect.width as usize * 4]);
        }
        let bgra = match bgra_memory {
            Some(memory) => SharedBuffer::try_from_reserved(out, memory)?,
            None => SharedBuffer::from_vec(out),
        };
        let rgba16 = match self.rgba16.as_ref() {
            Some(high) => {
                let px_count = rect.area() as usize;
                let mem = if high.is_leased() {
                    Some(WorkingSet::reserve(
                        px_count * std::mem::size_of::<[u16; 4]>(),
                    )?)
                } else {
                    None
                };
                let mut out16 = Vec::new();
                out16
                    .try_reserve_exact(px_count)
                    .map_err(|e| format!("Cannot allocate cropped 16-bit frame: {e}"))?;
                for row in 0..rect.height {
                    let start = (rect.y + row as i32) as usize * self.width as usize + rect.x as usize;
                    out16.extend_from_slice(&high[start..start + rect.width as usize]);
                }
                Some(match mem {
                    Some(memory) => SharedBuffer::try_from_reserved(out16, memory)?,
                    None => SharedBuffer::from_vec(out16),
                })
            }
            None => None,
        };
        Ok(Frame {
            width: rect.width,
            height: rect.height,
            pts_ms: self.pts_ms,
            bgra,
            rgba16,
        })
    }

    pub fn with_pts(mut self, pts_ms: u64) -> Self {
        self.pts_ms = pts_ms;
        self
    }
}

/// Rec. 601 luma of one BGRA pixel.
pub fn luma(pixel: [u8; 4]) -> u8 {
    let (b, g, r) = (pixel[0] as u32, pixel[1] as u32, pixel[2] as u32);
    ((77 * r + 150 * g + 29 * b) >> 8) as u8
}

/// Sum of the absolute per-channel differences of two BGRA pixels: the raw
/// motion signal the row scanner and the classifier both measure against.
pub fn channel_delta(a: [u8; 4], b: [u8; 4]) -> u32 {
    let db = (a[0] as i32 - b[0] as i32).unsigned_abs();
    let dg = (a[1] as i32 - b[1] as i32).unsigned_abs();
    let dr = (a[2] as i32 - b[2] as i32).unsigned_abs();
    db + dg + dr
}

pub fn row_black_ratio(frame: &Frame, y: u32, black_luma: u8) -> f32 {
    if frame.width == 0 {
        return 1.0;
    }
    let mut dark = 0u32;
    for x in 0..frame.width {
        if luma(frame.pixel(x, y)) <= black_luma {
            dark += 1;
        }
    }
    dark as f32 / frame.width as f32
}

pub fn col_black_ratio(frame: &Frame, x: u32, black_luma: u8) -> f32 {
    if frame.height == 0 {
        return 1.0;
    }
    let mut dark = 0u32;
    for y in 0..frame.height {
        if luma(frame.pixel(x, y)) <= black_luma {
            dark += 1;
        }
    }
    dark as f32 / frame.height as f32
}

/// Trim near-black bars from the edges of `region` inside `frame`.
///
/// A row or column counts as a bar when at least 98% of its pixels are at or
/// below `black_luma`. Bars are consumed from each edge inwards. The result is
/// refused (None) when nothing was trimmed, when it collapses below 16x16, or
/// when it keeps less than `min_area_fraction` of the region's area - the same
/// guard the parity detector uses so a mostly dark scene is never mistaken for
/// a crop.
pub fn content_rect(
    frame: &Frame,
    region: Rect,
    black_luma: u8,
    min_area_fraction: f32,
) -> Option<Rect> {
    let region = region
        .clamp_to(&Rect::new(0, 0, frame.width, frame.height))?
        .even();
    if region.width < 2 || region.height < 2 {
        return None;
    }
    let mut top = region.y;
    let mut bottom = region.y + region.height as i32;
    let mut left = region.x;
    let mut right = region.x + region.width as i32;
    while top < bottom && row_black_ratio(frame, top as u32, black_luma) >= 0.98 {
        top += 1;
    }
    while bottom - 1 > top && row_black_ratio(frame, (bottom - 1) as u32, black_luma) >= 0.98 {
        bottom -= 1;
    }
    while left < right && col_black_ratio(frame, left as u32, black_luma) >= 0.98 {
        left += 1;
    }
    while right - 1 > left && col_black_ratio(frame, (right - 1) as u32, black_luma) >= 0.98 {
        right -= 1;
    }
    let trimmed = Rect::new(left, top, (right - left) as u32, (bottom - top) as u32);
    if trimmed == region {
        return None;
    }
    if trimmed.width < 16 || trimmed.height < 16 {
        return None;
    }
    if (trimmed.area() as f32) < region.area() as f32 * min_area_fraction {
        return None;
    }
    Some(trimmed)
}

/// Absolute luma difference summed over sampled pixels: the motion energy of
/// a frame pair. Sampling every `step` pixels keeps full-HD analysis cheap.
pub fn motion_energy(cur: &Frame, prev: &Frame, threshold: u8, step: u32) -> u32 {
    let step = step.max(1);
    let mut energy = 0u32;
    for y in (0..cur.height).step_by(step as usize) {
        for x in (0..cur.width).step_by(step as usize) {
            let delta =
                luma(cur.pixel(x, y)).abs_diff(luma(prev.pixel(x, y))) as u32;
            if delta >= threshold as u32 {
                energy += delta;
            }
        }
    }
    energy
}

/// Bounding box of the pixels that changed between two frames.
pub fn motion_bbox(cur: &Frame, prev: &Frame, threshold: u8, step: u32) -> Option<Rect> {
    let step = step.max(1);
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    for y in (0..cur.height).step_by(step as usize) {
        for x in (0..cur.width).step_by(step as usize) {
            let delta = luma(cur.pixel(x, y)).abs_diff(luma(prev.pixel(x, y)));
            if delta >= threshold {
                min_x = min_x.min(x as i32);
                min_y = min_y.min(y as i32);
                max_x = max_x.max(x as i32);
                max_y = max_y.max(y as i32);
            }
        }
    }
    if max_x < min_x || max_y < min_y {
        return None;
    }
    Some(Rect::new(
        min_x,
        min_y,
        (max_x - min_x + 1) as u32,
        (max_y - min_y + 1) as u32,
    ))
}

/// Locate the moving picture inside a frame pair.
///
/// A row counts as active when at least `min_row_motion` sampled pixels moved
/// by more than `motion_threshold`; the raw rectangle is the union of the
/// active rows and their moved columns. The pair is refused when the total
/// motion stays below `min_total_motion` or the box degenerates (a clock or a
/// cursor is not a movie). The second rectangle is the same box refined to
/// even extents and clamped to the frame - callers that want the residual
/// black bars stripped apply `content_rect` on top.
pub fn detect_motion_and_crop(
    cur: &Frame,
    prev: &Frame,
    motion_threshold: u8,
    step: u32,
    min_row_motion: u32,
    min_total_motion: u32,
) -> Option<(Rect, Rect)> {
    if cur.width != prev.width || cur.height != prev.height {
        return None;
    }
    let step = step.max(1);
    // Per-row motion census: moved-pixel count plus the row's moved span.
    let mut rows: Vec<(i32, i32, u32)> = Vec::with_capacity(cur.height as usize);
    for y in 0..cur.height {
        let mut min_x = i32::MAX;
        let mut max_x = i32::MIN;
        let mut count = 0u32;
        for x in (0..cur.width).step_by(step as usize) {
            if channel_delta(cur.pixel(x, y), prev.pixel(x, y)) > motion_threshold as u32 {
                count += 1;
                min_x = min_x.min(x as i32);
                max_x = max_x.max(x as i32);
            }
        }
        rows.push((min_x, max_x, count));
    }
    let mut top = i32::MAX;
    let mut bottom = i32::MIN;
    let mut left = i32::MAX;
    let mut right = i32::MIN;
    let mut total = 0u64;
    for (y, &(min_x, max_x, count)) in rows.iter().enumerate() {
        if count >= min_row_motion {
            top = top.min(y as i32);
            bottom = bottom.max(y as i32);
            left = left.min(min_x);
            right = right.max(max_x);
            total += count as u64;
        }
    }
    if total < min_total_motion as u64 || top >= bottom || left >= right {
        return None;
    }
    let raw = Rect::new(left, top, (right - left + 1) as u32, (bottom - top + 1) as u32).even();
    // Trim any inactive rows left at the extremes of the box, then keep the
    // crop inside the frame; the extremes are active by construction, so this
    // is a defensive refinement that also normalises the even extents.
    let mut c_top = raw.y;
    while c_top < raw.y + raw.height as i32
        && rows.get(c_top as usize).map(|r| r.2).unwrap_or(0) < min_row_motion
    {
        c_top += 1;
    }
    let mut c_bottom = raw.y + raw.height as i32 - 1;
    while c_bottom > c_top
        && rows.get(c_bottom as usize).map(|r| r.2).unwrap_or(0) < min_row_motion
    {
        c_bottom -= 1;
    }
    let cropped = Rect::new(
        raw.x,
        c_top,
        (right - left + 1) as u32,
        (c_bottom - c_top + 1) as u32,
    )
    .even()
    .clamp_to(&Rect::new(0, 0, cur.width, cur.height))?;
    Some((raw, cropped))
}

/// Reconstruct the pixels hidden under an overlay rectangle by diffusing the
/// known border inwards, ring by ring. Every filled pixel is the mean of its
/// already-known 4-neighbours, so a solid overlay disappears into a smooth
/// blend of its surroundings instead of a hard box.
pub fn inpaint_rect(frame: &mut Frame, rect: Rect) {
    let rect = match rect.clamp_to(&Rect::new(0, 0, frame.width, frame.height)) {
        Some(r) if r.width > 0 && r.height > 0 => r,
        _ => return,
    };
    let w = rect.width as i32;
    let h = rect.height as i32;
    let mut filled = vec![[0u8; 4]; rect.area() as usize];
    let mut done = vec![false; rect.area() as usize];
    // Fill rings ordered by distance from the rectangle edge: ring 0 is the
    // outermost unknown row/column, which borders only known pixels, and each
    // later ring only ever reads rings that already carry a value.
    fn idx(rect: Rect, x: i32, y: i32) -> usize {
        ((y - rect.y) * rect.width as i32 + (x - rect.x)) as usize
    }
    fn neighbour(
        frame: &Frame,
        rect: Rect,
        filled: &[[u8; 4]],
        done: &[bool],
        x: i32,
        y: i32,
    ) -> Option<[u8; 4]> {
        if rect.contains(x, y) {
            let i = idx(rect, x, y);
            if done[i] {
                Some(filled[i])
            } else {
                None
            }
        } else if x >= 0 && y >= 0 && (x as u32) < frame.width && (y as u32) < frame.height {
            Some(frame.pixel(x as u32, y as u32))
        } else {
            None
        }
    }
    let max_ring = (w / 2).max(h / 2);
    for ring in 0..=max_ring {
        for y in rect.y..rect.y + h {
            for x in rect.x..rect.x + w {
                let dx = (x - rect.x).min(rect.x + w - 1 - x);
                let dy = (y - rect.y).min(rect.y + h - 1 - y);
                if dx.min(dy) != ring {
                    continue;
                }
                let mut sum = [0u32; 4];
                let mut count = 0u32;
                for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                    if let Some(pixel) = neighbour(frame, rect, &filled, &done, nx, ny) {
                        sum[0] += pixel[0] as u32;
                        sum[1] += pixel[1] as u32;
                        sum[2] += pixel[2] as u32;
                        sum[3] += pixel[3] as u32;
                        count += 1;
                    }
                }
                if count > 0 {
                    let i = idx(rect, x, y);
                    filled[i] = [
                        (sum[0] / count) as u8,
                        (sum[1] / count) as u8,
                        (sum[2] / count) as u8,
                        (sum[3] / count) as u8,
                    ];
                    done[i] = true;
                }
            }
        }
    }
    for y in rect.y..rect.y + h {
        for x in rect.x..rect.x + w {
            frame.set_pixel(x as u32, y as u32, filled[idx(rect, x, y)]);
        }
    }
}

/// Alpha-blend `src` over `dst` at (x, y). Pixels with alpha 0 leave the
/// destination untouched; alpha 255 replaces it.
pub fn blend_over(dst: &mut Frame, src: &Frame, x: i32, y: i32) {
    for sy in 0..src.height {
        for sx in 0..src.width {
            let dx = x + sx as i32;
            let dy = y + sy as i32;
            if dx < 0 || dy < 0 || dx >= dst.width as i32 || dy >= dst.height as i32 {
                continue;
            }
            let src_pixel = src.pixel(sx, sy);
            let alpha = src_pixel[3] as u32;
            if alpha == 0 {
                continue;
            }
            let dst_pixel = dst.pixel(dx as u32, dy as u32);
            let blend = |s: u8, d: u8| -> u8 {
                if alpha == 255 {
                    s
                } else {
                    ((s as u32 * alpha + d as u32 * (255 - alpha)) / 255) as u8
                }
            };
            dst.set_pixel(
                dx as u32,
                dy as u32,
                [
                    blend(src_pixel[0], dst_pixel[0]),
                    blend(src_pixel[1], dst_pixel[1]),
                    blend(src_pixel[2], dst_pixel[2]),
                    blend(src_pixel[3].max(dst_pixel[3]), dst_pixel[3]),
                ],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient_frame(width: u32, height: u32) -> Frame {
        let mut frame = Frame::new(width, height, 0);
        for y in 0..height {
            for x in 0..width {
                let v = (x * 255 / width.max(1)) as u8;
                frame.set_pixel(x, y, [v, v, v, 255]);
            }
        }
        frame
    }

    #[test]
    fn rect_geometry_helpers_agree() {
        let r = Rect::new(10, 20, 101, 51);
        assert_eq!(r.even(), Rect::new(10, 20, 100, 50));
        assert!(r.contains(10, 20));
        assert!(!r.contains(9, 20));
        assert_eq!(r.intersection(&Rect::new(60, 40, 100, 100)), Some(Rect::new(60, 40, 51, 31)));
        assert_eq!(r.intersection(&Rect::new(500, 500, 4, 4)), None);
        assert_eq!(r.clamp_to(&Rect::new(0, 0, 50, 30)), Some(Rect::new(10, 20, 40, 10)));
        assert_eq!(Rect::new(0, 0, 1920, 1080).area(), 1920 * 1080);
        assert_eq!(Rect::new(10, 10, 100, 100).inset(5), Rect::new(15, 15, 90, 90));
    }

    #[test]
    fn frame_constructs_crops_and_validates() {
        let frame = gradient_frame(8, 6);
        assert_eq!(frame.bgra.len(), 8 * 6 * 4);
        assert!(Frame::from_bgra(4, 4, 0, vec![0u8; 63]).is_err());
        let cropped = frame.crop(Rect::new(2, 1, 4, 3)).unwrap();
        assert_eq!((cropped.width, cropped.height), (4, 3));
        assert_eq!(cropped.pixel(0, 0), frame.pixel(2, 1));
        assert!(frame.crop(Rect::new(6, 2, 4, 3)).is_err());
        assert!(frame.crop(Rect::new(0, 0, 0, 3)).is_err());
    }

    #[test]
    fn content_rect_trims_letterbox_and_pillarbox() {
        let mut frame = Frame::solid([255, 255, 255, 255], 100, 100, 0);
        // White content with 10px black bars top and bottom.
        for y in 0..10 {
            for x in 0..100 {
                frame.set_pixel(x, y, [0, 0, 0, 255]);
            }
            for x in 0..100 {
                frame.set_pixel(x, 90 + y, [0, 0, 0, 255]);
            }
        }
        assert_eq!(
            content_rect(&frame, Rect::new(0, 0, 100, 100), 25, 0.25),
            Some(Rect::new(0, 10, 100, 80))
        );
        // Pillarbox: 12px black bars left and right.
        let mut bars = Frame::solid([255, 255, 255, 255], 100, 100, 0);
        for y in 0..100 {
            for x in 0..12 {
                bars.set_pixel(x, y, [0, 0, 0, 255]);
                bars.set_pixel(88 + x, y, [0, 0, 0, 255]);
            }
        }
        assert_eq!(
            content_rect(&bars, Rect::new(0, 0, 100, 100), 25, 0.25),
            Some(Rect::new(12, 0, 76, 100))
        );
        // No bars at all: nothing to trim. A flat mid-grey frame has no dark
        // edge for the trimmer to consume.
        let flat = Frame::solid([128, 128, 128, 255], 64, 64, 0);
        assert_eq!(content_rect(&flat, Rect::new(0, 0, 64, 64), 25, 0.25), None);
        // The gradient's dark left edge is real content-adjacent black, so it
        // trims to the first column that is bright enough.
        assert_eq!(
            content_rect(&gradient_frame(64, 64), Rect::new(0, 0, 64, 64), 25, 0.25),
            Some(Rect::new(7, 0, 57, 64))
        );
        // Almost entirely black: the surviving sliver is too small.
        let mut dark = Frame::solid([0, 0, 0, 255], 100, 100, 0);
        for x in 0..20 {
            dark.set_pixel(x, 50, [255, 255, 255, 255]);
        }
        assert_eq!(content_rect(&dark, Rect::new(0, 0, 100, 100), 25, 0.25), None);
    }

    #[test]
    fn motion_energy_and_bbox_find_the_picture() {
        let prev = Frame::solid([0, 0, 0, 255], 64, 64, 0);
        let mut cur = prev.clone();
        for y in 10..30 {
            for x in 10..40 {
                cur.set_pixel(x, y, [200, 200, 200, 255]);
            }
        }
        let energy = motion_energy(&cur, &prev, 12, 1);
        assert!(energy > 0);
        let bbox = motion_bbox(&cur, &prev, 12, 1).unwrap();
        assert_eq!(bbox, Rect::new(10, 10, 30, 20));
        assert_eq!(motion_bbox(&prev, &prev, 12, 1), None);
        let (raw, cropped) = detect_motion_and_crop(&cur, &prev, 12, 1, 4, 16).unwrap();
        assert_eq!(raw, Rect::new(10, 10, 30, 20));
        assert_eq!(cropped, Rect::new(10, 10, 30, 20));
        // A single moving pixel is not a movie.
        let mut tiny = prev.clone();
        tiny.set_pixel(5, 5, [255, 255, 255, 255]);
        assert!(detect_motion_and_crop(&tiny, &prev, 12, 1, 4, 16).is_none());
        // A few scattered moved pixels stay below the total-motion floor.
        let mut weak = prev.clone();
        for y in 10..13 {
            for x in 10..14 {
                weak.set_pixel(x, y, [255, 255, 255, 255]);
            }
        }
        assert!(detect_motion_and_crop(&weak, &prev, 12, 1, 4, 16).is_none());
        // Mismatched frame sizes are refused instead of indexed out of bounds.
        let smaller = Frame::solid([0, 0, 0, 255], 64, 63, 0);
        assert!(detect_motion_and_crop(&cur, &smaller, 12, 1, 4, 16).is_none());
    }

    #[test]
    fn inpaint_replaces_overlay_with_border_blend() {
        let mut frame = gradient_frame(32, 32);
        // A solid red overlay box in the middle.
        for y in 10..20 {
            for x in 10..20 {
                frame.set_pixel(x, y, [255, 0, 0, 255]);
            }
        }
        inpaint_rect(&mut frame, Rect::new(10, 10, 10, 10));
        // No red survives inside the rectangle.
        for y in 10..20 {
            for x in 10..20 {
                let p = frame.pixel(x, y);
                assert!(p[0] < 250 || p[1] > 5, "red overlay survived at {x},{y}: {p:?}");
            }
        }
        // The blend stays bounded by the gradient values around the hole.
        let border = frame.pixel(9, 15);
        for y in 12..18 {
            let p = frame.pixel(14, y);
            for channel in 0..3 {
                assert!((p[channel] as i32 - border[channel] as i32).unsigned_abs() < 120);
            }
        }
        // Pixels outside the rectangle are untouched.
        let g = (9 * 255 / 32) as u8;
        assert_eq!(frame.pixel(9, 9), [g, g, g, 255]);
    }

    #[test]
    fn inpaint_clamps_to_frame_and_handles_empty_rects() {
        let mut frame = gradient_frame(16, 16);
        for y in 12..16 {
            for x in 12..16 {
                frame.set_pixel(x, y, [255, 0, 0, 255]);
            }
        }
        for y in 0..4 {
            for x in 0..4 {
                frame.set_pixel(x, y, [0, 255, 0, 255]);
            }
        }
        // Both rectangles extend past the frame and must clamp to it.
        inpaint_rect(&mut frame, Rect::new(12, 12, 20, 20));
        inpaint_rect(&mut frame, Rect::new(4, 4, 0, 0));
        inpaint_rect(&mut frame, Rect::new(-4, -4, 8, 8));
        for y in 12..16 {
            for x in 12..16 {
                assert!(frame.pixel(x, y)[1] > 5, "red overlay survived");
            }
        }
        for y in 0..4 {
            for x in 0..4 {
                assert!(frame.pixel(x, y)[0] < 250, "green overlay survived");
            }
        }
        // A pixel outside both rectangles keeps its gradient value.
        let g = (8 * 255 / 16) as u8;
        assert_eq!(frame.pixel(8, 8), [g, g, g, 255]);
    }

    #[test]
    fn blend_over_respects_alpha() {
        let mut dst = Frame::solid([0, 0, 0, 255], 8, 8, 0);
        let src = Frame::solid([255, 255, 255, 128], 4, 4, 0);
        blend_over(&mut dst, &src, 2, 2);
        let blended = dst.pixel(3, 3);
        assert!(blended[0] > 100 && blended[0] < 160);
        // Outside the source footprint nothing changes.
        assert_eq!(dst.pixel(7, 7), [0, 0, 0, 255]);
        let opaque = Frame::solid([10, 20, 30, 255], 2, 2, 0);
        blend_over(&mut dst, &opaque, 0, 0);
        assert_eq!(dst.pixel(0, 0), [10, 20, 30, 255]);
        // A fully transparent source leaves the destination untouched, whether
        // the spot was never drawn on or already carries a blend.
        let clear = Frame::solid([200, 200, 200, 0], 2, 2, 0);
        blend_over(&mut dst, &clear, 6, 6);
        assert_eq!(dst.pixel(6, 6), [0, 0, 0, 255]);
        blend_over(&mut dst, &clear, 3, 3);
        assert_eq!(dst.pixel(3, 3), blended);
    }

    #[test]
    fn luma_matches_rec601_weights() {
        // Rec. 601 weights 0.299/0.587/0.114 scaled to 77/150/29 (sum 256),
        // truncated by the >> 8. Pixels are BGRA.
        assert_eq!(luma([0, 0, 0, 255]), 0);
        assert_eq!(luma([255, 255, 255, 255]), 255);
        assert_eq!(luma([255, 0, 0, 255]), 28); // blue
        assert_eq!(luma([0, 255, 0, 255]), 149); // green
        assert_eq!(luma([0, 0, 255, 255]), 76); // red
        assert_eq!(luma([128, 128, 128, 255]), 128); // mid grey is itself
    }
}