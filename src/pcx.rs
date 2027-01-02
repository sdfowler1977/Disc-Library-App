//! PCX picture codec.
//!
//! A PCX file opens with a header of 128 bytes, carries the picture data as
//! one or more colour planes and, for an 8-bit paletted picture, ends with a
//! palette of 256 colours. The picture data is stored row by row: every row
//! holds one run of samples for each plane. The data is either stored as it
//! is or run-length encoded.
//!
//! The codec is the product's own; no third-party library takes part in it.

use std::collections::HashMap;

/// The manufacturer byte every PCX file carries.
pub const MANUFACTURER: u8 = 0x0A;

/// The size of the header that opens every PCX file.
pub const HEADER_BYTES: usize = 128;

/// The marker that precedes the palette of an 8-bit paletted picture.
pub const PALETTE_MARKER: u8 = 0x0C;

/// The number of colours an 8-bit paletted picture carries.
pub const PALETTE_COLOURS: usize = 256;

/// The size of the palette that follows an 8-bit paletted picture.
pub const PALETTE_BYTES: usize = PALETTE_COLOURS * 3;

/// Maximum inclusive picture dimension representable by the 16-bit unsigned
/// PCX header coordinates (`Xmax - Xmin + 1` and `Ymax - Ymin + 1` with
/// coordinates in `0..=65,535`, representing up to 65,536 columns or rows;
/// ZSoft PCX File Format Technical Reference Manual, Rev. 5).
pub const MAX_DIMENSION: usize = u16::MAX as usize + 1;

/// Largest even 16-bit unsigned `BytesPerLine` value representable in a PCX
/// header (`65,534`; ZSoft PCX File Format Technical Reference Manual, Rev. 5
/// requires `BytesPerLine` to be an even 16-bit unsigned integer).
pub const MAX_EVEN_BYTES_PER_LINE: usize = (u16::MAX as usize) & !1;

/// The header version written for PCX pictures (version 5 supports both the
/// appended 256-colour palette with the 0x0C marker and true-colour planes).
const VERSION_FIVE: u8 = 5;

/// The resolution written into the header of a written picture.
const RESOLUTION: u16 = 72;

/// The header versions the reader knows.
const KNOWN_VERSIONS: [u8; 5] = [0, 2, 3, 4, 5];

/// Default 16-colour EGA/VGA palette used for low-bit-depth PCX images when
/// the file version carries no header palette or leaves it zeroed.
const EGA_PALETTE: [[u8; 3]; 16] = [
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0xAA],
    [0x00, 0xAA, 0x00],
    [0x00, 0xAA, 0xAA],
    [0xAA, 0x00, 0x00],
    [0xAA, 0x00, 0xAA],
    [0xAA, 0x55, 0x00],
    [0xAA, 0xAA, 0xAA],
    [0x55, 0x55, 0x55],
    [0x55, 0x55, 0xFF],
    [0x55, 0xFF, 0x55],
    [0x55, 0xFF, 0xFF],
    [0xFF, 0x55, 0x55],
    [0xFF, 0x55, 0xFF],
    [0xFF, 0xFF, 0x55],
    [0xFF, 0xFF, 0xFF],
];

/// Parsed PCX header metadata obtained without allocating pixel buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeaderInfo {
    /// Header version byte.
    pub version: u8,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Bits per pixel per plane (1, 2, 4, or 8).
    pub bits_per_pixel: u8,
    /// Number of colour planes.
    pub planes: u8,
    /// Bytes per scanline per plane.
    pub bytes_per_line: usize,
    /// Decoded pixel format category.
    pub format: PixelFormat,
    /// Storage encoding.
    pub compression: Compression,
}

/// The sample format of a PCX picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// Eight bits per pixel with a palette of 256 colours.
    Palette8,
    /// Twenty-four bits per pixel as three colour planes.
    Rgb24,
    /// Thirty-two bits per pixel as three colour planes and an alpha plane.
    Rgba32,
}

impl PixelFormat {
    /// The name the operation reports for this format.
    pub fn name(self) -> &'static str {
        match self {
            PixelFormat::Palette8 => "palette8",
            PixelFormat::Rgb24 => "rgb24",
            PixelFormat::Rgba32 => "rgba32",
        }
    }

    /// The number of planes the format stores.
    pub fn planes(self) -> usize {
        match self {
            PixelFormat::Palette8 => 1,
            PixelFormat::Rgb24 => 3,
            PixelFormat::Rgba32 => 4,
        }
    }
}

/// The way the picture data is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    /// Run-length encoded picture data.
    Rle,
    /// Picture data stored as it is.
    None,
}

impl Compression {
    /// The name the operation reports for this storage.
    pub fn name(self) -> &'static str {
        match self {
            Compression::Rle => "rle",
            Compression::None => "none",
        }
    }
}

/// A picture of 8-bit colour samples.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    /// The width of the picture in pixels.
    pub width: u32,
    /// The height of the picture in pixels.
    pub height: u32,
    /// The red, green and blue samples of every pixel, three bytes each.
    pub rgb: Vec<u8>,
    /// The alpha sample of every pixel when the picture carries one.
    pub alpha: Option<Vec<u8>>,
}

impl Image {
    /// A picture of the given size.
    pub fn new(
        width: u32,
        height: u32,
        rgb: Vec<u8>,
        alpha: Option<Vec<u8>>,
    ) -> Result<Image, String> {
        let image = Image {
            width,
            height,
            rgb,
            alpha,
        };
        image.validate_buffers()?;
        Ok(image)
    }

    /// Verify that the colour and alpha buffers match the picture dimensions.
    fn validate_buffers(&self) -> Result<(), String> {
        let pixels = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or_else(|| "the picture size overflows".to_owned())?;
        let rgb_bytes = pixels
            .checked_mul(3)
            .ok_or_else(|| "the picture colour buffer overflows".to_owned())?;
        if self.rgb.len() != rgb_bytes {
            return Err("the picture holds a wrong number of colour samples".into());
        }
        if let Some(plane) = &self.alpha {
            if plane.len() != pixels {
                return Err("the picture holds a wrong number of alpha samples".into());
            }
        }
        Ok(())
    }

    /// Total allocated pixel buffer bytes this picture holds, including any
    /// spare `Vec` capacity retained on the heap.
    pub fn retained_bytes(&self) -> usize {
        self.rgb
            .capacity()
            .saturating_add(self.alpha.as_ref().map_or(0, Vec::capacity))
    }

    /// The number of pixels in the picture.
    pub fn pixels(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// The colour of one pixel.
    pub fn colour(&self, pixel: usize) -> [u8; 3] {
        [
            self.rgb[pixel * 3],
            self.rgb[pixel * 3 + 1],
            self.rgb[pixel * 3 + 2],
        ]
    }
}

#[derive(Debug)]
struct LeasedEncoded {
    /// Declared before `memory_lease` so the heap buffer drops before the
    /// ledger reservation is released.
    bytes: Vec<u8>,
    memory_lease: crate::memory_budget::HostMemoryLease,
}

fn clone_leased_encoded(
    source: &LeasedEncoded,
    unreserved_resident: usize,
) -> Result<LeasedEncoded, String> {
    let mut lease = crate::memory_budget::reserve_host_memory(
        source.bytes.len() as u64,
        unreserved_resident as u64,
    )?;
    let mut copy = Vec::new();
    copy.try_reserve_exact(source.bytes.len())
        .map_err(|e| format!("cannot allocate PCX output buffer: {e}"))?;
    copy.extend_from_slice(&source.bytes);
    let retained = copy.capacity() as u64;
    if retained > lease.bytes() {
        lease.expand(retained - lease.bytes(), 0)?;
    }
    Ok(LeasedEncoded {
        bytes: copy,
        memory_lease: lease,
    })
}

/// Owned PCX byte buffer paired with its active R16 host-memory lease.
///
/// The buffer keeps its reservation alive for its entire lifetime (including
/// across zero-copy clones via `Arc`). Independent copies reserve a fresh
/// budget-checked lease through [`LeasedBytes::try_clone`].
#[derive(Clone, Debug)]
pub struct LeasedBytes {
    inner: std::sync::Arc<LeasedEncoded>,
}

impl LeasedBytes {
    /// Read-only view of the leased PCX byte buffer.
    pub fn bytes(&self) -> &[u8] {
        &self.inner.bytes
    }

    /// Number of bytes held in the buffer.
    pub fn len(&self) -> usize {
        self.inner.bytes.len()
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.inner.bytes.is_empty()
    }

    /// Total allocated byte buffer capacity retained, including spare `Vec`
    /// capacity.
    pub fn retained_bytes(&self) -> usize {
        self.inner.bytes.capacity()
    }

    /// Host bytes currently reserved in the shared R16 ledger for this buffer.
    pub fn leased_bytes(&self) -> usize {
        usize::try_from(self.inner.memory_lease.bytes()).unwrap_or(usize::MAX)
    }

    /// Bytes retained that are NOT covered by the live R16 ledger reservation
    /// (`0` whenever the reservation covers the buffer).
    pub fn unreserved_resident_bytes(&self) -> usize {
        self.retained_bytes().saturating_sub(self.leased_bytes())
    }

    /// Reserve and allocate an independent deep copy of this byte buffer
    /// against the active R16 memory ledger before copying.
    pub fn try_clone(&self) -> Result<LeasedBytes, String> {
        let copy = clone_leased_encoded(&self.inner, self.unreserved_resident_bytes())?;
        Ok(LeasedBytes {
            inner: std::sync::Arc::new(copy),
        })
    }

    /// Obtain a budget-checked mutable guard over the byte buffer, performing
    /// a budget-checked copy-on-write if the buffer is shared across clones.
    pub fn try_bytes_mut(&mut self) -> Result<EncodedBytesMut<'_>, String> {
        if std::sync::Arc::strong_count(&self.inner) > 1 {
            let unique = clone_leased_encoded(&self.inner, self.unreserved_resident_bytes())?;
            self.inner = std::sync::Arc::new(unique);
        }
        let inner = std::sync::Arc::get_mut(&mut self.inner)
            .expect("uniquely owned after copy-on-write");
        Ok(EncodedBytesMut { inner })
    }

    /// Transfer ownership of the underlying `Vec<u8>` together with its live
    /// [`crate::memory_budget::HostMemoryLease`] so the buffer never outlives
    /// its reservation. If this buffer is shared across clones, performs a
    /// budget-checked copy first so the remaining clones keep their own lease.
    pub fn try_into_parts(
        self,
    ) -> Result<(Vec<u8>, crate::memory_budget::HostMemoryLease), String> {
        match std::sync::Arc::try_unwrap(self.inner) {
            Ok(leased) => Ok((leased.bytes, leased.memory_lease)),
            Err(shared) => {
                let copy = clone_leased_encoded(&shared, 0)?;
                Ok((copy.bytes, copy.memory_lease))
            }
        }
    }
}

impl std::ops::Deref for LeasedBytes {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.bytes()
    }
}

impl AsRef<[u8]> for LeasedBytes {
    fn as_ref(&self) -> &[u8] {
        self.bytes()
    }
}

/// Budget-checked mutable guard over a leased PCX byte buffer.
///
/// In-place slice edits operate on existing bytes without changing allocation
/// size. Any growth method reserves headroom against the shared R16 memory
/// ledger before allocating, and shrinking immediately releases headroom.
#[derive(Debug)]
pub struct EncodedBytesMut<'a> {
    inner: &'a mut LeasedEncoded,
}

impl EncodedBytesMut<'_> {
    /// Read-only view of the byte buffer.
    pub fn as_slice(&self) -> &[u8] {
        &self.inner.bytes
    }

    /// Fixed-length mutable slice over the existing bytes.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.inner.bytes
    }

    /// Current byte length.
    pub fn len(&self) -> usize {
        self.inner.bytes.len()
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.inner.bytes.is_empty()
    }

    /// Current allocated `Vec` capacity.
    pub fn capacity(&self) -> usize {
        self.inner.bytes.capacity()
    }

    /// Reserve capacity for at least `additional` more bytes against the active
    /// R16 memory ledger before allocating.
    pub fn try_reserve_exact(&mut self, additional: usize) -> Result<(), String> {
        let target_cap = self
            .inner
            .bytes
            .len()
            .checked_add(additional)
            .ok_or_else(|| "PCX output buffer capacity overflows".to_owned())?;
        if target_cap <= self.inner.bytes.capacity() {
            return Ok(());
        }
        let prev_lease = self.inner.memory_lease.bytes();
        let target_bytes = target_cap as u64;
        if target_bytes > prev_lease {
            self.inner.memory_lease.expand(target_bytes - prev_lease, 0)?;
        }
        if let Err(err) = self.inner.bytes.try_reserve_exact(additional) {
            self.inner.memory_lease.shrink(prev_lease);
            return Err(format!("cannot allocate PCX output buffer: {err}"));
        }
        let actual_bytes = self.inner.bytes.capacity() as u64;
        if actual_bytes > self.inner.memory_lease.bytes() {
            self.inner
                .memory_lease
                .expand(actual_bytes - self.inner.memory_lease.bytes(), 0)?;
        }
        Ok(())
    }

    /// Append one byte after reserving any needed growth against the R16 budget.
    pub fn try_push(&mut self, byte: u8) -> Result<(), String> {
        if self.inner.bytes.len() == self.inner.bytes.capacity() {
            self.try_reserve_exact(1)?;
        }
        self.inner.bytes.push(byte);
        Ok(())
    }

    /// Append a slice of bytes after reserving any needed growth against the
    /// R16 budget.
    pub fn try_extend_from_slice(&mut self, slice: &[u8]) -> Result<(), String> {
        if !slice.is_empty() {
            self.try_reserve_exact(slice.len())?;
            self.inner.bytes.extend_from_slice(slice);
        }
        Ok(())
    }

    /// Shorten the buffer to `len` bytes without changing capacity.
    pub fn truncate(&mut self, len: usize) {
        self.inner.bytes.truncate(len);
    }

    /// Shrink the backing `Vec` capacity and immediately release freed headroom
    /// back to the shared R16 ledger.
    pub fn shrink_to_fit(&mut self) {
        self.inner.bytes.shrink_to_fit();
        self.inner
            .memory_lease
            .shrink(self.inner.bytes.capacity() as u64);
    }
}

impl std::ops::Deref for EncodedBytesMut<'_> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        &self.inner.bytes
    }
}

impl std::ops::DerefMut for EncodedBytesMut<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner.bytes
    }
}

/// A written picture.
///
/// The encoded file buffer holds an RAII reservation against the process-wide
/// R16 memory ledger for as long as it is alive, so encoded outputs retained
/// across parallel workers or callers stay accounted for until dropped.
/// Cloning (`Clone`) shares the already-leased buffer via `Arc` without
/// allocating a second copy (so infallible cloning never exceeds the active
/// ceiling), while [`Encoded::try_clone`] reserves headroom before allocating
/// an independent copy. Budget-checked mutable access goes through
/// [`Encoded::try_bytes_mut`], and owned extraction through
/// [`Encoded::into_bytes`] returns a [`LeasedBytes`] that keeps the buffer
/// tracked for its entire lifetime.
#[derive(Clone, Debug)]
pub struct Encoded {
    /// Shared leased encoded file buffer.
    inner: std::sync::Arc<LeasedEncoded>,
    /// The picture changed no sample: every colour of the picture is in the
    /// palette, or the format stores the colour samples themselves.
    pub exact: bool,
}

impl Encoded {
    /// Construct a retained encoded picture after reserving its allocated
    /// `Vec` capacity against the active R16 memory ledger.
    pub fn new(bytes: Vec<u8>, exact: bool) -> Result<Encoded, String> {
        Self::new_with_resident(bytes, exact, 0)
    }

    /// Construct a retained encoded picture while reserving its allocated
    /// `Vec` capacity and accounting for `resident` unreserved bytes already
    /// held by the caller.
    pub fn new_with_resident(
        bytes: Vec<u8>,
        exact: bool,
        resident: usize,
    ) -> Result<Encoded, String> {
        let lease =
            crate::memory_budget::reserve_host_memory(bytes.capacity() as u64, resident as u64)?;
        Ok(Encoded {
            inner: std::sync::Arc::new(LeasedEncoded {
                bytes,
                memory_lease: lease,
            }),
            exact,
        })
    }

    /// Read-only view of the encoded PCX file bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.inner.bytes
    }

    /// Budget-checked mutable guard over the encoded PCX byte buffer.
    ///
    /// Performs a budget-checked copy-on-write if this `Encoded` shares its
    /// buffer with another clone.
    pub fn try_bytes_mut(&mut self) -> Result<EncodedBytesMut<'_>, String> {
        if std::sync::Arc::strong_count(&self.inner) > 1 {
            let unique = clone_leased_encoded(&self.inner, self.unreserved_resident_bytes())?;
            self.inner = std::sync::Arc::new(unique);
        }
        let inner = std::sync::Arc::get_mut(&mut self.inner)
            .expect("uniquely owned after copy-on-write");
        Ok(EncodedBytesMut { inner })
    }

    /// Transfer ownership of the encoded PCX byte buffer as a [`LeasedBytes`]
    /// whose R16 memory lease stays live until the returned buffer drops.
    pub fn into_bytes(self) -> LeasedBytes {
        LeasedBytes { inner: self.inner }
    }

    /// Number of encoded bytes in the written picture.
    pub fn len(&self) -> usize {
        self.inner.bytes.len()
    }

    /// Whether the encoded buffer holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.inner.bytes.is_empty()
    }

    /// Total allocated byte buffer capacity this encoded picture retains,
    /// including any spare `Vec` capacity.
    pub fn retained_bytes(&self) -> usize {
        self.inner.bytes.capacity()
    }

    /// Host bytes currently reserved in the shared R16 ledger for this encoded
    /// picture.
    pub fn leased_bytes(&self) -> usize {
        usize::try_from(self.inner.memory_lease.bytes()).unwrap_or(usize::MAX)
    }

    /// Bytes this encoded picture retains that are NOT covered by its live R16
    /// ledger reservation (`0` whenever the reservation covers the buffer).
    pub fn unreserved_resident_bytes(&self) -> usize {
        self.retained_bytes().saturating_sub(self.leased_bytes())
    }

    /// Clone this encoded picture into an independent buffer, reserving its
    /// bytes against the shared R16 memory ledger before allocating, so an
    /// over-budget copy is refused instead of quietly exceeding the ceiling.
    pub fn try_clone(&self) -> Result<Encoded, String> {
        let copy = clone_leased_encoded(&self.inner, self.unreserved_resident_bytes())?;
        Ok(Encoded {
            inner: std::sync::Arc::new(copy),
            exact: self.exact,
        })
    }
}

impl AsRef<[u8]> for Encoded {
    fn as_ref(&self) -> &[u8] {
        self.bytes()
    }
}

#[derive(Debug)]
struct LeasedDecoded {
    /// Declared before `memory_lease` so heap buffers drop before the ledger
    /// reservation is released.
    image: Image,
    memory_lease: crate::memory_budget::HostMemoryLease,
}

fn clone_leased_decoded(
    source: &LeasedDecoded,
    unreserved_resident: usize,
) -> Result<LeasedDecoded, String> {
    let copy_bytes = source
        .image
        .rgb
        .len()
        .saturating_add(source.image.alpha.as_ref().map_or(0, Vec::len));
    let mut lease = crate::memory_budget::reserve_host_memory(
        copy_bytes as u64,
        unreserved_resident as u64,
    )?;
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(source.image.rgb.len())
        .map_err(|e| format!("cannot allocate PCX RGB buffer: {e}"))?;
    rgb.extend_from_slice(&source.image.rgb);
    let alpha = match &source.image.alpha {
        Some(plane) => {
            let mut copy = Vec::new();
            copy.try_reserve_exact(plane.len())
                .map_err(|e| format!("cannot allocate PCX alpha buffer: {e}"))?;
            copy.extend_from_slice(plane);
            Some(copy)
        }
        None => None,
    };
    let image = Image {
        width: source.image.width,
        height: source.image.height,
        rgb,
        alpha,
    };
    let retained = image.retained_bytes() as u64;
    if retained > lease.bytes() {
        lease.expand(retained - lease.bytes(), 0)?;
    }
    Ok(LeasedDecoded {
        image,
        memory_lease: lease,
    })
}

/// Owned decoded PCX [`Image`] paired with its active R16 host-memory lease.
///
/// The pixel buffers keep their reservation alive for their entire lifetime
/// (including across zero-copy clones via `Arc`). Independent copies reserve a
/// fresh budget-checked lease through [`LeasedImage::try_clone`].
#[derive(Clone, Debug)]
pub struct LeasedImage {
    inner: std::sync::Arc<LeasedDecoded>,
}

impl LeasedImage {
    /// Borrow the retained [`Image`].
    pub fn image(&self) -> &Image {
        &self.inner.image
    }

    /// Width of the picture in pixels.
    pub fn width(&self) -> u32 {
        self.inner.image.width
    }

    /// Height of the picture in pixels.
    pub fn height(&self) -> u32 {
        self.inner.image.height
    }

    /// Read-only view of the retained colour samples.
    pub fn rgb(&self) -> &[u8] {
        &self.inner.image.rgb
    }

    /// Read-only view of the retained alpha samples, when present.
    pub fn alpha(&self) -> Option<&[u8]> {
        self.inner.image.alpha.as_deref()
    }

    /// Colour of one pixel.
    pub fn colour(&self, pixel: usize) -> [u8; 3] {
        self.inner.image.colour(pixel)
    }

    /// Total allocated pixel buffer bytes retained, including spare `Vec`
    /// capacity.
    pub fn retained_bytes(&self) -> usize {
        self.inner.image.retained_bytes()
    }

    /// Host bytes currently reserved in the shared R16 ledger for this image.
    pub fn leased_bytes(&self) -> usize {
        usize::try_from(self.inner.memory_lease.bytes()).unwrap_or(usize::MAX)
    }

    /// Bytes retained that are NOT covered by the live R16 ledger reservation
    /// (`0` whenever the reservation covers every retained buffer).
    pub fn unreserved_resident_bytes(&self) -> usize {
        self.retained_bytes().saturating_sub(self.leased_bytes())
    }

    /// Reserve and allocate an independent deep copy of this image against the
    /// active R16 memory ledger before copying.
    pub fn try_clone(&self) -> Result<LeasedImage, String> {
        let copy = clone_leased_decoded(&self.inner, self.unreserved_resident_bytes())?;
        Ok(LeasedImage {
            inner: std::sync::Arc::new(copy),
        })
    }

    /// Transfer ownership of the underlying [`Image`] together with its live
    /// [`crate::memory_budget::HostMemoryLease`] so the buffers never outlive
    /// their reservation. If this image is shared across clones, performs a
    /// budget-checked copy first so remaining clones keep their own lease.
    pub fn try_into_parts(
        self,
    ) -> Result<(Image, crate::memory_budget::HostMemoryLease), String> {
        match std::sync::Arc::try_unwrap(self.inner) {
            Ok(leased) => Ok((leased.image, leased.memory_lease)),
            Err(shared) => {
                let copy = clone_leased_decoded(&shared, 0)?;
                Ok((copy.image, copy.memory_lease))
            }
        }
    }
}

impl std::ops::Deref for LeasedImage {
    type Target = Image;

    fn deref(&self) -> &Self::Target {
        self.image()
    }
}

impl AsRef<Image> for LeasedImage {
    fn as_ref(&self) -> &Image {
        self.image()
    }
}

/// A picture read back from a file.
///
/// The picture holds an RAII reservation against the process-wide R16 memory
/// ledger for as long as its colour and alpha buffers are alive, so a retained
/// preview or sequence picture stays accounted for until it is dropped or
/// replaced. Cloning (`Clone`) shares the already-leased buffers via `Arc`
/// without allocating a second copy (so infallible cloning never exceeds the
/// active ceiling), while [`Decoded::try_clone`] reserves headroom before
/// allocating an independent copy. Budget-checked mutations go through
/// `try_rgb_mut`, `try_alpha_mut`, `replace_image`, `set_rgb`, `set_alpha`,
/// `ensure_alpha`, and `clear_alpha`, and owned extraction through
/// [`Decoded::into_image`] returns a [`LeasedImage`] that keeps the buffers
/// tracked for their entire lifetime.
#[derive(Clone, Debug)]
pub struct Decoded {
    /// Shared leased picture buffers.
    inner: std::sync::Arc<LeasedDecoded>,
    /// The format the file carried.
    pub format: PixelFormat,
    /// The storage the file carried.
    pub compression: Compression,
}

impl Decoded {
    /// Construct a retained decoded picture after validating its buffers and
    /// reserving their allocated `Vec` capacities against the active R16
    /// memory ledger.
    pub fn new(
        image: Image,
        format: PixelFormat,
        compression: Compression,
    ) -> Result<Decoded, String> {
        Self::new_with_resident(image, format, compression, 0)
    }

    /// Construct a retained decoded picture while reserving its buffers'
    /// allocated `Vec` capacities and accounting for `resident` unreserved
    /// bytes already held by the caller.
    pub fn new_with_resident(
        image: Image,
        format: PixelFormat,
        compression: Compression,
        resident: usize,
    ) -> Result<Decoded, String> {
        image.validate_buffers()?;
        let lease = crate::memory_budget::reserve_host_memory(
            image.retained_bytes() as u64,
            resident as u64,
        )?;
        Ok(Decoded {
            inner: std::sync::Arc::new(LeasedDecoded {
                image,
                memory_lease: lease,
            }),
            format,
            compression,
        })
    }

    fn ensure_unique(&mut self) -> Result<&mut LeasedDecoded, String> {
        if std::sync::Arc::strong_count(&self.inner) > 1 {
            let unique = clone_leased_decoded(&self.inner, self.unreserved_resident_bytes())?;
            self.inner = std::sync::Arc::new(unique);
        }
        Ok(std::sync::Arc::get_mut(&mut self.inner)
            .expect("uniquely owned after copy-on-write"))
    }

    /// Borrow the retained [`Image`].
    pub fn image(&self) -> &Image {
        &self.inner.image
    }

    /// Transfer ownership of the retained [`Image`] as a [`LeasedImage`] whose
    /// R16 memory lease stays live until the returned image drops.
    pub fn into_image(self) -> LeasedImage {
        LeasedImage { inner: self.inner }
    }

    /// The width of the retained picture in pixels.
    pub fn width(&self) -> u32 {
        self.inner.image.width
    }

    /// The height of the retained picture in pixels.
    pub fn height(&self) -> u32 {
        self.inner.image.height
    }

    /// Read-only view of the retained colour samples.
    pub fn rgb(&self) -> &[u8] {
        &self.inner.image.rgb
    }

    /// Read-only view of the retained alpha samples, when present.
    pub fn alpha(&self) -> Option<&[u8]> {
        self.inner.image.alpha.as_deref()
    }

    /// The colour of one pixel.
    pub fn colour(&self, pixel: usize) -> [u8; 3] {
        self.inner.image.colour(pixel)
    }

    /// Fixed-length mutable slice of the retained colour samples.
    ///
    /// Samples can be updated in place without growing the buffer past its
    /// active memory reservation. If this picture is shared across clones,
    /// performs a budget-checked copy-on-write before granting mutable access.
    pub fn try_rgb_mut(&mut self) -> Result<&mut [u8], String> {
        Ok(&mut self.ensure_unique()?.image.rgb)
    }

    /// Fixed-length mutable slice of the retained alpha samples, when present.
    ///
    /// Samples can be updated in place without growing the buffer past its
    /// active memory reservation. If this picture is shared across clones,
    /// performs a budget-checked copy-on-write before granting mutable access.
    pub fn try_alpha_mut(&mut self) -> Result<Option<&mut [u8]>, String> {
        if self.inner.image.alpha.is_none() {
            return Ok(None);
        }
        Ok(self.ensure_unique()?.image.alpha.as_deref_mut())
    }

    /// Replace the retained picture after validating its buffers and reserving
    /// peak simultaneous allocated memory (both the currently retained buffers
    /// and the incoming replacement buffers' full `Vec` capacities) before
    /// dropping the old buffers and shrinking the reservation to the new
    /// retained capacity.
    pub fn replace_image(&mut self, image: Image) -> Result<(), String> {
        image.validate_buffers()?;
        let next_bytes = image.retained_bytes() as u64;
        let unreserved = self.unreserved_resident_bytes() as u64;
        if let Some(inner) = std::sync::Arc::get_mut(&mut self.inner) {
            if next_bytes > 0 {
                inner.memory_lease.expand(next_bytes, unreserved)?;
            }
            let old_image = std::mem::replace(&mut inner.image, image);
            drop(old_image);
            inner.memory_lease.shrink(next_bytes);
            Ok(())
        } else {
            let lease = crate::memory_budget::reserve_host_memory(next_bytes, unreserved)?;
            self.inner = std::sync::Arc::new(LeasedDecoded {
                image,
                memory_lease: lease,
            });
            Ok(())
        }
    }

    /// Replace the colour samples while reserving peak simultaneous allocated
    /// memory (both the currently retained picture buffers and the incoming
    /// colour buffer's full `Vec` capacity) before dropping the old colour
    /// buffer and shrinking the reservation to the new retained capacity.
    pub fn set_rgb(&mut self, rgb: Vec<u8>) -> Result<(), String> {
        let expected = self
            .inner
            .image
            .pixels()
            .checked_mul(3)
            .ok_or_else(|| "the picture colour buffer overflows".to_owned())?;
        if rgb.len() != expected {
            return Err("the picture holds a wrong number of colour samples".into());
        }
        let incoming_bytes = rgb.capacity() as u64;
        let unreserved = self.unreserved_resident_bytes() as u64;
        if let Some(inner) = std::sync::Arc::get_mut(&mut self.inner) {
            if incoming_bytes > 0 {
                inner.memory_lease.expand(incoming_bytes, unreserved)?;
            }
            let old_rgb = std::mem::replace(&mut inner.image.rgb, rgb);
            drop(old_rgb);
            inner
                .memory_lease
                .shrink(inner.image.retained_bytes() as u64);
            Ok(())
        } else {
            let alpha_len = self.inner.image.alpha.as_ref().map_or(0, Vec::len);
            let total_new = incoming_bytes
                .checked_add(alpha_len as u64)
                .ok_or_else(|| "the picture buffer size overflows".to_owned())?;
            let mut lease = crate::memory_budget::reserve_host_memory(total_new, unreserved)?;
            let alpha = match &self.inner.image.alpha {
                Some(plane) => {
                    let mut copy = Vec::new();
                    copy.try_reserve_exact(plane.len())
                        .map_err(|e| format!("cannot allocate PCX alpha buffer: {e}"))?;
                    copy.extend_from_slice(plane);
                    Some(copy)
                }
                None => None,
            };
            let image = Image {
                width: self.inner.image.width,
                height: self.inner.image.height,
                rgb,
                alpha,
            };
            let retained = image.retained_bytes() as u64;
            if retained > lease.bytes() {
                lease.expand(retained - lease.bytes(), 0)?;
            }
            self.inner = std::sync::Arc::new(LeasedDecoded {
                image,
                memory_lease: lease,
            });
            Ok(())
        }
    }

    /// Replace, add, or remove the alpha plane while reserving peak
    /// simultaneous allocated memory (including both the old and incoming
    /// alpha planes' full `Vec` capacities when replacing an existing plane)
    /// before dropping the old buffer and shrinking the reservation to the
    /// retained capacity.
    pub fn set_alpha(&mut self, alpha: Option<Vec<u8>>) -> Result<(), String> {
        if let Some(plane) = &alpha {
            if plane.len() != self.inner.image.pixels() {
                return Err("the picture holds a wrong number of alpha samples".into());
            }
        }
        let incoming_bytes = alpha.as_ref().map_or(0, Vec::capacity) as u64;
        let unreserved = self.unreserved_resident_bytes() as u64;
        if let Some(inner) = std::sync::Arc::get_mut(&mut self.inner) {
            if incoming_bytes > 0 {
                inner.memory_lease.expand(incoming_bytes, unreserved)?;
            }
            let old_alpha = std::mem::replace(&mut inner.image.alpha, alpha);
            drop(old_alpha);
            inner
                .memory_lease
                .shrink(inner.image.retained_bytes() as u64);
            Ok(())
        } else {
            let rgb_len = self.inner.image.rgb.len();
            let total_new = incoming_bytes
                .checked_add(rgb_len as u64)
                .ok_or_else(|| "the picture buffer size overflows".to_owned())?;
            let mut lease = crate::memory_budget::reserve_host_memory(total_new, unreserved)?;
            let mut rgb = Vec::new();
            rgb.try_reserve_exact(rgb_len)
                .map_err(|e| format!("cannot allocate PCX RGB buffer: {e}"))?;
            rgb.extend_from_slice(&self.inner.image.rgb);
            let image = Image {
                width: self.inner.image.width,
                height: self.inner.image.height,
                rgb,
                alpha,
            };
            let retained = image.retained_bytes() as u64;
            if retained > lease.bytes() {
                lease.expand(retained - lease.bytes(), 0)?;
            }
            self.inner = std::sync::Arc::new(LeasedDecoded {
                image,
                memory_lease: lease,
            });
            Ok(())
        }
    }

    /// Ensure an alpha plane exists, reserving its bytes against the R16
    /// memory ledger before allocating it, and return a fixed-length mutable
    /// slice to the alpha samples.
    pub fn ensure_alpha(&mut self, fill: u8) -> Result<&mut [u8], String> {
        let pixels = self.inner.image.pixels();
        let unreserved = self.unreserved_resident_bytes();
        if std::sync::Arc::strong_count(&self.inner) > 1 {
            if self.inner.image.alpha.is_some() {
                let unique = clone_leased_decoded(&self.inner, unreserved)?;
                self.inner = std::sync::Arc::new(unique);
            } else {
                let rgb_len = self.inner.image.rgb.len();
                let total_new = (rgb_len as u64)
                    .checked_add(pixels as u64)
                    .ok_or_else(|| "the picture buffer size overflows".to_owned())?;
                let mut lease =
                    crate::memory_budget::reserve_host_memory(total_new, unreserved as u64)?;
                let mut rgb = Vec::new();
                rgb.try_reserve_exact(rgb_len)
                    .map_err(|e| format!("cannot allocate PCX RGB buffer: {e}"))?;
                rgb.extend_from_slice(&self.inner.image.rgb);
                let mut plane = Vec::new();
                plane
                    .try_reserve_exact(pixels)
                    .map_err(|e| format!("cannot allocate PCX alpha buffer: {e}"))?;
                plane.resize(pixels, fill);
                let image = Image {
                    width: self.inner.image.width,
                    height: self.inner.image.height,
                    rgb,
                    alpha: Some(plane),
                };
                let retained = image.retained_bytes() as u64;
                if retained > lease.bytes() {
                    lease.expand(retained - lease.bytes(), 0)?;
                }
                self.inner = std::sync::Arc::new(LeasedDecoded {
                    image,
                    memory_lease: lease,
                });
            }
            return Ok(std::sync::Arc::get_mut(&mut self.inner)
                .expect("uniquely owned")
                .image
                .alpha
                .as_deref_mut()
                .expect("alpha plane initialized"));
        }

        let inner = std::sync::Arc::get_mut(&mut self.inner).expect("uniquely owned");
        if inner.image.alpha.is_none() {
            let prev_bytes = inner.memory_lease.bytes();
            inner
                .memory_lease
                .expand(pixels as u64, unreserved as u64)?;
            let mut plane = Vec::new();
            if let Err(err) = plane.try_reserve_exact(pixels) {
                inner.memory_lease.shrink(prev_bytes);
                return Err(format!("cannot allocate PCX alpha buffer: {err}"));
            }
            plane.resize(pixels, fill);
            let extra = plane.capacity().saturating_sub(pixels) as u64;
            if extra > 0 {
                if let Err(err) = inner.memory_lease.expand(extra, 0) {
                    drop(plane);
                    inner.memory_lease.shrink(prev_bytes);
                    return Err(err);
                }
            }
            inner.image.alpha = Some(plane);
            inner
                .memory_lease
                .shrink(inner.image.retained_bytes() as u64);
        }
        Ok(inner
            .image
            .alpha
            .as_deref_mut()
            .expect("alpha plane initialized"))
    }

    /// Remove the alpha plane (if any) and release its reserved bytes from the
    /// live ledger reservation. If shared across clones, performs a
    /// budget-checked copy of the colour plane so remaining clones stay intact.
    pub fn clear_alpha(&mut self) -> Result<(), String> {
        if self.inner.image.alpha.is_none() {
            return Ok(());
        }
        if let Some(inner) = std::sync::Arc::get_mut(&mut self.inner) {
            let old_alpha = inner.image.alpha.take();
            drop(old_alpha);
            inner
                .memory_lease
                .shrink(inner.image.retained_bytes() as u64);
            Ok(())
        } else {
            self.set_alpha(None)
        }
    }

    /// Total allocated pixel buffer bytes this picture currently retains,
    /// including any spare `Vec` capacity.
    pub fn retained_bytes(&self) -> usize {
        self.inner.image.retained_bytes()
    }

    /// Host bytes currently reserved in the shared R16 ledger for this picture.
    pub fn leased_bytes(&self) -> usize {
        usize::try_from(self.inner.memory_lease.bytes()).unwrap_or(usize::MAX)
    }

    /// Bytes this picture retains that are NOT covered by its live R16 ledger
    /// reservation (`0` whenever the reservation covers every retained buffer).
    pub fn unreserved_resident_bytes(&self) -> usize {
        self.retained_bytes().saturating_sub(self.leased_bytes())
    }

    /// Clone this picture into independent buffers, reserving its buffers
    /// against the shared R16 memory ledger before allocating, so an
    /// over-budget copy is refused instead of quietly exceeding the ceiling.
    pub fn try_clone(&self) -> Result<Decoded, String> {
        let copy = clone_leased_decoded(&self.inner, self.unreserved_resident_bytes())?;
        Ok(Decoded {
            inner: std::sync::Arc::new(copy),
            format: self.format,
            compression: self.compression,
        })
    }
}

/// Whether the bytes open a PCX picture.
pub fn looks_like_pcx(bytes: &[u8]) -> bool {
    bytes.len() >= HEADER_BYTES
        && bytes[0] == MANUFACTURER
        && KNOWN_VERSIONS.contains(&bytes[1])
        && bytes[2] <= 1
        && matches!(bytes[3], 1 | 2 | 4 | 8)
}

/// Parse and validate a PCX header without allocating pixel buffers.
pub fn probe_header(bytes: &[u8]) -> Result<HeaderInfo, String> {
    if bytes.len() < HEADER_BYTES {
        return Err("the file is shorter than a PCX header".into());
    }
    if bytes[0] != MANUFACTURER {
        return Err("the file does not carry the PCX manufacturer byte".into());
    }
    let version = bytes[1];
    if !KNOWN_VERSIONS.contains(&version) {
        return Err(format!(
            "the file carries the unknown PCX version {version}"
        ));
    }
    let compression = match bytes[2] {
        0 => Compression::None,
        1 => Compression::Rle,
        other => return Err(format!("the file carries the unknown PCX encoding {other}")),
    };
    let bits_per_pixel = bytes[3];
    if !matches!(bits_per_pixel, 1 | 2 | 4 | 8) {
        return Err(format!(
            "the file carries {bits_per_pixel} bits per pixel; 1, 2, 4 and 8 bits per pixel are read"
        ));
    }
    let xmin = u32::from(u16::from_le_bytes([bytes[4], bytes[5]]));
    let ymin = u32::from(u16::from_le_bytes([bytes[6], bytes[7]]));
    let xmax = u32::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    let ymax = u32::from(u16::from_le_bytes([bytes[10], bytes[11]]));
    if xmax < xmin || ymax < ymin {
        return Err("the file carries an empty picture window".into());
    }
    let width = xmax - xmin + 1;
    let height = ymax - ymin + 1;
    let planes = bytes[65];
    let format = match (bits_per_pixel, planes) {
        (8, 1) => PixelFormat::Palette8,
        (8, 3) => PixelFormat::Rgb24,
        (8, 4) => PixelFormat::Rgba32,
        (1, 1..=4) => PixelFormat::Palette8,
        (2, 1..=4) => PixelFormat::Palette8,
        (4, 1..=2) => PixelFormat::Palette8,
        (4, 3) => PixelFormat::Rgb24,
        (4, 4) => PixelFormat::Rgba32,
        _ => {
            return Err(format!(
                "the file carries {planes} colour planes at {bits_per_pixel} bits per pixel, which is not supported"
            ))
        }
    };
    let bytes_per_line = usize::from(u16::from_le_bytes([bytes[66], bytes[67]]));
    let row_bits = (width as usize)
        .checked_mul(usize::from(bits_per_pixel))
        .ok_or_else(|| "the picture row size overflows".to_owned())?;
    let min_bytes_per_line = row_bits.div_ceil(8);
    if bytes_per_line < min_bytes_per_line {
        return Err("the file carries fewer samples per row than its window needs".into());
    }
    let scanline_bytes = usize::from(planes)
        .checked_mul(bytes_per_line)
        .ok_or_else(|| "the scanline size overflows".to_owned())?;
    (height as usize)
        .checked_mul(scanline_bytes)
        .ok_or_else(|| "the picture data size overflows".to_owned())?;
    (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "the picture size overflows".to_owned())?;

    Ok(HeaderInfo {
        version,
        width,
        height,
        bits_per_pixel,
        planes,
        bytes_per_line,
        format,
        compression,
    })
}

/// Worst-case host memory (in bytes) leased simultaneously by [`encode`] for
/// one picture of the given dimensions, pixel format, and compression.
///
/// Enforces the ZSoft PCX Technical Reference Manual Rev. 5 inclusive 16-bit
/// header coordinate limit (`MAX_DIMENSION = 65,536`, representing `0..=65,535`)
/// and even 16-bit `BytesPerLine` limit (`MAX_EVEN_BYTES_PER_LINE = 65,534`),
/// accounts for the raw planar scanline buffer and worst-case encoded output
/// buffer (up to 2x expansion for PCX RLE when every byte is `>= 0xC0`, plus
/// the 128-byte header and optional 769-byte VGA palette trailer), as well as
/// palette quantisation temporaries for `Palette8`.
pub fn encode_peak_bytes(
    width: u32,
    height: u32,
    format: PixelFormat,
    compression: Compression,
) -> Result<u64, String> {
    let width = width as usize;
    let height = height as usize;
    if width == 0 || height == 0 {
        return Err("the picture holds no pixels".into());
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err("the picture is larger than the format holds".into());
    }
    let bytes_per_line = width.next_multiple_of(2);
    if bytes_per_line > MAX_EVEN_BYTES_PER_LINE {
        return Err("a picture row is longer than the format holds".into());
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| "the picture size overflows".to_owned())?;
    let planes = format.planes();
    let raw_len = height
        .checked_mul(planes)
        .and_then(|v| v.checked_mul(bytes_per_line))
        .ok_or_else(|| "the picture data size overflows".to_owned())?;
    let max_payload = match compression {
        Compression::None => raw_len,
        Compression::Rle => raw_len
            .checked_mul(2)
            .ok_or_else(|| "the picture data size overflows".to_owned())?,
    };
    let palette_trailer = if format == PixelFormat::Palette8 {
        PALETTE_BYTES + 1
    } else {
        0
    };
    let max_output = HEADER_BYTES
        .checked_add(max_payload)
        .and_then(|v| v.checked_add(palette_trailer))
        .ok_or_else(|| "the picture data size overflows".to_owned())?;
    let palette_entries = if format == PixelFormat::Palette8 {
        PALETTE_COLOURS * std::mem::size_of::<[u8; 3]>()
    } else {
        0
    };
    let scanline_and_output = raw_len
        .checked_add(max_output)
        .and_then(|v| v.checked_add(palette_entries))
        .ok_or_else(|| "the picture data size overflows".to_owned())?;
    let peak = if format == PixelFormat::Palette8 {
        let quantise_peak = quantise_peak_bytes(pixels)?;
        let copy_peak = pixels
            .checked_add(raw_len)
            .and_then(|v| v.checked_add(palette_entries))
            .ok_or_else(|| "the picture data size overflows".to_owned())?;
        scanline_and_output.max(quantise_peak).max(copy_peak)
    } else {
        scanline_and_output
    };
    u64::try_from(peak).map_err(|_| "the picture data size overflows".to_owned())
}

/// Maximum number of distinct 24-bit RGB colours a picture can hold:
/// 3 channels x 8 bits = `2^24` = 16,777,216 distinct RGB triples (ZSoft PCX
/// Technical Reference Manual Rev. 5 24-bit RGB format).
const MAX_RGB24_COLOURS: usize = 1 << 24;

/// Initial capacity step used when growing Palette8 quantisation tables:
/// `PALETTE_COLOURS` = 256 (exact VGA 256-colour palette size in the ZSoft PCX
/// Technical Reference Manual Rev. 5).
const QUANTISE_INITIAL_CAPACITY: usize = PALETTE_COLOURS;

/// Bucket count allocated by Rust's `std::collections::HashMap` (hashbrown
/// SwissTable `RawTable`: minimum 4 buckets, 7/8 = 87.5% max load factor for
/// `buckets >= 8` and `buckets - 1` for `buckets < 8`, power-of-two table
/// sizes) for a given logical `capacity`.
fn hash_map_buckets(capacity: usize) -> Result<usize, String> {
    if capacity == 0 {
        return Ok(0);
    }
    if capacity < 4 {
        return Ok(4);
    }
    if capacity < 8 {
        return Ok(8);
    }
    let min_buckets = capacity
        .checked_mul(8)
        .map(|v| v.div_ceil(7))
        .ok_or_else(|| "the picture colour table size overflows".to_owned())?;
    min_buckets
        .checked_next_power_of_two()
        .ok_or_else(|| "the picture colour table size overflows".to_owned())
}

/// Conservative backing allocation in bytes for a `HashMap<u32, u32>` with
/// logical `capacity`: `buckets * (size_of::<(u32, u32)>() + 1)` for bucket
/// key-value slots and 1 SwissTable control byte per bucket, plus 32 bytes for
/// the SIMD `Group::WIDTH` mirrored control tail (covers AVX2 32-byte and
/// SSE2/NEON 16-byte hashbrown SwissTable groups).
fn hash_map_bytes(capacity: usize) -> Result<usize, String> {
    let buckets = hash_map_buckets(capacity)?;
    if buckets == 0 {
        return Ok(0);
    }
    let per_bucket = std::mem::size_of::<(u32, u32)>() + 1;
    buckets
        .checked_mul(per_bucket)
        .and_then(|v| v.checked_add(32))
        .ok_or_else(|| "the picture colour table size overflows".to_owned())
}

/// Maximum logical capacity `std::collections::HashMap` (hashbrown SwissTable)
/// exposes for `buckets` buckets: `buckets - 1` for `buckets < 8` and
/// `buckets - buckets / 8` (7/8 load factor) for `buckets >= 8`.
fn hash_map_usable_capacity(buckets: usize) -> usize {
    if buckets < 8 {
        buckets.saturating_sub(1)
    } else {
        buckets - buckets / 8
    }
}

/// Worst-case heap peak (in bytes) during `quantise_with_resident` for a
/// picture with `pixels` pixels, including `pixel_colour`, `colours`, the
/// growing `HashMap<u32, u32>` (and transient old+new tables during growth),
/// and the median-cut / palette-index stages.
fn quantise_peak_bytes(pixels: usize) -> Result<usize, String> {
    let max_unique = pixels.min(MAX_RGB24_COLOURS);
    let pixel_colour_bytes = pixels
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| "the picture data size overflows".to_owned())?;

    // Simulate the controlled growth of `colours: Vec<u32>` up to `max_unique`
    // to capture both steady-state and transient old+new reallocation peak.
    let mut colours_cap = 0usize;
    let mut colours_transient_peak = 0usize;
    while colours_cap < max_unique {
        let next_cap = if colours_cap == 0 {
            QUANTISE_INITIAL_CAPACITY.min(max_unique)
        } else {
            colours_cap.saturating_mul(2).min(max_unique)
        };
        let old_bytes = colours_cap
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| "the picture data size overflows".to_owned())?;
        let new_bytes = next_cap
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| "the picture data size overflows".to_owned())?;
        let peak = old_bytes
            .checked_add(new_bytes)
            .ok_or_else(|| "the picture data size overflows".to_owned())?;
        colours_transient_peak = colours_transient_peak.max(peak);
        colours_cap = next_cap;
    }
    let colours_final_bytes = colours_cap
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| "the picture data size overflows".to_owned())?;

    // Simulate the controlled growth of `seen: HashMap<u32, u32>` up to
    // `max_unique` to capture both steady-state and transient rehash peak.
    let mut seen_cap = 0usize;
    let mut seen_transient_peak = 0usize;
    while seen_cap < max_unique {
        let next_req = if seen_cap == 0 {
            QUANTISE_INITIAL_CAPACITY.min(max_unique)
        } else {
            seen_cap.saturating_mul(2).min(max_unique)
        };
        let old_bytes = hash_map_bytes(seen_cap)?;
        let new_buckets = hash_map_buckets(next_req)?;
        let new_cap = hash_map_usable_capacity(new_buckets);
        let new_bytes = hash_map_bytes(new_cap)?;
        let peak = old_bytes
            .checked_add(new_bytes)
            .ok_or_else(|| "the picture data size overflows".to_owned())?;
        seen_transient_peak = seen_transient_peak.max(peak);
        seen_cap = new_cap.max(next_req);
    }
    let seen_final_bytes = hash_map_bytes(seen_cap)?;

    // During deduplication, `colours` and `seen` grow sequentially (never
    // overlapping their transient realloc/rehash copies), while both coexist
    // with `pixel_colour`.
    let dedup_colours_grow = pixel_colour_bytes
        .checked_add(colours_transient_peak)
        .and_then(|v| v.checked_add(seen_final_bytes))
        .ok_or_else(|| "the picture data size overflows".to_owned())?;
    let dedup_seen_grow = pixel_colour_bytes
        .checked_add(colours_final_bytes)
        .and_then(|v| v.checked_add(seen_transient_peak))
        .ok_or_else(|| "the picture data size overflows".to_owned())?;
    let dedup_peak = dedup_colours_grow.max(dedup_seen_grow);

    let entries_bytes = PALETTE_COLOURS * std::mem::size_of::<[u8; 3]>();
    let exact_colours_bytes = max_unique
        .min(PALETTE_COLOURS)
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| "the picture data size overflows".to_owned())?;
    let exact_peak = pixel_colour_bytes
        .checked_add(exact_colours_bytes)
        .and_then(|v| v.checked_add(entries_bytes))
        .and_then(|v| v.checked_add(pixels))
        .ok_or_else(|| "the picture data size overflows".to_owned())?;

    let median_cut_peak = if max_unique > PALETTE_COLOURS {
        let groups_bytes = PALETTE_COLOURS * std::mem::size_of::<std::ops::Range<usize>>();
        let order_and_map = max_unique
            .checked_mul(std::mem::size_of::<u32>() + std::mem::size_of::<u8>())
            .ok_or_else(|| "the picture data size overflows".to_owned())?;
        let split_stage = pixel_colour_bytes
            .checked_add(colours_final_bytes)
            .and_then(|v| v.checked_add(order_and_map))
            .and_then(|v| v.checked_add(groups_bytes))
            .and_then(|v| v.checked_add(entries_bytes))
            .ok_or_else(|| "the picture data size overflows".to_owned())?;
        let index_stage = pixel_colour_bytes
            .checked_add(max_unique)
            .and_then(|v| v.checked_add(entries_bytes))
            .and_then(|v| v.checked_add(pixels))
            .ok_or_else(|| "the picture data size overflows".to_owned())?;
        split_stage.max(index_stage)
    } else {
        0
    };

    Ok(dedup_peak.max(exact_peak).max(median_cut_peak))
}

/// Write a picture as a PCX file.
pub fn encode(
    image: &Image,
    format: PixelFormat,
    compression: Compression,
) -> Result<Encoded, String> {
    encode_with_resident(image, format, compression, 0)
}

/// Write a picture as a PCX file while accounting for `resident` unreserved
/// bytes already held by the caller against the active R16 memory budget.
///
/// Both the raw planar scanline buffer and the encoded output buffer are
/// reserved against the shared R16 host-memory ledger before allocation. The
/// scanline reservation is released before returning, and the returned
/// [`Encoded`] keeps its output buffer leased until dropped.
pub fn encode_with_resident(
    image: &Image,
    format: PixelFormat,
    compression: Compression,
    resident: usize,
) -> Result<Encoded, String> {
    let width = image.width as usize;
    let height = image.height as usize;
    if width == 0 || height == 0 {
        return Err("the picture holds no pixels".into());
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err("the picture is larger than the format holds".into());
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| "the picture size overflows".to_owned())?;
    let expected_rgb = pixels
        .checked_mul(3)
        .ok_or_else(|| "the picture colour buffer overflows".to_owned())?;
    if image.rgb.len() != expected_rgb {
        return Err("the picture holds a wrong number of colour samples".into());
    }
    if let Some(plane) = &image.alpha {
        if plane.len() != pixels {
            return Err("the picture holds a wrong number of alpha samples".into());
        }
    }
    let bytes_per_line = width.next_multiple_of(2);
    if bytes_per_line > MAX_EVEN_BYTES_PER_LINE {
        return Err("a picture row is longer than the format holds".into());
    }
    let planes = format.planes();

    let mut header = [0u8; HEADER_BYTES];
    header[0] = MANUFACTURER;
    // Version 5 is required for the appended 256-colour palette (0x0C marker)
    // as well as 24-bit/32-bit true-colour planes.
    header[1] = VERSION_FIVE;
    header[2] = match compression {
        Compression::Rle => 1,
        Compression::None => 0,
    };
    header[3] = 8;
    header[4..6].copy_from_slice(&0u16.to_le_bytes());
    header[6..8].copy_from_slice(&0u16.to_le_bytes());
    header[8..10].copy_from_slice(&((width - 1) as u16).to_le_bytes());
    header[10..12].copy_from_slice(&((height - 1) as u16).to_le_bytes());
    header[12..14].copy_from_slice(&RESOLUTION.to_le_bytes());
    header[14..16].copy_from_slice(&RESOLUTION.to_le_bytes());
    header[65] = planes as u8;
    header[66..68].copy_from_slice(&(bytes_per_line as u16).to_le_bytes());
    header[68..70].copy_from_slice(&1u16.to_le_bytes());

    let alpha_dropped = !matches!(format, PixelFormat::Rgba32)
        && image
            .alpha
            .as_ref()
            .is_some_and(|plane| plane.iter().any(|&a| a != 255));

    let raw_len = height
        .checked_mul(planes)
        .and_then(|v| v.checked_mul(bytes_per_line))
        .ok_or_else(|| "the picture data size overflows".to_owned())?;

    // For Palette8, quantise first so its working buffers drop before the
    // output buffer is allocated; only the palette indices stay live while
    // populating the planar scanline buffer.
    let quantised = if format == PixelFormat::Palette8 {
        Some(quantise_with_resident(&image.rgb, resident)?)
    } else {
        None
    };

    let mut scanline_lease =
        crate::memory_budget::reserve_host_memory(raw_len as u64, resident as u64)?;
    let mut data = Vec::new();
    data.try_reserve_exact(raw_len)
        .map_err(|e| format!("cannot allocate PCX scanline buffer: {e}"))?;
    data.resize(raw_len, 0);
    if data.capacity() as u64 > scanline_lease.bytes() {
        scanline_lease.expand(
            data.capacity() as u64 - scanline_lease.bytes(),
            resident as u64,
        )?;
    }

    let mut palette_lease = crate::memory_budget::HostMemoryLease::empty();
    let mut palette = None;
    let exact = match format {
        PixelFormat::Palette8 => {
            let quantised = quantised.expect("palette8 quantised above");
            for (index, colour) in quantised.entries.iter().take(16).enumerate() {
                let at = 16 + index * 3;
                header[at..at + 3].copy_from_slice(colour);
            }
            for row in 0..height {
                for column in 0..width {
                    data[row * bytes_per_line + column] = quantised.indices[row * width + column];
                }
            }
            let exact = quantised.exact && !alpha_dropped;
            palette = Some(quantised.entries);
            palette_lease = quantised.palette_lease;
            // Release quantised indices and their lease before reserving the
            // encoded output buffer.
            drop(quantised.indices);
            drop(quantised.memory_lease);
            exact
        }
        PixelFormat::Rgb24 | PixelFormat::Rgba32 => {
            for row in 0..height {
                for column in 0..width {
                    let pixel = row * width + column;
                    for channel in 0..3 {
                        data[(row * planes + channel) * bytes_per_line + column] =
                            image.rgb[pixel * 3 + channel];
                    }
                    if format == PixelFormat::Rgba32 {
                        let sample = image.alpha.as_ref().map_or(255, |plane| plane[pixel]);
                        data[(row * planes + 3) * bytes_per_line + column] = sample;
                    }
                }
            }
            !alpha_dropped
        }
    };

    let encoded_payload_len = match compression {
        Compression::None => data.len(),
        Compression::Rle => {
            let mut total = 0usize;
            for plane_line in data.chunks_exact(bytes_per_line) {
                total = total
                    .checked_add(run_length_encoded_len(plane_line))
                    .ok_or_else(|| "the encoded PCX output size overflows".to_owned())?;
            }
            total
        }
    };
    let palette_trailer = if palette.is_some() {
        PALETTE_BYTES + 1
    } else {
        0
    };
    let output_len = HEADER_BYTES
        .checked_add(encoded_payload_len)
        .and_then(|v| v.checked_add(palette_trailer))
        .ok_or_else(|| "the encoded PCX output size overflows".to_owned())?;

    // Reserve the exact encoded output buffer while `scanline_lease` is still
    // active so simultaneous peak memory (scanline + output) is enforced.
    let mut output_lease =
        crate::memory_budget::reserve_host_memory(output_len as u64, resident as u64)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(output_len)
        .map_err(|e| format!("cannot allocate PCX output buffer: {e}"))?;
    bytes.extend_from_slice(&header);
    match compression {
        Compression::Rle => {
            // Break RLE runs at every plane-line / scanline boundary so no run
            // ever spans adjacent scanlines (or planes within a scanline).
            for plane_line in data.chunks_exact(bytes_per_line) {
                run_length_encode_into(plane_line, &mut bytes);
            }
        }
        Compression::None => bytes.extend_from_slice(&data),
    }
    if let Some(entries) = palette {
        bytes.push(PALETTE_MARKER);
        for index in 0..PALETTE_COLOURS {
            let colour = entries.get(index).copied().unwrap_or([0, 0, 0]);
            bytes.extend_from_slice(&colour);
        }
        drop(entries);
        drop(palette_lease);
    }
    if bytes.capacity() as u64 > output_lease.bytes() {
        output_lease.expand(
            bytes.capacity() as u64 - output_lease.bytes(),
            resident as u64,
        )?;
    }
    // The scanline buffer dies here; drop it before releasing its reservation.
    drop(data);
    drop(scanline_lease);
    Ok(Encoded {
        inner: std::sync::Arc::new(LeasedEncoded {
            bytes,
            memory_lease: output_lease,
        }),
        exact,
    })
}

/// Read a picture from a PCX file.
pub fn decode(bytes: &[u8]) -> Result<Decoded, String> {
    decode_with_resident(bytes, 0)
}

/// Read and decode a PCX picture from disk while accounting for both the
/// encoded file buffer and the decoded picture buffers against the active R16
/// memory budget before allocating or reading the file.
pub fn decode_file(path: &std::path::Path) -> Result<Decoded, String> {
    decode_file_with_resident(path, 0)
}

/// Read and decode a PCX picture from disk while also accounting for `resident`
/// unreserved bytes already held by the caller against the active R16 memory
/// budget.
pub fn decode_file_with_resident(
    path: &std::path::Path,
    resident: usize,
) -> Result<Decoded, String> {
    let bytes =
        crate::preview_media_io::reserve_file_within_budget(path, resident).map_err(|e| {
            let prefix = format!("{}: ", path.display());
            if e.starts_with(&prefix) {
                e
            } else {
                format!("{prefix}{e}")
            }
        })?;
    decode_with_resident(&bytes, resident).map_err(|e| format!("{}: {e}", path.display()))
}

/// Read a picture from a PCX file while accounting for `resident` bytes
/// already held by the caller against the active R16 memory budget.
pub fn decode_with_resident(bytes: &[u8], resident: usize) -> Result<Decoded, String> {
    let info = probe_header(bytes)?;
    let width = info.width as usize;
    let height = info.height as usize;
    let planes = usize::from(info.planes);
    let bits = info.bits_per_pixel;
    let bytes_per_line = info.bytes_per_line;
    let total_bits = usize::from(bits) * planes;

    enum PaletteSource {
        None,
        Trailer { marker: usize },
        Header { num_colors: usize },
    }

    let mut data_end = bytes.len();
    let (palette_source, palette_entries) = if info.format == PixelFormat::Palette8 {
        if total_bits >= 6 {
            if bytes.len() >= HEADER_BYTES + PALETTE_BYTES + 1 {
                let marker = bytes.len() - PALETTE_BYTES - 1;
                if bytes[marker] == PALETTE_MARKER {
                    data_end = marker;
                    (PaletteSource::Trailer { marker }, PALETTE_COLOURS)
                } else {
                    (PaletteSource::None, 0)
                }
            } else {
                (PaletteSource::None, 0)
            }
        } else {
            let num_colors = 1usize << total_bits;
            (PaletteSource::Header { num_colors }, num_colors)
        }
    } else {
        (PaletteSource::None, 0)
    };

    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| "the picture size overflows".to_owned())?;
    let palette_bytes = palette_entries
        .checked_mul(std::mem::size_of::<[u8; 3]>())
        .ok_or_else(|| "the palette buffer size overflows".to_owned())?;
    let scanline_bytes = planes
        .checked_mul(bytes_per_line)
        .ok_or_else(|| "the scanline size overflows".to_owned())?;
    let expected = height
        .checked_mul(scanline_bytes)
        .ok_or_else(|| "the picture data size overflows".to_owned())?;
    let rgb_bytes = pixels
        .checked_mul(3)
        .ok_or_else(|| "the picture colour buffer overflows".to_owned())?;
    let alpha_bytes = if info.format == PixelFormat::Rgba32 {
        pixels
    } else {
        0
    };
    let working_bytes = palette_bytes
        .checked_add(scanline_bytes)
        .and_then(|v| v.checked_add(rgb_bytes))
        .and_then(|v| v.checked_add(alpha_bytes))
        .ok_or_else(|| "the picture buffer size overflows".to_owned())?;

    let mut lease =
        crate::memory_budget::reserve_host_memory(working_bytes as u64, resident as u64)?;

    let data = &bytes[HEADER_BYTES..data_end];
    match info.compression {
        Compression::None => {
            if data.len() < expected {
                return Err("the file holds fewer picture bytes than its window needs".into());
            }
        }
        Compression::Rle => {
            let max_rle = (data.len() / 2)
                .saturating_mul(63)
                .saturating_add(data.len() & 1);
            if expected > max_rle {
                return Err("the file ends inside its picture data".into());
            }
        }
    }

    let palette = match palette_source {
        PaletteSource::None => None,
        PaletteSource::Trailer { marker } => {
            let mut entries = Vec::new();
            entries
                .try_reserve_exact(PALETTE_COLOURS)
                .map_err(|e| format!("cannot allocate PCX palette buffer: {e}"))?;
            for index in 0..PALETTE_COLOURS {
                let at = marker + 1 + index * 3;
                entries.push([bytes[at], bytes[at + 1], bytes[at + 2]]);
            }
            Some(entries)
        }
        PaletteSource::Header { num_colors } => {
            let mut entries = Vec::new();
            entries
                .try_reserve_exact(num_colors)
                .map_err(|e| format!("cannot allocate PCX palette buffer: {e}"))?;
            if bits == 1 && planes == 1 {
                let c0 = [bytes[16], bytes[17], bytes[18]];
                let c1 = [bytes[19], bytes[20], bytes[21]];
                if matches!(info.version, 2 | 4 | 5) && c0 != c1 {
                    entries.push(c0);
                    entries.push(c1);
                } else {
                    entries.push([0, 0, 0]);
                    entries.push([255, 255, 255]);
                }
            } else {
                let header_slice = &bytes[16..16 + num_colors * 3];
                if matches!(info.version, 2 | 4 | 5) && header_slice.iter().any(|&b| b != 0) {
                    for i in 0..num_colors {
                        let at = 16 + i * 3;
                        entries.push([bytes[at], bytes[at + 1], bytes[at + 2]]);
                    }
                } else {
                    entries.extend_from_slice(&EGA_PALETTE[..num_colors]);
                }
            }
            Some(entries)
        }
    };

    let mut scanline = Vec::new();
    scanline
        .try_reserve_exact(scanline_bytes)
        .map_err(|e| format!("cannot allocate PCX scanline buffer: {e}"))?;
    scanline.resize(scanline_bytes, 0);

    let mut rgb = Vec::new();
    rgb.try_reserve_exact(rgb_bytes)
        .map_err(|e| format!("cannot allocate PCX RGB buffer: {e}"))?;
    rgb.resize(rgb_bytes, 0);

    let mut alpha = if info.format == PixelFormat::Rgba32 {
        let mut plane = Vec::new();
        plane
            .try_reserve_exact(alpha_bytes)
            .map_err(|e| format!("cannot allocate PCX alpha buffer: {e}"))?;
        plane.resize(alpha_bytes, 255);
        Some(plane)
    } else {
        None
    };

    let live_working = palette
        .as_ref()
        .map_or(0usize, |p| p.capacity() * std::mem::size_of::<[u8; 3]>())
        .saturating_add(scanline.capacity())
        .saturating_add(rgb.capacity())
        .saturating_add(alpha.as_ref().map_or(0, Vec::capacity)) as u64;
    if live_working > lease.bytes() {
        lease.expand(live_working - lease.bytes(), resident as u64)?;
    }

    let mut at = 0usize;
    for row in 0..height {
        match info.compression {
            Compression::None => {
                let start = row * scanline_bytes;
                scanline.copy_from_slice(&data[start..start + scanline_bytes]);
            }
            Compression::Rle => {
                decode_scanline_rle(data, &mut at, &mut scanline)?;
            }
        }
        for column in 0..width {
            let pixel = row * width + column;
            match (bits, info.format) {
                (8, PixelFormat::Palette8) => {
                    let index = usize::from(scanline[column]);
                    let colour = match &palette {
                        Some(entries) => entries[index],
                        None => [index as u8, index as u8, index as u8],
                    };
                    rgb[pixel * 3] = colour[0];
                    rgb[pixel * 3 + 1] = colour[1];
                    rgb[pixel * 3 + 2] = colour[2];
                }
                (8, PixelFormat::Rgb24 | PixelFormat::Rgba32) => {
                    for channel in 0..3 {
                        rgb[pixel * 3 + channel] = scanline[channel * bytes_per_line + column];
                    }
                    if let Some(plane) = alpha.as_mut() {
                        plane[pixel] = scanline[3 * bytes_per_line + column];
                    }
                }
                (1 | 2 | 4, PixelFormat::Palette8) => {
                    let mut index = 0usize;
                    for plane in 0..planes {
                        let row_plane = &scanline[plane * bytes_per_line..][..bytes_per_line];
                        let sample = unpack_plane_sample(row_plane, column, bits);
                        index |= usize::from(sample) << (plane * usize::from(bits));
                    }
                    let colour = match &palette {
                        Some(entries) if index < entries.len() => entries[index],
                        _ => {
                            let max_index = (1usize << total_bits) - 1;
                            let gray = ((index * 255) / max_index.max(1)) as u8;
                            [gray, gray, gray]
                        }
                    };
                    rgb[pixel * 3] = colour[0];
                    rgb[pixel * 3 + 1] = colour[1];
                    rgb[pixel * 3 + 2] = colour[2];
                }
                (4, PixelFormat::Rgb24 | PixelFormat::Rgba32) => {
                    for channel in 0..3 {
                        let row_plane = &scanline[channel * bytes_per_line..][..bytes_per_line];
                        rgb[pixel * 3 + channel] = unpack_plane_sample(row_plane, column, 4) * 17;
                    }
                    if let Some(plane) = alpha.as_mut() {
                        let row_plane = &scanline[3 * bytes_per_line..][..bytes_per_line];
                        plane[pixel] = unpack_plane_sample(row_plane, column, 4) * 17;
                    }
                }
                _ => {
                    return Err("unsupported PCX pixel layout".into());
                }
            }
        }
    }

    let image = Image::new(info.width, info.height, rgb, alpha)?;
    // The palette and scanline working buffers die with this frame, so drop
    // them before shrinking the reservation to the colour and alpha buffers
    // (including capacity) the picture keeps alive.
    drop(palette);
    drop(scanline);
    let retained = image.retained_bytes() as u64;
    if retained > lease.bytes() {
        lease.expand(retained - lease.bytes(), 0)?;
    } else {
        lease.shrink(retained);
    }
    Ok(Decoded {
        inner: std::sync::Arc::new(LeasedDecoded {
            image,
            memory_lease: lease,
        }),
        format: info.format,
        compression: info.compression,
    })
}

/// Extract one packed 1-, 2-, or 4-bit sample from a plane scanline (MSB first).
fn unpack_plane_sample(row_plane: &[u8], column: usize, bits: u8) -> u8 {
    let pixels_per_byte = 8 / usize::from(bits);
    let byte = row_plane[column / pixels_per_byte];
    let shift = 8 - usize::from(bits) * (1 + (column % pixels_per_byte));
    let mask = (1u8 << bits) - 1;
    (byte >> shift) & mask
}

/// Exact encoded byte length of one scanline or plane-line under PCX RLE
/// (ZSoft PCX Technical Reference Manual Rev. 5: top 2 bits `0xC0` mark a
/// run-count byte, leaving 6 bits = max run length 63; any single literal byte
/// `>= 0xC0` encodes as a 2-byte run of length 1).
fn run_length_encoded_len(data: &[u8]) -> usize {
    let mut total = 0usize;
    let mut at = 0usize;
    while at < data.len() {
        let value = data[at];
        let mut run = 1usize;
        while at + run < data.len() && data[at + run] == value && run < 63 {
            run += 1;
        }
        total += if run > 1 || value >= 0xC0 { 2 } else { 1 };
        at += run;
    }
    total
}

/// Append one scanline or plane-line encoded as PCX RLE runs into `out`.
fn run_length_encode_into(data: &[u8], out: &mut Vec<u8>) {
    let mut at = 0;
    while at < data.len() {
        let value = data[at];
        let mut run = 1;
        while at + run < data.len() && data[at + run] == value && run < 63 {
            run += 1;
        }
        if run > 1 || value >= 0xC0 {
            out.push(0xC0 | run as u8);
            out.push(value);
        } else {
            out.push(value);
        }
        at += run;
    }
}

/// Encode one contiguous line of picture data as literal samples and repeated runs.
#[cfg_attr(not(test), allow(dead_code))]
fn run_length_encode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + data.len() / 8 + 16);
    run_length_encode_into(data, &mut out);
    out
}

/// Decode one PCX scanline from RLE data, enforcing the scanline break.
fn decode_scanline_rle(data: &[u8], at: &mut usize, out: &mut [u8]) -> Result<(), String> {
    let mut pos = 0;
    while pos < out.len() {
        let byte = *data
            .get(*at)
            .ok_or_else(|| "the file ends inside its picture data".to_owned())?;
        *at += 1;
        if byte & 0xC0 == 0xC0 {
            let count = usize::from(byte & 0x3F);
            let value = *data
                .get(*at)
                .ok_or_else(|| "the file ends inside a run".to_owned())?;
            *at += 1;
            if pos + count > out.len() {
                return Err("the file holds a run that runs past a scanline".into());
            }
            out[pos..pos + count].fill(value);
            pos += count;
        } else {
            out[pos] = byte;
            pos += 1;
        }
    }
    Ok(())
}

/// Decode a bounded RLE buffer into its samples after checking the memory budget
/// and maximum possible expansion.
#[cfg_attr(not(test), allow(dead_code))]
fn run_length_decode(data: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    let _lease = crate::memory_budget::reserve_host_memory(expected as u64, 0)?;
    let max_rle = (data.len() / 2)
        .saturating_mul(63)
        .saturating_add(data.len() & 1);
    if expected > max_rle {
        return Err("the file ends inside its picture data".into());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(expected)
        .map_err(|e| format!("cannot allocate PCX decode buffer: {e}"))?;
    out.resize(expected, 0);
    let mut at = 0;
    decode_scanline_rle(data, &mut at, &mut out)?;
    Ok(out)
}

/// The palette of a picture and the index of every one of its pixels.
struct Quantised {
    /// The colours of the palette, in the order the indices name them.
    /// Declared before `palette_lease` so the buffer drops before its
    /// reservation is released.
    entries: Vec<[u8; 3]>,
    /// The palette index of every pixel. Declared before `memory_lease` so the
    /// buffer drops before the reservation is released.
    indices: Vec<u8>,
    /// The palette holds every colour of the picture.
    exact: bool,
    /// The reservation covering the retained palette-entry buffer.
    palette_lease: crate::memory_budget::HostMemoryLease,
    /// The reservation covering the retained palette-index buffer.
    memory_lease: crate::memory_budget::HostMemoryLease,
}

/// Sync a live [`HostMemoryLease`] to `target_bytes`, expanding against the
/// active budget if larger or shrinking immediately if smaller.
fn sync_lease(
    lease: &mut crate::memory_budget::HostMemoryLease,
    target_bytes: u64,
    resident: u64,
) -> Result<(), String> {
    if target_bytes > lease.bytes() {
        lease.expand(target_bytes - lease.bytes(), resident)?;
    } else if target_bytes < lease.bytes() {
        lease.shrink(target_bytes);
    }
    Ok(())
}

/// Build the palette of a picture and the index of every one of its pixels
/// while reserving working buffers against the active R16 memory ledger.
///
/// A picture with at most 256 colours keeps every one of them, so the
/// paletted write changes no sample. A picture with more colours has its
/// colours split into 256 groups whose colours are averaged, so the write
/// brings the colours closer together.
fn quantise_with_resident(rgb: &[u8], resident: usize) -> Result<Quantised, String> {
    let pixels = rgb.len() / 3;
    let max_unique = pixels.min(MAX_RGB24_COLOURS);
    let resident_u64 = resident as u64;

    let pixel_colour_bytes = pixels
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| "the picture colour buffer overflows".to_owned())?;
    let mut work_lease =
        crate::memory_budget::reserve_host_memory(pixel_colour_bytes as u64, resident_u64)?;
    let mut pixel_colour: Vec<u32> = Vec::new();
    pixel_colour
        .try_reserve_exact(pixels)
        .map_err(|e| format!("cannot allocate PCX quantisation buffer: {e}"))?;
    let pixel_colour_cap_bytes = pixel_colour
        .capacity()
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| "the picture colour buffer overflows".to_owned())?
        as u64;
    sync_lease(&mut work_lease, pixel_colour_cap_bytes, resident_u64)?;

    // Leases are declared before their paired containers so each heap buffer
    // drops before its reservation is released even on early error return.
    let mut colours_lease = crate::memory_budget::HostMemoryLease::empty();
    let mut colours: Vec<u32> = Vec::new();
    let mut seen_lease = crate::memory_budget::HostMemoryLease::empty();
    let mut seen: HashMap<u32, u32> = HashMap::new();

    for pixel in 0..pixels {
        let colour = (u32::from(rgb[pixel * 3]) << 16)
            | (u32::from(rgb[pixel * 3 + 1]) << 8)
            | u32::from(rgb[pixel * 3 + 2]);
        if let Some(&index) = seen.get(&colour) {
            pixel_colour.push(index);
            continue;
        }
        let next = colours.len() as u32;

        // Grow `colours` with a leased transient peak (old + new backing array)
        // and fallible reservation before pushing the new unique colour.
        if colours.len() == colours.capacity() {
            let old_cap = colours.capacity();
            let next_cap = if old_cap == 0 {
                QUANTISE_INITIAL_CAPACITY.min(max_unique)
            } else {
                old_cap
                    .saturating_mul(2)
                    .min(max_unique)
                    .max(colours.len() + 1)
            };
            let new_bytes = next_cap
                .checked_mul(std::mem::size_of::<u32>())
                .ok_or_else(|| "the picture colour buffer overflows".to_owned())?
                as u64;
            colours_lease.expand(new_bytes, resident_u64)?;
            colours
                .try_reserve_exact(next_cap - colours.len())
                .map_err(|e| format!("cannot allocate PCX colour table: {e}"))?;
            let live_bytes = colours
                .capacity()
                .checked_mul(std::mem::size_of::<u32>())
                .ok_or_else(|| "the picture colour buffer overflows".to_owned())?
                as u64;
            sync_lease(&mut colours_lease, live_bytes, resident_u64)?;
        }

        // Grow `seen` with a leased transient rehash peak (old + new hash table)
        // and fallible reservation before inserting the new unique colour.
        if seen.len() == seen.capacity() {
            let old_cap = seen.capacity();
            let next_req = if old_cap == 0 {
                QUANTISE_INITIAL_CAPACITY.min(max_unique)
            } else {
                old_cap
                    .saturating_mul(2)
                    .min(max_unique)
                    .max(seen.len() + 1)
            };
            let new_buckets = hash_map_buckets(next_req)?;
            let new_bytes = hash_map_bytes(hash_map_usable_capacity(new_buckets))? as u64;
            seen_lease.expand(new_bytes, resident_u64)?;
            seen.try_reserve(next_req - seen.len())
                .map_err(|e| format!("cannot allocate PCX colour map: {e}"))?;
            let live_bytes = hash_map_bytes(seen.capacity())? as u64;
            sync_lease(&mut seen_lease, live_bytes, resident_u64)?;
        }

        colours.push(colour);
        seen.insert(colour, next);
        pixel_colour.push(next);
    }
    drop(seen);
    drop(seen_lease);

    if colours.len() <= PALETTE_COLOURS {
        let entries_bytes = colours
            .len()
            .checked_mul(std::mem::size_of::<[u8; 3]>())
            .ok_or_else(|| "the picture palette overflows".to_owned())?
            as u64;
        let mut palette_lease =
            crate::memory_budget::reserve_host_memory(entries_bytes, resident_u64)?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(colours.len())
            .map_err(|e| format!("cannot allocate PCX palette entries: {e}"))?;
        for &colour in &colours {
            entries.push(colour_bytes(colour));
        }
        let live_entries_bytes = entries
            .capacity()
            .checked_mul(std::mem::size_of::<[u8; 3]>())
            .ok_or_else(|| "the picture palette overflows".to_owned())?
            as u64;
        sync_lease(&mut palette_lease, live_entries_bytes, resident_u64)?;

        let mut indices_lease =
            crate::memory_budget::reserve_host_memory(pixels as u64, resident_u64)?;
        let mut indices = Vec::new();
        indices
            .try_reserve_exact(pixels)
            .map_err(|e| format!("cannot allocate PCX palette index buffer: {e}"))?;
        for &index in &pixel_colour {
            indices.push(index as u8);
        }
        sync_lease(&mut indices_lease, indices.capacity() as u64, resident_u64)?;
        drop(pixel_colour);
        drop(colours);
        drop(colours_lease);
        drop(work_lease);
        return Ok(Quantised {
            entries,
            indices,
            exact: true,
            palette_lease,
            memory_lease: indices_lease,
        });
    }

    // Reserve working memory for the flat median-cut order buffer, fixed-size
    // range list (<= 256 groups), and compact reverse lookup table (`u8`).
    let order_bytes = colours
        .len()
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| "the picture colour buffer overflows".to_owned())?;
    let groups_bytes = PALETTE_COLOURS * std::mem::size_of::<std::ops::Range<usize>>();
    let group_of_bytes = colours.len();
    let median_cut_bytes = order_bytes
        .checked_add(groups_bytes)
        .and_then(|v| v.checked_add(group_of_bytes))
        .ok_or_else(|| "the picture colour buffer overflows".to_owned())?;
    work_lease.expand(median_cut_bytes as u64, resident_u64)?;

    // Split the colours into groups in place over one flat `colour_order`
    // buffer: the group with the widest colour range is sorted in place with
    // zero auxiliary heap allocation (every colour in `colours` is distinct, so
    // unstable sort preserves the exact total order) and split at its median.
    let mut colour_order: Vec<u32> = Vec::new();
    colour_order
        .try_reserve_exact(colours.len())
        .map_err(|e| format!("cannot allocate PCX quantisation group: {e}"))?;
    colour_order.extend(0..colours.len() as u32);
    let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
    groups
        .try_reserve_exact(PALETTE_COLOURS)
        .map_err(|e| format!("cannot allocate PCX quantisation group list: {e}"))?;
    groups.push(0..colours.len());

    while groups.len() < PALETTE_COLOURS {
        let mut chosen = None;
        let mut widest = 0u32;
        let mut largest = 0usize;
        for (index, range) in groups.iter().enumerate() {
            let len = range.len();
            if len < 2 {
                continue;
            }
            let range_span = colour_range(&colour_order[range.clone()], &colours);
            if chosen.is_none() || range_span > widest || (range_span == widest && len > largest) {
                chosen = Some(index);
                widest = range_span;
                largest = len;
            }
        }
        let Some(index) = chosen else { break };
        let range = groups[index].clone();
        let channel = widest_channel(&colour_order[range.clone()], &colours);
        colour_order[range.clone()].sort_unstable_by_key(|colour| {
            let value = colours[*colour as usize];
            (channel_value(value, channel), value)
        });
        let middle = range.start + range.len() / 2;
        groups[index] = range.start..middle;
        groups.push(middle..range.end);
    }

    let mut group_of: Vec<u8> = Vec::new();
    group_of
        .try_reserve_exact(colours.len())
        .map_err(|e| format!("cannot allocate PCX quantisation map: {e}"))?;
    group_of.resize(colours.len(), 0u8);
    for (index, range) in groups.iter().enumerate() {
        let group_index = index as u8;
        for &colour in &colour_order[range.clone()] {
            group_of[colour as usize] = group_index;
        }
    }

    let entries_bytes = groups
        .len()
        .checked_mul(std::mem::size_of::<[u8; 3]>())
        .ok_or_else(|| "the picture palette overflows".to_owned())? as u64;
    let mut palette_lease = crate::memory_budget::reserve_host_memory(entries_bytes, resident_u64)?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(groups.len())
        .map_err(|e| format!("cannot allocate PCX palette entries: {e}"))?;
    for range in &groups {
        let slice = &colour_order[range.clone()];
        let mut sum = [0u64; 3];
        for &colour in slice {
            let value = colours[colour as usize];
            sum[0] += u64::from((value >> 16) as u8);
            sum[1] += u64::from((value >> 8) as u8);
            sum[2] += u64::from(value as u8);
        }
        let count = slice.len() as u64;
        entries.push([
            ((sum[0] + count / 2) / count) as u8,
            ((sum[1] + count / 2) / count) as u8,
            ((sum[2] + count / 2) / count) as u8,
        ]);
    }
    let live_entries_bytes = entries
        .capacity()
        .checked_mul(std::mem::size_of::<[u8; 3]>())
        .ok_or_else(|| "the picture palette overflows".to_owned())?
        as u64;
    sync_lease(&mut palette_lease, live_entries_bytes, resident_u64)?;

    // Drop median-cut temporaries and shrink `work_lease` before reserving
    // the output palette index buffer.
    drop(groups);
    drop(colour_order);
    drop(colours);
    drop(colours_lease);
    let remaining_work_bytes = pixel_colour_cap_bytes
        .checked_add(group_of.capacity() as u64)
        .ok_or_else(|| "the picture colour buffer overflows".to_owned())?;
    sync_lease(&mut work_lease, remaining_work_bytes, resident_u64)?;

    let mut indices_lease = crate::memory_budget::reserve_host_memory(pixels as u64, resident_u64)?;
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(pixels)
        .map_err(|e| format!("cannot allocate PCX palette index buffer: {e}"))?;
    for &colour in &pixel_colour {
        indices.push(group_of[colour as usize]);
    }
    sync_lease(&mut indices_lease, indices.capacity() as u64, resident_u64)?;
    drop(pixel_colour);
    drop(group_of);
    drop(work_lease);
    Ok(Quantised {
        entries,
        indices,
        exact: false,
        palette_lease,
        memory_lease: indices_lease,
    })
}

/// The three colour samples of a packed colour.
fn colour_bytes(colour: u32) -> [u8; 3] {
    [(colour >> 16) as u8, (colour >> 8) as u8, colour as u8]
}

/// The colour of one channel of a packed colour.
fn channel_value(colour: u32, channel: usize) -> u8 {
    match channel {
        0 => (colour >> 16) as u8,
        1 => (colour >> 8) as u8,
        _ => colour as u8,
    }
}

/// The widest colour range of a group of colours.
fn colour_range(group: &[u32], colours: &[u32]) -> u32 {
    let mut lowest = [255u8; 3];
    let mut highest = [0u8; 3];
    for colour in group {
        let value = colours[*colour as usize];
        for channel in 0..3 {
            let sample = channel_value(value, channel);
            lowest[channel] = lowest[channel].min(sample);
            highest[channel] = highest[channel].max(sample);
        }
    }
    (0..3)
        .map(|channel| u32::from(highest[channel] - lowest[channel]))
        .max()
        .unwrap_or(0)
}

/// The channel a group of colours is split along.
fn widest_channel(group: &[u32], colours: &[u32]) -> usize {
    let mut lowest = [255u8; 3];
    let mut highest = [0u8; 3];
    for colour in group {
        let value = colours[*colour as usize];
        for channel in 0..3 {
            let sample = channel_value(value, channel);
            lowest[channel] = lowest[channel].min(sample);
            highest[channel] = highest[channel].max(sample);
        }
    }
    (0..3)
        .max_by_key(|channel| highest[*channel] - lowest[*channel])
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(width: u32, height: u32) -> Image {
        let pixels = (width * height) as usize;
        let rgb = (0..pixels)
            .flat_map(|pixel| [(pixel % 256) as u8, 0x20, 0x40])
            .collect();
        Image::new(width, height, rgb, None).expect("the picture is built")
    }

    #[test]
    fn a_true_colour_picture_survives_the_trip() {
        let image = picture(7, 5);
        let encoded =
            encode(&image, PixelFormat::Rgb24, Compression::Rle).expect("the write works");
        assert!(encoded.exact);
        let decoded = decode(encoded.bytes()).expect("the file reads back");
        assert_eq!(decoded.format, PixelFormat::Rgb24);
        assert_eq!(decoded.compression, Compression::Rle);
        assert_eq!(decoded.width(), 7);
        assert_eq!(decoded.height(), 5);
        assert_eq!(decoded.rgb(), image.rgb.as_slice());
    }

    #[test]
    fn an_uncompressed_picture_survives_the_trip() {
        let image = picture(4, 4);
        let encoded =
            encode(&image, PixelFormat::Rgb24, Compression::None).expect("the write works");
        let decoded = decode(encoded.bytes()).expect("the file reads back");
        assert_eq!(decoded.compression, Compression::None);
        assert_eq!(decoded.rgb(), image.rgb.as_slice());
    }

    #[test]
    fn a_paletted_picture_keeps_every_colour_it_has() {
        let rgb = vec![10, 20, 30, 40, 50, 60, 70, 80, 90];
        let image = Image::new(3, 1, rgb.clone(), None).expect("the picture is built");
        let encoded =
            encode(&image, PixelFormat::Palette8, Compression::Rle).expect("the write works");
        assert!(encoded.exact, "three colours fit in the palette");
        let decoded = decode(encoded.bytes()).expect("the file reads back");
        assert_eq!(decoded.format, PixelFormat::Palette8);
        assert_eq!(decoded.rgb(), rgb.as_slice());
    }

    #[test]
    fn a_paletted_picture_with_too_many_colours_is_grouped() {
        let rgb = (0..300u32)
            .flat_map(|colour| [(colour % 256) as u8, (colour / 256) as u8, 0x10])
            .collect();
        let image = Image::new(300, 1, rgb, None).expect("the picture is built");
        let encoded =
            encode(&image, PixelFormat::Palette8, Compression::Rle).expect("the write works");
        assert!(
            !encoded.exact,
            "three hundred colours do not fit in the palette"
        );
        let decoded = decode(encoded.bytes()).expect("the file reads back");
        assert_eq!(decoded.width(), 300);
        assert_eq!(decoded.height(), 1);
    }

    #[test]
    fn an_alpha_plane_survives_the_trip() {
        let rgb = vec![1, 2, 3, 4, 5, 6];
        let alpha = vec![7, 8];
        let image = Image::new(2, 1, rgb, Some(alpha)).expect("the picture is built");
        let encoded =
            encode(&image, PixelFormat::Rgba32, Compression::Rle).expect("the write works");
        let decoded = decode(encoded.bytes()).expect("the file reads back");
        assert_eq!(decoded.format, PixelFormat::Rgba32);
        assert_eq!(decoded.alpha(), Some([7u8, 8].as_slice()));
        assert_eq!(decoded.rgb(), [1u8, 2, 3, 4, 5, 6].as_slice());
    }

    #[test]
    fn a_picture_without_an_alpha_plane_is_written_opaque() {
        let image = picture(2, 2);
        let encoded =
            encode(&image, PixelFormat::Rgba32, Compression::Rle).expect("the write works");
        let decoded = decode(encoded.bytes()).expect("the file reads back");
        assert_eq!(decoded.alpha(), Some([255u8; 4].as_slice()));
    }

    #[test]
    fn a_run_of_equal_samples_is_one_run() {
        let encoded = run_length_encode(&[7; 300]);
        assert_eq!(encoded.len(), 10);
        assert_eq!(encoded[0], 0xC0 | 63);
        assert_eq!(encoded[1], 7);
    }

    #[test]
    fn a_sample_that_looks_like_a_run_is_written_as_one() {
        let encoded = run_length_encode(&[0xC5]);
        assert_eq!(encoded, vec![0xC1, 0xC5]);
        assert_eq!(run_length_decode(&encoded, 1).unwrap(), vec![0xC5]);
    }

    #[test]
    fn a_truncated_file_is_refused() {
        let image = picture(4, 4);
        let encoded =
            encode(&image, PixelFormat::Rgb24, Compression::Rle).expect("the write works");
        let cut = &encoded.bytes()[..encoded.len() - 4];
        assert!(decode(cut).is_err(), "a truncated file is refused");
    }

    #[test]
    fn a_file_that_is_not_a_picture_is_refused() {
        assert!(decode(&[0u8; 200]).is_err());
        assert!(!looks_like_pcx(&[0u8; 200]));
    }

    fn build_low_bit_pcx(
        version: u8,
        compression: Compression,
        bits: u8,
        planes: u8,
        width: u32,
        height: u32,
        bytes_per_line: u16,
        header_palette: Option<&[[u8; 3]]>,
        raw_plane_lines: &[u8],
    ) -> Vec<u8> {
        let mut header = [0u8; HEADER_BYTES];
        header[0] = MANUFACTURER;
        header[1] = version;
        header[2] = u8::from(compression == Compression::Rle);
        header[3] = bits;
        header[8..10].copy_from_slice(&((width - 1) as u16).to_le_bytes());
        header[10..12].copy_from_slice(&((height - 1) as u16).to_le_bytes());
        if let Some(pal) = header_palette {
            for (i, c) in pal.iter().take(16).enumerate() {
                header[16 + i * 3..16 + i * 3 + 3].copy_from_slice(c);
            }
        }
        header[65] = planes;
        header[66..68].copy_from_slice(&bytes_per_line.to_le_bytes());
        header[68..70].copy_from_slice(&1u16.to_le_bytes());
        let mut out = header.to_vec();
        match compression {
            Compression::None => out.extend_from_slice(raw_plane_lines),
            Compression::Rle => {
                for line in raw_plane_lines.chunks_exact(usize::from(bytes_per_line)) {
                    run_length_encode_into(line, &mut out);
                }
            }
        }
        out
    }

    #[test]
    fn one_bit_monochrome_and_ega_planar_pcx_decode() {
        // 1-bit, 1-plane monochrome with zeroed header palette: 8x2 pixels.
        // Row 0: 0b1010_0101 -> W, B, W, B, B, W, B, W
        // Row 1: 0b0101_1010 -> B, W, B, W, W, B, W, B
        let raw = [0b1010_0101u8, 0x00, 0b0101_1010u8, 0x00];
        for compression in [Compression::None, Compression::Rle] {
            let bytes = build_low_bit_pcx(5, compression, 1, 1, 8, 2, 2, None, &raw);
            assert!(looks_like_pcx(&bytes));
            let decoded = decode(&bytes).expect("1-bit monochrome PCX decodes");
            assert_eq!(decoded.format, PixelFormat::Palette8);
            assert_eq!((decoded.width(), decoded.height()), (8, 2));
            assert_eq!(decoded.colour(0), [255, 255, 255]);
            assert_eq!(decoded.colour(1), [0, 0, 0]);
            assert_eq!(decoded.colour(2), [255, 255, 255]);
            assert_eq!(decoded.colour(5), [255, 255, 255]);
            assert_eq!(decoded.colour(8), [0, 0, 0]);
            assert_eq!(decoded.colour(9), [255, 255, 255]);
        }

        // 1-bit, 4-plane EGA (16 colours): 4x1 pixels with indices 0, 5, 10, 15.
        let mut pal = [[0u8; 3]; 16];
        pal[0] = [10, 20, 30];
        pal[5] = [100, 110, 120];
        pal[10] = [200, 50, 25];
        pal[15] = [250, 240, 230];
        // indices: col0=0(0000), col1=5(0101), col2=10(1010), col3=15(1111)
        // plane 0 (bit 0): 0,1,0,1 -> 0b0101_0000
        // plane 1 (bit 1): 0,0,1,1 -> 0b0011_0000
        // plane 2 (bit 2): 0,1,0,1 -> 0b0101_0000
        // plane 3 (bit 3): 0,0,1,1 -> 0b0011_0000
        let ega_raw = [
            0b0101_0000u8,
            0,
            0b0011_0000,
            0,
            0b0101_0000,
            0,
            0b0011_0000,
            0,
        ];
        let ega_bytes = build_low_bit_pcx(5, Compression::Rle, 1, 4, 4, 1, 2, Some(&pal), &ega_raw);
        assert!(looks_like_pcx(&ega_bytes));
        let decoded = decode(&ega_bytes).expect("1-bit 4-plane EGA PCX decodes");
        assert_eq!(decoded.colour(0), pal[0]);
        assert_eq!(decoded.colour(1), pal[5]);
        assert_eq!(decoded.colour(2), pal[10]);
        assert_eq!(decoded.colour(3), pal[15]);
    }

    #[test]
    fn two_bit_and_four_bit_packed_pcx_decode() {
        let pal = [
            [10, 20, 30],
            [40, 50, 60],
            [70, 80, 90],
            [100, 110, 120],
            [130, 140, 150],
            [160, 170, 180],
            [190, 200, 210],
            [220, 230, 240],
            [15, 25, 35],
            [45, 55, 65],
            [75, 85, 95],
            [105, 115, 125],
            [135, 145, 155],
            [165, 175, 185],
            [195, 205, 215],
            [225, 235, 245],
        ];
        // 2-bit packed, 1 plane, 4x1 pixels: indices 0, 1, 2, 3 -> 0b00_01_10_11 = 0x1B
        let raw_2bit = [0x1Bu8, 0x00];
        for compression in [Compression::None, Compression::Rle] {
            let bytes = build_low_bit_pcx(5, compression, 2, 1, 4, 1, 2, Some(&pal), &raw_2bit);
            assert!(looks_like_pcx(&bytes));
            let decoded = decode(&bytes).expect("2-bit PCX decodes");
            for i in 0..4 {
                assert_eq!(decoded.colour(i), pal[i]);
            }
        }

        // 4-bit packed, 1 plane, 4x1 pixels: indices 1, 9, 14, 15 -> [0x19, 0xEF]
        let raw_4bit = [0x19u8, 0xEF];
        for compression in [Compression::None, Compression::Rle] {
            let bytes = build_low_bit_pcx(5, compression, 4, 1, 4, 1, 2, Some(&pal), &raw_4bit);
            assert!(looks_like_pcx(&bytes));
            let decoded = decode(&bytes).expect("4-bit PCX decodes");
            assert_eq!(decoded.colour(0), pal[1]);
            assert_eq!(decoded.colour(1), pal[9]);
            assert_eq!(decoded.colour(2), pal[14]);
            assert_eq!(decoded.colour(3), pal[15]);
        }
    }

    #[test]
    fn palette8_writes_version_five_with_marker_and_palette() {
        let rgb = vec![12, 34, 56, 78, 90, 123, 200, 210, 220];
        let image = Image::new(3, 1, rgb.clone(), None).expect("picture built");
        for compression in [Compression::Rle, Compression::None] {
            let encoded = encode(&image, PixelFormat::Palette8, compression).expect("encode works");
            assert_eq!(
                encoded.bytes()[1], 5,
                "Palette8 with 256-colour palette must write version 5"
            );
            let marker_at = encoded.len() - PALETTE_BYTES - 1;
            assert_eq!(encoded.bytes()[marker_at], PALETTE_MARKER);
            let decoded = decode(encoded.bytes()).expect("decode works");
            assert_eq!(decoded.rgb(), rgb.as_slice());
        }
    }

    #[test]
    fn rle_runs_break_at_scanline_boundaries() {
        // 4x3 solid picture: bytes_per_line = 4, height = 3.
        let image = Image::new(4, 3, vec![42u8; 4 * 3 * 3], None).expect("picture built");
        for format in [PixelFormat::Palette8, PixelFormat::Rgb24] {
            let encoded = encode(&image, format, Compression::Rle).expect("encode works");
            let info = probe_header(encoded.bytes()).expect("header parses");
            let data_end = if format == PixelFormat::Palette8 {
                encoded.len() - PALETTE_BYTES - 1
            } else {
                encoded.len()
            };
            let data = &encoded.bytes()[HEADER_BYTES..data_end];
            // Verify every single plane-line terminates cleanly on an RLE packet boundary.
            let mut at = 0;
            let total_plane_lines = (info.height as usize) * usize::from(info.planes);
            for line in 0..total_plane_lines {
                let mut produced = 0usize;
                while produced < info.bytes_per_line {
                    let b = data[at];
                    at += 1;
                    if b & 0xC0 == 0xC0 {
                        let count = usize::from(b & 0x3F);
                        at += 1;
                        assert!(
                            produced + count <= info.bytes_per_line,
                            "RLE run crossed plane/scanline boundary on line {line}"
                        );
                        produced += count;
                    } else {
                        produced += 1;
                    }
                }
            }
            assert_eq!(
                at,
                data.len(),
                "RLE stream consumed cleanly with no trailing bytes"
            );
        }

        // A crafted PCX whose single RLE run crosses a scanline boundary is refused.
        let mut header = [0u8; HEADER_BYTES];
        header[0] = MANUFACTURER;
        header[1] = 5;
        header[2] = 1;
        header[3] = 8;
        header[8..10].copy_from_slice(&3u16.to_le_bytes()); // width = 4
        header[10..12].copy_from_slice(&1u16.to_le_bytes()); // height = 2
        header[65] = 1;
        header[66..68].copy_from_slice(&4u16.to_le_bytes());
        let mut crossing = header.to_vec();
        // One run of 8 bytes crossing the 4-byte scanline boundary!
        crossing.extend_from_slice(&[0xC8, 0x00]);
        assert!(
            decode(&crossing).is_err(),
            "RLE run crossing scanline boundary must be refused"
        );
    }

    #[test]
    fn untrusted_giant_header_is_refused_before_allocation() {
        let mut bad = [0u8; 200];
        bad[0] = MANUFACTURER;
        bad[1] = 5;
        bad[2] = 1; // RLE
        bad[3] = 8;
        bad[8..10].copy_from_slice(&u16::MAX.to_le_bytes()); // width = 65536
        bad[10..12].copy_from_slice(&u16::MAX.to_le_bytes()); // height = 65536
        bad[65] = 4; // 4 planes (~16 GiB raw + 16 GiB decoded)
        bad[66..68].copy_from_slice(&u16::MAX.to_le_bytes());
        let err = decode(&bad).expect_err("oversized header must fail without allocating");
        assert!(!err.is_empty());

        // Even for a small valid PCX, a resident count near budget ceiling is refused.
        let small = encode(&picture(4, 4), PixelFormat::Rgb24, Compression::Rle).unwrap();
        let err = decode_with_resident(small.bytes(), usize::MAX)
            .expect_err("resident overflow / over-budget must fail before allocation");
        assert!(!err.is_empty());
    }

    #[test]
    fn dropping_non_opaque_alpha_reports_exact_false() {
        let rgb = vec![10, 20, 30, 40, 50, 60];
        let transparent = Image::new(2, 1, rgb.clone(), Some(vec![128, 255])).unwrap();
        assert!(
            !encode(&transparent, PixelFormat::Rgb24, Compression::Rle)
                .unwrap()
                .exact
        );
        assert!(
            !encode(&transparent, PixelFormat::Palette8, Compression::Rle)
                .unwrap()
                .exact
        );
        assert!(
            encode(&transparent, PixelFormat::Rgba32, Compression::Rle)
                .unwrap()
                .exact
        );

        let opaque = Image::new(2, 1, rgb, Some(vec![255, 255])).unwrap();
        assert!(
            encode(&opaque, PixelFormat::Rgb24, Compression::Rle)
                .unwrap()
                .exact
        );
        assert!(
            encode(&opaque, PixelFormat::Palette8, Compression::Rle)
                .unwrap()
                .exact
        );
    }

    #[test]
    fn a_decoded_picture_accounts_for_its_own_buffers() {
        let encoded = encode(&picture(7, 5), PixelFormat::Rgb24, Compression::Rle)
            .expect("the picture is written");
        let decoded = decode(encoded.bytes()).expect("the picture reads back");
        assert_eq!(
            decoded.retained_bytes(),
            7 * 5 * 3,
            "the picture retains a colour plane"
        );
        assert_eq!(
            decoded.unreserved_resident_bytes(),
            0,
            "the retained buffers are already reserved in the shared ledger"
        );
    }

    #[test]
    fn a_copied_picture_accounts_for_its_own_buffers() {
        let encoded = encode(&picture(7, 5), PixelFormat::Rgb24, Compression::Rle)
            .expect("the picture is written");
        let decoded = decode(encoded.bytes()).expect("the picture reads back");
        let copy = decoded.try_clone().expect("the copy reserves its buffers");
        assert_eq!(copy.retained_bytes(), decoded.retained_bytes());
        assert_eq!(copy.leased_bytes(), decoded.leased_bytes());
        assert_eq!(
            copy.unreserved_resident_bytes(),
            0,
            "the copy's buffers are reserved in their own right"
        );
        assert_eq!(copy.rgb(), decoded.rgb());
    }

    #[test]
    fn an_encoded_picture_accounts_for_its_own_buffer() {
        let encoded = encode(&picture(7, 5), PixelFormat::Rgb24, Compression::Rle)
            .expect("the picture is written");
        assert!(encoded.retained_bytes() >= encoded.len());
        assert_eq!(encoded.leased_bytes(), encoded.retained_bytes());
        assert_eq!(
            encoded.unreserved_resident_bytes(),
            0,
            "the encoded output buffer is already reserved in the shared ledger"
        );
        let copy = encoded.try_clone().expect("the copy reserves its buffer");
        assert_eq!(copy.bytes(), encoded.bytes());
        assert_eq!(copy.leased_bytes(), copy.retained_bytes());
        assert_eq!(copy.unreserved_resident_bytes(), 0);
    }

    #[test]
    fn hash_map_buckets_and_bytes_match_std_hashmap() {
        for req in [
            0usize, 1, 3, 4, 7, 8, 14, 15, 256, 448, 1000, 28_672, 28_673, 65_536,
        ] {
            let mut map: HashMap<u32, u32> = HashMap::new();
            if req > 0 {
                map.try_reserve(req).expect("try_reserve succeeds");
            }
            let cap = map.capacity();
            let buckets = hash_map_buckets(cap).expect("buckets compute");
            let req_buckets = hash_map_buckets(req).expect("req buckets compute");
            assert!(
                buckets >= req_buckets,
                "req={req}, cap={cap}, buckets={buckets}, req_buckets={req_buckets}"
            );
            assert!(
                hash_map_usable_capacity(buckets) >= cap,
                "req={req}, cap={cap}, buckets={buckets}"
            );
            let bytes = hash_map_bytes(cap).expect("bytes compute");
            if cap == 0 {
                assert_eq!(bytes, 0);
            } else {
                assert!(bytes >= buckets * (std::mem::size_of::<(u32, u32)>() + 1));
            }
        }
    }

    #[test]
    fn palette8_high_cardinality_peak_and_in_place_median_cut() {
        let width = 64u32;
        let height = 32u32;
        let pixels = (width * height) as usize;
        // Every pixel is a distinct 24-bit colour (2048 unique colours > 256).
        let rgb: Vec<u8> = (0..pixels)
            .flat_map(|p| {
                let c = (p as u32) * 4099;
                [
                    ((c >> 16) & 0xFF) as u8,
                    ((c >> 8) & 0xFF) as u8,
                    (c & 0xFF) as u8,
                ]
            })
            .collect();
        let image = Image::new(width, height, rgb, None).expect("high-cardinality image builds");
        let peak = encode_peak_bytes(width, height, PixelFormat::Palette8, Compression::Rle)
            .expect("peak computes");
        let old_underestimate = (pixels as u64) * 13;
        assert!(
            peak > old_underestimate,
            "Palette8 peak ({peak}) must include colours + HashMap above old 13 B/px ({old_underestimate})"
        );

        let encoded =
            encode(&image, PixelFormat::Palette8, Compression::Rle).expect("Palette8 encodes");
        assert!(
            !encoded.exact,
            "2048 unique colours must trigger median cut"
        );
        let decoded = decode(encoded.bytes()).expect("Palette8 decodes");
        assert_eq!(decoded.format, PixelFormat::Palette8);
        assert_eq!(decoded.width(), width);
        assert_eq!(decoded.height(), height);
    }

    #[test]
    fn encoded_and_decoded_clone_mutate_and_extract_owned_buffers() {
        let mut encoded =
            encode(&picture(4, 3), PixelFormat::Rgb24, Compression::Rle).expect("encode works");
        let cloned_enc = encoded.clone();
        assert_eq!(cloned_enc.bytes(), encoded.bytes());
        assert_eq!(cloned_enc.leased_bytes(), cloned_enc.retained_bytes());
        assert_eq!(cloned_enc.unreserved_resident_bytes(), 0);
        drop(cloned_enc);

        let orig_len = encoded.len();
        {
            let mut buf = encoded.try_bytes_mut().expect("mutable guard works");
            buf[0] = MANUFACTURER;
            buf.try_push(0xAA).expect("budget-checked push works");
        }
        assert_eq!(encoded.len(), orig_len + 1);
        assert_eq!(encoded.leased_bytes(), encoded.retained_bytes());
        assert_eq!(encoded.unreserved_resident_bytes(), 0);

        let mut decoded = decode(&encoded.bytes()[..orig_len]).expect("decode works");
        let cloned_dec = decoded.clone();
        assert_eq!(cloned_dec.image(), decoded.image());
        assert_eq!(cloned_dec.leased_bytes(), cloned_dec.retained_bytes());
        assert_eq!(cloned_dec.unreserved_resident_bytes(), 0);
        drop(cloned_dec);

        {
            let rgb = decoded.try_rgb_mut().expect("mutable rgb slice works");
            rgb[0] ^= 0xFF;
        }
        assert_eq!(decoded.leased_bytes(), decoded.retained_bytes());
        assert_eq!(decoded.unreserved_resident_bytes(), 0);

        let leased_bytes: LeasedBytes = encoded.into_bytes();
        assert_eq!(leased_bytes.len(), orig_len + 1);
        assert_eq!(leased_bytes.leased_bytes(), leased_bytes.retained_bytes());
        let leased_image: LeasedImage = decoded.into_image();
        assert_eq!((leased_image.width(), leased_image.height()), (4, 3));
        assert_eq!(leased_image.leased_bytes(), leased_image.retained_bytes());
    }

    #[test]
    fn inclusive_65536_rows_and_65536_columns_are_supported() {
        // 1. 2 x 65,536 rows: Ymin=0, Ymax=65,535 (inclusive 65,536 rows) and
        //    even BytesPerLine=2 fit the ZSoft PCX Rev. 5 header.
        let peak_rows =
            encode_peak_bytes(2, 65_536, PixelFormat::Rgb24, Compression::Rle)
                .expect("2 x 65,536 must be accepted by encode_peak_bytes");
        assert!(peak_rows > 0);
        assert!(encode_peak_bytes(2, 65_536, PixelFormat::Palette8, Compression::Rle).is_ok());
        assert!(encode_peak_bytes(2, 65_536, PixelFormat::Rgba32, Compression::None).is_ok());

        let rows_rgb: Vec<u8> = (0..(2 * 65_536usize))
            .flat_map(|p| [(p & 0xFF) as u8, ((p >> 8) & 0xFF) as u8, 0x55])
            .collect();
        let tall = Image::new(2, 65_536, rows_rgb, None).expect("2 x 65,536 image builds");
        let encoded_tall =
            encode(&tall, PixelFormat::Rgb24, Compression::Rle).expect("2 x 65,536 encodes");
        let tall_info = probe_header(encoded_tall.bytes()).expect("2 x 65,536 header parses");
        assert_eq!((tall_info.width, tall_info.height), (2, 65_536));
        assert_eq!(
            u16::from_le_bytes([encoded_tall.bytes()[10], encoded_tall.bytes()[11]]),
            u16::MAX,
            "Ymax must be 65,535 for 65,536 rows"
        );
        let decoded_tall = decode(encoded_tall.bytes()).expect("2 x 65,536 decodes");
        assert_eq!((decoded_tall.width(), decoded_tall.height()), (2, 65_536));
        assert_eq!(decoded_tall.colour(0), tall.colour(0));
        assert_eq!(
            decoded_tall.colour(2 * 65_536 - 1),
            tall.colour(2 * 65_536 - 1)
        );

        // 2. 65,534 x 1 is the maximum 8-bit width fitting an even 16-bit
        //    BytesPerLine (65,534 <= u16::MAX), and round-trips cleanly.
        assert!(encode_peak_bytes(65_534, 1, PixelFormat::Rgb24, Compression::Rle).is_ok());
        let wide8_rgb: Vec<u8> = (0..65_534usize)
            .flat_map(|x| [(x & 0xFF) as u8, ((x >> 8) & 0xFF) as u8, 0xAA])
            .collect();
        let wide8 = Image::new(65_534, 1, wide8_rgb, None).expect("65,534 x 1 image builds");
        let encoded_wide8 =
            encode(&wide8, PixelFormat::Rgb24, Compression::Rle).expect("65,534 x 1 encodes");
        let decoded_wide8 = decode(encoded_wide8.bytes()).expect("65,534 x 1 decodes");
        assert_eq!((decoded_wide8.width(), decoded_wide8.height()), (65_534, 1));
        assert_eq!(decoded_wide8.colour(65_533), wide8.colour(65_533));

        // 3. 65,536 columns (Xmin=0, Xmax=65,535) are valid in PCX for 1-, 2-,
        //    and 4-bit encodings whose even BytesPerLine fits u16 (8,192 /
        //    16,384 / 32,768 bytes).
        let mut raw_1bit = vec![0xAAu8; 8_192];
        raw_1bit[0] = 0b1000_0000;
        raw_1bit[8_191] = 0b0000_0001;
        let wide_1bit = build_low_bit_pcx(5, Compression::Rle, 1, 1, 65_536, 1, 8_192, None, &raw_1bit);
        let wide_1bit_info = probe_header(&wide_1bit).expect("65,536 x 1 1-bit header parses");
        assert_eq!((wide_1bit_info.width, wide_1bit_info.height), (65_536, 1));
        let decoded_1bit = decode(&wide_1bit).expect("65,536 x 1 1-bit decodes");
        assert_eq!((decoded_1bit.width(), decoded_1bit.height()), (65_536, 1));
        assert_eq!(decoded_1bit.colour(0), [255, 255, 255]);
        assert_eq!(decoded_1bit.colour(1), [0, 0, 0]);
        assert_eq!(decoded_1bit.colour(65_535), [255, 255, 255]);

        let pal = [[0u8; 3]; 16];
        let mut pal4 = pal;
        pal4[1] = [11, 22, 33];
        pal4[15] = [244, 233, 222];
        let mut raw_4bit = vec![0u8; 32_768];
        raw_4bit[0] = 0x10; // pixel 0 = index 1, pixel 1 = index 0
        raw_4bit[32_767] = 0x0F; // pixel 65,535 = index 15
        let wide_4bit =
            build_low_bit_pcx(5, Compression::Rle, 4, 1, 65_536, 1, 32_768, Some(&pal4), &raw_4bit);
        let decoded_4bit = decode(&wide_4bit).expect("65,536 x 1 4-bit decodes");
        assert_eq!((decoded_4bit.width(), decoded_4bit.height()), (65_536, 1));
        assert_eq!(decoded_4bit.colour(0), pal4[1]);
        assert_eq!(decoded_4bit.colour(65_535), pal4[15]);

        // 4. 8-bit encoding of 65,535 or 65,536 columns fails the even 16-bit
        //    BytesPerLine limit (65,536 > 65,534), while 65,537 fails the
        //    inclusive 16-bit coordinate limit.
        let bpl_err = encode_peak_bytes(65_536, 1, PixelFormat::Rgb24, Compression::Rle)
            .expect_err("8-bit 65,536-column row overflows 16-bit BytesPerLine");
        assert!(bpl_err.contains("row is longer"), "{bpl_err}");
        let dim_err = encode_peak_bytes(2, 65_537, PixelFormat::Rgb24, Compression::Rle)
            .expect_err("65,537 rows exceeds 16-bit inclusive coordinate limit");
        assert!(dim_err.contains("larger than the format"), "{dim_err}");
        let wide_dim_err = encode_peak_bytes(65_537, 1, PixelFormat::Rgb24, Compression::Rle)
            .expect_err("65,537 columns exceeds 16-bit inclusive coordinate limit");
        assert!(wide_dim_err.contains("larger than the format"), "{wide_dim_err}");
    }
}
