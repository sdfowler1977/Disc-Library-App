//! The stable C-compatible interface a processing extension implements.
//!
//! An extension is a shared library that exports [`ENTRY_SYMBOL`]. That symbol
//! returns a pointer to a [`DiscExtensionAbi`] table written in plain C
//! types, so an extension can be written in Rust, C or any other language
//! with a C compiler and needs no scripting runtime and no third-party plugin
//! framework. The product reads the table one field at a time through
//! [`ExtensionTable`], refusing to touch a field the library did not claim to
//! provide, so a table built against a smaller revision of this interface
//! stays usable instead of reading past its end.

use std::mem::{offset_of, size_of};

/// The revision of this interface. A library reporting any other value is
/// refused before any of its code runs.
pub const ABI_VERSION: u32 = 1;

/// The symbol every extension library exports, NUL terminated.
pub const ENTRY_SYMBOL: &[u8] = b"disc_extension_entry\0";

/// An extension returned this code and the frame or block is untouched.
pub const STATUS_OK: i32 = 0;
/// An extension rejected the input; the host bypasses the extension.
pub const STATUS_ERROR: i32 = 1;
/// An extension does not implement the entry point the host called.
pub const STATUS_UNSUPPORTED: i32 = 2;

/// A picture pixel format. RGBA8 is the only format the interface carries;
/// the field exists so a later revision can widen it without moving fields.
pub const PIXEL_FORMAT_RGBA8: u32 = 0;
/// A sound sample format. Float32 in the closed interval -1.0 to 1.0 is the
/// only format the interface carries.
pub const SAMPLE_FORMAT_FLOAT32: u32 = 0;

/// One runtime setting handed to an extension when it is opened.
#[repr(C)]
pub struct DiscExtensionParameter {
    /// NUL terminated UTF-8 parameter name.
    pub name: *const u8,
    /// [`PARAMETER_FLOAT`] or [`PARAMETER_INTEGER`].
    pub kind: u32,
    /// The value, interpreted according to `kind`.
    pub value: f64,
}

/// A float-valued parameter.
pub const PARAMETER_FLOAT: u32 = 0;
/// An integer-valued parameter.
pub const PARAMETER_INTEGER: u32 = 1;

/// One picture frame. `pixels` holds `width * height` RGBA8 pixels in
/// row-major order with no row padding, top row first.
#[repr(C)]
pub struct DiscExtensionFrame {
    pub width: u32,
    pub height: u32,
    /// [`PIXEL_FORMAT_RGBA8`].
    pub format: u32,
    /// Position of this frame in the stream, zero based.
    pub index: u64,
    /// Presentation time in nanoseconds.
    pub pts_nanos: i64,
    pub pixels: *const u8,
}

/// One block of sound. `samples` holds `frames * channels` float32 samples
/// interleaved by channel.
#[repr(C)]
pub struct DiscExtensionAudio {
    pub channels: u32,
    pub sample_rate: u32,
    /// [`SAMPLE_FORMAT_FLOAT32`].
    pub format: u32,
    pub frames: u64,
    /// Presentation time of the first sample in nanoseconds.
    pub pts_nanos: i64,
    pub samples: *const f32,
}

/// The table an extension exports. Every entry point is optional: a table
/// that leaves one out simply does not offer that capability, and the host
/// treats a missing entry point as a refusal rather than a crash.
#[repr(C)]
pub struct DiscExtensionAbi {
    /// Must equal [`ABI_VERSION`].
    pub abi_version: u32,
    /// The number of bytes this library filled in, so the host never reads
    /// past the end of a table written by a smaller revision.
    pub table_size: u32,
    /// [`crate::processing_extensions::ExtensionKind`] as a number.
    pub kind: u32,
    pub reserved: [u32; 5],
    /// Opens an instance with the given runtime settings and stores the
    /// instance pointer in `*instance`.
    pub open: Option<
        unsafe extern "C" fn(
            parameters: *const DiscExtensionParameter,
            count: u32,
            instance: *mut *mut std::ffi::c_void,
        ) -> i32,
    >,
    /// Transforms one picture frame in place.
    pub process_video:
        Option<unsafe extern "C" fn(*mut std::ffi::c_void, *const DiscExtensionFrame) -> i32>,
    /// Transforms one block of sound in place.
    pub process_audio:
        Option<unsafe extern "C" fn(*mut std::ffi::c_void, *const DiscExtensionAudio) -> i32>,
    /// Fills one picture frame produced by a frame source extension.
    pub produce_frame:
        Option<unsafe extern "C" fn(*mut std::ffi::c_void, *mut DiscExtensionFrame) -> i32>,
    /// Releases an instance opened by [`DiscExtensionAbi::open`].
    pub close: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
}

/// Reads one field of an extension table without reading past the size the
/// library reported for its own table.
///
/// # Safety
/// `base` points at the first byte of a live table of at least `size` bytes.
unsafe fn field<T: Copy>(base: *const u8, size: usize, offset: usize) -> Option<T> {
    if offset.checked_add(size_of::<T>())? > size {
        return None;
    }
    Some(std::ptr::read_unaligned(base.add(offset) as *const T))
}

/// A borrowed view of an exported extension table that refuses to read past
/// the end of the table the library filled in.
pub struct ExtensionTable {
    base: *const u8,
    size: usize,
    kind: u32,
}

impl ExtensionTable {
    /// # Safety
    /// `table` points at a live [`DiscExtensionAbi`] written by an extension.
    pub unsafe fn read(table: *const DiscExtensionAbi) -> Option<Self> {
        if table.is_null() {
            return None;
        }
        let base = table as *const u8;
        let full = size_of::<DiscExtensionAbi>();
        // SAFETY: `table` points at a live table, so its header is readable.
        if unsafe { field::<u32>(base, full, 0)? } != ABI_VERSION {
            return None;
        }
        // SAFETY: the header is readable as above.
        let reported = usize::try_from(unsafe { field::<u32>(base, full, 4)? }).ok()?;
        let size = reported.min(full);
        // SAFETY: the header is readable as above; a short table reports no kind.
        let kind = unsafe { field::<u32>(base, size, 8) }.unwrap_or(0);
        Some(Self { base, size, kind })
    }

    /// The size of the table this library filled in.
    pub fn table_size(&self) -> usize {
        self.size
    }

    /// The kind the extension declares, as a number.
    pub fn kind(&self) -> u32 {
        self.kind
    }

    pub fn open(
        &self,
        parameters: &[DiscExtensionParameter],
    ) -> Option<Result<*mut std::ffi::c_void, i32>> {
        let open = unsafe {
            field::<Option<unsafe extern "C" fn(*const DiscExtensionParameter, u32, *mut *mut std::ffi::c_void) -> i32>>(
                self.base,
                self.size,
                offset_of!(DiscExtensionAbi, open),
            )?
        }?;
        // SAFETY: `open` was read out of a live table and `parameters` outlives the call.
        let mut instance: *mut std::ffi::c_void = std::ptr::null_mut();
        let status = unsafe {
            open(
                parameters.as_ptr(),
                u32::try_from(parameters.len()).unwrap_or(u32::MAX),
                std::ptr::addr_of_mut!(instance),
            )
        };
        Some(if status == STATUS_OK {
            Ok(instance)
        } else {
            Err(status)
        })
    }

    /// # Safety
    /// `instance` is a pointer an [`ExtensionTable::open`] call produced.
    pub unsafe fn process_video(&self, instance: *mut std::ffi::c_void, frame: &DiscExtensionFrame) -> Option<i32> {
        let process = unsafe {
            field::<Option<unsafe extern "C" fn(*mut std::ffi::c_void, *const DiscExtensionFrame) -> i32>>(
                self.base,
                self.size,
                offset_of!(DiscExtensionAbi, process_video),
            )?
        }?;
        // SAFETY: the entry point and the instance follow the C ABI written here.
        Some(unsafe { process(instance, frame) })
    }

    /// # Safety
    /// `instance` is a pointer an [`ExtensionTable::open`] call produced.
    pub unsafe fn process_audio(&self, instance: *mut std::ffi::c_void, audio: &DiscExtensionAudio) -> Option<i32> {
        let process = unsafe {
            field::<Option<unsafe extern "C" fn(*mut std::ffi::c_void, *const DiscExtensionAudio) -> i32>>(
                self.base,
                self.size,
                offset_of!(DiscExtensionAbi, process_audio),
            )?
        }?;
        // SAFETY: the entry point and the instance follow the C ABI written here.
        Some(unsafe { process(instance, audio) })
    }

    /// # Safety
    /// `instance` is a pointer an [`ExtensionTable::open`] call produced.
    pub unsafe fn produce_frame(&self, instance: *mut std::ffi::c_void, frame: &mut DiscExtensionFrame) -> Option<i32> {
        let produce = unsafe {
            field::<Option<unsafe extern "C" fn(*mut std::ffi::c_void, *mut DiscExtensionFrame) -> i32>>(
                self.base,
                self.size,
                offset_of!(DiscExtensionAbi, produce_frame),
            )?
        }?;
        // SAFETY: the entry point and the instance follow the C ABI written here.
        Some(unsafe { produce(instance, frame) })
    }

    /// # Safety
    /// `instance` is a pointer an [`ExtensionTable::open`] call produced.
    pub unsafe fn close(&self, instance: *mut std::ffi::c_void) {
        if let Some(close) = unsafe {
            field::<Option<unsafe extern "C" fn(*mut std::ffi::c_void)>>(
                self.base,
                self.size,
                offset_of!(DiscExtensionAbi, close),
            )
        }
        .flatten()
        {
            // SAFETY: the entry point and the instance follow the C ABI written here.
            unsafe { close(instance) }
        }
    }
}

