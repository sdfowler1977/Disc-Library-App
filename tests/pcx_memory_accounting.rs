//! The memory accounting of a decoded PCX picture.
//!
//! A decoded picture keeps its colour and alpha buffers inside the shared R16
//! memory ledger for as long as it is alive, so a retained preview or
//! sequence picture is never held outside the budget. A copy of a picture
//! carries its own reservation rather than leaning on the original's, and a
//! picture that cannot be reserved is refused without leaving a reservation
//! behind. The fixtures are real PCX files written by the product's own
//! encoder.

#![allow(dead_code)]

use std::sync::{Mutex, MutexGuard, OnceLock};

use disc_library::memory_budget::{
    apply_shared_config, shared_config, shared_reserved_host_bytes, BudgetConfig, Ceiling,
    ResourceMode,
};
use disc_library::pcx::{self, Compression, Image, PixelFormat};

/// The width of the fixture picture.
const WIDTH: u32 = 64;
/// The height of the fixture picture.
const HEIGHT: u32 = 48;
/// The bytes the fixture picture's colour and alpha buffers hold.
const RETAINED: u64 = (WIDTH * HEIGHT * 4) as u64;
/// A ceiling that leaves the ledger room for the fixture picture.
const ROOMY: u64 = 512 * 1024 * 1024;
/// A ceiling that leaves the ledger no room at all.
const TIGHT: u64 = 1;

/// The ledger belongs to the whole process, so the checks that read it take
/// turns one after another.
fn ledger() -> MutexGuard<'static, ()> {
    static LEDGER: OnceLock<Mutex<()>> = OnceLock::new();
    LEDGER
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Put the shared budget into the named mode under the named ceiling and
/// answer with the configuration that was in force.
fn budget(mode: ResourceMode, ceiling: Ceiling) -> BudgetConfig {
    let previous = shared_config();
    apply_shared_config(BudgetConfig {
        mode,
        ceiling,
        reserve: None,
    });
    previous
}

/// The shared budget, put back the way it was when the guard drops.
struct Budget {
    _turn: MutexGuard<'static, ()>,
    previous: BudgetConfig,
}

impl Budget {
    /// Put the shared budget into the named mode under the named ceiling.
    fn set(mode: ResourceMode, ceiling: Ceiling) -> Self {
        let turn = ledger();
        let previous = budget(mode, ceiling);
        Budget {
            _turn: turn,
            previous,
        }
    }
}

impl Drop for Budget {
    fn drop(&mut self) {
        let _ = apply_shared_config(self.previous);
    }
}

/// A real PCX file with an alpha plane, written by the product's own encoder.
fn pcx_file() -> Vec<u8> {
    let pixels = (WIDTH * HEIGHT) as usize;
    let rgb = (0..pixels)
        .flat_map(|pixel| [(pixel % 251) as u8, (pixel / 251) as u8, 0x40])
        .collect();
    let alpha = (0..pixels).map(|pixel| (pixel % 256) as u8).collect();
    let image = Image::new(WIDTH, HEIGHT, rgb, Some(alpha)).expect("the fixture picture is built");
    pcx::encode(&image, PixelFormat::Rgba32, Compression::Rle)
        .expect("the fixture picture is encoded")
        .bytes
}

/// A retained picture keeps its buffers reserved until the picture is dropped.
#[test]
fn a_retained_picture_keeps_its_reservation() {
    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(ROOMY));
    let bytes = pcx_file();
    let base = shared_reserved_host_bytes();
    let decoded = pcx::decode(&bytes).expect("the picture reads back");
    assert_eq!(
        decoded.retained_bytes() as u64,
        RETAINED,
        "the picture holds a colour plane and an alpha plane"
    );
    assert_eq!(
        decoded.unreserved_resident_bytes(),
        0,
        "the picture's buffers are already reserved"
    );
    assert_eq!(
        shared_reserved_host_bytes(),
        base + RETAINED,
        "the retained buffers are reserved while the picture is alive"
    );
    drop(decoded);
    assert_eq!(
        shared_reserved_host_bytes(),
        base,
        "the reservation is released with the picture"
    );
}

/// Replacing a retained picture releases the reservation the old one held.
#[test]
fn a_replaced_picture_releases_its_reservation() {
    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(ROOMY));
    let bytes = pcx_file();
    let base = shared_reserved_host_bytes();
    let mut decoded = pcx::decode(&bytes).expect("the picture reads back");
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);
    decoded = pcx::decode(&bytes).expect("the picture reads back again");
    assert_eq!(
        shared_reserved_host_bytes(),
        base + RETAINED,
        "the replacement holds one picture's reservation, not two"
    );
    drop(decoded);
    assert_eq!(shared_reserved_host_bytes(), base);
}

/// A copy of a picture carries a reservation of its own.
#[test]
fn a_copied_picture_carries_its_own_reservation() {
    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(ROOMY));
    let bytes = pcx_file();
    let base = shared_reserved_host_bytes();
    let decoded = pcx::decode(&bytes).expect("the picture reads back");
    let copy = decoded.clone();
    assert_eq!(
        copy.retained_bytes() as u64,
        RETAINED,
        "the copy holds the same buffers"
    );
    assert_eq!(
        copy.unreserved_resident_bytes(),
        0,
        "the copy's buffers are reserved in their own right"
    );
    assert_eq!(
        shared_reserved_host_bytes(),
        base + RETAINED * 2,
        "the copy is reserved beside the picture it came from"
    );
    drop(copy);
    assert_eq!(
        shared_reserved_host_bytes(),
        base + RETAINED,
        "the copy's reservation goes with the copy"
    );
    drop(decoded);
    assert_eq!(shared_reserved_host_bytes(), base);
}

/// A copy that is reserved before it is written is refused rather than
/// quietly exceeding the ceiling.
#[test]
fn a_copy_over_the_budget_is_refused() {
    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(ROOMY));
    let bytes = pcx_file();
    let base = shared_reserved_host_bytes();
    let decoded = pcx::decode(&bytes).expect("the picture reads back");
    // The picture already holds one reservation; a copy needs a second one,
    // and the ledger only has room for the first.
    let previous = budget(ResourceMode::Standard, Ceiling::Bytes(RETAINED));
    let refused = decoded.try_clone();
    let _ = apply_shared_config(previous);
    assert!(refused.is_err(), "the copy is refused: {refused:?}");
    assert_eq!(
        shared_reserved_host_bytes(),
        base + RETAINED,
        "the refused copy left no reservation behind"
    );
    drop(decoded);
    assert_eq!(shared_reserved_host_bytes(), base);
}

/// A picture that does not fit the budget is refused, and the refusal stays
/// with that picture alone.
#[test]
fn a_picture_over_the_budget_is_refused_and_stays_scoped() {
    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(TIGHT));
    let bytes = pcx_file();
    let base = shared_reserved_host_bytes();
    let refused = pcx::decode(&bytes);
    assert!(refused.is_err(), "the picture is refused: {refused:?}");
    let message = refused.err().unwrap_or_default();
    assert!(
        message.contains("exceeding the available memory budget"),
        "the refusal names the budget: {message}"
    );
    assert_eq!(
        shared_reserved_host_bytes(),
        base,
        "the refused picture left no reservation behind"
    );
    // The refusal is scoped to that picture: the ledger still works, and a
    // picture that fits is read back without trouble.
    let previous = budget(ResourceMode::Standard, Ceiling::Bytes(ROOMY));
    let decoded = pcx::decode(&bytes).expect("the picture reads back");
    assert_eq!(decoded.image.width, WIDTH);
    drop(decoded);
    let _ = apply_shared_config(previous);
    assert_eq!(shared_reserved_host_bytes(), base);
}

/// The YOLO mode the user selects keeps the picture uncapped.
#[test]
fn the_yolo_mode_keeps_the_picture_uncapped() {
    let _budget = Budget::set(ResourceMode::Yolo, Ceiling::Bytes(TIGHT));
    let bytes = pcx_file();
    let base = shared_reserved_host_bytes();
    let decoded = pcx::decode(&bytes).expect("the picture reads back");
    assert_eq!(
        shared_reserved_host_bytes(),
        base + RETAINED,
        "the picture is still reserved truthfully in the uncapped mode"
    );
    drop(decoded);
    assert_eq!(shared_reserved_host_bytes(), base);
}

/// The Performance mode the user selects keeps the picture reserved.
#[test]
fn the_performance_mode_keeps_the_picture_reserved() {
    let _budget = Budget::set(ResourceMode::Performance, Ceiling::Bytes(ROOMY));
    let bytes = pcx_file();
    let base = shared_reserved_host_bytes();
    let decoded = pcx::decode(&bytes).expect("the picture reads back");
    assert_eq!(
        shared_reserved_host_bytes(),
        base + RETAINED,
        "the picture is reserved in the performance mode"
    );
    drop(decoded);
    assert_eq!(shared_reserved_host_bytes(), base);
}

/// The preview path hands the reservation over to the preview frame and lets
/// the decoded picture go.
#[test]
fn the_preview_frame_takes_over_the_reservation() {
    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(ROOMY));
    let bytes = pcx_file();
    let base = shared_reserved_host_bytes();
    let frame = disc_library::preview_stills::decode_pcx_bytes(&bytes, 0)
        .expect("the preview reads the picture back");
    assert_eq!(frame.width, WIDTH);
    assert_eq!(frame.height, HEIGHT);
    assert_eq!(
        frame.unreserved_resident_bytes(),
        0,
        "the preview frame's buffers are reserved"
    );
    assert_eq!(
        shared_reserved_host_bytes(),
        base + frame.retained_bytes() as u64,
        "the preview frame holds the reservation the picture let go of"
    );
    drop(frame);
    assert_eq!(
        shared_reserved_host_bytes(),
        base,
        "the preview frame's reservation goes with the frame"
    );
}
