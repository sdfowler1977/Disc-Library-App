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

use std::marker::PhantomData;
use std::sync::{Mutex, MutexGuard, OnceLock};

use disc_library::memory_budget::{
    apply_shared_config, shared_config, shared_reserved_host_bytes, BudgetConfig, Ceiling,
    ResourceMode,
};
use disc_library::pcx::{self, Compression, Decoded, Image, PixelFormat};

/// The width of the fixture picture.
const WIDTH: u32 = 64;
/// The height of the fixture picture.
const HEIGHT: u32 = 48;
/// The bytes the fixture picture's colour buffer holds.
const RGB_BYTES: u64 = (WIDTH * HEIGHT * 3) as u64;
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

/// A real PCX file without an alpha plane, written by the product's own encoder.
fn rgb_pcx_file() -> Vec<u8> {
    let pixels = (WIDTH * HEIGHT) as usize;
    let rgb = (0..pixels)
        .flat_map(|pixel| [(pixel % 251) as u8, (pixel / 251) as u8, 0x40])
        .collect();
    let image = Image::new(WIDTH, HEIGHT, rgb, None).expect("the RGB fixture picture is built");
    pcx::encode(&image, PixelFormat::Rgb24, Compression::Rle)
        .expect("the RGB fixture picture is encoded")
        .bytes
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
    let copy = decoded.try_clone().expect("the copy reserves its buffers");
    assert_eq!(
        copy.retained_bytes() as u64,
        RETAINED,
        "the copy holds the same buffers"
    );
    assert_eq!(
        copy.leased_bytes() as u64,
        RETAINED,
        "the copy holds a matching ledger reservation"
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
    assert_eq!(decoded.width(), WIDTH);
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

/// Decoded does not expose an infallible Clone implementation that could
/// bypass the active R16 memory ceiling; copying must go through try_clone.
#[test]
fn decoded_has_no_infallible_clone_bypass() {
    trait NotClone {
        fn implements_clone(&self) -> bool {
            false
        }
    }
    struct CloneProbe<T>(PhantomData<T>);
    impl<T> NotClone for CloneProbe<T> {}
    impl<T: Clone> CloneProbe<T> {
        fn implements_clone(&self) -> bool {
            true
        }
    }

    assert!(
        CloneProbe::<Image>(PhantomData).implements_clone(),
        "sanity check: standalone Image implements Clone"
    );
    assert!(
        !CloneProbe::<Decoded>(PhantomData).implements_clone(),
        "retained Decoded must not implement infallible Clone"
    );

    // Confirm try_clone respects Standard ceilings, allows Performance when
    // within ceiling, and lifts software caps in YOLO while recording bytes.
    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(ROOMY));
    let bytes = pcx_file();
    let base = shared_reserved_host_bytes();
    let decoded = pcx::decode(&bytes).expect("the picture reads back");

    let saved = budget(ResourceMode::Standard, Ceiling::Bytes(RETAINED));
    assert!(
        decoded.try_clone().is_err(),
        "try_clone refuses when Standard ceiling cannot hold a second copy"
    );
    assert_eq!(
        shared_reserved_host_bytes(),
        base + RETAINED,
        "refused copy leaves reservation unchanged"
    );

    let _ = budget(ResourceMode::Yolo, Ceiling::Bytes(TIGHT));
    let yolo_copy = decoded
        .try_clone()
        .expect("YOLO mode allows copying uncapped while accounting bytes");
    assert_eq!(
        shared_reserved_host_bytes(),
        base + RETAINED * 2,
        "YOLO copy still records its live buffers truthfully"
    );
    assert_eq!(yolo_copy.unreserved_resident_bytes(), 0);
    drop(yolo_copy);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

    let _ = apply_shared_config(saved);
    drop(decoded);
    assert_eq!(shared_reserved_host_bytes(), base);
}

/// In-place pixel edits operate on fixed-length slices and keep the live
/// reservation equal to the retained buffers.
#[test]
fn in_place_buffer_edits_stay_within_the_reservation() {
    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(ROOMY));
    let bytes = pcx_file();
    let base = shared_reserved_host_bytes();
    let mut decoded = pcx::decode(&bytes).expect("the picture reads back");

    decoded.rgb_mut()[0] = 0xAA;
    decoded.rgb_mut()[1] = 0xBB;
    decoded.rgb_mut()[2] = 0xCC;
    if let Some(alpha) = decoded.alpha_mut() {
        alpha[0] = 0x77;
    }

    assert_eq!(decoded.colour(0), [0xAA, 0xBB, 0xCC]);
    assert_eq!(decoded.alpha().expect("alpha plane present")[0], 0x77);
    assert_eq!(decoded.retained_bytes() as u64, RETAINED);
    assert_eq!(decoded.leased_bytes() as u64, RETAINED);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

    drop(decoded);
    assert_eq!(shared_reserved_host_bytes(), base);
}

/// Growing a retained picture by adding an alpha plane is checked against the
/// active R16 ceiling before mutating or allocating, and clearing releases it.
#[test]
fn growing_alpha_plane_is_checked_against_the_memory_budget() {
    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(ROOMY));
    let bytes = rgb_pcx_file();
    let base = shared_reserved_host_bytes();
    let pixels = (WIDTH * HEIGHT) as usize;
    let mut decoded = pcx::decode(&bytes).expect("the RGB picture reads back");
    assert_eq!(decoded.retained_bytes() as u64, RGB_BYTES);
    assert_eq!(decoded.leased_bytes() as u64, RGB_BYTES);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + RGB_BYTES);

    // Tighten the ceiling to the exact current RGB reservation so adding an
    // alpha plane must be refused without mutating the picture or ledger.
    let saved = budget(ResourceMode::Standard, Ceiling::Bytes(RGB_BYTES));
    let refused_ensure = decoded.ensure_alpha(255);
    assert!(
        refused_ensure.is_err(),
        "ensure_alpha must refuse growth past the R16 ceiling"
    );
    assert!(decoded.alpha().is_none());
    assert_eq!(decoded.retained_bytes() as u64, RGB_BYTES);
    assert_eq!(decoded.leased_bytes() as u64, RGB_BYTES);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + RGB_BYTES);

    let refused_set = decoded.set_alpha(Some(vec![128; pixels]));
    assert!(
        refused_set.is_err(),
        "set_alpha must refuse growth past the R16 ceiling"
    );
    assert!(decoded.alpha().is_none());
    assert_eq!(decoded.retained_bytes() as u64, RGB_BYTES);
    assert_eq!(decoded.leased_bytes() as u64, RGB_BYTES);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + RGB_BYTES);

    // Restore headroom: growth succeeds and expands the live reservation.
    let _ = apply_shared_config(saved);
    {
        let alpha = decoded
            .ensure_alpha(200)
            .expect("ensure_alpha expands the reservation when headroom allows");
        assert_eq!(alpha.len(), pixels);
        assert_eq!(alpha[0], 200);
        alpha[1] = 123;
    }
    assert_eq!(decoded.retained_bytes() as u64, RETAINED);
    assert_eq!(decoded.leased_bytes() as u64, RETAINED);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);
    assert_eq!(decoded.alpha().unwrap()[1], 123);

    // Removing the alpha plane shrinks the reservation immediately.
    decoded.clear_alpha();
    assert!(decoded.alpha().is_none());
    assert_eq!(decoded.retained_bytes() as u64, RGB_BYTES);
    assert_eq!(decoded.leased_bytes() as u64, RGB_BYTES);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + RGB_BYTES);

    // In YOLO mode growth stays uncapped while still recording live bytes.
    let saved_yolo = budget(ResourceMode::Yolo, Ceiling::Bytes(TIGHT));
    decoded
        .ensure_alpha(99)
        .expect("YOLO mode allows uncapped alpha plane growth");
    assert_eq!(decoded.retained_bytes() as u64, RETAINED);
    assert_eq!(decoded.leased_bytes() as u64, RETAINED);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);
    let _ = apply_shared_config(saved_yolo);

    drop(decoded);
    assert_eq!(shared_reserved_host_bytes(), base);
}

/// Replacing a retained picture's image rechecks growth against the budget and
/// releases excess reservation when shrinking.
#[test]
fn replacing_retained_image_updates_the_reservation() {
    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(ROOMY));
    let bytes = pcx_file();
    let base = shared_reserved_host_bytes();
    let mut decoded = pcx::decode(&bytes).expect("the picture reads back");

    let larger_width = WIDTH * 2;
    let larger_pixels = (larger_width * HEIGHT) as usize;
    let larger_bytes = (larger_pixels * 4) as u64;
    let larger = Image::new(
        larger_width,
        HEIGHT,
        vec![42u8; larger_pixels * 3],
        Some(vec![255u8; larger_pixels]),
    )
    .expect("larger image builds");

    // Refuse growth when ceiling only fits the original picture.
    let saved = budget(ResourceMode::Standard, Ceiling::Bytes(RETAINED));
    let refused = decoded.replace_image(larger.clone());
    assert!(
        refused.is_err(),
        "replace_image must refuse growing past the R16 ceiling"
    );
    assert_eq!(decoded.width(), WIDTH);
    assert_eq!(decoded.retained_bytes() as u64, RETAINED);
    assert_eq!(decoded.leased_bytes() as u64, RETAINED);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

    // Allow growth when headroom is available.
    let _ = apply_shared_config(saved);
    decoded
        .replace_image(larger)
        .expect("replace_image expands reservation when headroom fits");
    assert_eq!(decoded.width(), larger_width);
    assert_eq!(decoded.retained_bytes() as u64, larger_bytes);
    assert_eq!(decoded.leased_bytes() as u64, larger_bytes);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + larger_bytes);

    // Replacing with a smaller picture immediately shrinks the reservation.
    let smaller_bytes = (16 * 16 * 3) as u64;
    let smaller = Image::new(16, 16, vec![7u8; smaller_bytes as usize], None)
        .expect("smaller image builds");
    decoded
        .replace_image(smaller)
        .expect("replace_image shrinks reservation");
    assert_eq!(decoded.width(), 16);
    assert_eq!(decoded.height(), 16);
    assert_eq!(decoded.retained_bytes() as u64, smaller_bytes);
    assert_eq!(decoded.leased_bytes() as u64, smaller_bytes);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + smaller_bytes);

    drop(decoded);
    assert_eq!(shared_reserved_host_bytes(), base);
}

/// Public construction of Decoded reserves buffers against the shared ledger
/// and refuses over-budget or malformed images without leaking reservations.
#[test]
fn public_constructor_reserves_buffers_and_respects_ceiling() {
    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(TIGHT));
    let base = shared_reserved_host_bytes();
    let pixels = (WIDTH * HEIGHT) as usize;
    let image = Image::new(
        WIDTH,
        HEIGHT,
        vec![10u8; pixels * 3],
        Some(vec![255u8; pixels]),
    )
    .expect("fixture image builds");

    // Over-budget construction is refused cleanly.
    let refused = Decoded::new(image.clone(), PixelFormat::Rgba32, Compression::Rle);
    assert!(refused.is_err(), "Decoded::new refuses when over budget");
    assert_eq!(
        shared_reserved_host_bytes(),
        base,
        "refused construction leaves no reservation behind"
    );

    // Roomy budget allows construction and holds a matching reservation.
    let _ = budget(ResourceMode::Standard, Ceiling::Bytes(ROOMY));
    let decoded = Decoded::new(image, PixelFormat::Rgba32, Compression::Rle)
        .expect("Decoded::new succeeds within budget");
    assert_eq!(decoded.width(), WIDTH);
    assert_eq!(decoded.height(), HEIGHT);
    assert_eq!(decoded.format, PixelFormat::Rgba32);
    assert_eq!(decoded.compression, Compression::Rle);
    assert_eq!(decoded.retained_bytes() as u64, RETAINED);
    assert_eq!(decoded.leased_bytes() as u64, RETAINED);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

    // Malformed buffer dimensions are rejected without leaking a reservation.
    let malformed = Image {
        width: 4,
        height: 4,
        rgb: vec![0u8; 3],
        alpha: None,
    };
    assert!(Decoded::new(malformed, PixelFormat::Rgb24, Compression::None).is_err());
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

    drop(decoded);
    assert_eq!(shared_reserved_host_bytes(), base);
}
