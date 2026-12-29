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
use disc_library::pcx::{self, Compression, Decoded, Image, ImageView, PixelFormat};

/// The width of the fixture picture.
const WIDTH: u32 = 64;
/// The height of the fixture picture.
const HEIGHT: u32 = 48;
/// The bytes the fixture picture's colour buffer holds.
const RGB_BYTES: u64 = (WIDTH * HEIGHT * 3) as u64;
/// The bytes the fixture picture's alpha buffer holds.
const ALPHA_BYTES: u64 = (WIDTH * HEIGHT) as u64;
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

/// Decoded and its read-only image view do not expose an infallible Clone
/// implementation that could bypass the active R16 memory ceiling; copying
/// must go through try_clone.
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
    assert!(
        !CloneProbe::<ImageView<'static>>(PhantomData).implements_clone(),
        "Decoded::image() view must not implement infallible Clone"
    );

    // Confirm Decoded::image() returns ImageView<'_> (not &Image), keeps the
    // reservation untouched on read-only access, and forces copies through
    // try_clone under Standard, Performance, and YOLO modes.
    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(ROOMY));
    let bytes = pcx_file();
    let base = shared_reserved_host_bytes();
    let decoded = pcx::decode(&bytes).expect("the picture reads back");
    let view: ImageView<'_> = decoded.image();
    assert_eq!(view.width, WIDTH);
    assert_eq!(view.height, HEIGHT);
    assert_eq!(view.retained_bytes() as u64, RETAINED);
    assert_eq!(view.colour(0), decoded.colour(0));
    assert_eq!(view.rgb.len() as u64, RGB_BYTES);
    assert_eq!(view.alpha.expect("alpha plane present").len() as u64, ALPHA_BYTES);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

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

    // Refuse growth when ceiling only fits the original picture or only the
    // net new size without covering simultaneous peak (RETAINED + larger_bytes).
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

    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(RETAINED + larger_bytes - 1),
    );
    let refused_peak = decoded.replace_image(larger.clone());
    assert!(
        refused_peak.is_err(),
        "replace_image must refuse when simultaneous peak exceeds ceiling"
    );
    assert_eq!(decoded.width(), WIDTH);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

    // Allow growth when ceiling covers the exact simultaneous peak.
    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(RETAINED + larger_bytes),
    );
    decoded
        .replace_image(larger)
        .expect("replace_image expands reservation when simultaneous peak fits");
    assert_eq!(decoded.width(), larger_width);
    assert_eq!(decoded.retained_bytes() as u64, larger_bytes);
    assert_eq!(decoded.leased_bytes() as u64, larger_bytes);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + larger_bytes);

    // Replacing with a smaller picture also requires peak headroom for both
    // the old and incoming pictures before shrinking the reservation.
    let smaller_bytes = (16 * 16 * 3) as u64;
    let smaller = Image::new(16, 16, vec![7u8; smaller_bytes as usize], None)
        .expect("smaller image builds");
    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(larger_bytes + smaller_bytes - 1),
    );
    let refused_shrink_peak = decoded.replace_image(smaller.clone());
    assert!(
        refused_shrink_peak.is_err(),
        "shrinking replace_image must still require simultaneous peak headroom"
    );
    assert_eq!(decoded.width(), larger_width);
    assert_eq!(shared_reserved_host_bytes(), base + larger_bytes);

    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(larger_bytes + smaller_bytes),
    );
    decoded
        .replace_image(smaller)
        .expect("replace_image succeeds at exact simultaneous peak and shrinks reservation");
    let _ = apply_shared_config(saved);
    assert_eq!(decoded.width(), 16);
    assert_eq!(decoded.height(), 16);
    assert_eq!(decoded.retained_bytes() as u64, smaller_bytes);
    assert_eq!(decoded.leased_bytes() as u64, smaller_bytes);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + smaller_bytes);

    drop(decoded);
    assert_eq!(shared_reserved_host_bytes(), base);
}

/// Public buffer replacements (`replace_image`, `set_rgb`, and `set_alpha`)
/// account for simultaneous peak memory while both old and incoming buffers
/// are live, refusing off-by-one ceilings and succeeding at the exact peak
/// (and uncapped in YOLO mode).
#[test]
fn public_buffer_replacements_account_for_simultaneous_peak_memory() {
    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(ROOMY));
    let bytes = pcx_file();
    let base = shared_reserved_host_bytes();
    let pixels = (WIDTH * HEIGHT) as usize;
    let mut decoded = pcx::decode(&bytes).expect("the picture reads back");
    let original_colour0 = decoded.colour(0);
    let original_alpha0 = decoded.alpha().expect("alpha plane present")[0];

    // 1. Same-size replace_image requires 2 * RETAINED at peak.
    let same_size = Image::new(
        WIDTH,
        HEIGHT,
        vec![0x33u8; pixels * 3],
        Some(vec![0x44u8; pixels]),
    )
    .expect("same-size image builds");
    let _ = budget(ResourceMode::Standard, Ceiling::Bytes(RETAINED * 2 - 1));
    let err = decoded
        .replace_image(same_size.clone())
        .expect_err("same-size replace_image must refuse below 2 * RETAINED peak");
    assert!(
        err.contains("exceeding the available memory budget"),
        "refusal names memory budget: {err}"
    );
    assert_eq!(decoded.colour(0), original_colour0);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

    let _ = budget(ResourceMode::Standard, Ceiling::Bytes(RETAINED * 2));
    decoded
        .replace_image(same_size)
        .expect("same-size replace_image succeeds at exact 2 * RETAINED peak");
    assert_eq!(decoded.colour(0), [0x33, 0x33, 0x33]);
    assert_eq!(decoded.alpha().expect("alpha plane")[0], 0x44);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

    // 2. set_rgb requires RETAINED + RGB_BYTES at peak (old RGB + alpha + new RGB).
    let replacement_rgb = vec![0x55u8; pixels * 3];
    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(RETAINED + RGB_BYTES - 1),
    );
    let err = decoded
        .set_rgb(replacement_rgb.clone())
        .expect_err("set_rgb must refuse when ceiling is below RETAINED + RGB_BYTES");
    assert!(
        err.contains("exceeding the available memory budget"),
        "refusal names memory budget: {err}"
    );
    assert_eq!(decoded.colour(0), [0x33, 0x33, 0x33]);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

    let _ = budget(ResourceMode::Standard, Ceiling::Bytes(RETAINED + RGB_BYTES));
    decoded
        .set_rgb(replacement_rgb)
        .expect("set_rgb succeeds at exact RETAINED + RGB_BYTES peak");
    assert_eq!(decoded.colour(0), [0x55, 0x55, 0x55]);
    assert_eq!(decoded.retained_bytes() as u64, RETAINED);
    assert_eq!(decoded.leased_bytes() as u64, RETAINED);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

    // 3. set_alpha(Some(...)) when an alpha plane already exists requires
    //    RETAINED + ALPHA_BYTES at peak (RGB + old alpha + new alpha).
    let replacement_alpha = vec![0x66u8; pixels];
    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(RETAINED + ALPHA_BYTES - 1),
    );
    let err = decoded
        .set_alpha(Some(replacement_alpha.clone()))
        .expect_err("replacing set_alpha must refuse below RETAINED + ALPHA_BYTES peak");
    assert!(
        err.contains("exceeding the available memory budget"),
        "refusal names memory budget: {err}"
    );
    assert_eq!(decoded.alpha().expect("alpha plane")[0], 0x44);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(RETAINED + ALPHA_BYTES),
    );
    decoded
        .set_alpha(Some(replacement_alpha))
        .expect("replacing set_alpha succeeds at exact RETAINED + ALPHA_BYTES peak");
    assert_eq!(decoded.alpha().expect("alpha plane")[0], 0x66);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

    // 4. Removing the alpha plane needs zero extra headroom and shrinks immediately.
    let _ = budget(ResourceMode::Standard, Ceiling::Bytes(RETAINED));
    decoded
        .set_alpha(None)
        .expect("removing alpha needs no additional headroom");
    assert!(decoded.alpha().is_none());
    assert_eq!(decoded.retained_bytes() as u64, RGB_BYTES);
    assert_eq!(decoded.leased_bytes() as u64, RGB_BYTES);
    assert_eq!(shared_reserved_host_bytes(), base + RGB_BYTES);

    // 4b. set_rgb on an RGB-only picture requires 2 * RGB_BYTES at peak.
    let _ = budget(ResourceMode::Standard, Ceiling::Bytes(RGB_BYTES * 2 - 1));
    assert!(
        decoded.set_rgb(vec![0x5Au8; pixels * 3]).is_err(),
        "set_rgb on RGB picture must refuse below 2 * RGB_BYTES peak"
    );
    assert_eq!(decoded.colour(0), [0x55, 0x55, 0x55]);
    assert_eq!(shared_reserved_host_bytes(), base + RGB_BYTES);

    let _ = budget(ResourceMode::Standard, Ceiling::Bytes(RGB_BYTES * 2));
    decoded
        .set_rgb(vec![0x5Au8; pixels * 3])
        .expect("set_rgb on RGB picture succeeds at exact 2 * RGB_BYTES peak");
    assert_eq!(decoded.colour(0), [0x5A, 0x5A, 0x5A]);
    assert_eq!(shared_reserved_host_bytes(), base + RGB_BYTES);

    // 5. Re-adding alpha on an RGB picture requires RGB_BYTES + ALPHA_BYTES.
    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(RGB_BYTES + ALPHA_BYTES - 1),
    );
    assert!(decoded.set_alpha(Some(vec![original_alpha0; pixels])).is_err());
    assert!(decoded.alpha().is_none());
    assert_eq!(shared_reserved_host_bytes(), base + RGB_BYTES);

    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(RGB_BYTES + ALPHA_BYTES),
    );
    decoded
        .set_alpha(Some(vec![original_alpha0; pixels]))
        .expect("adding alpha succeeds at exact RGB_BYTES + ALPHA_BYTES ceiling");
    assert_eq!(decoded.alpha().expect("alpha plane")[0], original_alpha0);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

    // 6. Wrong-length buffers are refused without mutating or leaking leases.
    assert!(decoded.set_rgb(vec![0u8; 3]).is_err());
    assert!(decoded.set_alpha(Some(vec![0u8; 1])).is_err());
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

    // 7. YOLO mode lifts software caps for all three mutators while keeping
    //    the live reservation truthful.
    let _ = budget(ResourceMode::Yolo, Ceiling::Bytes(TIGHT));
    decoded
        .set_rgb(vec![0x77u8; pixels * 3])
        .expect("YOLO allows set_rgb uncapped");
    decoded
        .set_alpha(Some(vec![0x88u8; pixels]))
        .expect("YOLO allows set_alpha uncapped");
    let yolo_img = Image::new(
        WIDTH,
        HEIGHT,
        vec![0x99u8; pixels * 3],
        Some(vec![0xAAu8; pixels]),
    )
    .expect("YOLO image builds");
    decoded
        .replace_image(yolo_img)
        .expect("YOLO allows replace_image uncapped");
    assert_eq!(decoded.colour(0), [0x99, 0x99, 0x99]);
    assert_eq!(decoded.alpha().expect("alpha plane")[0], 0xAA);
    assert_eq!(shared_reserved_host_bytes(), base + RETAINED);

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

/// Remove a temporary test file when dropped.
struct TempFile(std::path::PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Build a real on-disk large PCX file whose encoded byte length exceeds its
/// decoded working buffer size, written by the product's own encoder.
fn write_large_pcx_file(label: &str) -> (TempFile, u64, u64, u64) {
    const LARGE_W: u32 = 1024;
    const LARGE_H: u32 = 512;
    let pixels = (LARGE_W * LARGE_H) as usize;
    let mut rgb = Vec::with_capacity(pixels * 3);
    let mut alpha = Vec::with_capacity(pixels);
    // Alternating bytes >= 0xC0 force 2-byte PCX RLE packets per sample so the
    // valid product-encoded file is ~4 MiB (> ~2 MiB decoded working buffers).
    for pixel in 0..pixels {
        let lo = if pixel % 2 == 0 { 0xC0u8 } else { 0xC1u8 };
        rgb.extend_from_slice(&[lo, lo ^ 0x03, lo ^ 0x05]);
        alpha.push(lo ^ 0x07);
    }
    let image = Image::new(LARGE_W, LARGE_H, rgb, Some(alpha)).expect("large fixture builds");
    let encoded =
        pcx::encode(&image, PixelFormat::Rgba32, Compression::Rle).expect("large fixture encodes");
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock is after epoch")
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "disc-library-pcx-accounting-{label}-{}-{stamp}.pcx",
        std::process::id()
    ));
    std::fs::write(&path, &encoded.bytes).expect("large fixture writes to disk");

    let file_len = encoded.bytes.len() as u64;
    let scanline = (LARGE_W as u64).next_multiple_of(2) * 4;
    let retained = (pixels * 4) as u64;
    let working = scanline + retained;
    assert!(
        file_len > working,
        "fixture encoded file ({file_len}) must exceed decoded working size ({working})"
    );
    (TempFile(path), file_len, working, retained)
}

/// `pcx::decode_file` charges the encoded PCX file buffer to the active R16
/// budget before reading from disk and keeps it leased while decoding.
#[test]
fn decode_file_charges_encoded_file_before_reading_and_across_decode() {
    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(ROOMY));
    let (file, file_len, working, retained) = write_large_pcx_file("budget-file");
    let base = shared_reserved_host_bytes();

    // 1. Ceiling exceeds decoded working size alone, but is smaller than the
    //    encoded file: refusal must happen before reading/decoding the file.
    let below_file = working + 512 * 1024;
    assert!(below_file < file_len);
    let _ = budget(ResourceMode::Standard, Ceiling::Bytes(below_file));
    let err = pcx::decode_file(&file.0)
        .expect_err("large encoded PCX file must be refused before read when ceiling < file_len");
    assert!(
        err.contains("exceeding the available memory budget"),
        "refusal must name the memory budget: {err}"
    );
    assert!(
        err.contains(&file_len.to_string()),
        "refusal must charge the encoded file size ({file_len}): {err}"
    );
    assert_eq!(
        shared_reserved_host_bytes(),
        base,
        "refused file read must leave no reservation behind"
    );

    // 2. Ceiling exceeds both file_len alone and working alone, but is smaller
    //    than file_len + working: file lease must remain active during decode.
    let headroom_after_file = 512 * 1024;
    let below_peak = file_len + headroom_after_file;
    assert!(below_peak < file_len + working);
    let _ = budget(ResourceMode::Standard, Ceiling::Bytes(below_peak));
    let err = pcx::decode_file(&file.0).expect_err(
        "decode must fail when encoded file + decoded working buffers exceed ceiling",
    );
    assert!(
        err.contains("exceeding the available memory budget"),
        "refusal must name the memory budget: {err}"
    );
    assert!(
        err.contains(&working.to_string()) && err.contains(&headroom_after_file.to_string()),
        "decode refusal must reflect remaining headroom after file lease: {err}"
    );
    assert_eq!(
        shared_reserved_host_bytes(),
        base,
        "refused decode must release the file lease cleanly"
    );

    // 3. Ceiling covering exact peak (file_len + working) succeeds, releases
    //    the encoded file lease on return, and retains only the decoded image.
    let _ = budget(ResourceMode::Standard, Ceiling::Bytes(file_len + working));
    let decoded = pcx::decode_file(&file.0).expect("decode succeeds when peak fits ceiling");
    assert_eq!(decoded.width(), 1024);
    assert_eq!(decoded.height(), 512);
    assert_eq!(decoded.retained_bytes() as u64, retained);
    assert_eq!(decoded.leased_bytes() as u64, retained);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(
        shared_reserved_host_bytes(),
        base + retained,
        "encoded file lease must be released once decode returns"
    );
    assert_eq!(decoded.colour(0), [0xC0, 0xC3, 0xC5]);
    assert_eq!(decoded.alpha().expect("alpha plane")[0], 0xC7);
    drop(decoded);
    assert_eq!(shared_reserved_host_bytes(), base);

    // 4. YOLO mode lifts the finite ceiling while still accounting retained bytes.
    let _ = budget(ResourceMode::Yolo, Ceiling::Bytes(below_file));
    let yolo_decoded = pcx::decode_file(&file.0).expect("YOLO mode decodes large file uncapped");
    assert_eq!(shared_reserved_host_bytes(), base + retained);
    drop(yolo_decoded);
    assert_eq!(shared_reserved_host_bytes(), base);
}

/// `pcx::decode_file_with_resident` accounts for unreserved caller bytes
/// alongside both the leased encoded file buffer and decoded working buffers.
#[test]
fn decode_file_with_resident_accounts_for_caller_bytes_alongside_file() {
    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(ROOMY));
    let (file, file_len, working, retained) = write_large_pcx_file("budget-resident");
    let base = shared_reserved_host_bytes();

    // Exact peak for file + working fits with resident=0, but must refuse resident=1.
    let _ = budget(ResourceMode::Standard, Ceiling::Bytes(file_len + working));
    let refused = pcx::decode_file_with_resident(&file.0, 1);
    assert!(
        refused.is_err(),
        "caller resident byte must tip exact peak over the ceiling"
    );
    assert_eq!(shared_reserved_host_bytes(), base);

    // One more byte of ceiling admits file + working + resident.
    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(file_len + working + 1),
    );
    let decoded = pcx::decode_file_with_resident(&file.0, 1)
        .expect("decode succeeds once ceiling includes caller resident byte");
    assert_eq!(shared_reserved_host_bytes(), base + retained);
    drop(decoded);
    assert_eq!(shared_reserved_host_bytes(), base);
}

/// Allocate and touch `capacity` bytes, then truncate to `len` filled with
/// `fill` so the returned `Vec<u8>` retains its full backing heap allocation.
fn over_capacity_vec(len: usize, capacity: usize, fill: u8) -> Vec<u8> {
    assert!(capacity >= len);
    let mut buf = vec![fill; capacity];
    buf.truncate(len);
    assert_eq!(buf.len(), len);
    assert!(
        buf.capacity() >= capacity,
        "truncated Vec must retain at least {capacity} bytes of capacity"
    );
    buf
}

/// Spare `Vec` capacity in `Decoded::new`, `Decoded::new_with_resident`,
/// `replace_image`, `set_rgb`, and `set_alpha` is accounted for in the active
/// R16 memory ledger so an oversized backing allocation truncated to a small
/// pixel count cannot bypass the memory ceiling.
#[test]
fn vec_capacity_is_accounted_in_constructor_and_replacement_apis() {
    const CEILING_4_MIB: u64 = 4 * 1024 * 1024;
    const HUGE_CAP: usize = 64 * 1024 * 1024;
    const SMALL_CAP: usize = 2 * 1024 * 1024;

    let _budget = Budget::set(ResourceMode::Standard, Ceiling::Bytes(CEILING_4_MIB));
    let base = shared_reserved_host_bytes();

    // 1. Direct audit reproduction: 64 MiB allocated and touched RGB Vec
    //    truncated to 3 bytes (1x1 image) must be refused under a 4 MiB
    //    Standard ceiling by Decoded::new and Decoded::new_with_resident.
    let huge_rgb = over_capacity_vec(3, HUGE_CAP, 0xAA);
    let huge_rgb_cap = huge_rgb.capacity() as u64;
    let huge_rgb_image = Image::new(1, 1, huge_rgb, None).expect("1x1 RGB image builds");
    assert_eq!(huge_rgb_image.retained_bytes() as u64, huge_rgb_cap);
    let err = Decoded::new(huge_rgb_image, PixelFormat::Rgb24, Compression::None)
        .expect_err("Decoded::new must refuse excess RGB Vec capacity above ceiling");
    assert!(
        err.contains("exceeding the available memory budget"),
        "refusal must name memory budget: {err}"
    );
    assert_eq!(
        shared_reserved_host_bytes(),
        base,
        "refused Decoded::new must leave no reservation behind"
    );

    // Excess capacity in the alpha plane must also be refused by constructor.
    let huge_alpha = over_capacity_vec(1, HUGE_CAP, 0xCC);
    let huge_alpha_cap = huge_alpha.capacity() as u64;
    let huge_alpha_image =
        Image::new(1, 1, vec![1, 2, 3], Some(huge_alpha)).expect("1x1 RGBA image builds");
    assert_eq!(
        huge_alpha_image.retained_bytes() as u64,
        3 + huge_alpha_cap
    );
    let err = Decoded::new_with_resident(
        huge_alpha_image,
        PixelFormat::Rgba32,
        Compression::None,
        0,
    )
    .expect_err("Decoded::new_with_resident must refuse excess alpha Vec capacity above ceiling");
    assert!(
        err.contains("exceeding the available memory budget"),
        "refusal must name memory budget: {err}"
    );
    assert_eq!(shared_reserved_host_bytes(), base);

    // Scoped-failure check: a normal 1x1 picture still constructs cleanly
    // under the same 4 MiB Standard ceiling right after the refusals.
    let mut decoded = Decoded::new(
        Image::new(1, 1, vec![0x11, 0x22, 0x33], Some(vec![0xFF])).expect("1x1 image builds"),
        PixelFormat::Rgba32,
        Compression::None,
    )
    .expect("normal 1x1 image succeeds under 4 MiB ceiling");
    assert_eq!(decoded.retained_bytes(), 4);
    assert_eq!(decoded.leased_bytes(), 4);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + 4);

    // 2. replace_image must refuse excess capacity in either RGB or alpha.
    let overcap_replace_rgb =
        Image::new(1, 1, over_capacity_vec(3, HUGE_CAP, 0x55), None).expect("builds");
    let err = decoded
        .replace_image(overcap_replace_rgb)
        .expect_err("replace_image must refuse excess RGB capacity above ceiling");
    assert!(
        err.contains("exceeding the available memory budget"),
        "refusal must name memory budget: {err}"
    );
    assert_eq!(decoded.colour(0), [0x11, 0x22, 0x33]);
    assert_eq!(decoded.alpha().expect("alpha preserved"), &[0xFF]);
    assert_eq!(decoded.leased_bytes(), 4);
    assert_eq!(shared_reserved_host_bytes(), base + 4);

    let overcap_replace_alpha = Image::new(
        1,
        1,
        vec![0x10, 0x20, 0x30],
        Some(over_capacity_vec(1, HUGE_CAP, 0x80)),
    )
    .expect("builds");
    assert!(
        decoded.replace_image(overcap_replace_alpha).is_err(),
        "replace_image must refuse excess alpha capacity above ceiling"
    );
    assert_eq!(decoded.colour(0), [0x11, 0x22, 0x33]);
    assert_eq!(shared_reserved_host_bytes(), base + 4);

    // 3. set_rgb must refuse excess capacity above ceiling.
    let err = decoded
        .set_rgb(over_capacity_vec(3, HUGE_CAP, 0x44))
        .expect_err("set_rgb must refuse excess Vec capacity above ceiling");
    assert!(
        err.contains("exceeding the available memory budget"),
        "refusal must name memory budget: {err}"
    );
    assert_eq!(decoded.colour(0), [0x11, 0x22, 0x33]);
    assert_eq!(decoded.leased_bytes(), 4);
    assert_eq!(shared_reserved_host_bytes(), base + 4);

    // 4. set_alpha must refuse excess capacity above ceiling.
    let err = decoded
        .set_alpha(Some(over_capacity_vec(1, HUGE_CAP, 0x77)))
        .expect_err("set_alpha must refuse excess Vec capacity above ceiling");
    assert!(
        err.contains("exceeding the available memory budget"),
        "refusal must name memory budget: {err}"
    );
    assert_eq!(decoded.alpha().expect("alpha preserved"), &[0xFF]);
    assert_eq!(decoded.leased_bytes(), 4);
    assert_eq!(shared_reserved_host_bytes(), base + 4);

    // 5. When excess capacity fits within the ceiling, constructor and
    //    replacement APIs succeed and keep the full capacity leased truthfully.
    let cap_rgb = over_capacity_vec(3, SMALL_CAP, 0x90);
    let cap_rgb_bytes = cap_rgb.capacity() as u64;
    let _ = budget(ResourceMode::Standard, Ceiling::Bytes(4 + cap_rgb_bytes - 1));
    assert!(
        decoded
            .set_rgb(over_capacity_vec(3, SMALL_CAP, 0x90))
            .is_err(),
        "set_rgb must refuse 1 byte below exact simultaneous capacity peak"
    );
    assert_eq!(shared_reserved_host_bytes(), base + 4);

    let _ = budget(ResourceMode::Standard, Ceiling::Bytes(4 + cap_rgb_bytes));
    decoded
        .set_rgb(cap_rgb)
        .expect("set_rgb succeeds at exact simultaneous capacity peak");
    assert_eq!(decoded.colour(0), [0x90, 0x90, 0x90]);
    assert_eq!(decoded.retained_bytes() as u64, cap_rgb_bytes + 1);
    assert_eq!(decoded.leased_bytes() as u64, cap_rgb_bytes + 1);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + cap_rgb_bytes + 1);

    // Removing alpha while RGB holds excess capacity must preserve RGB's full
    // capacity reservation rather than shrinking to rgb.len().
    decoded
        .set_alpha(None)
        .expect("set_alpha(None) shrinks only the removed alpha plane");
    assert_eq!(decoded.retained_bytes() as u64, cap_rgb_bytes);
    assert_eq!(decoded.leased_bytes() as u64, cap_rgb_bytes);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + cap_rgb_bytes);

    // Adding an over-capacity alpha plane must require peak headroom for both
    // the current over-capacity RGB and the incoming over-capacity alpha.
    let cap_alpha = over_capacity_vec(1, SMALL_CAP, 0xA0);
    let cap_alpha_bytes = cap_alpha.capacity() as u64;
    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(cap_rgb_bytes + cap_alpha_bytes - 1),
    );
    assert!(
        decoded
            .set_alpha(Some(over_capacity_vec(1, SMALL_CAP, 0xA0)))
            .is_err(),
        "set_alpha must refuse 1 byte below combined capacity ceiling"
    );
    assert!(decoded.alpha().is_none());
    assert_eq!(shared_reserved_host_bytes(), base + cap_rgb_bytes);

    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(cap_rgb_bytes + cap_alpha_bytes),
    );
    decoded
        .set_alpha(Some(cap_alpha))
        .expect("set_alpha succeeds at exact combined capacity ceiling");
    assert_eq!(
        decoded.retained_bytes() as u64,
        cap_rgb_bytes + cap_alpha_bytes
    );
    assert_eq!(
        decoded.leased_bytes() as u64,
        cap_rgb_bytes + cap_alpha_bytes
    );
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(
        shared_reserved_host_bytes(),
        base + cap_rgb_bytes + cap_alpha_bytes
    );

    // Replacing RGB with a compact Vec while alpha holds excess capacity must
    // preserve alpha's full capacity reservation.
    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(cap_rgb_bytes + cap_alpha_bytes + 3),
    );
    decoded
        .set_rgb(vec![0x01, 0x02, 0x03])
        .expect("set_rgb with compact Vec fits peak");
    assert_eq!(decoded.retained_bytes() as u64, 3 + cap_alpha_bytes);
    assert_eq!(decoded.leased_bytes() as u64, 3 + cap_alpha_bytes);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + 3 + cap_alpha_bytes);

    // try_clone allocates exact-sized buffers (not the source's spare capacity)
    // and holds a matching compact reservation.
    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(3 + cap_alpha_bytes + 4),
    );
    let cloned = decoded
        .try_clone()
        .expect("try_clone needs only compact pixel buffer size");
    assert_eq!(cloned.retained_bytes(), 4);
    assert_eq!(cloned.leased_bytes(), 4);
    assert_eq!(cloned.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + 3 + cap_alpha_bytes + 4);
    drop(cloned);
    assert_eq!(shared_reserved_host_bytes(), base + 3 + cap_alpha_bytes);

    // clear_alpha releases the full over-capacity alpha allocation immediately.
    decoded.clear_alpha();
    assert_eq!(decoded.retained_bytes(), 3);
    assert_eq!(decoded.leased_bytes(), 3);
    assert_eq!(shared_reserved_host_bytes(), base + 3);

    // replace_image with an over-capacity image checks exact peak and updates
    // the live lease to the new image's capacity.
    let replace_cap_img = Image::new(
        1,
        1,
        over_capacity_vec(3, SMALL_CAP, 0xB1),
        Some(over_capacity_vec(1, SMALL_CAP, 0xB2)),
    )
    .expect("over-capacity replacement builds");
    let replace_cap_bytes = replace_cap_img.retained_bytes() as u64;
    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(3 + replace_cap_bytes - 1),
    );
    assert!(
        decoded
            .replace_image(
                Image::new(
                    1,
                    1,
                    over_capacity_vec(3, SMALL_CAP, 0xB1),
                    Some(over_capacity_vec(1, SMALL_CAP, 0xB2)),
                )
                .expect("builds"),
            )
            .is_err(),
        "replace_image must refuse 1 byte below exact capacity peak"
    );
    assert_eq!(shared_reserved_host_bytes(), base + 3);

    let _ = budget(
        ResourceMode::Standard,
        Ceiling::Bytes(3 + replace_cap_bytes),
    );
    decoded
        .replace_image(replace_cap_img)
        .expect("replace_image succeeds at exact capacity peak");
    assert_eq!(decoded.retained_bytes() as u64, replace_cap_bytes);
    assert_eq!(decoded.leased_bytes() as u64, replace_cap_bytes);
    assert_eq!(decoded.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + replace_cap_bytes);

    // Decoded::new_with_resident exact capacity + caller resident boundary.
    drop(decoded);
    assert_eq!(shared_reserved_host_bytes(), base);
    let _ = budget(ResourceMode::Standard, Ceiling::Bytes(cap_rgb_bytes));
    assert!(
        Decoded::new_with_resident(
            Image::new(1, 1, over_capacity_vec(3, SMALL_CAP, 0xC1), None).expect("builds"),
            PixelFormat::Rgb24,
            Compression::None,
            1,
        )
        .is_err(),
        "caller resident byte must tip exact capacity ceiling over budget"
    );
    assert_eq!(shared_reserved_host_bytes(), base);

    let constructed = Decoded::new_with_resident(
        Image::new(1, 1, over_capacity_vec(3, SMALL_CAP, 0xC1), None).expect("builds"),
        PixelFormat::Rgb24,
        Compression::None,
        0,
    )
    .expect("Decoded::new_with_resident succeeds at exact capacity ceiling");
    assert_eq!(constructed.retained_bytes() as u64, cap_rgb_bytes);
    assert_eq!(constructed.leased_bytes() as u64, cap_rgb_bytes);
    assert_eq!(constructed.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + cap_rgb_bytes);
    drop(constructed);
    assert_eq!(shared_reserved_host_bytes(), base);

    // 6. YOLO mode permits over-capacity construction and replacement uncapped
    //    while truthfully recording full allocated Vec capacities in the ledger.
    let _ = budget(ResourceMode::Yolo, Ceiling::Bytes(TIGHT));
    let mut yolo = Decoded::new(
        Image::new(1, 1, over_capacity_vec(3, SMALL_CAP, 0xD1), None).expect("builds"),
        PixelFormat::Rgb24,
        Compression::None,
    )
    .expect("YOLO allows over-capacity Decoded::new uncapped");
    assert_eq!(yolo.retained_bytes() as u64, cap_rgb_bytes);
    assert_eq!(yolo.leased_bytes() as u64, cap_rgb_bytes);
    assert_eq!(yolo.unreserved_resident_bytes(), 0);
    assert_eq!(shared_reserved_host_bytes(), base + cap_rgb_bytes);

    yolo.set_alpha(Some(over_capacity_vec(1, SMALL_CAP, 0xD2)))
        .expect("YOLO allows over-capacity set_alpha uncapped");
    assert_eq!(
        yolo.retained_bytes() as u64,
        cap_rgb_bytes + cap_alpha_bytes
    );
    assert_eq!(
        yolo.leased_bytes() as u64,
        cap_rgb_bytes + cap_alpha_bytes
    );
    assert_eq!(
        shared_reserved_host_bytes(),
        base + cap_rgb_bytes + cap_alpha_bytes
    );

    drop(yolo);
    assert_eq!(shared_reserved_host_bytes(), base);
}
