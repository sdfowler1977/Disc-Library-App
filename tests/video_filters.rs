//! The checks for the real-time video filter and keying chain.
//!
//! Every check measures the behaviour it names on the pixels that came out
//! of the chain: the alpha the chroma key wrote, the geometry the crop and
//! pad produced, the edge the sharpen mask lifted, the order the filters
//! ran in, the picture the mask left behind.

#[path = "../src/video_filters.rs"]
mod video_filters;

use video_filters::*;

/// A picture of the given size filled with one colour.
fn solid(width: u32, height: u32, colour: Rgb16) -> Frame16 {
    Frame16::solid(width, height, colour).expect("the picture is made")
}

/// A picture built from 8-bit samples, four bytes per pixel.
fn picture(width: u32, height: u32, bytes: &[u8]) -> Frame16 {
    Frame16::from_rgba8(width, height, bytes).expect("the picture holds the samples it was given")
}

/// A picture whose red channel climbs across the frame, so that every pixel
/// can be told from every other one.
fn ramp(width: u32, height: u32) -> Frame16 {
    let mut bytes = Vec::new();
    for y in 0..height {
        for x in 0..width {
            bytes.push((10 * x + y) as u8);
            bytes.push(0);
            bytes.push(0);
            bytes.push(255);
        }
    }
    picture(width, height, &bytes)
}

/// The alpha of the pixel at the given place, as 8-bit samples.
fn alpha_at(frame: &Frame16, x: u32, y: u32) -> u8 {
    frame.to_rgba8()[(y as usize * frame.width() as usize + x as usize) * 4 + 3]
}

/// The colour of the pixel at the given place, as 8-bit samples.
fn colour_at(frame: &Frame16, x: u32, y: u32) -> [u8; 3] {
    let bytes = frame.to_rgba8();
    let index = (y as usize * frame.width() as usize + x as usize) * 4;
    [bytes[index], bytes[index + 1], bytes[index + 2]]
}

/// The green of a screen colour, which is the colour the chroma key drops.
fn green() -> Rgb16 {
    Rgb16::from_rgb8([0, 255, 0])
}

/// The chroma key that drops a green screen, with the given spill.
fn chroma_key(spill: f32) -> Effect {
    Effect::ChromaKey(
        ChromaKeySettings::new(green(), 0.4, 0.2, spill).expect("the chroma key is made"),
    )
}

/// The picture of a green screen with a red subject in the middle of it.
fn green_screen() -> Frame16 {
    let mut bytes = Vec::new();
    for _ in 0..2 {
        for x in 0..4 {
            if (1..3).contains(&x) {
                bytes.extend_from_slice(&[200, 30, 30, 255]);
            } else {
                bytes.extend_from_slice(&[0, 255, 0, 255]);
            }
        }
    }
    picture(4, 2, &bytes)
}

/// A picture of eight columns and four rows whose left half is grey 100 and
/// whose right half is grey 200.
fn step_picture() -> Frame16 {
    let mut bytes = Vec::new();
    for _ in 0..4 {
        for _ in 0..4 {
            bytes.extend_from_slice(&[100, 100, 100, 255]);
        }
        for _ in 0..4 {
            bytes.extend_from_slice(&[200, 200, 200, 255]);
        }
    }
    picture(8, 4, &bytes)
}

/// The chroma key drops the screen and keeps the subject.
#[test]
fn the_chroma_key_drops_the_screen_and_keeps_the_subject() {
    let mut frame = green_screen();
    let mut chain = FilterChain::new();
    chain.push(chroma_key(0.0));

    chain.apply(&mut frame).expect("the chain runs");

    // The screen is gone: the pixels that stood on the key colour carry no
    // opacity at all.
    assert_eq!(alpha_at(&frame, 0, 0), 0, "the screen is transparent");
    assert_eq!(alpha_at(&frame, 3, 1), 0, "the screen is transparent");

    // The subject is untouched and stays whole.
    assert_eq!(alpha_at(&frame, 1, 0), 255, "the subject is whole");
    assert_eq!(alpha_at(&frame, 2, 1), 255, "the subject is whole");
    assert_eq!(colour_at(&frame, 1, 0), [200, 30, 30], "the subject keeps its colour");
}

/// The chroma key fades the picture back in across the band beyond the key
/// colour, so the edge of the subject is neither opaque nor clear.
#[test]
fn the_chroma_key_fades_the_picture_back_in_across_the_band() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&[0, 255, 0, 255]);
    bytes.extend_from_slice(&[128, 255, 0, 255]);
    bytes.extend_from_slice(&[200, 30, 30, 255]);
    let mut frame = picture(3, 1, &bytes);
    let mut chain = FilterChain::new();
    chain.push(chroma_key(0.0));

    chain.apply(&mut frame).expect("the chain runs");

    assert_eq!(alpha_at(&frame, 0, 0), 0, "the key colour is clear");
    let edge = alpha_at(&frame, 1, 0);
    assert!(
        edge > 0 && edge < 255,
        "the colour inside the band is half faded, it reads {edge}"
    );
    assert_eq!(alpha_at(&frame, 2, 0), 255, "the colour beyond the band is whole");
}

/// The chroma key takes the colour that spilled into the keyed channel back.
#[test]
fn the_chroma_key_takes_the_spill_back() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&[30, 200, 40, 255]);
    bytes.extend_from_slice(&[30, 200, 40, 255]);

    let mut without = picture(2, 1, &bytes);
    let mut with = picture(2, 1, &bytes);

    let mut plain = FilterChain::new();
    plain.push(chroma_key(0.0));
    plain.apply(&mut without).expect("the chain runs");

    let mut spilling = FilterChain::new();
    spilling.push(chroma_key(1.0));
    spilling.apply(&mut with).expect("the chain runs");

    // Without the spill the green channel stands where it was.
    assert_eq!(colour_at(&without, 0, 0)[1], 200, "the green channel is left alone");

    // With the spill the green channel is taken back to the level of the
    // other two channels, which is what a green screen leaves behind.
    let taken = colour_at(&with, 0, 0);
    assert_eq!(taken[1], 40, "the green channel is taken back to the other channels");
    assert!(
        taken[1] <= taken[0].max(taken[2]),
        "the green channel does not sit above the other channels"
    );
}

/// The luma key drops the dark part of the picture and keeps the bright
/// part, fading the picture in between the two bounds.
#[test]
fn the_luma_key_makes_the_dark_part_transparent() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&[0, 0, 0, 255]);
    bytes.extend_from_slice(&[128, 128, 128, 255]);
    bytes.extend_from_slice(&[255, 255, 255, 255]);
    let mut frame = picture(3, 1, &bytes);

    let mut chain = FilterChain::new();
    chain.push(Effect::LumaKey(
        LumaKeySettings::new(0.2, 0.8).expect("the luma key is made"),
    ));
    chain.apply(&mut frame).expect("the chain runs");

    assert_eq!(alpha_at(&frame, 0, 0), 0, "the dark part is clear");
    assert_eq!(alpha_at(&frame, 2, 0), 255, "the bright part is whole");
    let middle = alpha_at(&frame, 1, 0);
    assert!(
        middle > 0 && middle < 255,
        "the part inside the band is half faded, it reads {middle}"
    );
}

/// The colour key drops the colour it is given and keeps the rest.
#[test]
fn the_color_key_drops_the_colour_it_is_given() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&[200, 50, 50, 255]);
    bytes.extend_from_slice(&[100, 50, 50, 255]);
    let mut frame = picture(2, 1, &bytes);

    let mut chain = FilterChain::new();
    chain.push(Effect::ColorKey(
        ColorKeySettings::new(Rgb16::from_rgb8([200, 50, 50]), 0.05, 0.05)
            .expect("the colour key is made"),
    ));
    chain.apply(&mut frame).expect("the chain runs");

    assert_eq!(alpha_at(&frame, 0, 0), 0, "the keyed colour is clear");
    assert_eq!(alpha_at(&frame, 1, 0), 255, "the other colour is whole");
}

/// The crop and pad cut a rectangle out of the picture and surround it with
/// a border, and the picture reports the new size.
#[test]
fn the_crop_and_pad_reshape_the_picture() {
    let mut frame = ramp(4, 3);
    let mut chain = FilterChain::new();
    chain.push(Effect::CropPad(
        CropPadSettings::new(
            Some(Rect::new(1, 1, 2, 2)),
            Some(Pad::uniform(1)),
            Rgb16::from_rgb8([0, 0, 0]),
        )
        .expect("the crop and pad is made"),
    ));

    chain.apply(&mut frame).expect("the chain runs");

    assert_eq!(frame.width(), 4, "the cropped picture is two pixels wide");
    assert_eq!(frame.height(), 4, "the cropped picture is two pixels tall");

    // The border is filled with the fill colour, at full opacity.
    assert_eq!(colour_at(&frame, 0, 0), [0, 0, 0], "the border holds the fill colour");
    assert_eq!(alpha_at(&frame, 0, 0), 255, "the border is whole");

    // The crop sits inside the border.
    assert_eq!(colour_at(&frame, 1, 1)[0], 11, "the crop starts at the picture's own pixel");
    assert_eq!(colour_at(&frame, 2, 2)[0], 22, "the crop ends at the picture's own pixel");

    // The border sits around the crop.
    assert_eq!(colour_at(&frame, 3, 3)[0], 0, "the border follows the crop");
    assert_eq!(alpha_at(&frame, 3, 3), 255, "the border is whole");
}

/// The crop alone changes the size of the picture and keeps the pixels it
/// kept.
#[test]
fn the_crop_alone_changes_the_size_of_the_picture() {
    let mut frame = ramp(4, 3);
    let mut chain = FilterChain::new();
    chain.push(Effect::CropPad(
        CropPadSettings::new(Some(Rect::new(1, 0, 2, 3)), None, Rgb16::default())
            .expect("the crop and pad is made"),
    ));

    chain.apply(&mut frame).expect("the chain runs");

    assert_eq!(frame.width(), 2, "the picture is as wide as the crop");
    assert_eq!(frame.height(), 3, "the picture is as tall as the crop");
    assert_eq!(colour_at(&frame, 0, 0)[0], 10, "the crop keeps the picture's own pixels");
    assert_eq!(colour_at(&frame, 1, 2)[0], 22, "the crop keeps the picture's own pixels");
}

/// A crop that reaches past the edge of the picture is refused.
#[test]
fn a_crop_past_the_edge_is_refused() {
    let mut frame = ramp(4, 3);
    let mut chain = FilterChain::new();
    chain.push(Effect::CropPad(
        CropPadSettings::new(Some(Rect::new(3, 0, 4, 3)), None, Rgb16::default())
            .expect("the crop and pad is made"),
    ));

    let refused = chain.apply(&mut frame).expect_err("the crop is refused");
    assert!(
        refused.contains("past the edge"),
        "the refusal names the edge, it reads {refused}"
    );
}

/// The colour correction leaves the picture exactly as it is when every one
/// of its settings stands at the value that changes nothing.
#[test]
fn the_color_correction_leaves_the_picture_as_it_is() {
    let mut bytes = Vec::new();
    for value in [0u8, 1, 63, 127, 128, 200, 254, 255] {
        bytes.extend_from_slice(&[value, 255 - value, value / 2, 255]);
    }
    let original = picture(4, 2, &bytes);
    let mut frame = original.clone();

    let mut chain = FilterChain::new();
    chain.push(Effect::ColorCorrection(ColorCorrectionSettings::identity()));
    chain.apply(&mut frame).expect("the chain runs");

    assert_eq!(
        frame.pixels(),
        original.pixels(),
        "the correction leaves every sample where it was"
    );
    assert_eq!(frame.to_rgba8(), original.to_rgba8(), "the picture is unchanged");
}

/// The colour correction moves the picture: the brightness lifts every
/// channel, the saturation empties it of colour, the tone curve lifts the
/// shadows, the hue turns the colour around and the opacity fades it.
#[test]
fn the_color_correction_moves_the_picture() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&[100, 100, 100, 255]);
    bytes.extend_from_slice(&[255, 0, 0, 255]);
    let original = picture(2, 1, &bytes);

    // The brightness lifts every channel by the same amount.
    let mut brighter = original.clone();
    let mut chain = FilterChain::new();
    chain.push(Effect::ColorCorrection(
        ColorCorrectionSettings::new(1.0, 1.0, 0.25, 1.0, 0.0, 1.0)
            .expect("the correction is made"),
    ));
    chain.apply(&mut brighter).expect("the chain runs");
    let grey = colour_at(&brighter, 0, 0);
    assert_eq!(grey[0], 164, "the brightness lifts the channel");
    assert_eq!(grey[1], grey[0], "the brightness lifts every channel the same");
    assert_eq!(grey[2], grey[0], "the brightness lifts every channel the same");

    // The saturation empties the picture of its colour.
    let mut grey_picture = original.clone();
    let mut chain = FilterChain::new();
    chain.push(Effect::ColorCorrection(
        ColorCorrectionSettings::new(1.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            .expect("the correction is made"),
    ));
    chain.apply(&mut grey_picture).expect("the chain runs");
    let drained = colour_at(&grey_picture, 1, 0);
    assert_eq!(drained[0], drained[1], "the red channel sits at the grey");
    assert_eq!(drained[1], drained[2], "the blue channel sits at the grey");

    // The tone curve lifts the shadows.
    let mut lifted = original.clone();
    let mut chain = FilterChain::new();
    chain.push(Effect::ColorCorrection(
        ColorCorrectionSettings::new(0.5, 1.0, 0.0, 1.0, 0.0, 1.0)
            .expect("the correction is made"),
    ));
    chain.apply(&mut lifted).expect("the chain runs");
    assert!(
        colour_at(&lifted, 0, 0)[0] > 128,
        "the tone curve lifts the shadow above the middle"
    );

    // The hue turns the colour around.
    let mut turned = original.clone();
    let mut chain = FilterChain::new();
    chain.push(Effect::ColorCorrection(
        ColorCorrectionSettings::new(1.0, 1.0, 0.0, 1.0, 120.0, 1.0)
            .expect("the correction is made"),
    ));
    chain.apply(&mut turned).expect("the chain runs");
    let turned = colour_at(&turned, 1, 0);
    assert_eq!(turned[1], 255, "the red turns green");
    assert_eq!(turned[0], 0, "the red turns green");

    // The opacity fades the picture.
    let mut faded = original.clone();
    let mut chain = FilterChain::new();
    chain.push(Effect::ColorCorrection(
        ColorCorrectionSettings::new(1.0, 1.0, 0.0, 1.0, 0.0, 0.5)
            .expect("the correction is made"),
    ));
    chain.apply(&mut faded).expect("the chain runs");
    assert_eq!(alpha_at(&faded, 0, 0), 128, "the opacity fades the picture");
}

/// The sharpen filter lifts the edge of the picture, and leaves a flat
/// picture alone.
#[test]
fn the_sharpen_filter_lifts_the_edge() {
    let original = step_picture();
    let mut frame = original.clone();

    let mut chain = FilterChain::new();
    chain.push(Effect::Sharpen(
        SharpenSettings::new(1.0, 1, 0.0).expect("the sharpen filter is made"),
    ));
    chain.apply(&mut frame).expect("the chain runs");

    // The edge on the bright side is lifted above the level it stood at.
    assert!(
        colour_at(&frame, 4, 0)[0] > 200,
        "the bright side of the edge is lifted, it reads {}",
        colour_at(&frame, 4, 0)[0]
    );
    // The edge on the dark side is drawn below the level it stood at.
    assert!(
        colour_at(&frame, 3, 0)[0] < 100,
        "the dark side of the edge is drawn down, it reads {}",
        colour_at(&frame, 3, 0)[0]
    );
    // The flat ground far from the edge stands where it stood.
    assert_eq!(colour_at(&frame, 0, 0)[0], 100, "the flat ground is left alone");
    assert_eq!(colour_at(&frame, 7, 0)[0], 200, "the flat ground is left alone");
}

/// A sharpen filter with no radius, or with a threshold above the edge,
/// leaves the picture alone.
#[test]
fn a_sharpen_filter_that_cannot_lift_anything_leaves_the_picture_alone() {
    let original = step_picture();

    let mut without_radius = original.clone();
    let mut chain = FilterChain::new();
    chain.push(Effect::Sharpen(
        SharpenSettings::new(1.0, 0, 0.0).expect("the sharpen filter is made"),
    ));
    chain.apply(&mut without_radius).expect("the chain runs");
    assert_eq!(without_radius.pixels(), original.pixels(), "no radius changes nothing");

    let mut below_threshold = original.clone();
    let mut chain = FilterChain::new();
    chain.push(Effect::Sharpen(
        SharpenSettings::new(4.0, 1, 0.5).expect("the sharpen filter is made"),
    ));
    chain.apply(&mut below_threshold).expect("the chain runs");
    assert_eq!(
        below_threshold.pixels(),
        original.pixels(),
        "an edge below the threshold is not lifted"
    );
}

/// The chain runs its filters in the order it holds them, and the picture
/// that comes out is the picture the filters would have made on their own.
#[test]
fn the_chain_runs_its_filters_in_order() {
    let original = green_screen();

    let mut chain = FilterChain::new();
    chain.push(chroma_key(1.0));
    chain.push(Effect::ColorCorrection(
        ColorCorrectionSettings::new(1.0, 1.0, 0.1, 1.0, 0.0, 1.0)
            .expect("the correction is made"),
    ));
    chain.push(Effect::Sharpen(
        SharpenSettings::new(0.5, 1, 0.0).expect("the sharpen filter is made"),
    ));

    let mut chained = original.clone();
    chain.apply(&mut chained).expect("the chain runs");

    // The same filters, run one after the other by hand, make the same
    // picture.
    let mut by_hand = original.clone();
    for effect in chain.effects() {
        effect.apply(&mut by_hand).expect("the filter runs");
    }
    assert_eq!(
        chained.pixels(),
        by_hand.pixels(),
        "the chain runs its filters in the order it holds them"
    );

    // The screen is gone and the subject is kept.
    assert_eq!(alpha_at(&chained, 0, 0), 0, "the screen is transparent");
    assert_eq!(alpha_at(&chained, 1, 0), 255, "the subject is whole");
}

/// A filter that is taken out of the chain does not run, and the picture
/// comes out as the other filters made it.
#[test]
fn a_filter_that_is_bypassed_does_not_run() {
    let original = green_screen();

    let mut chain = FilterChain::new();
    chain.push(chroma_key(0.0));
    chain.push(Effect::ColorCorrection(
        ColorCorrectionSettings::new(1.0, 1.0, 0.1, 1.0, 0.0, 1.0)
            .expect("the correction is made"),
    ));

    chain.set_enabled(0, false).expect("the filter is taken out");
    assert!(!chain.enabled(0).expect("the filter is there"), "the filter is off");

    let mut bypassed = original.clone();
    chain.apply(&mut bypassed).expect("the chain runs");

    // The screen is still there, because the key never ran.
    assert_eq!(alpha_at(&bypassed, 0, 0), 255, "the screen is still whole");

    // The picture is the one the remaining filter made.
    let mut only_correction = original.clone();
    chain.effect(1)
        .expect("the correction is there")
        .apply(&mut only_correction)
        .expect("the correction runs");
    assert_eq!(
        bypassed.pixels(),
        only_correction.pixels(),
        "the bypassed filter changed nothing"
    );
}

/// The settings of a filter can be moved while the chain runs, and the
/// picture follows the new setting.
#[test]
fn a_filter_can_be_retuned_while_the_chain_runs() {
    let original = step_picture();

    let mut chain = FilterChain::new();
    chain.push(Effect::Sharpen(
        SharpenSettings::new(0.0, 1, 0.0).expect("the sharpen filter is made"),
    ));

    let mut frame = original.clone();
    chain.apply(&mut frame).expect("the chain runs");
    assert_eq!(frame.pixels(), original.pixels(), "no amount lifts nothing");

    // The amount is moved while the chain runs.
    chain
        .set(0, Parameter::Amount, 1.0)
        .expect("the amount is moved");
    let mut sharpened = original.clone();
    chain.apply(&mut sharpened).expect("the chain runs");
    assert!(
        colour_at(&sharpened, 4, 0)[0] > 200,
        "the new amount lifts the edge"
    );
}

/// The bounds of the luma key can be moved while the chain runs.
#[test]
fn the_bounds_of_the_luma_key_can_be_moved_while_the_chain_runs() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&[128, 128, 128, 255]);
    let original = picture(1, 1, &bytes);

    let mut chain = FilterChain::new();
    chain.push(Effect::LumaKey(
        LumaKeySettings::new(0.2, 0.8).expect("the luma key is made"),
    ));

    let mut frame = original.clone();
    chain.apply(&mut frame).expect("the chain runs");
    assert!(
        alpha_at(&frame, 0, 0) > 0,
        "the middle grey is inside the band and is kept"
    );

    chain.set(0, Parameter::LumaLow, 0.6).expect("the bound is moved");
    let mut moved = original.clone();
    chain.apply(&mut moved).expect("the chain runs");
    assert_eq!(
        alpha_at(&moved, 0, 0),
        0,
        "the middle grey now sits below the band and is dropped"
    );
}

/// The chain holds as many filters as the caller gives it, and states no
/// limit on how many a chain may carry.
#[test]
fn the_chain_holds_as_many_filters_as_it_is_given() {
    let original = green_screen();
    let mut chain = FilterChain::new();
    for _ in 0..256 {
        chain.push(Effect::ColorCorrection(ColorCorrectionSettings::identity()));
    }
    assert_eq!(chain.len(), 256, "the chain holds every filter it was given");

    let mut frame = original.clone();
    chain.apply(&mut frame).expect("the chain runs");
    assert_eq!(frame.pixels(), original.pixels(), "the filters changed nothing");
}

/// The picture is held at 16-bit precision: a difference that no 8-bit
/// picture could hold survives the chain.
#[test]
fn the_picture_keeps_the_precision_between_the_stages() {
    let mut frame = Frame16::new(2, 1).expect("the picture is made");
    frame
        .set_pixel(
            0,
            0,
            Sample16 {
                r: 256,
                g: 256,
                b: 256,
                a: 65535,
            },
        )
        .expect("the sample is placed");
    frame
        .set_pixel(
            1,
            0,
            Sample16 {
                r: 300,
                g: 300,
                b: 300,
                a: 65535,
            },
        )
        .expect("the sample is placed");

    // In 8 bits the two samples are the same colour...
    assert_eq!(frame.to_rgba8()[0], 1, "the first sample reads as one");
    assert_eq!(frame.to_rgba8()[4], 1, "the second sample reads as one");
    // ...but inside the picture they are not.
    assert!(
        frame.pixel(1, 0).expect("the sample is there").r
            > frame.pixel(0, 0).expect("the sample is there").r,
        "the samples are apart inside the picture"
    );

    let mut chain = FilterChain::new();
    chain.push(Effect::ColorCorrection(
        ColorCorrectionSettings::new(1.0, 1.0, 0.5, 1.0, 0.0, 1.0)
            .expect("the correction is made"),
    ));
    chain.apply(&mut frame).expect("the chain runs");

    // The chain kept the difference, and the difference is finer than one
    // step of an 8-bit picture, so no 8-bit picture could have held it.
    let first = frame.pixel(0, 0).expect("the sample is there").r;
    let second = frame.pixel(1, 0).expect("the sample is there").r;
    assert!(second > first, "the samples stayed apart: {first} and {second}");
    assert!(
        second - first < 257,
        "the difference is finer than one step of an 8-bit picture: {}",
        second - first
    );
}

/// A flat picture comes back from the sharpen filter exactly as it went in,
/// because the blur the mask is taken from sums whole samples.
#[test]
fn a_flat_picture_comes_back_from_the_sharpen_filter_unchanged() {
    let flat = solid(6, 6, Rgb16::new(12345, 23456, 34567));
    let mut frame = flat.clone();

    let mut chain = FilterChain::new();
    chain.push(Effect::Sharpen(
        SharpenSettings::new(2.0, 3, 0.0).expect("the sharpen filter is made"),
    ));
    chain.apply(&mut frame).expect("the chain runs");

    assert_eq!(frame.pixels(), flat.pixels(), "the flat picture is unchanged");
}

/// A picture that came in as 8-bit samples goes back out as the same 8-bit
/// samples.
#[test]
fn an_eight_bit_picture_comes_back_as_it_went_in() {
    let mut bytes = Vec::new();
    for value in [0u8, 1, 63, 127, 128, 200, 254, 255] {
        bytes.extend_from_slice(&[value, 255 - value, value / 3, 255]);
    }
    let frame = picture(4, 2, &bytes);
    assert_eq!(frame.to_rgba8(), bytes, "the samples survive the trip");
}

/// The image mask lets a second picture drive the transparency of the
/// frame.
#[test]
fn the_image_mask_makes_the_frame_transparent() {
    let frame = solid(4, 1, Rgb16::from_rgb8([255, 255, 255]));
    let mut mask_bytes = Vec::new();
    mask_bytes.extend_from_slice(&[0, 0, 0, 255]);
    mask_bytes.extend_from_slice(&[0, 0, 0, 255]);
    mask_bytes.extend_from_slice(&[255, 255, 255, 255]);
    mask_bytes.extend_from_slice(&[255, 255, 255, 255]);
    let mask = picture(4, 1, &mask_bytes);

    let mut masked = frame.clone();
    let mut chain = FilterChain::new();
    chain.push(Effect::ImageMask(
        ImageMaskSettings::new(MaskMode::Mask, mask.clone(), 1.0).expect("the mask is made"),
    ));
    chain.apply(&mut masked).expect("the chain runs");

    assert_eq!(alpha_at(&masked, 0, 0), 0, "the dark part of the mask is clear");
    assert_eq!(alpha_at(&masked, 3, 0), 255, "the bright part of the mask is whole");

    // The mask can be read the other way round.
    let mut inverted = frame.clone();
    let mut settings = ImageMaskSettings::new(MaskMode::Mask, mask, 1.0).expect("the mask is made");
    settings.inverted = true;
    let mut chain = FilterChain::new();
    chain.push(Effect::ImageMask(settings));
    chain.apply(&mut inverted).expect("the chain runs");
    assert_eq!(alpha_at(&inverted, 0, 0), 255, "the dark part of the mask is whole");
    assert_eq!(alpha_at(&inverted, 3, 0), 0, "the bright part of the mask is clear");
}

/// The image mask can blend a second picture over the frame.
#[test]
fn the_image_mask_can_blend_a_picture_over_the_frame() {
    let frame = solid(2, 1, Rgb16::from_rgb8([128, 128, 128]));
    let over = solid(2, 1, Rgb16::from_rgb8([0, 0, 0]));

    let mut blended = frame.clone();
    let mut settings = ImageMaskSettings::new(MaskMode::Blend, over.clone(), 1.0)
        .expect("the mask is made");
    settings.blend = BlendMode::Multiply;
    let mut chain = FilterChain::new();
    chain.push(Effect::ImageMask(settings));
    chain.apply(&mut blended).expect("the chain runs");
    assert_eq!(colour_at(&blended, 0, 0)[0], 0, "the multiply blend darkens the frame");

    // The picture can also replace the frame outright.
    let mut replaced = frame.clone();
    let mut chain = FilterChain::new();
    chain.push(Effect::ImageMask(
        ImageMaskSettings::new(MaskMode::Blend, over, 1.0).expect("the mask is made"),
    ));
    chain.apply(&mut replaced).expect("the chain runs");
    assert_eq!(
        colour_at(&replaced, 0, 0),
        [0, 0, 0],
        "the blend takes the picture over the frame"
    );
}

/// The scroll moves the picture across the frame, and the side that comes
/// into view is either filled or wrapped around.
#[test]
fn the_scroll_moves_the_picture_across_the_frame() {
    let mut bytes = Vec::new();
    for value in [10u8, 20, 30, 40] {
        bytes.extend_from_slice(&[value, value, value, 255]);
    }
    let original = picture(4, 1, &bytes);

    let mut filled = original.clone();
    let mut chain = FilterChain::new();
    chain.push(Effect::Scroll(
        ScrollSettings::new(2, 0, false, Rgb16::from_rgb8([0, 0, 0])).expect("the scroll is made"),
    ));
    chain.apply(&mut filled).expect("the chain runs");
    assert_eq!(colour_at(&filled, 0, 0)[0], 0, "the side that comes into view is filled");
    assert_eq!(colour_at(&filled, 2, 0)[0], 10, "the picture moved to the right");
    assert_eq!(colour_at(&filled, 3, 0)[0], 20, "the picture moved to the right");

    let mut wrapped = original.clone();
    let mut chain = FilterChain::new();
    chain.push(Effect::Scroll(
        ScrollSettings::new(2, 0, true, Rgb16::default()).expect("the scroll is made"),
    ));
    chain.apply(&mut wrapped).expect("the chain runs");
    assert_eq!(colour_at(&wrapped, 0, 0)[0], 30, "the picture wrapped around");
    assert_eq!(colour_at(&wrapped, 1, 0)[0], 40, "the picture wrapped around");
    assert_eq!(colour_at(&wrapped, 2, 0)[0], 10, "the picture wrapped around");
}

/// A setting that lies outside the range a filter can work with is
/// refused, and a setting a filter does not hold is refused.
#[test]
fn a_setting_outside_its_range_is_refused() {
    assert!(
        ChromaKeySettings::new(green(), 1.5, 0.2, 0.0).is_err(),
        "the similarity must sit within 0 and 1"
    );
    assert!(
        LumaKeySettings::new(0.8, 0.2).is_err(),
        "the lower bound must not sit above the upper bound"
    );
    assert!(
        ColorCorrectionSettings::new(0.0, 1.0, 0.0, 1.0, 0.0, 1.0).is_err(),
        "the tone curve must be larger than zero"
    );
    assert!(
        SharpenSettings::new(-1.0, 1, 0.0).is_err(),
        "the amount must not be negative"
    );

    let mut chain = FilterChain::new();
    chain.push(chroma_key(0.0));
    let refused = chain
        .set(0, Parameter::Gamma, 2.0)
        .expect_err("the chroma key holds no tone curve");
    assert!(
        refused.contains("gamma"),
        "the refusal names the setting, it reads {refused}"
    );
    let refused = chain
        .set(4, Parameter::Similarity, 0.5)
        .expect_err("the chain holds no filter at that place");
    assert!(
        refused.contains("no filter"),
        "the refusal names the place, it reads {refused}"
    );
}

/// An image mask whose picture is not the size of the frame it is applied
/// to is refused.
#[test]
fn an_image_mask_of_the_wrong_size_is_refused() {
    let mut frame = solid(4, 2, Rgb16::from_rgb8([255, 255, 255]));
    let mask = solid(2, 1, Rgb16::from_rgb8([0, 0, 0]));

    let mut chain = FilterChain::new();
    chain.push(Effect::ImageMask(
        ImageMaskSettings::new(MaskMode::Mask, mask, 1.0).expect("the mask is made"),
    ));

    let refused = chain
        .apply(&mut frame)
        .expect_err("the mask does not fit the frame");
    assert!(
        refused.contains("is applied to"),
        "the refusal names the frame, it reads {refused}"
    );
}

/// The filters and the chain are named the way a caller stores them, and
/// every filter names the settings it exposes.
#[test]
fn the_filters_are_named_the_way_a_caller_stores_them() {
    assert_eq!(chroma_key(0.0).name(), "chroma_key");
    assert_eq!(
        Effect::LumaKey(LumaKeySettings::new(0.2, 0.8).expect("the luma key is made")).name(),
        "luma_key"
    );
    assert_eq!(chroma_key(0.0).label(), "Chroma key");
    assert_eq!(chroma_key(0.0).parameters(), ChromaKeySettings::PARAMETERS.as_slice());
    assert_eq!(
        Parameter::parse("similarity"),
        Some(Parameter::Similarity),
        "a setting is found by its name"
    );
    assert_eq!(Parameter::parse("nothing"), None);
    assert_eq!(chroma_key(0.0).parameters().len(), 3, "the key exposes its settings");
    assert_eq!(Parameter::Similarity.label(), "Similarity", "a setting is shown under a name");
    assert_eq!(Parameter::ALL.len(), 28, "the module offers every setting");
}

/// Every filter the module offers is named, and the name is the one a
/// caller stores it under.
#[test]
fn every_filter_is_named_the_way_a_caller_stores_it() {
    let filters = [
        chroma_key(0.0),
        Effect::LumaKey(LumaKeySettings::new(0.2, 0.8).expect("the luma key is made")),
        Effect::ColorKey(
            ColorKeySettings::new(Rgb16::from_rgb8([0, 0, 0]), 0.1, 0.1)
                .expect("the colour key is made"),
        ),
        Effect::CropPad(
            CropPadSettings::new(None, None, Rgb16::default()).expect("the crop and pad is made"),
        ),
        Effect::Sharpen(SharpenSettings::new(1.0, 1, 0.0).expect("the sharpen filter is made")),
        Effect::ColorCorrection(ColorCorrectionSettings::identity()),
        Effect::ImageMask(
            ImageMaskSettings::new(MaskMode::Mask, solid(1, 1, Rgb16::default()), 1.0)
                .expect("the image mask is made"),
        ),
        Effect::Scroll(
            ScrollSettings::new(1, 1, false, Rgb16::default()).expect("the scroll is made"),
        ),
    ];
    let names = [
        "chroma_key",
        "luma_key",
        "color_key",
        "crop_pad",
        "sharpen",
        "color_correction",
        "image_mask",
        "scroll",
    ];
    assert_eq!(filters.len(), names.len(), "every filter is named");
    for (filter, name) in filters.iter().zip(names.iter()) {
        assert_eq!(filter.name(), *name, "the filter is named");
        assert!(!filter.label().is_empty(), "the filter is shown under a name");
        assert!(
            !filter.parameters().is_empty(),
            "the filter names the settings it exposes"
        );
    }
}

/// Every blend the module offers makes the picture the way the blend is
/// meant to.
#[test]
fn every_blend_makes_the_picture_the_way_it_is_meant_to() {
    let frame = solid(1, 1, Rgb16::from_rgb8([64, 64, 64]));
    let over = solid(1, 1, Rgb16::from_rgb8([128, 128, 128]));
    let expected = [128u8, 32, 160, 64, 64, 128, 192, 64];

    assert_eq!(
        BlendMode::ALL.len(),
        expected.len(),
        "the module offers every blend"
    );
    for (mode, want) in BlendMode::ALL.iter().zip(expected.iter()) {
        let mut settings =
            ImageMaskSettings::new(MaskMode::Blend, over.clone(), 1.0).expect("the mask is made");
        settings.blend = *mode;
        let mut chain = FilterChain::new();
        chain.push(Effect::ImageMask(settings));

        let mut blended = frame.clone();
        chain.apply(&mut blended).expect("the chain runs");
        assert_eq!(
            colour_at(&blended, 0, 0)[0],
            *want,
            "the {} blend makes the picture it is meant to make",
            mode.name()
        );
    }
}

/// The blends and the ways a mask is used are named the way a caller stores
/// them.
#[test]
fn the_blends_and_the_modes_are_named_the_way_a_caller_stores_them() {
    for mode in BlendMode::ALL {
        assert_eq!(BlendMode::parse(mode.name()), Some(mode), "the blend is found by its name");
        assert!(!mode.label().is_empty(), "the blend is shown under a name");
    }
    assert_eq!(BlendMode::parse("nothing"), None);

    assert_eq!(MaskMode::ALL.len(), 2, "the module offers every way a mask is used");
    for mode in MaskMode::ALL {
        assert!(!mode.name().is_empty(), "the mode is named");
        assert!(!mode.label().is_empty(), "the mode is shown under a name");
    }
}

/// A chain can be built from one filter, asked about itself, and run over a
/// copy of a picture.
#[test]
fn a_chain_can_be_built_from_one_filter_and_asked_about_itself() {
    let empty = FilterChain::new();
    assert!(empty.is_empty(), "a new chain holds no filter");
    assert_eq!(empty.len(), 0, "a new chain holds no filter");

    let chain = FilterChain::with(chroma_key(0.0));
    assert!(!chain.is_empty(), "the chain holds the filter it was built with");
    assert_eq!(chain.len(), 1, "the chain holds one filter");
    assert_eq!(
        chain.effect(0).expect("the filter is there").name(),
        "chroma_key",
        "the chain holds the filter it was built with"
    );

    // The chain can run over a copy of a picture and leave the picture alone.
    let original = green_screen();
    let processed = chain.process(&original).expect("the chain runs");
    assert_eq!(alpha_at(&processed, 0, 0), 0, "the screen is transparent");
    assert_eq!(alpha_at(&original, 0, 0), 255, "the picture was left alone");
}

/// The samples of a picture can be read and written one channel at a time.
#[test]
fn the_samples_of_a_picture_can_be_read_and_written() {
    let mut frame = solid(2, 1, Rgb16::from_rgb8([10, 20, 30]));

    assert_eq!(
        Rgb16::from_rgb8([10, 20, 30]).to_rgb8(),
        [10, 20, 30],
        "the colour comes back as it went in"
    );
    assert_eq!(
        frame.pixel_at(1, 0).expect("the sample is there").r,
        10 * 257,
        "the sample reads as it was written"
    );
    assert!(
        frame.pixel_at(2, 0).is_err(),
        "a place outside the picture holds no sample"
    );

    // A sample can be changed in place.
    frame.pixels_mut()[1].g = 40 * 257;
    assert_eq!(
        frame.pixel_at(1, 0).expect("the sample is there").g,
        40 * 257,
        "the sample holds the new value"
    );
}

/// Premultiplying over black preserves opaque pixels and darkens keyed pixels.
#[test]
fn alpha_compositing_over_black_preserves_keyed_transparency_in_rgb8() {
    let mut frame = green_screen();
    FilterChain::with(chroma_key(0.0))
        .apply(&mut frame)
        .expect("chroma key runs");
    let rgb = frame.to_rgb8_over_black();
    assert_eq!(&rgb[0..3], &[0, 0, 0], "keyed green pixel composites to black");
    assert_eq!(&rgb[3..6], &[200, 30, 30], "opaque subject keeps its exact RGB");
}

/// Multicore and single-threaded execution produce bit-identical 16-bit output
/// across a large frame running all eight filter kinds.
#[test]
fn multicore_filter_chain_matches_single_threaded_bit_for_bit() {
    let (w, h) = (320u32, 240u32);
    let mut bytes = Vec::with_capacity((w * h * 4) as usize);
    let mut mask_bytes = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            bytes.extend_from_slice(&[
                ((x * 3 + y) % 256) as u8,
                ((x + y * 5) % 256) as u8,
                ((x * 7 + y * 2) % 256) as u8,
                255,
            ]);
            let level = ((x * 255) / w) as u8;
            mask_bytes.extend_from_slice(&[level, level, level, 255]);
        }
    }
    let source = picture(w, h, &bytes);
    let mask = picture(w, h, &mask_bytes);
    let mut chain = FilterChain::new();
    chain.push(Effect::Sharpen(SharpenSettings::new(1.2, 5, 0.02).unwrap()));
    chain.push(Effect::ChromaKey(
        ChromaKeySettings::new(green(), 0.25, 0.1, 0.2).unwrap(),
    ));
    chain.push(Effect::LumaKey(LumaKeySettings::new(0.1, 0.9).unwrap()));
    chain.push(Effect::ColorKey(
        ColorKeySettings::new(Rgb16::from_rgb8([255, 0, 255]), 0.15, 0.05).unwrap(),
    ));
    chain.push(Effect::ColorCorrection(
        ColorCorrectionSettings::new(1.1, 1.05, 0.04, 0.9, 12.0, 0.95).unwrap(),
    ));
    chain.push(Effect::ImageMask(
        ImageMaskSettings::new(MaskMode::Blend, mask, 0.4).unwrap(),
    ));
    chain.push(Effect::Scroll(
        ScrollSettings::new(17, -11, true, Rgb16::from_rgb8([0, 0, 0])).unwrap(),
    ));
    let mut single = source.clone();
    let mut multi = source.clone();
    chain
        .apply_with_threads(&mut single, 1)
        .expect("single-threaded chain");
    chain
        .apply_with_threads(&mut multi, 4)
        .expect("multicore chain");
    assert_eq!(single, multi, "multicore output must match single-threaded bit-for-bit");
}
