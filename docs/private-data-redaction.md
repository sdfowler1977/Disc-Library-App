# Private data redaction

Open **Operations → Private data redaction**. Live protection starts off. A recorded preview or export always runs the selected masks, even when live protection is off.

1. Use **Windows** to list visible window IDs, displays and bounds. Select the windows to protect, then open **Live setup** to save. Check the ID again after reopening a window. The operating system can reuse an ID.
2. In **Live setup**, turn on live protection. Select email addresses, phone numbers, payment cards or a combination. Enter window IDs or studio source IDs separated by commas. Use **Regions** for a fixed area or an area visible for part of the video. Run the operation to save the setup.
3. Check **Status** and look at the studio preview. Protection follows the active settings during capture. When capturing a selected window directly, the entire picture is masked. In a desktop capture, the mask covers the part of the window inside the capture. If the window moves during a grab or enumeration is unavailable, protection covers the full grab. A selected studio source is masked before it is fitted into its layer.
4. For a recording, select **Preview** to write a PNG for one frame. Review the picture and adjust recognition or add regions. Select **Export** to write an MP4 or MOV. The original recording remains private and unchanged. Window identities are absent from ordinary recordings. Use timed regions to cover those windows in existing footage.

Choose **solid** for confidential information. Blur and pixelation retain some visual information, particularly with a small radius or block size. Automatic recognition can still miss visually obscured text or mask unrelated numbers. Use source, window or region protection for content that must stay hidden. Review the actual output before sharing. Audio is retained, including any spoken private information.

## Command and served operation

The operation name is `live_private_data_redaction`. The CLI accepts an action and a JSON object, or one object containing `action`. The served tool accepts the same object directly or inside `input`.

```sh
disc-library --live-private-data-redaction windows '{}'
disc-library --live-private-data-redaction configure '{"enabled":true,"protected_windows":[1234,"notes"],"style":"solid","color":"#101820","workers":0}'
disc-library --live-private-data-redaction status '{}'
disc-library --live-private-data-redaction preview '{"source":"session.mp4","frame":42,"output":"review.png","padding":5}'
disc-library --live-private-data-redaction apply '{"source":"session.mp4","output":"share.mp4","regions":[{"x":40,"y":60,"width":320,"height":48,"start_ms":500,"end_ms":3500}],"workers":4}'
disc-library --live-private-data-redaction configure '{"enabled":false,"protected_windows":[],"regions":[]}'
```

The setup is local to the shared studio settings store. An export override changes that job only. Use an empty list to clear saved selections. A successful export returns per-category mask counts, changed and total frame counts, dimensions, audio track count, rate, codec, worker selection, byte count and destination. Recognized strings and window titles stay out of reports and settings.

| Field | Meaning |
| --- | --- |
| `enabled` | Live studio and streaming protection. Default off. |
| `emails`, `phones`, `cards` | Independent detection switches. Each defaults on. |
| `protected_windows` | Positive desktop IDs in decimal or hexadecimal, or non-empty studio source IDs. The UI accepts comma-separated entries. |
| `regions` | Rectangles in source picture or live scene pixels, measured from top left. `x` and `y` are nonnegative; `width` and `height` are at least 1 pixel. A supplied `end_ms` must be greater than `start_ms`; start is inclusive and end exclusive, relative to presentation time. Omit both for every frame. At application time a rectangle is clipped to the current frame bounds. |
| `style`, `color` | `solid` (default), `pixelate` or `blur`. Solid defaults to opaque black, with six hexadecimal RGB digits. |
| `strength`, `padding` | Block size or blur radius in pixels (default 16, minimum 2, no configured maximum) and extra pixels around each mask (default 3, nonnegative, no configured maximum). |
| `contrast`, `min_height`, `tolerance` | Minimum local contrast difference (default 36, minimum 1, no configured maximum), minimum text height (default 5 pixels, minimum 1, no configured maximum), and allowed glyph difference (default 0.28, finite and nonnegative, no configured maximum). Contrast is measured as an 8-bit luma or RGB channel delta (0–255); a higher configured threshold is accepted but no glyph can meet it. Higher tolerance can increase false positives. |
| `workers` | Zero uses all available logical CPUs. Positive values select a worker count. The requested value is stored and passed unchanged to the row scheduler, which creates workers only for nonempty row stripes. |
| `source`, `output`, `overwrite` | Input recording and new path. Existing files require explicit replacement for each job. Publication occurs after the output is finished and checked. |
| `frame` | Zero-based preview frame, default 0. |
| `bitrate_kbps` | Export rate. Zero selects lossless coding, a positive value requests variable bitrate. The current codec contract represents this value as `u32`, so its representable range is 0 through 4,294,967,295 kbps. Uncompressed precision formats require zero. |

## Numeric parameter references

The values in this table are the operation's exact schema and validation boundaries. The contract and parser use the same values. Limits on `x`, `y`, `width`, `height`, and timed regions describe valid geometry and ordering; they do not cap the selectable frame area. During rendering, geometry is intersected with the current frame rectangle from `(0, 0)` through `(width, height)`. `strength`, `padding`, `contrast`, `min_height`, and `tolerance` have no configured upper limit. `workers: 0` selects all available logical CPUs; every positive worker count is stored and passed unchanged to the row scheduler, which only creates threads for nonempty row stripes.

The bitrate maximum is the representation limit of the current `u32` codec field (`u32::MAX`, exactly 4,294,967,295), not a smaller policy ceiling. See the Rust standard-library definition of [`u32::MAX`](https://doc.rust-lang.org/std/primitive.u32.html#associatedconstant.MAX).

Preview `frame` is zero-based and must identify a frame present in the source. Pixelation uses at least one tile along each nonempty region axis so regions smaller than `strength` remain covered. Alpha-bearing sources and sources above 12-bit precision use the uncompressed output path and require `bitrate_kbps` 0; the built-in encoder path handles up to 12-bit input.

## Detector numeric references

These classifier values describe recognition behavior; they are not ceilings on the user settings above.

| Stage | Exact value used |
| --- | --- |
| Luma | ITU-R BT.709-6 item 3.5 gives weights `0.2126`, `0.7152`, and `0.0722`. The detector uses the exact fixed-point approximation `[54, 183, 19] / 256` and maps the result to full-range eight-bit luma, so a measured delta is in `0..=255`. [ITU-R BT.709-6](https://www.itu.int/rec/R-REC-BT.709-6-201506-I/en) |
| 2D local sampling & thresholding | Tile size is `min(frame_extent, 4 × min_height)` on each axis, evaluated across its `3 × 3` tile neighborhood clipped to the frame. When luma contrast is below `contrast`, the RGB channel with the largest local range is used as a chromatic fallback. Each active tile runs 4 iterations of Ridler–Calvard iterative thresholding and requires bimodal separation at least `0.75 × contrast`, producing continuous soft ink coverage in `0..=255`. |
| Touching-glyph splitting | Non-solid foreground components (`fill_density < 0.72`, not spanning full frame height wider than tall, height at least `min_height`) wider than `0.75 × height` first separate wide flat upright mid-height connector plateaus spanning at least `max(3, height / 4)` columns (ink at most `height / 3`, vertical extent below `height / 2` and strictly interior to `0..height`) as standalone punctuation connectors (`-`). Remaining fused components use globally optimal width-weighted 1D dynamic programming segmentation (Casey & Lecolinet 1996) over candidate boundaries spaced by at least `max(1, height / 7)` (or `max(1, step / 2)` at local `seam_ink` minima) and segment widths `[max(2, height / 5), ceil(1.15 × height)]`, maximizing `∑ (width × ocr_score)` minus per-boundary cut cost `0.06 × height + 0.10 × seam_ink`, with slanted (`-0.25`, `+0.25`) fallback (`seam_ink <= 0.40 × height`) for fused runs wider than `1.25 × height` when no upright split is found. |
| Line grouping & orientation | Horizontal (0°/180°) and vertical (90° CCW/90° CW) line passes seed from tallest components first and search `height / 2` above and below the seed, rejecting height above `1.5 × seed_height`, width above `2 × seed_height`, and (for components at least `0.5 × seed_height`) center offset above `0.4 × seed_height`. Vertically stacked diacritics and dots merge against the preceding 2 glyphs when horizontal overlap is at least `0.5 × min_width`, vertical overlap is below `0.3 × min_height`, and combined height is at most `1.5 × seed_height`. Lines join gaps up to `1.5 × ref_height` and require at least 5 components, of which at least 3 meet `min_height`. Parallel line classification creates threads only for nonempty line chunks (`min(workers, line_count)`). Duplicate hits sharing at least 50% of the smaller hit's area are deduplicated; components overlapping at least 50% of an already-found hit skip touching-glyph splitting. |
| Arbitrary-angle deskewing | Remaining components (aspect at most `3:1`) are seeded largest-first to form oblique chains (`|ux| > 0.08`, `|uy| > 0.08`) within distance `[0.3, 2.5] × size`, scale ratio `0.4..=2.2`, perpendicular offset at most `0.80 × size`, and along-axis gap up to `2.0 × size` (at least 5 components, 3 meeting `min_height`), refined by a `2 × 2` PCA pass before re-growing along the exact line axis. Single elongated tilted blobs (`minor >= min_height`, `major >= 3 × min_height`, pixel count at least `max(16, 4 × min_height)`, principal eigenvalue ratio at least `4.0`, `|sin(2θ)| > 0.17`, thickness at least `0.8 × min_height`, length at least `2.5 × thickness`) are also deskewed. Each oblique strip adds a margin of `max(3.0, 0.5 × size)` pixels, resamples with bilinear interpolation at `-θ` (ink threshold `0.40`), recognizes horizontally at 0° and 180°, and maps back by `+θ` with the 1-pixel `2 × 2` bilinear support radius included on each strip edge. |
| Multi-feature glyph matching | Exact per-component continuous coverage bitmaps (with adjacent unowned anti-aliased fringe) are resampled to a `16 × 16` area-averaged grid with stroke estimate `max(1.0, 0.14 × height)`, height classes (`Desc` for `rel_bottom > 1.12`, `X` for `rel_top > 0.18` and span `< 0.80`, otherwise `Cap`), and matched against multi-style vector templates (regular, bold, italic, light, serif/alternates for Latin, Western diacritics, and Cyrillic), crisp bitmap templates (`5×7`, `8×8`, `6×9`, `3×5` micro-font, and accented `6×9`), and Arabic-Indic (`٠`–`٩`) and Devanagari (`०`–`९`) digit templates. Scoring combines normalized cross-correlation, bidirectional Chamfer distance transform, `4 × 4 × 4`-orientation HOG, horizontal/vertical projections, log aspect ratio, line-relative vertical bounds, enclosed-hole topology, component count (capped at 4 in the descriptor), and density. Distance is `1.0 − score` in `[0.0, 1.0]`. |
| Row baseline and dots | The reference height `h` is `sorted_heights[floor(2 × N / 3)]`. The baseline is `line_top + floor(2 × h / 3)`. A dot is shorter than `0.5 × h`, no wider than `0.5 × h`, and reaches the baseline. |
| Email glyphs | Supports ASCII (RFC 5322) and internationalized Unicode addresses (RFC 6531). An at-sign candidate must have height at least `0.8 × h`; a tolerance-based at-sign also requires `at <= tolerance`, `at <= best_distance + 0.25 × tolerance`, and width at least `0.7 × h`. Domain search requires at least 3 glyphs after `@`, joins gaps up to `0.75 × h` (or adjacent dots), requires at least one character following a domain dot, and stops left expansion at `:`. |
| Numeric glyphs | Require height at least `0.75 × h` and width at most `1.1 × h`. ASCII digits use `distance <= 1.35 × tolerance`, competitive margin `distance <= best_distance + 0.20 × tolerance` (or narrow `1` with width at most `0.55 × h`), and certainty `best is digit`, `distance <= 0.65 × tolerance`, or narrow `1` within `tolerance`. Arabic-Indic and Devanagari digit runs require `intl_distance <= best_distance + 0.25 × tolerance` and at least two distinct digit values. Numeric runs break at gaps above `1.5 × h`. |
| Number run | Require at least 7 digits and at least half of the digits to meet the certainty rule. Phone candidates are capped at 15 digits by [ITU-T E.164, Annex A.3.1.1](https://www.itu.int/rec/dologin_pub.asp?id=T-REC-E.164-202602-I%21%21PDF-E&lang=e&type=items#page=28). Payment card (PAN) candidates cover 10 through 19 digits per [ISO/IEC 7812-1](https://www.iso.org/standard/70484.html) and [ISO's PAN length overview](https://www.iso.org/news/2016/11/Ref2146.html), excluding international `+` or parenthesized phone syntax; 10- through 12-digit card candidates must pass the ISO/IEC 7812-1 Annex B Luhn check, while 13- through 19-digit candidates without phone syntax are conservatively covered. |

The detector performs local on-device OCR across both polarities and chromatic contrast boundaries, splits joined or tightly kerned characters, handles horizontal, vertical (90°/180°/270°), and arbitrarily tilted text lines, and matches multi-style typographic, micro-font, accented Latin, Cyrillic, Arabic-Indic, and Devanagari glyphs. Visually obscured, heavily distorted, or ambiguous content should still be verified in preview before sharing.

## Fixed implementation references

These values describe format conversion, bounded working buffers and representation checks. They do not cap user-selected regions, mask strength, padding, recognition tolerance, contrast or worker counts.

| Operation | Exact value and reason |
| --- | --- |
| RGB color | `color` is six hexadecimal digits, three 8-bit channels. Each channel is expanded exactly to `u16` by multiplying by 257 (`0x0101`), so 0 maps to 0 and 255 maps to 65,535. |
| Desktop window projection | Window edges are clipped to the capture interval `0..=extent` before scaling to output pixels. A zero capture extent has no usable projection and protects the complete nonempty output frame. |
| Pixelation | Tile count on each nonempty region axis is `ceil(axis_length / strength)`, so tiles cover the full region and do not exceed the requested block size. There is no upper limit on the configured tile size. |
| Blur | Radius `r` reads at most `2r + 1` samples per axis, clipped to the current protected region. The configured radius has no upper limit. |
| Recognition workspace | Recognition reserves 12 bytes per source pixel (and per deskewed strip pixel) for its raster, coverage, and component ownership workspace. This is accounting for the working allocation, not a frame-size refusal threshold. |
| Recorded-media workspace | The media path reserves `pixels × (48 + 10 × retained_frames)` bytes. The 48-byte per-pixel working allowance covers the active precision-picture and conversion work; non-streaming readers add 10 bytes for every source pixel retained in each frame. |
| Video look-ahead | The forward decoder requests 2 cached pictures, the current and next picture. This is a reader working pair, not a maximum on video duration. |
| Audio batch | Lossless audio is submitted in batches of 4,096 interleaved sample frames. Batch boundaries only limit temporary packet assembly; all samples are written. |
| AAC descriptor length | Extended `AudioSpecificConfig` payloads carried in an MP4 `ES_Descriptor` must satisfy `config.len() + 29 <= 0x0fff_ffff`, the 28-bit expandable length field limit in ISO/IEC 14496-1. |
| Stream redaction workspace | The streaming redaction path reserves 7 bytes per source pixel: `3/2` for source I420, 4 for BGRA and `3/2` for redacted I420. Arithmetic overflow is refused rather than wrapped. |
| Preview framebuffer | The UI preview stores four 8-bit channels, taking the high byte of each 16-bit display channel. This display conversion does not change the 16-bit PNG preview or recorded output. |
| Picture time | Nanoseconds are floored to the operation's millisecond region clock by division by 1,000,000; track ticks use the declared nonzero time scale. Clip frame-rate numerator and denominator must both be nonzero. A looping source repeats its presentation-time index by the frame count. Milliseconds convert to encoder microseconds by multiplying by 1,000, with overflow refused. |
| Picture duration | Each encoded sample duration must be a positive `u32` media-tick count. A value outside that representation is refused, not truncated. |
| Picture dimensions | Output width and height must each fit the MP4 writer's `u32` dimensions. A source dimension outside that representation is refused rather than narrowed. |
| Video output format | The built-in AVC path is selected for 8-bit input with even width and height and compatible 4:2:0 sampling. Odd dimensions use 4:4:4 for the precision path. Alpha-bearing input and input above 12-bit use uncompressed output and require `bitrate_kbps: 0`. |

Live masks precede program delivery. Recorded processing reads pictures in presentation order, retains the video clock and writes only the newly rendered picture track and audio. It does not copy the source video as an alternate track, subtitle text, attachments or authoring metadata. Compatible audio packets are remuxed. Other supported source containers use decoded sound with a lossless audio track. A failed or cancelled render discards its staged file.

## Research references

- [ITU-R BT.709-6](https://www.itu.int/rec/R-REC-BT.709-6-201506-I/en): Parameter values for the HDTV standards for production and international programme exchange (luma matrix coefficients).
- [ITU-T E.164](https://www.itu.int/rec/T-REC-E.164): The international public telecommunication numbering plan (15-digit maximum international number length).
- [ISO/IEC 7812-1](https://www.iso.org/standard/70484.html) and [ISO PAN length overview](https://www.iso.org/news/2016/11/Ref2146.html): Identification cards — numbering system and registration procedure (10–19 digit primary account number length and Annex B Luhn check digit).
- [RFC 5322](https://www.rfc-editor.org/rfc/rfc5322) and [RFC 6531](https://www.rfc-editor.org/rfc/rfc6531): Internet Message Format and SMTP Extension for Internationalized Email.
- T. W. Ridler and S. Calvard (1978), "Picture Thresholding Using an Iterative Selection Method," *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-8(8), pp. 630–632.
- G. Borgefors (1986), "Distance Transformations in Digital Images," *Computer Vision, Graphics, and Image Processing*, 34(3), pp. 344–371.
- N. Dalal and B. Triggs (2005), "Histograms of Oriented Gradients for Human Detection," *Proceedings of the IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 886–893.
- H. S. Baird (1987), "The Skew Angle of Printed Documents," *Proceedings of the SPSE 40th Symposium on Hybrid Imaging Systems*, pp. 21–24.
- R. G. Casey and E. Lecolinet (1996), "A Survey of Methods and Strategies in Character Segmentation," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 18(7), pp. 690–706.
