# Private data redaction

Open **Operations → Private data redaction**. Live protection starts off. A recorded preview or export always runs the selected masks, even when live protection is off.

1. Use **Windows** to list visible window IDs, displays and bounds. Select the windows to protect, then open **Live setup** to save. Check the ID again after reopening a window. The operating system can reuse an ID.
2. In **Live setup**, turn on live protection. Select email addresses, phone numbers, payment cards or a combination. Enter window IDs or studio source IDs separated by commas. Use **Regions** for a fixed area or an area visible for part of the video. Run the operation to save the setup.
3. Check **Status** and look at the studio preview. Protection follows the active settings during capture. When capturing a selected window directly, the entire picture is masked. In a desktop capture, the mask covers the part of the window inside the capture. If the window moves during a grab or enumeration is unavailable, protection covers the full grab. A selected studio source is masked before it is fitted into its layer.
4. For a recording, select **Preview** to write a PNG for one frame. Review the picture and adjust recognition or add regions. Select **Export** to write an MP4 or MOV. The original recording remains private and unchanged. Window identities are absent from ordinary recordings. Use timed regions to cover those windows in existing footage.

Choose **solid** for confidential information. Blur and pixelation retain some visual information, particularly with a small radius or block size. Automatic recognition can miss text and can mask unrelated numbers. Use source, window or region protection for content that must stay hidden. Review the actual output before sharing. Audio is retained, including any spoken private information.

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
| `contrast`, `min_height`, `tolerance` | Minimum local luminance difference (default 36, minimum 1, no configured maximum), minimum text height (default 5 pixels, minimum 1, no configured maximum), and allowed glyph difference (default 0.28, finite and nonnegative, no configured maximum). Contrast is measured as an 8-bit luma delta (0–255); a higher configured threshold is accepted but no glyph can meet it. Higher tolerance can increase false positives. |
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
| Local sampling | Partition width is `min(frame_width, 4 × min_height)`. Each partition's luma range is measured across that partition plus up to one partition on either side, clipped to the frame (at most 3 partition widths). |
| Glyph row | The reference height is the element at `floor(2 × glyph_count / 3)` in the sorted component heights. Candidate search extends `height / 4` above and below the seed. |
| Component geometry | Reject height above `1.5 × reference_height`, width above `2 × reference_height`, and, for components at least `0.5 × reference_height`, center offset above `0.4 × reference_height`. |
| Line grouping | Join components with a gap up to `1.5 × reference_height`. Require at least 5 components in a candidate line and at least 5 in a candidate group, of which at least 3 meet `min_height`. |
| Glyph signature | Sample a `9 × 14` grid (126 bits). Shape difference is Hamming distance divided by 126 plus aspect-ratio difference multiplied by 0.16. |
| Row baseline and dots | The baseline is `2/3 × reference_height`. A dot is shorter than `0.5 × reference_height`, no wider than `0.5 × reference_height`, and reaches the baseline. |
| Email glyphs | An at-sign candidate must have height at least `0.8 × reference_height`; a tolerance-based at-sign also requires width at least `0.9 × reference_height`. Domain search requires 3 glyphs after the at-sign and joins gaps up to `0.75 × reference_height` (or adjacent dots). |
| Numeric glyphs | Require height at least `0.75 × reference_height` and width no greater than the reference height. Distance checks use `1.35 × tolerance`, `0.45 × tolerance`, and `0.65 × tolerance`; a narrow `1` has width no greater than `0.5 × reference_height`. Numeric runs also break at gaps above `0.75 × reference_height`. |
| Number run | Require at least 7 digits and at least half of the digits to meet the recognizer's certainty rule. Phone candidates are capped at 15 digits by [ITU-T E.164, Annex A.3.1.1](https://www.itu.int/rec/dologin_pub.asp?id=T-REC-E.164-202602-I%21%21PDF-E&lang=e&type=items#page=28); card candidates use 12 through 19 digits, with the 19-digit maximum in [ISO/IEC 7812-1](https://www.iso.org/standard/70484.html) and [ISO's PAN length overview](https://www.iso.org/news/2016/11/Ref2146.html). |

The detector reads pixels of both polarities at local contrast boundaries and groups connected glyphs by line. It compares their normalized shapes with a local set of raster typefaces. It looks for an address separator with a domain, grouped phone digits and card-length numbers. A 12-digit card candidate must pass Luhn; longer payment-like runs are conservatively covered even when a digit is uncertain. The detector works best with horizontal, separated, high-contrast Latin text. Tiny, rotated, decorative, joined or heavily compressed text and visually ambiguous number groups need manual review.

## Fixed implementation references

These values describe format conversion, bounded working buffers and representation checks. They do not cap user-selected regions, mask strength, padding, recognition tolerance, contrast or worker counts.

| Operation | Exact value and reason |
| --- | --- |
| RGB color | `color` is six hexadecimal digits, three 8-bit channels. Each channel is expanded exactly to `u16` by multiplying by 257 (`0x0101`), so 0 maps to 0 and 255 maps to 65,535. |
| Desktop window projection | Window edges are clipped to the capture interval `0..=extent` before scaling to output pixels. A zero capture extent has no usable projection and protects the complete nonempty output frame. |
| Pixelation | Tile count on each nonempty region axis is `ceil(axis_length / strength)`, so tiles cover the full region and do not exceed the requested block size. There is no upper limit on the configured tile size. |
| Blur | Radius `r` reads at most `2r + 1` samples per axis, clipped to the current protected region. The configured radius has no upper limit. |
| Recognition workspace | Recognition reserves 12 bytes per source pixel for its raster and component workspace. This is accounting for the working allocation, not a frame-size refusal threshold. |
| Recorded-media workspace | The media path reserves `pixels × (48 + 10 × retained_frames)` bytes. The 48-byte per-pixel working allowance covers the active precision-picture and conversion work; non-streaming readers add 10 bytes for every source pixel retained in each frame. |
| Video look-ahead | The forward decoder requests 2 cached pictures, the current and next picture. This is a reader working pair, not a maximum on video duration. |
| Audio batch | Lossless audio is submitted in batches of 4,096 interleaved sample frames. Batch boundaries only limit temporary packet assembly; all samples are written. |
| Stream redaction workspace | The streaming redaction path reserves 7 bytes per source pixel: `3/2` for source I420, 4 for BGRA and `3/2` for redacted I420. Arithmetic overflow is refused rather than wrapped. |
| Preview framebuffer | The UI preview stores four 8-bit channels, taking the high byte of each 16-bit display channel. This display conversion does not change the 16-bit PNG preview or recorded output. |
| Picture time | Nanoseconds are floored to the operation's millisecond region clock by division by 1,000,000; track ticks use the declared nonzero time scale. Clip frame-rate numerator and denominator must both be nonzero. A looping source repeats its presentation-time index by the frame count. Milliseconds convert to encoder microseconds by multiplying by 1,000, with overflow refused. |
| Picture duration | Each encoded sample duration must be a positive `u32` media-tick count. A value outside that representation is refused, not truncated. |
| Picture dimensions | Output width and height must each fit the MP4 writer's `u32` dimensions. A source dimension outside that representation is refused rather than narrowed. |
| Video output format | The built-in AVC path is selected for 8-bit input with even width and height and compatible 4:2:0 sampling. Odd dimensions use 4:4:4 for the precision path. Alpha-bearing input and input above 12-bit use uncompressed output and require `bitrate_kbps: 0`. |

Live masks precede program delivery. Recorded processing reads pictures in presentation order, retains the video clock and writes only the newly rendered picture track and audio. It does not copy the source video as an alternate track, subtitle text, attachments or authoring metadata. Compatible audio packets are remuxed. Other supported source containers use decoded sound with a lossless audio track. A failed or cancelled render discards its staged file.

## Research references

- [Text actions in screen capture](https://support.microsoft.com/en-gb/windows/apps/use-snipping-tool-to-capture-screenshots) documents automatic email and phone redaction.
- [Image inspection and redaction](https://docs.cloud.google.com/sensitive-data-protection/docs/concepts-image-redaction) describes locating text in pixels and replacing the affected rectangles with opaque color.
- [Sensitive data during screen sharing](https://getscreenmask.com/) describes card check digits and best-effort detection.
- [Screen recording privacy controls](https://securescreenshot.com/features) describes scanning each frame locally before storage and reviewing the result.
- [Individual window protection](https://hushglass.com/) illustrates masking selected desktop windows in a shared view.
