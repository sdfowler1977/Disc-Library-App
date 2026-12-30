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
| `protected_windows` | Desktop IDs in decimal or hexadecimal, or studio source IDs. The UI accepts comma-separated entries. |
| `regions` | Rectangles in source picture or live scene pixels, measured from top left. Each requires `x`, `y`, `width` and `height`. Optional `start_ms` is inclusive and `end_ms` exclusive, relative to presentation time. Omit both for every frame. |
| `style`, `color` | `solid` (default), `pixelate` or `blur`. Solid defaults to opaque black, with six hexadecimal RGB digits. |
| `strength`, `padding` | Block size or blur radius in pixels (default 16, minimum 2) and extra pixels around each mask (default 3). |
| `contrast`, `min_height`, `tolerance` | Minimum local luminance difference (1–255, default 36), minimum text height (default 5 pixels) and allowed glyph difference (0–1, default 0.28). Higher tolerance can increase false positives. |
| `workers` | Zero uses all available logical CPUs. Positive values select a worker count. Independent rows are split across that many workers when there is enough work. |
| `source`, `output`, `overwrite` | Input recording and new path. Existing files require explicit replacement for each job. Publication occurs after the output is finished and checked. |
| `frame` | Zero-based preview frame, default 0. |
| `bitrate_kbps` | Export rate. Zero selects lossless coding, a positive value requests variable bitrate. Uncompressed precision formats require zero. |

The detector reads pixels of both polarities at local contrast boundaries and groups connected glyphs by line. It compares their normalized shapes with a local set of raster typefaces. It looks for an address separator with a domain, grouped phone digits and card-length numbers. A check digit helps identify card numbers. Long payment-like runs are conservatively covered even when a digit is uncertain. The detector works best with horizontal, separated, high-contrast Latin text. Tiny, rotated, decorative, joined or heavily compressed text and visually ambiguous number groups need manual review.

Live masks precede program delivery. Recorded processing reads pictures in presentation order, retains the video clock and writes only the newly rendered picture track and audio. It does not copy the source video as an alternate track, subtitle text, attachments or authoring metadata. Compatible audio packets are remuxed. Other supported source containers use decoded sound with a lossless audio track. A failed or cancelled render discards its staged file.

## Research references

- [Text actions in screen capture](https://support.microsoft.com/en-gb/windows/apps/use-snipping-tool-to-capture-screenshots) documents automatic email and phone redaction.
- [Image inspection and redaction](https://docs.cloud.google.com/sensitive-data-protection/docs/concepts-image-redaction) describes locating text in pixels and replacing the affected rectangles with opaque color.
- [Sensitive data during screen sharing](https://getscreenmask.com/) describes card check digits and best-effort detection.
- [Screen recording privacy controls](https://securescreenshot.com/features) describes scanning each frame locally before storage and reviewing the result.
- [Individual window protection](https://hushglass.com/) illustrates masking selected desktop windows in a shared view.
