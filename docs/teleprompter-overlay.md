# Teleprompter overlay

In Operations, choose **Teleprompter overlay** to scroll a script over a video,
render a still preview, or run a live scrolling session.

- **Report** resolves saved defaults and request overrides without writing media.
- **Preview** composites the script at `at_ms` over either the first decoded
  frame of `source` or a neutral checkerboard (`width` × `height`) and writes a
  PNG to `output`. Existing files are protected unless `overwrite` is true.
- **Render** burns the scrolling script into a new MP4 or MOV video using H.264
  or HEVC while preserving all original audio tracks, timing (unless `fps` is
  set), colour metadata, and 10-bit HEVC precision. Cancel discards staged
  output without touching an existing destination.
- **Start**, **Pause**, **Resume**, **Restart**, **Status**, and **Stop** drive
  a named live session (`session`) and publish transparent RGBA PNG frames on
  the session clock. The Operations UI refreshes live pixels on the session
  frame rate.

## Command and RPC

Pass the same JSON object to `--teleprompter-overlay` or the
`teleprompter_overlay` RPC tool. The action defaults to `report`.

```sh
disc-library --teleprompter-overlay '{"action":"report"}'
disc-library --teleprompter-overlay '{"action":"preview","output":"preview.png","text":"Opening line","width":1280,"height":720}'
disc-library --teleprompter-overlay '{"action":"render","source":"studio.mp4","output":"prompter.mp4","text":"Line one\nLine two","codec":"h264","container":"mp4"}'
disc-library --teleprompter-overlay '{"action":"start","session":"desk","text":"Welcome back","width":1920,"height":1080,"fps":60}'
disc-library --settings-set 'teleprompter_overlay.bitrate_kbps=12000'
```

| Saved control | Default | Meaning |
| --- | ---: | --- |
| `font_size` | `6` | Integer glyph scale of the built-in 5×7 script font (`>= 1`). |
| `line_spacing` | `1.25` | Positive baseline spacing in multiples of glyph height. |
| `speed` | `1.0` | Non-negative scroll speed in lines per second (`0` holds still). |
| `text_color` | `#FFFFFF` | Script colour as `#RRGGBB` or `#RRGGBBAA`. |
| `background_color` | `#000000` | Prompter band colour as `#RRGGBB` or `#RRGGBBAA`. |
| `text_opacity` | `1.0` | Script alpha opacity in `[0, 1]`. |
| `background_opacity` | `0.55` | Prompter band alpha opacity in `[0, 1]`. |
| `margin_left`, `margin_right`, `margin_top`, `margin_bottom` | `48` each | Prompter area margins in pixels (`>= 0`). |
| `alignment` | `center` | Horizontal alignment inside the prompter area (`left`, `center`, `right`). |
| `mirror` | `false` | Horizontal mirror for beam-splitter glass prompters. |
| `start_delay_ms` | `0` | Delay in milliseconds before scrolling starts. |
| `loop_script` | `false` | Wrap scroll position back to the first line after the final line. |
| `fps`, `fps_den` | `0`, `1` | Rational frame rate (`fps / fps_den`). `fps = 0` preserves source timing for render and uses `30/1` fps for live display. |
| `codec` | `h264` | Output video codec (`h264` or `hevc`). |
| `container` | `mp4` | Output container (`mp4` or `mov`). |
| `bitrate_kbps` | `8000` | Target video bitrate in kbps (`>= 1`). |

Per-run fields also include `source`, `output`, `script`, `session`, `text`,
`at_ms`, `width` (default `1920`), `height` (default `1080`), `quality`,
`duration_ms`, `workers` (`0` = automatic across all available CPU cores under
the shared R4 multicore baseline in `src/media_pipeline/compute.rs`; a positive
count is honoured as requested without clamping to core count under the shared
R16 resource policy in `src/memory_budget.rs`), `overwrite` (default `false`),
and `yolo` (default `false`; selects `MemoryPolicy::Yolo` from
`src/memory_budget.rs`, lifting software memory ceilings and using all available
host resources when `workers` is `0`).

## Exact numeric bounds and reference values

Operational parameters (`font_size`, `line_spacing`, `speed`, `margin_*`,
`width`, `height`, `fps`, `fps_den`, `bitrate_kbps`, `duration_ms`, `workers`)
carry no artificial ceilings. Every retained numeric bound, clamp, minimum, or
maximum corresponds to an exact standard, format, or mathematical reference:

| Quantity | Bound / Value | Reference |
| --- | --- | --- |
| `text_opacity`, `background_opacity`, composited alpha | `[0.0, 1.0]` | Porter & Duff (1984) / ISO/IEC 15948 normalized alpha range (`0` = transparent, `1` = opaque). |
| `quality`, H.264 `qp_min`..=`qp_max` | `0..=51` | ITU-T H.264 §7.4.2.2 / §7.4.3 and ITU-T H.265 §7.4.3.3.1 8-bit luma quantization parameter (QP) range. |
| H.264 bit-depth check | `<= 8` bits (`> 8` selects HEVC) | ITU-T H.264 Annex A Baseline/Main/High 8-bit profile (`bit_depth_luma_minus8 = 0`); ITU-T H.265 Annex A.3.3 Main 10 for 10-bit preservation. |
| 8-bit RGB / YCbCr / alpha coverage clamp | `[0, 255]` (`u8::MIN..=u8::MAX`) | ITU-T H.273 §8.3 8-bit unsigned sample range. |
| Narrow-range YCbCr scaling | Y `16..=235` (span `219`), Cb/Cr `16..=240` (centre `128`, span `224`) | ITU-R BT.601-7, ITU-R BT.709-6, ITU-R BT.2020-2, and ITU-T H.273 §8.3. |
| Luma matrix coefficients `(Kr, Kb)` | BT.601 `(0.299, 0.114)`, BT.709 `(0.2126, 0.0722)`, BT.2020 NCL `(0.2627, 0.0593)`; H.273 matrix codes `{1, 5, 6, 9}` | ITU-T H.273 / ISO/IEC 23091-2 Table 4, ITU-R BT.601-7, BT.709-6, BT.2020-2. |
| Untagged colour-matrix width fallback | `width >= 1280` -> BT.709 (`1`), else BT.601 (`6`) | SMPTE ST 296 / ITU-R BT.709-6 HD minimum horizontal active raster width (`1280` px). |
| Native-depth YUV sample quantization | `[0, 2^bit_depth - 1]` (`0..=255` for 8-bit, `0..=1023` for 10-bit) | ITU-T H.264 §6.2 / ITU-T H.265 §6.2 unsigned sample representation. |
| Chroma subsampling stride (`SubWidthC`, `SubHeightC`) | `>= 1`: 4:2:0 `(2, 2)`, 4:2:2 `(2, 1)`, 4:4:4 `(1, 1)` | ITU-T H.264 Table 6-1 / ITU-T H.265 Table 6-1. |
| Preview 8-to-16-bit RGB scaling | `257` (`u16::MAX / u8::MAX = 65535 / 255`) | ISO/IEC 15948 §12.5 linear sample depth scaling. |
| Built-in font glyph height | `7 * font_size` | Exact 7-row bitmap height of the built-in 5×7 glyph face in `src/motion_graphics.rs`. |
| Integer field upper bound & MP4 sample count | `0..=u32::MAX` (`4,294,967,295`), positive fields `1..=u32::MAX` | Rust `u32` and ISO/IEC 14496-12 §8.4.2 (`mdhd`), §8.6.1.2 (`stts`), §8.7.3.2 (`stsz` `unsigned int(32)` `sample_count`). |
| MP4 `AudioSampleEntry` header length & `stsd` `entry_count` | base `28` B (v0), `44` B (v1), `64` B (v2); `entry_count == 1` | ISO/IEC 14496-12 §8.5.2 & §12.2.3; Apple QuickTime `SoundSampleDescription` v0/v1/v2. |
| MP4 `AudioSampleEntry.samplerate` | `<= 0xFFFF` (`u16::MAX = 65535`); writes `0` above `u16::MAX` | ISO/IEC 14496-12 §12.2.3 16.16 unsigned fixed-point `samplerate` field (higher rates use the `mdhd` media clock). |
| MP4 `DecoderConfigDescriptor.avgBitrate` | `0..=u32::MAX` bits/s (`0` when duration is zero) | ISO/IEC 14496-1 §7.2.6.6 `unsigned int(32)` `avgBitrate`. |
| MP4 `mdhd` timescale & `elst` v1 `media_time` | timescale `>= 1`; `media_start <= i64::MAX` | ISO/IEC 14496-12 §8.4.2 non-zero timescale; §8.6.6 signed `int(64)` `media_time`. |
| Parallel worker dispatch | `default_workers >= 1`; at most `rows` chroma-row bands | Shared R4 multicore baseline (`src/media_pipeline/compute.rs`) and R16 resource policy (`src/memory_budget.rs`); indivisible chroma row count. |
| Live frame pacing | `1_000_000_000` ns/s | SI definition `1 s = 10^9 ns`. |
| Line wrap / glyph / buffer bounds | `>= 1` char per line, `>= 1` px raster unit, `[0, rows)` / `[0, bits)` texel bounds, `[0, len)` slice bounds | Mathematical termination and memory-safety invariants for in-bounds rasterization and compositing. |
