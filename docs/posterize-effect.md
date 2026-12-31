# Posterize effect

In **Operations → Posterize effect**, choose a source picture or clip and a
different output path. Set the channel level count, dither mode, strength,
and (for timed clips) optional keyframes and active time range. The panel
shows a live before-and-after preview of the first frame before you run the
operation.

Stills carry no timeline, so the clip range controls stay hidden for still
sources and the still is always reduced in full. Timed clips expose
`start_seconds` and `end_seconds`; frames outside the active range are passed
through unchanged in both the render and the first-frame preview.

## Command and RPC

Pass the same JSON object to `--posterize-effect` or the served
`posterize_effect` MCP tool:

```sh
disc-library --posterize-effect '{"source":"frame.ppm","output":"posterized.ppm","levels":4,"dither":"none"}'
disc-library --posterize-effect '{"source":"frame.png","output":"flat.png","levels":1,"dither":"none","strength":1.0}'
disc-library --posterize-effect '{"source":"clip.mp4","output":"banded.mov","levels":6,"dither":"ordered","start_seconds":0.5,"end_seconds":4.0}'
disc-library --settings-set 'posterize_effect={"levels":6,"dither":"ordered","strength":0.85}'
```

## Controls and numeric bounds

Every numeric bound enforced by the engine, CLI, RPC schema, and saved
defaults matches a concrete mathematical, format, or published reference
value:

| Control | Default | Bound | Exact reference value |
| --- | ---: | --- | --- |
| `levels` | `6` | `>= 1`, no upper cap (`u32`, up to `4_294_967_295`) | Published posterize minimum is `1` level per colour channel (`0` levels cannot represent any colour). No artificial ceiling (64, 256, 65536, and higher values for high-depth sources are accepted). |
| `dither` | `none` | `none`, `ordered`, `floyd_steinberg` | Discrete mode enumeration; `ordered` uses the published 8×8 Bayer matrix (`0..=63` over `64` cells); `floyd_steinberg` uses the published `7/16`, `3/16`, `5/16`, `1/16` kernel (sum `16/16 = 1.0`). |
| `strength` | `1.0` | `0.0..=1.0` | Closed unit interval `[0, 1]` for linear dry/wet interpolation `original + strength * (quantized - original)` (`0` = original, `1` = fully quantized). |
| `keyframes[].time_ms` | — | `>= 0` (`u64`) | Source timeline origin starts at `0 ms` (frame 0). No upper cap. |
| `keyframes[].levels` | — | `>= 1`, no upper cap (`u32`) | Same minimum (`1`) and uncapped upper domain as top-level `levels`. |
| `keyframes[].strength` | — | `0.0..=1.0` | Same closed unit interval `[0, 1]` as top-level `strength`. |
| `start_seconds` | `0.0` | `>= 0.0` | Source timeline origin starts at `0.0 s` (frame 0). No upper cap. |
| `end_seconds` | none | `>= 0.0` and `>= start_seconds` | Non-negative timeline bound forming a non-inverted closed interval `[start_seconds, end_seconds]`. |
| `workers` | `0` | `>= 0` (`usize`) | `0` selects automatic scheduling from the active resource policy; positive values select an explicit worker count (runtime execution clamps only to `>= 1` worker and at most row count / frame count so no empty band or batch is spawned). |
| `bitrate_kbps` | `8000` | `1..=u32::MAX` (`4_294_967_295`) | Positive 32-bit unsigned bitrate in kilobits per second for bitrate-controlled video encoders. |

## Quantization, precision, and internal sample bounds

- **Single-level quantization (`levels == 1`):** Every red, green, and blue
  channel quantizes to the single midpoint tone `(maximum * 0.5).round()`
  (`128` in 8-bit `[0, 255]`, `32768` in 16-bit `[0, 65535]`), which is the
  minimum-MSE representative of the full channel interval and narrows
  consistently (`narrow(32768) == 128`). Alpha is preserved untouched, and
  `strength` blends linearly between the original channel and the midpoint.
- **Multi-level ladder (`levels >= 2`):** Each RGB channel quantizes onto the
  uniform ladder spanning `[0, maximum]` with step
  `maximum / (levels - 1)`, rounding to the nearest rung and clamping to the
  exact channel sample domain:
  - 8-bit unsigned samples: `[0, 255]` (`u8::MIN..=u8::MAX`, ISO/IEC 15948
    PNG 8-bit and Netpbm P6 maxval `255`).
  - 16-bit unsigned samples: `[0, 65535]` (`u16::MIN..=u16::MAX`, ISO/IEC
    15948 PNG 16-bit and Netpbm P6 maxval `65535`). Both 16-bit PNG and
    16-bit P6 PPM stills render in full 16-bit precision and write 16-bit PNG
    or 16-bit P6 PPM (`maxval = 65535`) output.
- **Alpha preservation and preview scaling:** Alpha is never quantized (opaque
  defaults are `u8::MAX = 255` in 8-bit and `u16::MAX = 65535` in 16-bit). When
  building the 8-bit live preview from a 16-bit decoded frame, alpha converts
  using the exact rounding ratio `((sample + 128) / 257)` (`65535 / 255 = 257`,
  half-up bias `128 = 257 / 2`).
- **Frame timestamps and duration narrowing:** Both the 8-bit and high-depth
  clip paths compute each frame's timeline position using the shared rational
  nearest-millisecond formula `frame_time_ms(frame, (fps_num, fps_den)) =
  floor((frame * 1000 * fps_den + fps_num / 2) / fps_num)` (half-up rounding,
  e.g. frame 1 at `24/1` fps = `42 ms`), so `start_seconds`, `end_seconds`,
  and keyframe boundaries match identically across bit depths. Frame
  timestamps (`frame_time_ms`) and measured elapsed durations (`elapsed_ms`)
  narrow from `u128` to `u64` by saturating at `u64::MAX`
  (`18_446_744_073_709_551_615`) so extreme values cannot silently wrap around.
- **Image geometry bounds:** Still and clip dimensions narrow to `u32`
  (`u32::MAX = 4_294_967_295`, ISO/IEC 15948 PNG IHDR 32-bit unsigned width
  and height).
- **High-depth clip streaming:** High-depth clips stream sequentially with a
  2-frame reader cache (current + lookahead slot for zero-radius per-frame
  quantization).

## Research references

The posterize engine is implemented from scratch against published algorithms
and standards:

- Uniform scalar quantization and single-level midpoint quantization over the
  channel domain `[0, maximum]`, with minimum level count `1` matching
  published posterize operation interfaces.
- Dispersed-dot 8×8 ordered dithering matrix (`0..=63` normalized by
  `(threshold + 0.5) / 64.0 - 0.5`): B. E. Bayer, "An Optimum Method for
  Two-Level Rendition of Continuous-Tone Pictures", *IEEE International
  Conference on Communications*, 1973, pp. 26-11–26-15.
- Spatial error diffusion (`7/16` right, `3/16` bottom-left, `5/16` bottom,
  `1/16` bottom-right): R. W. Floyd and L. Steinberg, "An Adaptive Algorithm
  for Spatial Greyscale", *Proceedings of the Society for Information
  Display*, vol. 17, no. 2, 1976, pp. 75–77.
- 8-bit (`0..=255`) and 16-bit (`0..=65535`) sample domains: ISO/IEC 15948
  (PNG) and Netpbm P6 binary PPM.
