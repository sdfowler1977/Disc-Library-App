# Playback preview thumbnails

In Operations, choose **Playback preview thumbnails**, select a video source,
and pick an action: `generate`, `regenerate`, `cancel`, `export`, `lookup`, or
`status`.

A preview set lives in the configured output folder (or `<stem>_previews` beside
the source when `output_dir` is empty) and consists of one thumbnail per chapter
start (when `chapter_thumbnails` is enabled), timestamped interval thumbnails
across the selected range, and the index file (`preview_index.json` by default).
Every image is rendered on the active multicore compute topology with one reader
per worker and encoded through the built-in PNG, JPEG, or WebP encoders.

## Command and RPC

The CLI flag `--playback-preview-thumbnails` and the served MCP tool
`playback_preview_thumbnails` accept the same JSON fields and inherit saved
defaults from the `playback_preview_thumbnails.*` settings namespace.

```sh
disc-library --playback-preview-thumbnails '{"action":"generate","source":"movie.mov","interval_seconds":5.0}'
disc-library --playback-preview-thumbnails '{"action":"status","source":"movie.mov"}'
disc-library --playback-preview-thumbnails '{"action":"regenerate","source":"movie.mov"}'
disc-library --playback-preview-thumbnails '{"action":"lookup","source":"movie.mov","position_ms":12500}'
disc-library --playback-preview-thumbnails '{"action":"export","source":"movie.mov","sheet_rows":4,"sheet_columns":5}'
disc-library --playback-preview-thumbnails '{"action":"cancel","source":"movie.mov"}'
```

## Preview set integrity and regeneration

A preview set is complete and current only when all of the following hold:

1. The index records `complete: true`, `cancelled: false`, `planned_previews > 0`,
   and `entries.len() == planned_previews`.
2. The index matches the requested source path, byte length, and full-file
   SHA-256 content digest (`content_digest`), so same-size edits anywhere in the
   source invalidate the set.
3. Every preview file referenced by the index has a single plain file name
   inside the preview folder, exists as a non-empty regular file, can be opened
   and read, and begins with the expected image format header:
   - PNG: 8-byte signature `\x89PNG\r\n\x1a\n` (ISO/IEC 15948, Section 5.2).
   - JPEG: 3-byte SOI (`0xFF 0xD8`) plus leading marker prefix (`0xFF`)
     (ITU-T T.81 / ISO/IEC 10918-1).
   - WebP: 12-byte `RIFF....WEBP` container header (RFC 9649, Section 3).

If any referenced preview file is missing, empty, unreadable, or corrupt:

- `status` reports `complete: false` and `up_to_date: false`.
- `regenerate` rebuilds the full set in a staging folder and swaps it atomically
  without requiring `force: true`.
- `lookup` and `export` return a scoped error without modifying existing files.
- The player refuses to load the incomplete set, and if an already-loaded image
  fails to decode because its file disappeared or became corrupt, the player
  drops the broken preview strip instead of rendering partial blank tiles.

## Memory budgets and caching

Generation, sheet export, and player thumbnail decoding all reserve live host
memory leases through the shared memory budget ledger:

- **Standard mode**: caps resident usage at 50% of measured usable host RAM.
- **Performance mode**: allows up to measured usable host RAM while preserving
  cancellation and allocation-failure recovery.
- **YOLO mode**: lifts software memory and cache caps while keeping live leases
  and fallible allocation recovery (`try_reserve_exact`).

`playback_preview_thumbnails.cache_max_bytes` configures the player LRU cache
budget (`0` uses automatic host memory headroom; positive values accept up to
`u64::MAX` and are bounded by the active memory ceiling outside YOLO mode).

## Reference bounds and format limits

Every fixed numeric limit retained in the implementation corresponds to a
published specification, type representation, or container geometry:

| Quantity | Value | Reference |
| --- | --- | --- |
| Millisecond fields (`start_ms`, `end_ms`, `position_ms`, `interval_ms`) | `0..=u64::MAX` (`2^64 - 1`); float rejection at `18_446_744_073_709_551_616.0` | Exact IEEE 754 binary64 representation of `2^64` (`u64::MAX + 1`); `interval_ms` requires rounding to at least `1` ms for strict forward progress |
| Positive geometry/count fields (`thumbnail_width`, `label_px`, `sheet_rows`, `sheet_columns`) | `1..=u32::MAX` | Positive domain matching `Rule::PositiveU32`; zero is rejected rather than clamped |
| Aspect-derived thumbnail height | `>= 1` px, `<= u32::MAX` | ISO/IEC 15948, Section 11.2.2 (positive image height) |
| PNG dimensions and chunk length (`try_encode`) | `<= 2_147_483_647` (`2^31 - 1`) | ISO/IEC 15948, Sections 5.3 and 11.2.2 |
| PNG stored DEFLATE block size and framing | `65_535` bytes max block, `5`-byte block header, `6`-byte zlib wrapper | RFC 1951, Section 3.2.4; RFC 1950, Section 2.2 |
| PNG fixed container framing | `57` bytes (`8` signature + `25` IHDR + `12` IDAT framing + `12` IEND) plus exact `tEXt` lengths | ISO/IEC 15948, Sections 5.2, 5.3, 11.2.2, 11.2.5 |
| JPEG dimensions (`encode_canvas`) | `<= 65_535` (`u16::MAX`) | ITU-T T.81 (ISO/IEC 10918-1), Table B.2 (16-bit SOF0 width/height) |
| BMP dimensions (`encode_canvas`) | `<= 2_147_483_647` (`i32::MAX`) | Microsoft `BITMAPINFOHEADER` signed 32-bit `biWidth`/`biHeight` |
| WebP lossless dimensions | `<= 16_384` | RFC 9649, Section 3 (14-bit VP8L dimension encoding) |
| Player chapter strip width | `640` DIP | Matches the `640 x 360` DIP preview viewport width in `src/dialogs.rs` |
| Player chapter tile minimum width | `24` DIP | W3C WCAG 2.2, Success Criterion 2.5.8 Target Size (Minimum): `24 x 24` DIP |
| Player chapter tile maximum width | `64` DIP | ITU-R BT.709 / SMPTE ST 274 16:9 aspect width at `36` DIP tile height (`36 * 16 / 9 = 64` DIP) |
| Player chapter strip navigation button width | `28` DIP | Exceeds W3C WCAG 2.2 SC 2.5.8 `24` DIP minimum pointer target |
| Scrub bar hover hit band | `preview_viewport::geometry().scrub_grab` | Read from the declared preview viewport widget geometry |
| Hover preview bubble dimensions | `3` DIP min image height (`2` DIP border + `1` DIP interior) up to exact viewport height above transport row | Bounded solely by preview viewport container geometry |
| Sheet page number zero-padding | Minimum `2` digits (`01`..`99`), expanding automatically for `>= 100` pages | Formatting width only; no upper cap or truncation |
| Worker and export peak memory estimates | Source frame `24` B/px + cell `4x` + `1 MiB` worker overhead; sheet canvas `4` B/px + format encoder (`7` PNG / `5` JPEG / `8` WebP / `6` BMP & QOI) + cell `8` B/px + thumbnail decode `16` B/px | Exact per-pixel buffer layout accounting for host memory budget reservation |
