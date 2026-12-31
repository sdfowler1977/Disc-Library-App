# PCX memory accounting

The PCX codec (`src/pcx.rs`), preview decoder (`src/preview_stills.rs`), and
image-sequence exporter and importer (`src/pcx_sequence.rs`) reserve every
working and retained host-memory buffer against the shared resource ledger
before allocating, using fallible reservations (`try_reserve_exact` /
`try_reserve`) and RAII `HostMemoryLease` lifetimes.

## Tracked lifetimes

- **Codec encode and decode (`src/pcx.rs`)**: `Encoded` and `Decoded` expose
  their public `bytes: Vec<u8>` and `image: Image` buffers alongside their
  `HostMemoryLease` (declared so buffers drop before leases release). Both
  types implement `Clone` using `record_host_memory` so infallible copies
  record their allocated capacity in the shared ledger without removing
  cloning, while `try_clone` provides budget-checked pre-allocation cloning.
  Callers retain mutable access through `bytes` / `bytes_mut` and `image` /
  `image_mut` (with the RAII guards reconciling capacity changes on drop via
  `sync_memory_accounting`), owned extraction through `into_bytes` /
  `into_image` or field moves, and checked peak-reserving mutators
  (`replace_image`, `set_rgb`, `set_alpha`, `ensure_alpha`, `clear_alpha`).
  `Palette8` quantisation reserves its deduplication vectors, `HashMap`
  buckets (including transient rehash peaks), and in-place median-cut working
  arrays.
- **Sequence export and import (`src/pcx_sequence.rs`)**:
  - `export` scales worker concurrency against `export_slot_bytes` (combining
    reader/conversion buffers and `pcx::encode_peak_bytes`), leases the output
    file list via `reserve_files`, and transfers that lease into `Report` so
    `Report.files` remains tracked through `Report::to_json` until `Report` is
    dropped.
  - `import` reserves every candidate path before allocation in
    `collect_pcx_files`, streams PCX decoding through `pcx::decode_file`,
    leases each import sample buffer, and transfers the file-list lease into
    `Report` until `Report` is dropped.
  - `Manifest` reserves the raw file buffer, all `BTreeMap<String, String>`
    nodes and entry strings (including escaped keys and digests before
    decoding), the explicit container nesting stack inside
    `JsonScanner::skip_value` (with fallible `try_reserve_exact` and transient
    reallocation peak accounting), and the streaming write buffer in
    `BudgetedFileWriter`. Memory-budget and allocation refusals propagate
    through `Manifest::load_lenient` without being swallowed.

## Manifest write buffer setting

The setting `pcx_sequence.manifest_write_buffer_bytes` (also exposed in the
Operations panel, CLI, and RPC schema for `pcx_sequence`) configures the
streaming write buffer used when saving `.pcx-sequence.json` and file-sidecar
manifests:

- `0` selects automatically from the active resource mode and any configured
  `compute.io_chunk_bytes` override.
- Any positive unsigned 64-bit integer is honoured directly with no upper cap
  (bounded only by the exact serialized manifest length so small manifests do
  not reserve unused headroom).
- In **YOLO** resource mode, software buffer caps are lifted so the full
  manifest writes in a single pass (`serialized_len.max(1)`).

## Reference numeric values

Every fixed numeric constant in the PCX memory-accounting implementation derives
from an external format specification, language standard library layout, or
platform/policy default rather than an arbitrary truncation cap:

| Symbol / expression | Value | Reference |
| --- | --- | --- |
| `width`, `height`, `bytes_per_line` limit (`src/pcx.rs`) | `u16::MAX` (65,535), even `bytes_per_line` | ZSoft PCX Technical Reference Manual Rev. 5: 16-bit unsigned header coordinates (`Xmin`/`Xmax`/`Ymin`/`Ymax`) and even `BytesPerLine` |
| RLE run length and escape threshold (`src/pcx.rs`) | max run `63` (`0x3F`), escape `>= 0xC0`, worst-case `2x` expansion | ZSoft PCX Technical Reference Manual Rev. 5: top two bits `11` (`0xC0`) mark a 6-bit run count; single bytes `>= 0xC0` encode as 2 bytes |
| `MAX_RGB24_COLOURS` (`src/pcx.rs`) | `1 << 24` (16,777,216) | ZSoft PCX Technical Reference Manual Rev. 5: 24-bit RGB colour space (`3 x 8` bits) |
| `QUANTISE_INITIAL_CAPACITY` (`src/pcx.rs`) | `PALETTE_COLOURS` (`256`) | ZSoft PCX Technical Reference Manual Rev. 5: 256-colour VGA palette trailer |
| `hash_map_buckets` / `hash_map_bytes` / `hash_map_usable_capacity` (`src/pcx.rs`) | min `4` buckets, `7/8` load factor (`buckets - 1` for `< 8`), `+ 1` control byte/bucket, `+ 32` SIMD tail | Rust `std::collections::HashMap` (`hashbrown` SwissTable `RawTable` layout; 32-byte tail covers AVX2 32-byte and SSE2/NEON 16-byte `Group::WIDTH`) |
| `BTREE_B`, `BTREE_MAX_KEYS`, `BTREE_MAX_EDGES`, `btree_node_bytes` (`src/pcx_sequence.rs`) | `B = 6`, `2B - 1 = 11` keys, `2B = 12` edges, `4 * size_of::<usize>()` header | Rust standard library `alloc::collections::btree::node` (`alloc/src/collections/btree/node.rs`: `B = 6`, `LeafNode` parent/index/len header + padding) |
| JSON string control chars & surrogate ranges (`src/pcx_sequence.rs`) | `0x00..=0x1F`, `0xD800..=0xDBFF`, `0xDC00..=0xDFFF`, `0x10000`, `[0u8; 4]` | RFC 8259 Section 7 (JSON strings and UTF-16 surrogate pairs) and RFC 3629 (UTF-8 max 4 bytes per scalar) |
| `DEFAULT_STANDARD_MANIFEST_WRITE_BUFFER_BYTES` & `digest_file` chunk (`src/pcx_sequence.rs`) | `64 * 1024` (64 KiB) | Standard-mode I/O chunk default in `src/conversion_resources.rs` (`64 << 10`); exact multiple of the 64-byte SHA-256 block size (FIPS 180-4); overridable default, not a cap |
| `DEFAULT_PERFORMANCE_MANIFEST_WRITE_BUFFER_BYTES` (`src/pcx_sequence.rs`) | `256 * 1024` (256 KiB) | 4x Performance-mode scaling of the 64 KiB Standard I/O chunk default; overridable default, not a cap |
| `DIR_ENTRY_SCRATCH_BYTES` (`src/pcx_sequence.rs`) | `size_of::<DirEntry>() + size_of::<OsString>() + MAX_FILENAME_UNITS * 3 + 1` | POSIX `<limits.h>` `NAME_MAX = 255` and NTFS 255 UTF-16 code units (worst-case 3-byte WTF-8 per BMP unit per RFC 3629 plus NUL); initial reservation expanded dynamically via `sync_host_lease` |
