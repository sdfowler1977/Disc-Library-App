# VC-3 CID 1244 Reference Specification

This document records the independent normative provenance for the VC-3 Compression ID 1244 reference oracle in [tests/support/vc3_reference.rs](../tests/support/vc3_reference.rs) and the end-to-end verification tests in [tests/vc3_codec_e2e.rs](../tests/vc3_codec_e2e.rs).

## Authoritative Standard Edition

- **Standard**: SMPTE ST 2019-1:2026-07, *VC-3 Video Compression — Picture Compression and Data Stream Format*
- **Approval Date**: July 8, 2026 (revision of SMPTE ST 2019-1:2016; 124 pages)
- **Public SMPTE Publication**: `https://pub.smpte.org/pub/st2019-1/st2019-1-2026-07.pdf`
- **Normative Color / Sample Range Reference**: Recommendation ITU-R BT.709-6 (06/2015), *Parameter Values for the HDTV Standards for Production and International Programme Exchange*, Section 4.6, Table 4 (normatively referenced by SMPTE ST 2019-1:2026-07, Clause 3, page 8 of 124)

## CID 1244 Normative Compression Parameters

From **SMPTE ST 2019-1:2026-07, Annex C (Normative), Table C.1 — HD Profile compression parameters (page 74 of 124)**, **Annex G, Table G.1 (page 119 of 124)**, and **Annex H, Table H.1 (page 122 of 124)**:

| Parameter | Normative Value | Standard Citation |
| --- | --- | --- |
| Compression ID (CID) | `1244` | Annex C, Table C.1 (page 74) |
| Profile / Level | HD Profile, Level TR (Thin Raster) | Annex H, Table H.1 (page 122) |
| Source scan type | `interlaced` (field-coded) | Annex C, Table C.1 (page 74) |
| Samples per line | `1440` | Annex C, Table C.1 (page 74) |
| Active lines | `540` per field (`1080` per frame) | Annex C, Table C.1 (page 74) |
| Channel sub-sampling | `4:2:2(:4)` | Annex C, Table C.1 (page 74) |
| Quantization Range ID (QRID) | `1` (8-bit; DCT amplitude range `-1024..=1023`, 11 bits; max DC `eta = 11`) | Annex C, Table C.1 (page 74); Clause 10.3.5 (page 58); Clause 10.3.9.1, Table 12 (page 64) |
| Quantization weighting table | `Table D.7` (shared with deprecated interlaced frame-coded CID `(1260)`) | Annex C, Table C.1 (page 74, Note 2); Annex D, Table D.7 (page 78) |
| VLC tables | `Table E.4` (amplitude, EOB codeword `101` at 0-based index `3`), `Table E.5` (zero-run), `Table E.6` (DC differential) | Annex E.3, Tables E.4–E.6 (pages 86–91) |
| Amplitude index width (`P`) | `4` bits (`index_bits = 4` for 8-bit sampling) | Annex A, Clause A.2 (page 68) |
| Inverse quantization parameter (`p`) | `32` (`level_bias = 32`, `level_shift = 6` since `2 * p = 64 = 2^6`) | Clause 10.3.8, Formula (10.1) (page 63) |
| Compressed Frame Size | `606,208` bytes | Annex C, Table C.1 (page 74) |
| Coding Unit Size | `303,104` bytes (per field) | Annex C, Table C.1 (page 74) |
| Compressed Payload Size | `302,460` bytes (per field) | Annex C, Table C.1 (page 74) |
| Nominal bitrate at 25 fps | `120` Mbps (`145` Mbps at 29.97 fps) | Annex G, Table G.1 (page 119) |

## Normative Quantization Weighting Matrices (Table D.7, Page 78)

Transcribed directly from **SMPTE ST 2019-1:2026-07, Annex D (Normative), Table D.7 — Compression IDs 1244, (1260), page 78 of 124** in 8×8 `(v, u)` spatial-frequency order (`v = 0..7` vertical index, `u = 0..7` horizontal index). Entry `(0, 0)` is printed as `-` in Table D.7 because Clause 10.3.8 (page 63) applies no inverse quantization to the DC coefficient (`X(0,0) = X_hat(0,0)`); it is represented as `0` in `LUMA_WEIGHT_MATRIX_1244` and `CHROMA_WEIGHT_MATRIX_1244`.

### Luma Quantization Weighting Table (`LUMA_WEIGHT_MATRIX_1244`, AC sum = `2731`)

| `v \ u` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0** | `-` | 32 | 37 | 37 | 40 | 41 | 52 | 53 |
| **1** | 33 | 36 | 36 | 38 | 40 | 48 | 49 | 52 |
| **2** | 34 | 34 | 37 | 39 | 44 | 47 | 49 | 54 |
| **3** | 33 | 35 | 38 | 40 | 45 | 46 | 54 | 51 |
| **4** | 34 | 37 | 37 | 42 | 44 | 49 | 52 | 48 |
| **5** | 34 | 34 | 38 | 43 | 44 | 51 | 50 | 50 |
| **6** | 33 | 36 | 41 | 44 | 51 | 52 | 50 | 54 |
| **7** | 36 | 38 | 44 | 47 | 53 | 53 | 54 | 54 |

### Chroma Quantization Weighting Table (`CHROMA_WEIGHT_MATRIX_1244`, AC sum = `2897`)

| `v \ u` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0** | `-` | 32 | 40 | 38 | 42 | 40 | 45 | 45 |
| **1** | 34 | 42 | 36 | 43 | 38 | 46 | 46 | 49 |
| **2** | 38 | 35 | 43 | 39 | 44 | 47 | 47 | 49 |
| **3** | 35 | 42 | 43 | 42 | 46 | 47 | 49 | 52 |
| **4** | 38 | 43 | 43 | 44 | 50 | 49 | 56 | 50 |
| **5** | 42 | 43 | 44 | 50 | 51 | 57 | 52 | 53 |
| **6** | 41 | 45 | 46 | 53 | 53 | 56 | 53 | 54 |
| **7** | 46 | 46 | 51 | 49 | 56 | 53 | 58 | 58 |

## Zigzag Scan Order Mapping (Figure 50, Page 62)

`LUMA_WEIGHT_1244` and `CHROMA_WEIGHT_1244` in [tests/support/vc3_reference.rs](../tests/support/vc3_reference.rs) are derived at compile time from `LUMA_WEIGHT_MATRIX_1244` and `CHROMA_WEIGHT_MATRIX_1244` via `ZIGZAG_ORDER_MATRIX`, transcribed directly from **SMPTE ST 2019-1:2026-07, Clause 10.3.7, Figure 50 — Zigzag ordering `r -> (u,v)` (page 62 of 124)**:

| `v \ u` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0** | 0 | 1 | 5 | 6 | 14 | 15 | 27 | 28 |
| **1** | 2 | 4 | 7 | 13 | 16 | 26 | 29 | 42 |
| **2** | 3 | 8 | 12 | 17 | 25 | 30 | 41 | 43 |
| **3** | 9 | 11 | 18 | 24 | 31 | 40 | 44 | 53 |
| **4** | 10 | 19 | 23 | 32 | 39 | 45 | 52 | 54 |
| **5** | 20 | 22 | 33 | 38 | 46 | 51 | 55 | 60 |
| **6** | 21 | 34 | 37 | 47 | 50 | 56 | 59 | 61 |
| **7** | 35 | 36 | 48 | 49 | 57 | 58 | 62 | 63 |

## Reference Bounds in Test Fixtures

Every fixed numeric range in the CID 1244 test fixture and assertions cites a published standard value:

- **Luma sample range `16..=235` (`BT709_LUMA_BLACK = 16`, `BT709_LUMA_LEVELS = 220`)**: Recommendation ITU-R BT.709-6 (06/2015), Section 4.6, Table 4 (8-bit narrow-range luma black level `16`, peak white `235`).
- **Chroma sample range `16..=240` (`BT709_CHROMA_MIN = 16`, `BT709_CHROMA_LEVELS = 225`)**: Recommendation ITU-R BT.709-6 (06/2015), Section 4.6, Table 4 (8-bit narrow-range `Cb`/`Cr` range `16..=240`, achromatic center `128`).
- **DCT block grid `8` (`DCT_BLOCK_SIDE = 8`, `64` coefficients)**: SMPTE ST 2019-1:2026-07, Clause 10.3.9.2, Formula (10.3) (page 64 of 124).
- **Deterministic LCG parameters (`6_364_136_223_846_793_005` / `1_442_695_040_888_963_407`)**: Donald E. Knuth, *The Art of Computer Programming*, Vol. 2, 3rd ed., Section 3.3.4, Table 1 (64-bit linear congruential generator used solely to excite mid- and high-frequency AC DCT coefficients in test input pictures).
- **CID 1244 raster (`1440×1080`), frame size (`606,208` bytes), bitrate (`120` Mbps at `25` fps), `index_bits = 4`, `eob_index = 3`, `level_bias = 32`, `level_shift = 6`**: SMPTE ST 2019-1:2026-07 Tables C.1 (page 74), D.7 (page 78), E.4 (page 86), G.1 (page 119), Clause A.2 (page 68), and Clause 10.3.8 Formula (10.1) (page 63).
