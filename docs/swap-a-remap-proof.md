# Swap (a) remap proof

Fixture: `tests/fixtures/book_of_life_remap/VIDEO_TS`. It is the Book of Life IFO set with `VTS_02_0.IFO` changed in two ways:

- Logical audio track 1 is made an English stereo main track (attribute `04-C1-65-6E-00-00`). It was the English visually impaired track.
- The PGC 1 audio stream control table is remapped from `80 81 82 83` to `81 80 83 82`. Logical track 0 (English 5.1 main) is on 0x81, logical track 1 (English stereo) is on 0x80, Spanish is on 0x83 and French is on 0x82.

The expected stream is the English 5.1 main track, which is physical substream 0x81.

The picks below come from title 2 of the fixture. Each build read the title with `playback::title_inventory`, then applied `prefer_english`. The 0.4.41 column was observed by running the baseline source at 017b249 in a separate worktree with a temporary probe. That probe was not committed, and the 0.4.41 result is not asserted by any test.

| Fixture | Expected stream | 0.4.41 pick (017b249) | Swap (a) pick |
| --- | --- | --- | --- |
| book_of_life (control map 80 81 82 83, unchanged) | 0x80 | 0x80 (48512) | 0x80 (48512) |
| book_of_life_remap (control map 81 80 83 82, track 1 English stereo) | 0x81 | 0x80 (48512), the English stereo track | 0x81 (48513), the English 5.1 main track |

dvd_reader track IDs on the remap fixture:

- 0.4.41 `parse_vts_pgc` reports stream IDs 0x80, 0x81, 0x82, 0x83. These follow the logical index and ignore the PGC remap.
- Swap (a) `parse_vts_pgc` reports 0x81, 0x80, 0x83, 0x82, which are the physical substreams.

Why 0.4.41 picks 0x80: its `prefer_english` takes the lowest English main stream number. On this fixture that number is the stereo track. Swap (a) prefers the English main track with the most channels, which is the 5.1 track on 0x81.

Tests: `remap_fixture_tests` in `src/main.rs`.
