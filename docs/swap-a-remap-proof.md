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

Tests: `remap_fixture_tests` in `src/remap_fixture_tests.rs`.

## Book of Life output tracks

Both output files were read with the app media probe (`disc-library --probe`, which reports only size, frame rate and duration) and then by walking the MP4 `moov` boxes directly, read-only:

- Reference, installed 0.4.41: `%TEMP%\dl041-installed-bol\movies\Book Of Life.mp4`
- Swap (a): `movie-reference\swap-a-run\movies\Book.mp4`

Both files have the same 7 tracks, and neither has a `bin_data` track:

| # | Sample entry | Handler | Channels | Language | Name | Enabled (default) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | avc1 1920x1080 | vide | | und | VideoHandler | yes |
| 2 | mp4a | soun | 2 | eng | Stereo for TV | yes |
| 3 | ac-3 | soun | 6 | eng | Original Dolby Digital | no |
| 4 | ac-3 | soun | 6 | eng | English Audio Description | no |
| 5 | ac-3 | soun | 2 | spa | Spanish | no |
| 6 | ac-3 | soun | 2 | fra | French | no |
| 7 | text | text | | | SubtitleHandler (chapter track; tracks 1-6 reference it with `tref/chap`) | no |

The stereo track is the default and is downmixed from the English 5.1 track, the same as 0.4.41.

## check-policy

check-policy reports 141 violations and exits with code 1 on this commit. The 017b249 baseline gives the same 141 violations and exit code 1, so swap (a) adds 0 violations.
