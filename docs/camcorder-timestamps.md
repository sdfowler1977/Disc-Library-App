# Camcorder timestamps

In **Operations → Camcorder timestamps**, choose a recording and start with **Analyze**. Check the date order, title text, first frame and number of matching samples before saving. The camera clock may have been set incorrectly. The scan reads the picture pixels. It leaves an unstamped clip undated.

The command line and the served `camcorder_timestamp_recognition` operation accept the same fields. Supply a JSON object directly or wrap the object in `input` for a tool call.

```sh
disc-library --camcorder-timestamp-recognition analyze '{"source":"lake.mp4"}'
disc-library --camcorder-timestamp-recognition movie '{"source":"lake.mp4","output":"indexed.mp4","timestamp_regions":"bottom;top_right","date_order":"mdy","min_hits":3}'
disc-library --camcorder-timestamp-recognition metadata '{"source":"lake.avi","output":"lake.json","timestamp_regions":"50,70,50,30","title_regions":"full"}'
disc-library --settings-set camcorder_timestamp_recognition.workers=4
```

## Outputs

| Action | Result |
| --- | --- |
| `analyze` (default) | Returns readings, chapter points and recording metadata without writing a file. |
| `metadata` | Saves the analysis as JSON, including source clock ticks, milliseconds, readings, match scores, agreement counts and recording dates. |
| `chapters` | Writes UTF-8 simple chapter text with numbered start times and names. |
| `subtitles` | Writes SRT cues for the visible dates, clocks and title cards. |
| `movie` | Writes a separate non-fragmented MP4 or MOV copy with a merged chapter index and recording dates. Use the same container as the input. |

Each file action needs an `output` path. Only `overwrite: true` on that request permits replacement. A staged file is published after writing, verification and the last cancellation check. The source remains unchanged. Movie export retains the original media bytes, track headers, sample locations, timing, audio, existing chapters and unrelated metadata. It stores the first confirmed local date and any simultaneous time in `©day`, and the distinct days in a `recording/dates` freeform item. The camera does not supply a time zone. The embedded `chpl` format has single-byte counts and label lengths. Use the text export for more than 255 chapters or a label over 255 UTF-8 bytes.

The other actions also work with the application's AVI, Matroska and legacy video readers and raw DV25 tapes. A scan with no reliable readings returns empty lists. An export requiring missing chapters, subtitles or movie annotations reports the problem without replacing an existing file.

## Recognition controls

Use the field pages on the Operations panel or the corresponding request keys. Save preferences as an operation defaults object or under `camcorder_timestamp_recognition.<field>`. Explicit fields take priority. Source, action, destination and replacement permission belong to the current request.

| Field | Default | Meaning |
| --- | --- | --- |
| `timestamp_regions` | `full` | Search for dates and clocks here. |
| `title_regions` | `center` | Search for persistent title text here. |
| `date_order` | `auto` | Choose `mdy`, `dmy` or `ymd` for ambiguous digits. Explicit four-digit years and English month names also work. |
| `year_start` | 1970 | First of the hundred years represented by two digits. |
| `sample_step` | 1 | Read every nth presentation frame. Larger steps can miss brief flashes and ticking seconds. |
| `min_hits` | 2 | Matching samples needed to confirm a reading. |
| `gap_samples` | 1 | Missed samples allowed between matches. |
| `polarity` | `auto` | Search both light and dark letters, or select `light` or `dark`. |
| `threshold` | 0 | Automatic separation of ink and background. A value from 1 through 255 selects a fixed level. |
| `contrast` | 40 | Minimum span of eight-bit brightness or colour levels. |
| `min_height` | 5 | Minimum height in pixels for a line's main letters. |
| `min_confidence` | 78 | Minimum mean glyph similarity, in percent. This measures shape fit, not the probability that a date is correct. |
| `min_letters` | 3 | Minimum alphabetic characters on each title line. |
| `chapter_source` | `both` | Include `dates`, `titles`, `both` or `none`. Simultaneous chapters share a label. |
| `write_dates` | true | Include recording date metadata. Turning this off retains measured readings and independently selected chapters. |
| `workers` | 0 | Use all available CPU cores. A positive value selects the worker count. Threads start as sampled frames become available. |
| `deinterlace` | `auto` | Interlace handling: `auto` detects combing and reconstructs fields on demand, or select `off`, `top_field`, `bottom_field` or `bob`. |
| `sharpen` | `auto` | Blur restoration via unsharp masking: `auto` engages on soft or scaled overlays, or select `off`, `light` or `strong`. |
| `binarization` | `auto` | Foreground separation: `auto` combines global Otsu, local adaptive Sauvola and morphological top-hat passes, or select `global` or `adaptive`. |

Regions accept `full`, `center` (middle 70% vertically), `top`, `bottom`, `top_left`, `top_right`, `bottom_left`, `bottom_right`, or `x,y,width,height` in percentages from the top left. Separate several areas with semicolons. Set either group to `off` to skip that category.

Automatic date order weighs unambiguous numeric readings across the recording. If the evidence ties, ambiguous dates use day first at 25 or 50 fps and month first otherwise. Check the `estimated_date_order` flag. Dates and clocks accumulate independently, so a changing second does not create a new chapter. A confirmed day or title starts at its first matching sample. A repeated day after a blank interval does not create a second chapter.

The optical reader combines multi-channel luma and chromaticity planes, edge-directed field reconstruction for interlaced frames, local adaptive and top-hat foreground separation for uneven backgrounds and outlined lettering, dot-matrix gap closing, valley-guided multi-character splitting, and a multi-feature glyph classifier (normalized cross-correlation, bidirectional Chamfer distance, oriented gradients, projections, and topology) across proportional sans/serif/bold/italic, dot-matrix, seven-segment, and bitmap character families, followed by grammar-guided lattice decoding. Stylized cursive or unreadable motion-blurred lettering can still be missed, and persistent text in the title region can be mistaken for a card. Review the results before publishing.

## Research references

- The [camcorder date stamp guide](https://www.tapesave.com/guide/read-camcorder-date-stamp) describes brief flashes, two-frame agreement, month names, short years, mixed date order and transitions inside an uninterrupted shot.
- [Multi-frame recognition research](https://www.cs.cmu.edu/~liuanan/ICME2009.pdf) motivates combining repeated observations and separating uncertainty in a single frame from agreement over time.
- The [tape logging examples](https://www.hi8datetime.com/faqProduct.htm) show the use of visible recording dates and times as switchable subtitle cues.
- The [movie user data specification](https://developer.apple.com/documentation/quicktime-file-format/user_data_atoms) defines the content date field. The [simple chapter format](https://mkvtoolnix.download/doc/mkvmerge.html#chapter_files) describes paired time and title lines.
