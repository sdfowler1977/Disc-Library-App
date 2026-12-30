# Archive moment search

Open **Operations → Archive moment search**. Enter a natural-language
description or structured query such as `a bright outdoor coastal scene with ocean water`,
`a red square moving right`, `sign reading EXIT`,
`visual:blue sky while speech:voice`, or
`visual:blue sky then ocr:EXIT then speech:"all aboard"`. You can also supply a
**Reference image**, **Reference video clip**, or **Reference audio clip** for
standalone or text-conditioned multimodal moment retrieval against an existing
index without reindexing.

Select one media file or a library folder. **Find moments** analyzes the
selection and shows each match with its time span and evidence. Use **Jump**
beside any step to open the original video or a seekable waveform of the
original audio at that point. **Edit search** returns to the controls. **Last
matches** returns to the results.

Leave both paths empty to search the current index. On first use this reads
the local catalog. **Index** sets the selection to the specified folder, file
or current catalog and refreshes changed entries. **Reindex** decodes the
whole selection again. Use different index folders for independent collections.
A search scoped to a file or folder also refreshes that selection, preserving
other titles. A search of the saved index checks the recorded sources and
transcripts. If either has changed, refresh the affected selection to get new
times. Querying an existing index needs no access to the example folder.

## Requests

The command accepts an action plus a JSON object, or one object containing
the action. The default action is `search`. The served `archive_moment_search`
tool accepts the same object through `tools/call`.

```sh
disc-library --archive-moment-search index '{"root":"Films","extensions":"mov,mp4,mkv","recursive":true,"workers":4}'
disc-library --archive-moment-search search '{"query":"visual:blue sky | visual:sunset then ocr:EXIT","max_gap_ms":8000,"order":"earliest","start_ms":1500,"end_ms":20000}'
disc-library --archive-moment-search search '{"query":"bright outdoor scene","reference_image":"Refs/object_crop.png","visual_confidence":0.85}'
disc-library --archive-moment-search search '{"reference_video":"Refs/action_clip.mp4","visual_confidence":0.88}'
disc-library --archive-moment-search '{"action":"jump","source":"Films/Station.mov","timestamp_ms":2350}'
```

A result contains a source, an inclusive start, an exclusive end, a relevance
score, the ordered or co-occurring events, truthful optional `ai` peer status,
and a ready-to-use `jump` request. Each event retains its channel, observation,
confidence, evidence type and interval. Headless jumps decode the picture
covering the requested time and return its actual frame index, presentation
time, dimensions and readable description. Audio-only jumps locate the original
sample and return its rate and peak. No preview or index operation transcodes
the source.

## Query language

- **Natural-language and exact matching:** Unqualified words match both exact
  observations and ranked open-vocabulary natural-language descriptions using
  morphological normalization, cross-modal cues (`sign reading EXIT`,
  `person speaking in English`), visual/audio concept expansion, and BM25
  scoring governed by `semantic_threshold`. Double quotes require consecutive
  literal words in that order. Quote a literal phrase containing `then` or
  `while`.
- **Channels & alternatives:** Use `visual:`, `ocr:` or `speech:` (or `audio:`)
  for one channel. A vertical bar `|` separates alternatives in the same step.
  Each alternative can have its own channel.
- **Negation:** Use `not <term>` or `without <term>` inside a step (for example
  `visual:outdoor without dark`) to exclude matching concepts.
- **Temporal relations:** Join ordered steps with `then`, `and then`,
  `followed by`, `->` or `→` (strictly increasing start times in the same
  source within optional `max_gap_ms`). Join simultaneous or overlapping steps
  with `while` or `during`. For each first match, the best complete
  continuation wins so a high-scoring intermediate step with no viable
  continuation cannot hide a valid sequence.
- **Multimodal conditioning:** Supply `reference_image`, `reference_video` or
  `reference_audio` alone (with an empty `query`) or jointly with a text
  `query` to fuse visual/temporal/acoustic similarity with semantic text
  matching.
- **Time windows:** `start_ms` and `end_ms` are relative to the start of each
  file. Partially overlapping events are clipped to that window before sequence
  matching so the returned start is always a valid jump inside the window.

## Index evidence

**Visual scenes & spatial descriptors** measure decoded pixels, multi-zone
opponent colour distribution, illumination and contrast (`dark`, `night`,
`bright`, `high contrast`, `warm`, `cool`, `monochrome`), spatial-pyramid
oriented gradients (HOG texture, structure, `horizontal lines`, `vertical
lines`, `minimal`, `textured`), multi-object foreground segmentation (up to
four salient objects with shape and position), title cards, and camera/object
dynamics (`motion left/right/up/down`, `pan`, `tilt`, `fade in/out`, `cut`,
`still`). Compact per-frame visual descriptors (`12×12` RGB grids, `4×4×8`
normalized HOG histograms, and motion vectors) are stored in `moments.index`
for query-time whole-frame, cropped-region/object, and temporal video-clip DTW
retrieval.

**On-screen text** uses two-polarity segmentation, connected components, glyph
comparisons, and the shared proportional line reader with the selected
language's alphabet, character spacing, and lexicon context. The configured
`ocr_confidence` threshold (full `0.0..=1.0` range, with no hidden floor)
directly controls character and line admission.

**Speech & audio scenes** include voice activity regions, confident spoken
language labels from the embedded 20-language neural detector, audio scene
classification (`music melody song`, `tone alarm beep`), and timed transcripts
from embedded MP4/MKV text tracks plus same-stem SRT, VTT, ASS, SSA, TTML, SCC,
or MCC files. Compact quantized 16-band log-mel and 8-class acoustic-phonetic
posterior frames (derived from measured formants, voicing, ZCR, and spectral
shape) are stored in `moments.index`. This supports both search-time
`reference_audio` DTW matching and open-vocabulary phonetic spoken term
spotting (`phonetic_confidence`) on uncaptioned speech via in-house
grapheme-to-phonetic alignment.

**Examples & reference conditioning** work both at index time (`vocabulary`
folder of still images and WAV examples) and directly at search time
(`reference_image`, `reference_video`, `reference_audio`). Image matching fuses
exposure-robust spatial colour and HOG similarity plus multi-scale
sliding-window region matching for cropped objects. Video matching runs
subsequence DTW across stored frame descriptors and motion vectors. Audio
matching runs subsequence DTW across stored spectral frames. The source movie's
filename is never treated as a scene or transcript.

**Optional pluggable AI peer assistance (`ai_assist`)** integrates with any
user-configured provider in `providers.json` (HTTP Chat, API-key, OAuth, MCP,
ACP, or A2A — zero built-in models or vendor lock-in). When `ai_assist` is
`auto` or `on` and a `vision` peer is configured, shot keyframes are captioned
for open-vocabulary visual retrieval (`origin: "ai vision"`). When a `text` peer
is configured, natural-language queries benefit from semantic query expansion
and candidate moment reranking while the deterministic engine remains
authoritative over all files, intervals, and evidence. When no AI provider is
configured, Native mode runs in full without blocking and reports truthful
`ai.status = "unavailable"`.

## Controls

The UI fields, command arguments and served properties use the same settings.
Save defaults under `archive_moment_search.<key>` in settings. Supply the
selection, query, reference media, and jump time with each request. Explicit
values take priority.

| Keys | Meaning |
| --- | --- |
| `root`, `source`, `directory` | Recursive folder or one file, plus an optional index folder. The catalog folder is the default destination. |
| `reference_image`, `reference_video`, `reference_audio` | Optional search-time image, video clip, or audio clip for conditioned multimodal retrieval against the stored index. |
| `recursive`, `extensions` | Include subfolders by default. Blank extensions follow library preferences. |
| `visual`, `ocr`, `speech`, `captions` | Enabled by default. They select evidence to collect on refresh or to include in a stored search. |
| `interval_ms`, `scene_threshold` | Sample every frame at zero. Larger intervals trade timing precision for speed. Default normalized scene change is `0.25`. |
| `ocr_language`, `ocr_confidence` | Three-letter language tag and minimum character/line confidence across the full `0..1` range. Defaults are `eng` and `0.84`. |
| `vocabulary`, `visual_confidence`, `speech_confidence` | Optional example folder and similarity thresholds for image/video (`0.90`) and spoken/audio (`0.92`) matching. |
| `semantic_threshold`, `phonetic_confidence` | Minimum BM25/semantic score (`0.35`) for natural-language retrieval and minimum acoustic-phonetic confidence (`0.78`) for uncaptioned spoken term spotting. |
| `ai_assist` | Optional pluggable AI peer mode: `auto` (default), `off` (Native only), or `on`. Never blocks Native execution when unconfigured. |
| `pause_ms`, `language_confidence` | Merge adjacent voice regions across pauses up to `250 ms` by default. Language labels use the spoken-language detector's confidence setting. |
| `query`, `start_ms`, `end_ms`, `max_gap_ms` | Search expression, window and maximum gap. Zero end or gap leaves that boundary open. |
| `order`, `offset`, `limit` | Rank by `relevance`, `earliest`, `latest`, `source` or longest `duration`. Skip zero by default. Zero limit returns all results. `total` is counted before paging. |
| `timestamp_ms` | Required position for a jump. |
| `workers` | Zero follows the current CPU budget. YOLO uses all available cores. A positive override is retained, with workers active only for available work. |

Index analysis settings take effect when reading media. Search-only filters
never remove saved evidence. Results use the original presentation clock.
The local `moments.index` stores paths, observations, compact visual/acoustic
descriptors, timing, and change information. Updates hold an operating-system
writer lock, validate the input again, and replace the snapshot only after a
complete staged write. Cancellation or an input error leaves the preceding
snapshot intact.

## Research references

- [TREC 2025 Ad-hoc Video Search overview](https://trec.nist.gov/pubs/trec34/papers/Overview_avs.pdf)
  informed open-vocabulary natural-language video search, multimodal fusion, and
  optional semantic reranking.
- [MomentSeeker (NeurIPS 2025)](https://proceedings.neurips.cc/paper_files/paper/2025/file/281e0b9142763f2b6c944fedb8550ba9-Paper-Datasets_and_Benchmarks_Track.pdf)
  informed long-video moment localization across event/object queries and
  image/video-conditioned retrieval tasks.
- [Large-scale search using visual features and text postings](https://www.mdpi.com/2313-433X/7/5/76)
  informed the spatial colour, oriented gradient, and combined term lookup.
- [Comparison of interactive video retrieval systems](https://pmc.ncbi.nlm.nih.gov/articles/PMC8791088/)
  describes ordered and simultaneous multi-query retrieval with same-video time constraints.
- [Visual and transcript search](https://helpx.adobe.com/ie/premiere/desktop/organize-media/file-organization/media-intelligence-and-search-panel.html)
  and [local analysis storage](https://helpx.adobe.com/in/premiere/desktop/organize-media/file-organization/manage-media-intelligence-metadata.html)
  informed multiple results per clip, direct range navigation and local reuse.
- [Query-by-example spoken term detection](https://www.isca-archive.org/interspeech_2014/yang14c_interspeech.pdf)
  describes spectral and phonetic sequence comparison with dynamic time warping.
