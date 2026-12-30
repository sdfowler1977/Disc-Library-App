# Archive moment search

Open **Operations → Archive moment search**. Enter a description such as
`a red square moving right` or `visual:blue sky then ocr:EXIT then speech:"all aboard"`.
Select one media file or a library folder. **Find moments** analyzes the
selection and shows each match with its time span and evidence. Use **Jump**
beside any step to open the original video or a seekable waveform of the
original audio at that point. **Edit search**
returns to the controls. **Last matches** returns to the results.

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
disc-library --archive-moment-search '{"action":"jump","source":"Films/Station.mov","timestamp_ms":2350}'
```

A result contains a source, an inclusive start, an exclusive end, a relevance
score, the ordered events and a ready-to-use `jump` request. Each event
retains its channel, observation, confidence, evidence type and interval.
Headless jumps decode the picture covering the requested time and return its
actual frame index, presentation time, dimensions and readable description.
Audio-only jumps locate the original sample and return its rate and peak.
No preview or index operation transcodes the source.

## Query language

- Unqualified words must occur together in a single observation, in any
  order. Text matching is case insensitive. Double quotes require consecutive
  words in that order. Quote a literal phrase containing `then`.
- Use `visual:`, `ocr:` or `speech:` for one channel. A vertical bar separates
  alternatives in the same step. Each alternative can have its own channel.
- Join steps with `then`, `followed by`, `->` or `→`. Steps must start at
  strictly increasing times in the same source. They may overlap. The
  optional maximum gap is measured from one event's end to the next start.
  For each first match, the best complete continuation wins. A high-scoring
  intermediate step with no viable continuation cannot hide a valid sequence.
- The time window is relative to the start of each file. A partially
  overlapping event is clipped to that window before sequence matching.
  The start of the returned interval is always a valid jump inside the window.

## Index evidence

**Visual scenes** use decoded pixels, spatial colour distribution, brightness,
contrast, simple foreground shapes, position and change across frames.
Descriptions include terms such as `still`, `cut`, `bright`, `blue sky`,
`landscape`, `water`, `square` and `moving left`. These are measured visual
cues. For instance a blue upper region over green can suggest a landscape.
Such labels can be ambiguous.

**On-screen text** uses two-polarity segmentation, connected components and
glyph comparisons. The line reader uses the selected language's alphabet,
character spacing and context. High-contrast titles with separated letters
work best. Blur, complex backgrounds, ornamented lettering and unsupported
scripts can cause omissions or substitutions.

**Speech** includes voice regions and confident spoken-language labels from
decoded audio. Timed words come from text tracks in movies, alongside
same-stem SRT, VTT, ASS, SSA, TTML, SCC or MCC transcripts, and from
matching spoken examples. Search for `speech:voice` to locate speech even
when no words are available. The acoustic matcher recognizes supplied
examples. It does not produce open-vocabulary dictation.

**Examples** are local files in the vocabulary folder. A file called
`station_platform.png` supplies a picture for `visual:station platform`.
A spoken recording named `train_announcement.wav` supplies the phrase for
`speech:train announcement`. Picture similarity compares spatial colour
cells across the whole frame. Spoken similarity uses subsequence dynamic
time warping over normalized log-mel frames. Samples of the same utterance
work best. Different speakers, framing and lighting can reduce similarity.
The source movie's filename is never treated as a scene or transcript.

## Controls

The UI fields, command arguments and served properties use the same settings.
Save defaults under `archive_moment_search.<key>` in settings. Supply the
selection, query and jump time with each request. Explicit values take priority.

| Keys | Meaning |
| --- | --- |
| `root`, `source`, `directory` | Recursive folder or one file, plus an optional index folder. The catalog folder is the default destination. |
| `recursive`, `extensions` | Include subfolders by default. Blank extensions follow library preferences. |
| `visual`, `ocr`, `speech`, `captions` | Enabled by default. They select evidence to collect on refresh or to include in a stored search. |
| `interval_ms`, `scene_threshold` | Sample every frame at zero. Larger intervals trade timing precision for speed. The default normalized scene change is 0.25. |
| `ocr_language`, `ocr_confidence` | Three-letter language tag and minimum character or line similarity. Defaults are `eng` and 0.84. |
| `vocabulary`, `visual_confidence`, `speech_confidence` | Optional example folder. Minimum picture and spoken similarities default to 0.90 and 0.92. |
| `pause_ms`, `language_confidence` | Merge adjacent voice regions across pauses up to 250 ms by default. Language labels use the spoken-language detector's confidence setting. |
| `query`, `start_ms`, `end_ms`, `max_gap_ms` | Search expression, window and maximum gap. Zero end or gap leaves that boundary open. |
| `order`, `offset`, `limit` | Rank by `relevance`, `earliest`, `latest`, `source` or longest `duration`. Skip zero by default. Zero limit returns all results. `total` is counted before paging. |
| `timestamp_ms` | Required position for a jump. |
| `workers` | Zero follows the current CPU budget. YOLO uses all available cores. A positive override is retained, with workers active only for available work. |

Index analysis settings take effect when reading media. Search-only filters
never remove saved evidence. Results use the original presentation clock.
The local `moments.index` stores paths, observations, timing and change
information. Updates hold an operating-system writer lock, validate the
input again and replace the snapshot only after a complete staged write.
Cancellation or an input error leaves the preceding snapshot intact.

## Research references

- [Large-scale search using visual features and text postings](https://www.mdpi.com/2313-433X/7/5/76)
  informed the spatial colour representation and combined term lookup.
- [Comparison of interactive video retrieval systems](https://pmc.ncbi.nlm.nih.gov/articles/PMC8791088/)
  describes ordered multi-query retrieval and same-video time constraints.
- [Visual and transcript search](https://helpx.adobe.com/ie/premiere/desktop/organize-media/file-organization/media-intelligence-and-search-panel.html)
  and [local analysis storage](https://helpx.adobe.com/in/premiere/desktop/organize-media/file-organization/manage-media-intelligence-metadata.html)
  informed multiple results per clip, direct range navigation and local reuse.
- [Query-by-example spoken term detection](https://www.isca-archive.org/interspeech_2014/yang14c_interspeech.pdf)
  describes spectral sequence comparison with dynamic time warping.
