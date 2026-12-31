# Radio song history

In Operations, choose **Radio song history**. The history remembers every
song that played on a station: the station, the title, the artist and the
start and end times. Songs arrive on their own when a radio recording or a
live capture announces new metadata, and you can also record a song by hand.
Browse the history with **List**, find entries with **Search** or **Filter**,
and write the result to a file with **Export**.

Songs that already finished playing can have their audio attached later:
when a retained recording or buffer file exists, **Save audio** copies it
into the history and links it to the entry.

## Command and RPC

Pass the same fields to the `radio_song_history` tool or the command. The
action defaults to `status`. The command accepts an action before the JSON
object or an `action` key inside it.

```sh
disc-library --radio-song-history status
disc-library --radio-song-history record '{"station_id":"jazz-fm","title":"So What","artist":"Miles Davis","started_epoch_secs":1735689600,"ended_epoch_secs":1735689780}'
disc-library --radio-song-history list '{"limit":20}'
disc-library --radio-song-history search '{"query":"jazz"}'
disc-library --radio-song-history export '{"output":"history.json"}'
disc-library --radio-song-history save_audio '{"entry_id":1,"audio_path":"recordings/jazz-fm/0001.flac"}'
disc-library --radio-song-history prune '{"retention_seconds":604800}'
disc-library --radio-song-history filter '{"query":"jazz","workers":4}'
```

| Saved control | Default | Meaning |
| --- | ---: | --- |
| `radio_song_history.retention_seconds` | 0 | Keep entries whose playback ended within this many seconds. Zero keeps every entry. |
| `radio_song_history.keep_audio` | false | Copy the audio of songs added to the history instead of only linking it. |
| `radio_song_history.workers` | 0 | Workers for the history scans, audio copies and pruning. Zero uses the automatic multicore count. |

There is no cap on the number of entries; retention is the only aging rule.
Omitting `limit` or passing `0` returns all matching entries from `offset`;
any positive `limit` is honored without an artificial upper cap.
Per-run fields override the saved controls.

| Action | Purpose | Fields |
| --- | --- | --- |
| `status` | Entry counts, retained audio size, store path, effective retention. | `retention_seconds`, `keep_audio` |
| `record` | Add one song. | `title` (required), `station_id`, `station_name`, `url`, `artist`, `album`, `genre`, `started_epoch_secs`, `ended_epoch_secs`, `duration_seconds`, `audio_path`, `source`, `wishlist_matched`, `retention_seconds`, `keep_audio` |
| `list` | Newest first. | `offset`, `limit` |
| `search` | Match title, artist, album, station or genre. | `query`, `offset`, `limit` |
| `filter` | Narrow by station, genre, time window, audio state or text. | `station_id`, `station_name`, `genre`, `query`, `from_epoch_secs`, `to_epoch_secs`, `wishlist_matched`, `has_audio`, `audio_saved`, `offset`, `limit` |
| `export` | Write the filtered history as JSON. | `output`, `overwrite` plus the filter fields |
| `save_audio` | Attach a retained recording or buffer to an entry. | `entry_id`, `audio_path`, `move`, `replace` |
| `prune` | Drop entries outside the retention window. | `retention_seconds`, `now_epoch_secs` |
| `remove` | Drop one entry. | `entry_id`, `remove_audio` |
| `clear` | Drop every entry. | `remove_audio` |

Every action also accepts `workers`.

An unknown action or field is refused before anything is written. A record
without a title, an export without an output path or a search without a
query is refused with a message naming what is missing.

## Workers

The history spreads its independent work over the CPU cores by default. A
scan, an export, a prune and a batch of kept audio copies run on a bounded
pool of workers, and the results are assembled in the original order, so the
answer never depends on the worker count.

`workers` overrides the count for one request, and
`radio_song_history.workers` sets it for the whole installation. An explicit
count wins over the saved one. A count of zero is treated as no explicit
count, so the saved count applies and, when none is saved, the automatic
count applies; the history is never left running on no workers at all. The
automatic count follows the host's usable cores and the active resource mode,
the same way the rest of the library scales its parallel work.

## Storage and audio ownership

The history is one JSON document, `radio_song_history.json`, inside the
radio state directory (`radio-podcast` under the data directory). Both
`radio_song_history` and `radio_recorder history` read and write this same
store, so recordings from every radio route and `remove`, `prune`, and
`clear` operations stay consistent across both surfaces. If an older
`radio_history.json` exists and `radio_song_history.json` has not been
created yet, the existing entries are loaded from `radio_history.json` and
persisted into `radio_song_history.json` on the next write.

Audio the history keeps is copied into a sibling `song-audio` directory
under a name built from the entry number and a slug of the artist and title;
collision suffixes advance without an artificial collision limit (bounded
only by Rust's `u64::MAX` counter space).

A copy the history owns is removed together with its entry by prune, remove
or clear. A path the history does not own — the absolute path of a recording
— is a reference only and is never deleted by the history. In filters and
entry metadata, `has_audio` is true whenever an entry carries either an
owned copy or a linked recording path, whereas `audio_saved` is true only
when the history owns a saved copy (whether kept at record/append time via
`keep_audio` or attached later via `save_audio`). `save_audio` copies the
source into the history by default; `move` consumes the source afterwards,
and `replace` swaps audio an entry already has. Only a file the history owns
is ever replaced or deleted.

Automatic appends from recordings and captures copy audio only when
`keep_audio` is on; otherwise the song is recorded with its metadata and
timing and can have its audio attached later with `save_audio`. Appends are
best effort: a song whose audio cannot be copied still lands in the history,
and parallel recording workers serialize their appends.

## Timing

Recorded songs carry the wall-clock window of their playback. The radio
recorder stamps each split track when its metadata changes; live capture
derives per-segment windows from the announced bitrate using the exact
SI/IEC unit conversion (`1 kbps = 1000 bits/s ÷ 8 bits/byte = 125 bytes/s`),
falling back to proportional shares of the capture window, clamped inside
the measured capture window `[window_start, window_end]`. `record` accepts
`started_epoch_secs` and `ended_epoch_secs`, or a start plus
`duration_seconds`; a missing end defaults to the start, and a duration-only
request ends now. `status` reports the oldest and newest start times.