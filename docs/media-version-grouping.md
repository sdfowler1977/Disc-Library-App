# Media versions

Open **Library → Media versions** to load the saved view for the current
library. You can also choose **Operations → Media versions** and browse for a
folder. Use **Scan files** to refresh it. Scanning reads the formats enabled
in the library settings, skips directory links and leaves the media untouched.
The first row of each group shows the preferred copy. Expand the row to see
alternatives or choose **Groups only** to hide single files. **Details** shows
the full path, measured format and timing, differences, individual audio and
subtitle tracks, and match scores where available.

Select files across rows or pages, choose an action, then use the button
beside the folder. **Group** links exactly the selected files. **Ungroup**
keeps the selected files separate on future scans. **Prefer** moves one
selection to the front. **Automatic** clears manual choices for selected
files. **Saved** reloads the most recent scan without reading the media again.
Rescan after moving or replacing recordings. Choices belong to the library
folder and file paths, so a renamed file appears as a new item.

## Commands

The CLI takes a JSON object, with the action either in that object or as a
separate argument. The served tool is `media_version_grouping` and accepts
the same object. Use paths relative to the library root or absolute paths
inside the root. The operation has no media output path.

```sh
disc-library --media-version-grouping scan '{"root":"Recordings","workers":4,"samples":24}'
disc-library --media-version-grouping '{"root":"Recordings","action":"list"}'
disc-library --media-version-grouping group '{"root":"Recordings","members":["Film.mp4","Film.mkv"]}'
disc-library --media-version-grouping prefer '{"root":"Recordings","members":["Film.mkv"]}'
disc-library --media-version-grouping ungroup '{"root":"Recordings","members":["Film.mp4"]}'
disc-library --media-version-grouping restore '{"root":"Recordings","members":["Film.mp4","Film.mkv"]}'
```

The response includes `groups`, `singles`, skipped-file `warnings`, the scan
settings and the number of workers used during this request. Each group
has a measured `best`, a `preferred` path, ordered `members` and the fields
that differ. Measurements refer to the last successful scan. An automatic
comparison identifies its reference file even if a later manual edit moved
it to another group. Manual changes never invent a similarity score.

## Scan settings

The shared settings key is `media_version_grouping`. Save a JSON object of
scan preferences there or override them in **Scan settings** or the request.
Paths, member selections and actions apply to one request only.

| Field | Default | Meaning |
| --- | --- | --- |
| `recursive` | true | Include subfolders |
| `samples` | 12 | Positive number of intervals across each recording |
| `similarity_percent` | 90 | Minimum signal agreement for different or absent titles |
| `tagged_percent` | 78 | Minimum agreement for compatible matching titles |
| `tolerance_ms` | 1000 | Maximum absolute duration difference |
| `workers` | 0 | Automatic CPU scheduling. A positive value requests that many workers for available files |

The matcher compares equal positions through each recording. Picture
measurements use area-averaged colour grids and spatial and temporal
variation. Sound measurements use gain-normalized spectra on a common
sample clock. The matcher accepts strong picture matches even with a new
language track. Matching sound can corroborate a weaker picture match.
For audio-only recordings, the matcher uses sound alone. Unchanging flat video and
digital silence alone have no identifying signal. A shared title can lower
the required agreement when years, episode numbers and artists are
compatible. Every proposed member must agree with every existing member.
Different cuts, heavily cropped pictures or shifted sound may need manual
grouping.

Ranking prioritizes picture area and depth, lossless audio, sample rate,
audio depth and channels, track counts and total bitrate. This ranking is
a starting point. Choose a preferred version when a soundtrack or specific
edit matters more. The application stores measurements and manual choices
in `media-versions.json` in the configured library catalog directory.
Publication uses a temporary sibling and an atomic rename. Cancellation
before publication or a failed request preserves the last saved catalog.
A mixed scan reports skipped files. A scan with no playable media fails.

## Research references

The [video library guide](https://audials.com/en/i-want-to/record-films)
describes finding the original and switching between related video edits.
The [music library guide](https://audials.com/en/i-want-to/record-music)
describes showing the best copy first, changing the displayed version and
finding tracks with multiple copies. The [version selection guide](https://audials.com/how-to/en/music-load-discover-music-2/)
illustrates expanding a single entry to see alternatives. Media versions
keeps all copies and limits changes to catalog relationships.
