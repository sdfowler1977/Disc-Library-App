# Wave64 import

In Operations, choose **Wave64 import** and select a source. The container
holds one interleaved audio track. **Probe layout** reads the chunk table and
the format header without decoding a single sample. **Import audio** decodes
the samples and writes them to a supported output format. Overwrite is off by
default, so an existing destination is never replaced by accident. Cancel
stops the import at the next segment boundary.

## Command and RPC

Pass the same fields to the `wave64_import` tool or the command. The action
defaults to `convert`. The command accepts an action before the JSON object
or an `action` key inside it.

```sh
disc-library --wave64-import probe '{"source":"master.w64"}'
disc-library --wave64-import convert '{"source":"master.w64","output":"master.wav"}'
disc-library --wave64-import convert '{"source":"master.w64","output":"master.flac","format":"flac","workers":4}'
disc-library --settings-set 'wave64_import={"format":"flac","workers":2}'
```

| Saved control | Default | Meaning |
| --- | ---: | --- |
| `format` | auto | The output format. `auto` follows the extension of the chosen destination path. |
| `workers` | 0 | Zero uses every available CPU core. A positive count specifies the team size. |

Per-run fields override saved controls. `source` is required for every
action. `convert` takes `output`, optional `format` and optional
`overwrite`. An explicit `workers` count is honoured but never exceeds the
frame count, so every worker decodes at least one frame.

## The container

A Wave64 file is a RIFF descendant: the same 8-byte chunk discipline, but
with 64-bit sizes and 16-byte markers instead of four-character codes. Every
chunk carries a 16-byte GUID, an unsigned 64-bit size covering the marker and
the header, then the body padded to an 8-byte boundary. The file opens with
the `riff` marker, which holds the size of everything after its own header
and the `wave` marker that names the form type.

| Chunk | Marker | Carries |
| --- | --- | --- |
| `riff` | `72 69 66 66 2E 91 CF 11 A5 D6 28 DB 04 C1 00 00` | The enclosing RIFF container |
| `wave` | `77 61 76 65 F3 AC D3 11 8C D1 00 C0 4F 8E DB 8A` | The form type |
| `fmt ` | `66 6D 74 20 F3 AC D3 11 8C D1 00 C0 4F 8E DB 8A` | The format header |
| `fact` | `66 61 63 74 F3 AC D3 11 8C D1 00 C0 4F 8E DB 8A` | The reference frame count |
| `data` | `64 61 74 61 F3 AC D3 11 8C D1 00 C0 4F 8E DB 8A` | The interleaved samples |

Optional chunks are inventoried by name and skipped, never decoded: `levl`
carries the labelling chunks, `list` carries the metadata lists, `junk`
carries filler, and `bext`, `acid`, `marker` and `sumlist` carry the
editorial and summary material. An unknown marker is reported by the first
four bytes of its GUID in hexadecimal.

The `fmt ` body uses the same layout as a RIFF WAVE format header: the format
tag, the channel count, the sample clock, the average byte rate, the block
alignment and the bit depth. An extensible header carries a sub-format GUID
instead, whose first two words hold the real format tag.

## Encodings

| Format tag | Encoding | Decodes to |
| ---: | --- | --- |
| `0x0001` | Integer PCM at 8, 16, 24 or 32 bits | Linear PCM |
| `0x0003` | IEEE floating point at 32 or 64 bits | Linear PCM |
| `0x0006` | A-law | 16-bit linear PCM |
| `0x0007` | Mu-law | 16-bit linear PCM |

Eight-bit PCM is unsigned, so it decodes as `(byte − 128) / 128`. Sixteen,
twenty-four and thirty-two bit PCM are little-endian signed integers divided
by their full-scale value. Floating point samples are taken as they are; a
64-bit source keeps its full precision through the import instead of being
narrowed to 32 bits first. Mu-law and A-law expand to 16-bit linear levels
following the published companding curves, so no compression is lost.

A sample whose depth has no published decoder decodes to silence rather than
guessing, and the import reports the depth it read.

## Measurements

A probe reports the geometry the container declares, under these keys:
`format_tag`, `encoding`, `channels`, `sample_rate`, `byte_rate`,
`block_align`, `bit_depth`, `channel_mask` and `valid_bits`. The channel mask
and the valid bit count come from an EXTENSIBLE header and are reported only
when the file carries one. `frames` is the count the `data` chunk holds,
`fact_frames` the count the `fact` chunk claims, and the two are reported
together so a disagreement is visible rather than hidden. `riff_size` and
`file_size` record the container's own account of its length, `data_offset`
and `data_bytes` locate the samples inside the file, and `chunks` lists every
optional chunk by name and size.

A conversion reports the decoded frame count, the channel count, the sample
clock, the source bit depth, the worker count that ran, and the destination
path. The source is never modified.

## Failures

Every failure names the chunk or the field that caused it. A file whose first
marker is not the `riff` marker is not a Wave64 file. A `riff` size larger
than the file is reported as a length overrun before the chunk walk begins, so
a file chopped short is diagnosed by its declared length; a chunk that runs
past the end of a file whose declared length does match is reported as a
truncated chunk. A chunk whose size is smaller than its own header cannot be
walked. A frame that is not a whole number of samples wide cannot be split
between workers. An unsupported format tag, a missing `fmt ` chunk, a missing
`data` chunk, a channel count of zero and a sample clock of zero are each
reported on their own.

## Research references

The importer is written from scratch against the published format reference
and the published standards the container relies on:

- The container's own reference, *Wave64 Sound File Format*, revision 1.0,
  which defines the 64-bit RIFF discipline, the GUID chunk markers, the
  `riff`, `wave`, `fmt `, `fact` and `data` chunks, the optional `levl`,
  `list` and `junk` chunks, and the format tags listed above.
- The 16-byte markers are DCE common unique identifiers, whose layout and
  variant encoding are described in
  [RFC 4122, section 4.4](https://www.rfc-editor.org/rfc/rfc4122.html#section-4.4).
- The mu-law and A-law companding curves, their bias and segment tables and
  the 16-bit levels they expand to follow
  [ITU-T Recommendation G.711](https://www.itu.int/rec/T-REC-G.711), the
  published telephone-band companding standard.
- The floating-point encodings follow the published binary floating-point
  interchange formats, whose 32-bit and 64-bit layouts the importer reads
  directly from the sample bytes.