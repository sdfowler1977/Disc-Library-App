# Portable device transfer

Choose **Operations → Portable device transfer** to copy or convert selected
library items, playlists or collections to a connected portable, removable or
network destination. The operation reads the library catalog when it is
available so a title or an episode number can stand in for a path, and it
leaves the source media untouched. Every published file is verified before the
run reports success: copied files are checked against the source SHA-256 digest,
converted outputs are parsed or decoded through the built-in format readers
before publication, and the published file is checked against its expected
SHA-256 digest after the atomic move.

**Scan** lists only connected portable, removable, and network destinations
(excluding fixed operating-system volumes such as `/`, `/boot/efi`, or fixed
system drive letters). **Plan** resolves the selection inside the named library
root and previews every file the transfer would publish, together with the
converted output size estimate, the capacity decision, and the collision
decision for each name. **Transfer** runs the plan. **Status** shows the last
transfer report and its resumption state. **Profile save**, **Profile list**
and **Profile delete** manage saved transfer profiles that later transfers
reuse.

The selection names exactly one of `items` (library paths, catalog titles or
file names, relative to the library root or absolute strictly inside it),
`playlist`, or `collection`. Absolute paths or relative traversals resolving
outside the library root are refused. A request without a selection, or with
any unresolvable selection entry, refuses the whole request before anything is
published.

## Commands

The CLI takes a JSON object, with the action either in that object or as a
separate argument. The served tool is `portable_device_transfer` and accepts
the same object. The operation has no media output path; it publishes to the
`destination` folder.

```sh
disc-library --portable-device-transfer scan
disc-library --portable-device-transfer plan '{"destination":"/media/user/USB","items":["Film.mp4"],"format":"source"}'
disc-library --portable-device-transfer transfer '{"destination":"/media/user/USB","playlist":"Weekend","collision":"rename"}'
disc-library --portable-device-transfer transfer '{"action":"transfer","collection":"Favourites","destination":"/run/media/user/SD","profile":"Phone"}'
disc-library --portable-device-transfer status
disc-library --portable-device-transfer profile_save '{"name":"Phone","destination":"/media/user/Phone","format":"mp4","height":720}'
disc-library --portable-device-transfer profile_list
disc-library --portable-device-transfer profile_delete '{"name":"Phone"}'
```

The transfer response includes the destination, the number of workers used,
the number of resumed files, whether the run was cancelled, whether resumption
state persisted (`state_persisted`), one report per file, and the totals. Each
file report carries the source path, the published destination, whether it is a
sidecar or conversion, the status, the size, and the SHA-256 digest of the
published file, or the error when the file failed. Warnings name insufficient capacity (in `plan`), empty selections with no media
to publish, cancelled runs, destinations that are disconnected or unavailable
before or during the transfer, and any resumption-state write failure (which
never overwrites a completed transfer's truthful per-file result). An
unresolvable selection entry refuses the whole request before anything is
published, and a `skip` collision produces a per-file `skipped` status rather
than a top-level warning. A file error never loses the source media and never
publishes a partial file.

## Transfer settings

The shared settings key is `portable_device_transfer`. Save a JSON object of
transfer preferences there or override them in **Transfer settings** or the
request. A named `profile` fills only the fields the request leaves unset.
Selections, actions and the destination of one run apply to one request only.

| Field | Default | Meaning |
| --- | --- | --- |
| `destination` | — | Portable, removable or network folder to publish into |
| `format` | `source` | `source` keeps the original container; `mp4`, `mov`, `mkv`, `wav`, `flac`, `m4a` or `ac3` converts with the built-in encoder or remuxer |
| `height` | 0 | Target 32-bit unsigned picture height (`0..=4294967295`) for a conversion; 0 keeps the source height |
| `folder_template` | `{title}` | Folder name rule under the destination |
| `file_template` | `{title}` | File name rule; unknown tokens are refused |
| `include_subtitles` | true | Copy subtitle sidecars (`.srt`, `.ass`, `.ssa`, `.sub`, `.idx`), renaming them to share the rendered media basename |
| `include_artwork` | true | Copy artwork sidecars (same-stem images renamed to the rendered media basename, plus folder artwork `poster`, `fanart`, `cover`, `folder`, `movie`, `thumb`, `banner` in `.jpg`, `.jpeg`, `.png`, `.webp`) |
| `collision` | `rename` | `rename` publishes beside the existing file using a UTC timestamp and non-digit SHA-256 disambiguator with no suffix ceiling, `skip` leaves it and records a per-file `skipped` status, `overwrite` replaces it in place, `fail` reports the conflict |
| `verify` | true | Verify copies by SHA-256 and converted files by built-in codec/container validation plus post-publish SHA-256 |
| `workers` | 0 | Multicore CPU scheduling (`0` uses `std::thread::available_parallelism()`, bounded only by the number of files to transfer; any positive integer is accepted with no fixed upper cap) |
| `reserve_bytes` | 0 | Free space kept in reserve beyond the required bytes |

Name templates may reference `{title}`, `{show}`, `{season}`, `{episode}`,
`{year}` and `{artist}`. Values come from the library catalog when the entry
is known and from the file name otherwise. Publication uses a hidden temporary
part file carrying a non-digit SHA-256 tag and an atomic move that never
replaces an existing user file unless `overwrite` was requested. A cancelled or
failed run keeps its state, and a later run resumes only files whose
destination, expected target path, target format, height, conversion flag, and
source file metadata all match and whose published file still verifies. The
transfer profiles live in `transfer-profiles.json` and the resumption state in
`transfer-state.json` under the configured data folder.

## Method notes

The transfers above are produced by the built-in readers, encoders, and
remuxers, an in-house RFC 8259 JSON parser/serializer, an in-house NIST FIPS
180-4 SHA-256 hasher, and deterministic capacity, naming, and verification
code. Lossless audio conversions to `.wav` and `.flac` carry the source audio
bit depth (`24`-bit output for sources exceeding 16 bits per sample, including
20-bit, 24-bit, 32-bit integer, and 32-bit IEEE 754 float sources; `16`-bit
output for 8-bit and 16-bit sources, widening 8-bit unsigned PCM losslessly),
and verification checks that the decoded output preserves that expected bit
depth. Capacity planning computes converted output byte estimates from source
media headers (RIFF WAVE `WAVEFORMATEX` / full `WAVEFORMATEXTENSIBLE` `fmt `
and `data`, FLAC `STREAMINFO`, or container duration/profile) and the built-in
conversion settings rather than raw input file sizes. Collision and temporary
part-file disambiguators encode all 32 bytes of a NIST FIPS 180-4 SHA-256
digest with no truncation. Streaming I/O uses the active `memory_budget` chunk
size (default 64 KiB = 65,536 bytes in Standard mode, matching
`src/conversion_resources.rs` and `src/file_convert/pcm.rs`). Running a
transfer does not change the system volume.

## Reference floor

The supported formats, OS device classification, hashing, JSON interchange,
naming rules, and numeric bounds are grounded in the following published
specifications:

- **JSON data interchange**: [RFC 8259 — The JavaScript Object Notation (JSON) Data Interchange Format](https://www.rfc-editor.org/rfc/rfc8259) (grammar, string escapes, and UTF-16 surrogate pairs `0xD800..=0xDBFF` / `0xDC00..=0xDFFF`).
- **Cryptographic verification and disambiguator tags**: [NIST FIPS 180-4 — Secure Hash Standard (SHS)](https://csrc.nist.gov/pubs/fips/180-4/upd1/final) (SHA-256: 512-bit / 64-byte message blocks, 64 compression rounds, full 256-bit / 32-byte digest with no truncation, initial hash values `H0..H7`, and round constants `K0..K63`).
- **RIFF WAVE PCM input and 44-byte PCM header sizing**:
  - [Microsoft Learn — `WAVEFORMATEX` structure](https://learn.microsoft.com/en-us/windows/win32/api/mmreg/ns-mmreg-waveformatex) (`WAVE_FORMAT_PCM = 0x0001` for 8-bit unsigned PCM with silence midpoint 128 and signed 16-bit PCM, `WAVE_FORMAT_IEEE_FLOAT = 0x0003` for 32-bit IEEE 754 float, and 16-byte `PCMWAVEFORMAT` / 18-byte `WAVEFORMATEX` `fmt ` header).
  - [Microsoft Learn — `WAVEFORMATEXTENSIBLE` structure](https://learn.microsoft.com/en-us/windows/win32/api/mmreg/ns-mmreg-waveformatextensible) (`WAVE_FORMAT_EXTENSIBLE = 0xFFFE` for 24- and 32-bit PCM, >2 channels, and speaker layouts: 40-byte minimum `fmt ` chunk, `cbSize >= 22`, `wValidBitsPerSample` MSB-aligned within `1..=wBitsPerSample`, `dwChannelMask` speaker-position bitmask excluding reserved bits `0x7FFC_0000` and rejecting masks with more set bits than `nChannels`, and full 16-byte `SubFormat` GUID matching `KSDATAFORMAT_SUBTYPE_PCM` `{00000001-0000-0010-8000-00aa00389b71}` or `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT` `{00000003-0000-0010-8000-00aa00389b71}`). Legacy tag-1 24- and 32-bit PCM WAV files are accepted alongside `WAVEFORMATEXTENSIBLE`.
  - [IEEE 754-2019 — Floating-Point Arithmetic](https://standards.ieee.org/ieee/754/6210/) (binary32 24-bit significand precision mapped to signed 24-bit linear PCM `[-2^23, 2^23 - 1] = [-8,388,608, 8,388,607]`) and [Library of Congress — WAVE Audio File Format (FDD000001)](https://www.loc.gov/preservation/digital/formats/fdd/fdd000001.shtml) (12-byte RIFF + 24-byte `fmt ` + 8-byte `data` header = 44 bytes).
- **FLAC lossless audio and `STREAMINFO` sizing**: [RFC 9639 — Free Lossless Audio Codec (FLAC)](https://www.rfc-editor.org/rfc/rfc9639) (4-byte `fLaC` marker + 38-byte `STREAMINFO` block = 42 bytes, 4096-sample default block size, frame-header sample-size codes `0x04` = 16-bit and `0x06` = 24-bit, section 9.1 maximum 16-byte frame header + 2-byte CRC-16 footer + 1-byte/channel subframe header overhead, and RFC 1321 PCM MD5 integrity check).
- **AAC-LC and ISO Base Media / MP4 / M4A / MOV**: [ISO/IEC 14496-3 (AAC-LC 1024-sample access unit)](https://www.iso.org/standard/76383.html) and [ISO/IEC 14496-12 (ISO Base Media File Format: 32-bit picture dimensions, 4-byte `stsz` + 4-byte `stco` = 8 bytes/frame sample-table overhead)](https://www.iso.org/standard/83102.html). Video bitrate/size estimation maps target picture heights to the built-in `delivery_profiles::PlaybackProfile` ladder (`720` Portable per ITU-R BT.709 / SMPTE ST 296, `1080` Living Room per ITU-R BT.709 / SMPTE ST 274, `2160` Home Theater per ITU-R BT.2020 / SMPTE ST 2036-1, and source height Archival Master).
- **Matroska (MKV)**: [RFC 9559 — Matroska Media Container Format Specifications](https://www.rfc-editor.org/rfc/rfc9559) (EBML container and 32-bit unsigned `PixelHeight`).
- **Dolby Digital (AC-3)**: [ATSC A/52 — Digital Audio Compression (AC-3, E-AC-3) Standard](https://www.atsc.org/standard/a52-digital-audio-compression-ac-3-e-ac-3/) (syncword `0x0B77` and nominal frame bitrate table).
- **Standard broadcast PCM fallback sample rate**: [AES3 / ITU-R BS.646](https://www.itu.int/rec/R-REC-BS.646/en) (48 kHz stereo PCM when an input container reports duration without an explicit audio sample header).
- **Subtitle sidecars**: [Library of Congress — SubRip (.srt, FDD000569)](https://www.loc.gov/preservation/digital/formats/fdd/fdd000569.shtml), SubStation Alpha (`.ass`/`.ssa`), and DVD VobSub (`.sub`/`.idx`).
- **Connected destination discovery**:
  - Linux: [Linux `proc(5)` manual (`/proc/mounts` octal unescaping)](https://man7.org/linux/man-pages/man5/proc.5.html) and [Linux Kernel `sysfs-block` ABI (`/sys/class/block/<dev>/removable`)](https://www.kernel.org/doc/Documentation/ABI/testing/sysfs-block).
  - Windows: [Microsoft Learn — Volume Management (`FindFirstVolumeW` / `FindNextVolumeW` / `GetVolumePathNamesForVolumeNameW`)](https://learn.microsoft.com/en-us/windows/win32/fileio/displaying-volume-paths) for both drive-letter and folder-mounted volumes (buffer grown dynamically on `ERROR_MORE_DATA = 234`), [Microsoft Learn — `IOCTL_STORAGE_QUERY_PROPERTY` / `STORAGE_BUS_TYPE`](https://learn.microsoft.com/en-us/windows/win32/api/winioctl/ne-winioctl-storage_bus_type) (`BusType1394 = 4`, `BusTypeUsb = 7`, `BusTypeSd = 12`, `BusTypeMmc = 13` for external portable disks), [Microsoft Learn — `GetLogicalDrives` / `GetDriveTypeW`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getdrivetypew) (26-bit `A..=Z` bitmask; `DRIVE_REMOVABLE = 2`, `DRIVE_REMOTE = 4`; excludes fixed internal OS volumes `DRIVE_FIXED = 3`, optical drives `DRIVE_CDROM = 5`, and RAM disks `DRIVE_RAMDISK = 6`), [Microsoft Learn — `WNetOpenEnumW` / `WNetEnumResourceW`](https://learn.microsoft.com/en-us/windows/win32/api/winnetwk/nf-winnetwk-wnetenumresourcew) (`RESOURCE_CONNECTED = 1`, `RESOURCETYPE_DISK = 1`, 16 KiB initial buffer grown dynamically on `ERROR_MORE_DATA = 234` for mapped network drives and unmapped connected UNC shares `\\server\share`), and [Microsoft Learn — `GetVolumeInformationW` / `MAX_PATH + 1 = 261` UTF-16 buffer](https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation).
- **Portable filename sanitization and date/time stamps**: [Microsoft Learn — Naming Files, Paths, and Namespaces](https://learn.microsoft.com/en-us/windows/win32/fileio/naming-a-file) (prohibited characters `< > : " / \ | ? *` and trailing dots), [POSIX.1-2017 Pathname Resolution](https://pubs.opengroup.org/onlinepubs/9699919799/basedefs/V1_chap04.html#tag_04_13), and [ISO 8601-1:2019](https://www.iso.org/standard/70907.html) (four-digit calendar year `YYYY` and UTC date-time stamp).
- **Binary size prefixes in Operations output**: [IEC 80000-13](https://www.iso.org/standard/31898.html) (base-1024 prefixes `B`, `KiB`, `MiB`, `GiB`, `TiB`, `PiB`, `EiB`).
