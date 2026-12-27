# shq

The SpeedHQ (SHQ) intra picture codec in pure Rust, vendored from
[MikanseiLaboratory/shq-rs](https://github.com/MikanseiLaboratory/shq-rs)
(MIT OR Apache-2.0) for Disc Library's native NDI studio input/output. NDI
carries its high-bandwidth video as SHQ2, so a product-owned NDI receiver
needs the decoder and a product-owned NDI sender needs the encoder; linking
the proprietary NDI SDK is not an option.

The vendored tree is documented in `NOTICE`, which lists every adaptation
made here. Upstream ships SHQ0, SHQ2, SHQ4, SHQ7 and SHQ9 encoders and
decoders; Disc Library uses SHQ2 (4:2:2, the NDI video fourcc) and keeps the
other variants available through the same `encode`/`decode` entry points.

## Use from Disc Library

`src/capture/studio/ndi.rs` is the only consumer:

- the NDI sender encodes each program frame with `shq::encode` into the SHQ2
  payload of its video packets;
- the NDI receiver decodes every incoming video payload with `shq::decode`
  and converts the planes back to the studio's BGRA frames.

The crate's own tests (`tests/roundtrip.rs`, `tests/captured_fixture.rs`)
run as part of the repository's test suite; the captured fixture is a real
NDI SHQ2 bitstream, so the decode path is checked against a capture and not
only against the crate's own encoder.
