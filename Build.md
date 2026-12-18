# Disc Library 0.2 source

The application owns its Rust Win32 UI, movie queue, disc parsing, OS codec bridge, processing scheduler, MCP toolkit, HTTP transport and client. The .cargo directory configures offline builds against the included versioned Rust sources in vendor. The lockfile pins the graph. Source licenses are included alongside the libraries. The direct libraries provide JSON parsing, Base64, SHA-256, random bytes, HTTP header parsing and mDNS. They compile into the executables.

## Windows build

Use stable Rust with the MSVC build tools and SDK. Open a terminal in this directory. The desktop binary reads Dazzle layout IDs and labels at build time and links the included icon resource. There is no runtime dependency on Dazzle, Python or the build machine.

```powershell
cargo build --offline --locked --release --target aarch64-pc-windows-msvc --bin disc-library --bin disc-client
cargo build --offline --locked --release --target x86_64-pc-windows-msvc --bin disc-library --bin disc-client
cargo test --offline --locked --release --bin disc-library
```

The full suite needs a dedicated empty DISC_LIBRARY_DATA test directory and the path of a short 1080p H.264/AAC MP4 in DISC_LIBRARY_SAMPLE. Close any other local MCP listener on port 18767. Run `cargo test --offline --locked --release --bin disc-library -- --include-ignored --test-threads=1`. Keep your normal user settings separate from test data.

## Linux build

```sh
cargo build --release --locked --offline --bin disc-node --bin disc-client
rustc --edition=2021 src/worker.rs -O -o disc-worker
```

The delivered Linux binaries use the x86_64-unknown-linux-musl target and rust-lld. For cross building add that target to Rust, set CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER to rust-lld and pass --target x86_64-unknown-linux-musl. Add -C linker=rust-lld to the rustc command. Linux deployment requires the system tools and model listed in Node.md. The model weights ship separately with the Linux package. Do not copy service credentials into source control.

## Verification

See Windows tests.txt and End to end.txt. The packaged ARM64 GUI connected to the paired Linux service. A real neural clip crossed from the Surface to Bodhi and back on CPU. Authenticated tool discovery was tested from Bodhi to Windows. DNS-SD discovery was tested locally. The physical 3090 cards, a full-length neural movie, a production NAS write, commercial encrypted video conversion, Plex playback and an actual third-party harness UI were not tested. A Linux terminal service and client are included. The graphical interface targets Windows.
