# Disc Library 0.1

This source bundle contains a Rust native Windows application and a separate Rust x86-64 Linux companion. See **Start here.md** for the user guide and **Linux.md** for the file protocol. Neither build has external Cargo dependencies. The Windows app calls Win32, Media Foundation and the locally available Windows codecs through direct ABI bindings. The Linux worker uses the standard library and Linux's no-replace rename operation.

## Build on Windows

Use a recent stable Rust compiler, MSVC build tools and a Windows SDK. The release builds were made with Rust 1.100.1. The icon resource is provided. To change it, run the Windows SDK resource compiler from the project directory with `rc /nologo /fo design/movie.res design/movie.rc`. Dazzle's four page templates, the control spec and the binding map live in design. build.rs reads the Dazzle identities and control labels at build time. The renderer and interaction code are in src. Runtime operation does not require a Dazzle service.

```powershell
cargo build --release --target aarch64-pc-windows-msvc
cargo build --release --target x86_64-pc-windows-msvc
cargo test
```

To run all tests on Windows, set DISC_LIBRARY_DATA to a dedicated temporary folder outside your live application data. Set DISC_LIBRARY_SAMPLE to a short, playable 1920 × 1080 H.264/AAC MP4. Keep localhost port 18767 free. Run `cargo test --release -- --include-ignored`. Tests include an actual intake delay and intentionally incomplete AI output. No commercial film or private configuration is included in this bundle.

## Build the companion

```sh
rustc --edition=2021 src/worker.rs --target x86_64-unknown-linux-musl -C linker=rust-lld -C opt-level=3 -C strip=symbols -o disc-worker
rustc --edition=2021 --test src/worker.rs -o worker-tests
./worker-tests
```

The Windows GUI is the default entry point. For console use the debug binary or redirect output from the Windows release executable and wait for exit. In command-line mode provide an explicit destination. The positional title selector counts the sorted list starting at 1.

```text
--drives
--scan DISC_ROOT
--probe VIDEO
--import SOURCE MOVIE_FOLDER [source|1080|2160] [--name TITLE] [--title N] [--cpu] [--detail] [--exchange DIR]
--snapshot OUTPUT.bmp [review|connections|preview]
--export NEW_SETTINGS_FILE
```

## Scope of verification

The test logs record development checks. The Dazzle page audit covers four editable design contracts and the adapter map. It does not certify the runtime. The program has not received independent acceptance review, accessibility certification, full hardware-matrix testing or code signing. Preview is silent. Playback support depends on the Windows codec set and the player used for the finished file. The current build covers the common single-feature workflow. It has no automatic online metadata lookup, protected-sector access, subtitle processing, multitrack audio selection or multi-clip Blu-ray assembly.
