---
name: disc-library-lane-module-delivery
description: Deliver a new pure-Rust module lane in Disc-Library-App - declare it in every crate root, calibrate it against the product's own preset, cross-check the Windows path, and commit without trailers
source: auto-skill
extracted_at: '2026-12-19T06:38:38.747Z'
---

The lane brief for a new module in this repo is only half the job. The half that gets missed is
wiring: a module that is not declared in every crate root that can reach it, and a derived
constant that is never tied back to the product's own preset, both look finished until the next
platform is compiled or the next quality step is picked.

## Procedure

1. **Read the brief's boundaries and list them.** Note the directories other lanes own and the
   rules the lane must satisfy (no outside programs, pure Rust, neutral naming, no version
   numbers in names or labels, playback-only output metadata). Write the changed-file list before
   coding; a lane stays inside it.
2. **Keep the module pure Rust.** No `unsafe` outside the FFI crate, no `std::process` or
   `Command`, no external binary, no version numbers, no brand or product names in the file, its
   identifiers or its user-facing labels. Grep the finished file for `unsafe`, `std::process`,
   `Command`, vendor tokens and `\d+\.\d+\.\d+` before committing - the release gates check this
   too, but a targeted scan names the offender in one line.
3. **Declare the module in every crate root that can reach it.** `src/main.rs` and `src/node.rs`
   are both crate roots, and `src/node.rs` declares its own Windows-only `mod media`. A module
   referenced from a Windows-only path but declared only in `main.rs` compiles on Linux and
   fails on Windows with `E0433 cannot find <module> in crate`. Declare it in both:
   `mod <module>;` in `main.rs`, `#[cfg(windows)] #[allow(dead_code)] mod <module>;` next to the
   matching declaration in `node.rs`.
4. **Calibrate derived constants against the product's own preset.** If the module computes a
   rate, a budget or a ladder, do not invent the numbers: derive them from the product's
   existing preset (for example the quality preset's `kbps(height, texture)`) and pin the
   agreement with a test that asserts the two stay within a stated tolerance for every step and
   every size class. The test is the deliverable that stops the two from drifting apart.
5. **Wire the module into the real path.** A module with no production consumer is an orphan.
   Make the computed result drive the actual behaviour - the queue's reservation and encoder
   order, the encode path's bitrate - and make the fallback order explicit: the preferred
   encoder first, the safe path always present, and the preferred path never allowed to spend
   less than the safe one.
6. **Prove it, in this order.**
   - Full suite, sequential, nothing else building: `CUDA_VISIBLE_DEVICES='' nice -n 19 cargo
     test --offline`. A run with another cargo process alive proves nothing.
   - The platform-only path: `cargo check --offline --target x86_64-pc-windows-gnu`. This is the
     compile leg only; on a Linux host the Windows runtime leg is **not measured**, and the
     report must say so.
   - The release gates by name: `cargo test --offline --test release_gates`.
7. **Commit atomically and clean up in the same step.** Stage the explicit paths, including the
   new untracked file:
   `git add src/<new>.rs src/<a>.rs src/<b>.rs` then `git commit -F -` with the subject and body
   on stdin.
   - **No trailers.** The harness appends a co-authored-by line by default; the brief forbids it.
     After committing, check `git log -1 --format=%B` for trailer lines and amend if one slipped
     in.
   - **Do not push.** Leave the branch with no upstream.
   - **Remove the lane's scratch** (base trees, copies, logs) in the same step as the commit;
     only the commit and its evidence remain.
   - Finish with `git status --short` empty and `git branch --show-current` naming the lane's
     branch.

## Traps

- `cargo test` on Linux never compiles the Windows-only path, so a green suite does not prove
  the Windows wiring. Only the cross-target check does.
- A module full of settings the encoder surface does not consume yet is still a live orphan
  risk; keep it reachable from a named caller or fold it into the surface that uses it.
- Deriving a rate ceiling from "what looks reasonable" instead of from the product's own encoder
  arguments produces a number that quietly disagrees with the software path.
- Never let a red from a neighbouring lane's test into your commit; attribute it separately
  (see the `attribute-a-red-test` skill) and report it to its owner.
