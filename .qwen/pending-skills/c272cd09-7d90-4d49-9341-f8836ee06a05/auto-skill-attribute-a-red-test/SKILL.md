---
name: attribute-a-red-test
description: Attribute an intermittent or concurrency-only test failure before touching any code, using a base-tree control leg that runs the unmodified base against itself
source: auto-skill
extracted_at: '2026-12-19T06:38:38.747Z'
---

A red test is a symptom until it is attributed. The question is never "is my diff guilty?" but
"does the same failure occur without my diff?" Answer it with a control leg, then change code.

## Procedure

1. **Reproduce in isolation first.** Run the failing test alone, sequentially, with nothing else
   running. If it passes alone, the fault is environmental or timing-related, not a logic error in
   the changed code.
2. **Test concurrency as the variable.** Run the same test twice at the same time. Two failures
   with one green means the two runs interfere with each other.
3. **Find the shared state.** Grep the test helpers for fixed absolute paths:
   `std::env::temp_dir().join(format!("<prefix>-{name}"))` combined with a `remove_dir_all`
   before use. A fixed path plus a pre-use delete means every concurrent run destroys the other
   run's output file. A missing-file error (`Os { code: 2, kind: NotFound }`) on a file the test
   itself just wrote is this signature.
4. **Run the control leg.** Take the base commit's tree, unmodified, and run *its own compiled
   test binary* twice concurrently. If the unmodified base fails the same way, the fault
   pre-exists the diff — the lane is innocent and the suite is unsafe to run in parallel.
   - Get the base tree without disturbing the lane's tree:
     `git archive <base-commit> | tar -x -C <scratch>` (plus any `crates/` directory), or
     `git worktree add --detach <scratch> <base-commit>`.
   - Run the compiled binary directly, not through cargo, so the two runs are not serialised by
     a build lock: `<target>/debug/deps/<bin> <test filter> --exact`.
5. **Re-verify the lane sequentially.** With no other cargo or rustc process running
   (`pgrep -a cargo`), run the whole suite once, end to end. That is the run that counts.
6. **Report, do not absorb.** A defect in a file owned by another lane is that lane's to repair.
   Do not fold the fix into your commit; hand the owner the reproduction and the evidence.

## Traps

- **A paired differential that runs two trees at once is itself a concurrency experiment.** Two
  trees sharing one fixed scratch path will produce a systematic winner/loser split (6/6 green
  versus 6/6 red) that reads exactly like a regression. Sequence the two legs, or accept that
  the result only says "something collided".
- **One green run proves nothing about an intermittent fault.** The same test can pass in
  isolation and fail in every concurrent run.
- **Do not "fix" it by changing the other lane's test.** The ownership boundary is part of the
  brief, and a silent repair in someone else's subtree hides the defect from its owner.
- **Evidence, not inference.** A red attributed to a shared scratch path needs the base-vs-base
  control leg before it is a conclusion; otherwise it is a hypothesis.

## Worked example (2026-12-19)

A lane's paired base-vs-lane differential came back base 6/6 green and lane 6/6 red on
`media_pipeline::tests::an_encoded_file_carries_only_playback_metadata`, which looked like a
lane regression. The test helpers used fixed paths (`/tmp/disc-pipeline-{name}`,
`/tmp/disc-mp4-{tag}`) and removed them before use. Running the base tree's own test binary
twice concurrently reproduced the identical `NotFound` at `src/media_pipeline/tests.rs:166`, so
the fault pre-existed the diff. The lane tree then passed the full suite sequentially with no
concurrent cargo. The defect was reported to the owning lane, not fixed in the lane's commit.
