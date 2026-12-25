# Soak Benchmarks

The product carries a soak benchmark for the physical hosts the measurements
run on. A soak repeats one production path and records what the host actually
did, so the defaults can be tuned from live telemetry instead of guesswork.

Every scenario drives the product's own production path. Nothing in a soak
starts another program, and a soak needs no accelerator: a host without one
measures the CPU baseline and says so in the report.

## Scenarios

| Scenario | What it repeats | The path it drives |
| --- | --- | --- |
| `verify` | The hardware matrix verification | The product's own `--hw-verify` harness |
| `movie` | The full-movie processing of a source | The disc job for an optical drive, the conversion pipeline for a media file |
| `capture` | The live capture and the live publish | The capture engine; studio mode when a live publish endpoint is configured |

## Running a soak

```text
disc-library --hw-soak verify --soak-iterations 16 --soak-report report.json
disc-library --hw-soak movie --soak-source /media/cdrom --soak-destination ~/soak-out --soak-iterations 16
disc-library --hw-soak movie --soak-source ~/Movies/title.mkv --soak-iterations 8
disc-library --hw-soak capture --soak-fps 60 --soak-height 2160 --soak-seconds 60 --soak-iterations 8
disc-library --hw-verify --soak --soak-quick --soak-iterations 4
```

| Flag | What it asks for |
| --- | --- |
| `--soak-iterations N` | How many times the scenario runs |
| `--soak-quick` | Stays on the quick verification path, which opens no hardware encoder |
| `--soak-source PATH` | The optical drive or media file the movie scenario reads |
| `--soak-destination PATH` | The folder the run writes into |
| `--soak-seconds N` | How long each capture iteration runs |
| `--soak-fps N` | The frame rate the capture scenario asks for |
| `--soak-height N` | The picture height the capture scenario asks for |
| `--soak-report PATH` | Where the JSON report is written |

The report holds the host telemetry once - the operating system, the processor
architecture, the logical CPU cores, the vector and matrix extensions, the
resource mode in force, the measured system memory and the resident ceilings -
and the measurement of every iteration: how long it took, whether the work ran
on an accelerator that returned an execution receipt or fell back to the CPU,
the bytes and pictures it produced, the accelerator route the product selected
with the reason for the fallback, and the scenario's own facts.

An iteration that fails is recorded with the reason and the run continues, so a
soak reports the failures it found instead of stopping at the first one. The
command exits with a failure when any iteration failed.

## The headless surface

The served MCP surface carries the same soak as `soak.run`:

```text
soak.run {"scenario": "verify", "iterations": 16, "quick": true, "report": "report.json"}
```

## Tuning from the telemetry

The report is the input for the per-architecture defaults: the CPU cores, the
vector and matrix extensions, the memory in force and the accelerator receipt
of every iteration. The Standard, Performance and YOLO resource modes keep
their own budgets; a soak measures them and never changes them.
