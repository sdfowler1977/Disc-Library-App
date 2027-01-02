# Conversion queue completion actions

Configure the watch-folder conversion queue to sleep or power off the computer
after every queued job reaches a terminal state. Completion actions are an
explicit opt-in: the built-in default `power` value is `none`, which leaves
existing queue summaries, files, and receipts untouched until configured.

## Operations panel

Open **Operations -> Queue completion actions** to inspect status, save a
policy, start a countdown, or cancel a pending countdown:

- **Status** (`status`) reports the saved policy, any active pending countdown
  notice, and streamed, paginated completion receipts (newest first, without
  deleting receipts and without an artificial count cap). Optional `offset` and
  `limit` fields select a page; responses also report `offset`, `limit`,
  `returned`, `has_more`, `next_offset`, `memory_limited`, and any scoped
  `receipt_error`.
- **Configure** (`configure`) updates one or more policy fields (`power`,
  `countdown_seconds`, `failed_jobs`, `backend`). Omitted fields keep their
  current saved values.
- **Start** (`start`) begins a countdown immediately using the merged effective
  policy (requires `power` to be `sleep` or `shutdown`).
- **Cancel** (`cancel`) cancels a pending countdown (optionally targeting a
  specific `id`) and reaps stale notices left behind by an exited owner.

## Command line, settings, and RPC

The `--conversion-queue-completion-actions` CLI flag and the served
`conversion_queue_completion_actions` RPC/MCP tool accept the same JSON object
and read/write the same `conversion_queue_completion_actions` setting in the
settings registry:

```sh
disc-library --conversion-queue-completion-actions '{"action":"status"}'
disc-library --conversion-queue-completion-actions '{"action":"status","offset":0,"limit":50}'
disc-library --conversion-queue-completion-actions '{"action":"configure","power":"sleep","countdown_seconds":60,"failed_jobs":"skip","backend":"os"}'
disc-library --conversion-queue-completion-actions '{"action":"start"}'
disc-library --conversion-queue-completion-actions '{"action":"cancel"}'
disc-library --settings-get conversion_queue_completion_actions
```

| Field | Default | Allowed values | Meaning |
| --- | --- | --- | --- |
| `power` | `"none"` | `"none"`, `"sleep"`, `"shutdown"` | Power action requested when the queue finishes. `"none"` disables the completion hook. |
| `countdown_seconds` | `60` | Any non-negative 64-bit integer (`0..=u64::MAX`) | Wait duration in seconds before issuing the power request. `0` issues immediately. No artificial upper cap applies. |
| `failed_jobs` | `"skip"` | `"skip"`, `"proceed"` | Whether terminal failed jobs prevent (`"skip"`) or allow (`"proceed"`) the completion countdown. |
| `backend` | `"os"` | `"os"`, `"simulated"` | `"os"` invokes the platform power API; `"simulated"` records the completion receipt without suspending or powering off the host. |
| `id` | none | Non-negative 64-bit integer (`u64`) | Optional countdown identifier for `cancel`. |
| `offset` | `0` | Any non-negative 64-bit integer (`u64`) | Optional newest-first receipt offset for `status` pagination. |
| `limit` | none (`0` = unbounded) | Any non-negative 64-bit integer (`u64`) | Optional maximum receipts to return in one `status` page; omitted or `0` imposes no count cap and stops only at EOF or the active R16 memory budget. |

## Queue hook and durable state

When `watch_folder_auto_convert` finishes `run` or `watch` and the saved
`power` action is not `"none"`, the queue evaluates `after_queue`:

1. If any job is still `queued` or `running` (including jobs waiting for retry
   backoff), the hook returns `outcome: "queue_not_complete"` and starts no
   countdown.
2. If any job is `failed` and `failed_jobs` is `"skip"`, the hook records a
   `skipped_failed_jobs` receipt and returns `outcome: "skipped_failed_jobs"`.
3. Otherwise it acquires an exclusive file lock (`owner.lock`), writes a
   crash-safe notice (`pending.json`), waits out `countdown_seconds` while
   watching for `cancel` or external stop signals, transitions to the
   `issuing` phase under `state.lock`, invokes the selected backend, removes
   `pending.json`, and appends a durable JSONL receipt to `receipts.jsonl`.

All durable state lives under `<data home>/queue-completion/`:

- `pending.json` — active countdown notice (`id`, `power`, `countdown_seconds`,
  `started_ms`, `deadline_ms`, `phase`, `counts`).
- `owner.lock` — held for the lifetime of the active countdown owner.
- `state.lock` — serializes short state transitions (`claim`, `cancel`,
  `finish`).
- `receipts.jsonl` — append-only log of `skipped_failed_jobs`, `cancelled`,
  `issued`, and `failed` receipts. Receipts are never deleted or truncated on
  disk. `status` streams `receipts.jsonl` backward from the end of the file in
  chunks sized by the active R16 `memory_budget` (`Standard`, `Performance`, or
  `YOLO`) and reserves each parsed receipt against the shared residency ledger.
  If a page reaches the active R16 ceiling in `Standard` or `Performance` mode,
  `status` stops cleanly with `memory_limited: true`, `has_more: true`, and
  `next_offset` so callers can walk the entire history page by page. `next_id`
  likewise streams `receipts.jsonl` line-by-line in O(1) memory.

## Scoped receipt errors

Receipt persistence is descriptive bookkeeping and never hides or overwrites an
actual conversion or completion outcome:

- If `receipts.jsonl` cannot be opened or appended after a queue run, watch
  session, countdown, or cancellation completes, the actual conversion summary
  (`scan`, `jobs`, `counts`) and completion result (`outcome`, `power`,
  `backend`, `id`, `failed`, or OS `error`) are preserved and returned with a
  scoped `receipt_error` string.
- If `receipts.jsonl` cannot be opened or parsed during `status`, the saved
  `policy`, active `pending` notice, and any valid receipts already read are
  preserved alongside a scoped `receipt_error`.

## OS power backends

No external executable is spawned on any platform:

- **Windows (`crates/disc-os-ffi/src/platform_win.rs`)**: enables
  `SeShutdownPrivilege` on the current process token, calls `SetSuspendState`
  for sleep or `ExitWindowsEx(EWX_POWEROFF, ...)` (orderly, without
  `EWX_FORCE`) for power off, restores the previous privilege state, and closes
  the token handle.
- **Linux (`crates/disc-os-ffi/src/wayland_pipewire.rs`)**: connects directly
  to the D-Bus system bus socket (`/run/dbus/system_bus_socket`) and calls
  `org.freedesktop.login1.Manager` `Suspend(false)` or `PowerOff(false)` with
  `interactive = false` so existing inhibitors are respected.
- **Simulated (`backend: "simulated"`)**: runs the exact same durable notice,
  lock, countdown, cancellation, and receipt pipeline without calling the OS
  power API, so automated tests never suspend or shut down the machine.

## Reference numeric values

Every remaining fixed numeric default, unit conversion, and platform ABI
constant cites its exact reference; no artificial countdown cap or receipt
history truncation is imposed:

| Symbol | Value | Reference |
| --- | --- | --- |
| `DEFAULT_COUNTDOWN_SECONDS` (`src/queue_completion_actions.rs`) | `60` seconds | POSIX/Linux `shutdown(8)` manual specification (`+1` minute = 60 seconds implied when no time argument is specified) and the `conversion_queue_completion_actions` default in `src/settings_registry.rs`. User-configurable default, not a cap. |
| `COUNTDOWN_STEP` (`src/queue_completion_actions.rs`) | `200` ms (`Duration::from_millis(200)`) | Conversion queue filesystem signal polling interval in `src/queue.rs` (`Job::check`, `Duration::from_millis(200)`) and `src/radio_catalog/scheduler.rs`. |
| `MILLIS_PER_SECOND` (`src/queue_completion_actions.rs`) | `1_000` | International System of Units (BIPM SI Brochure): 1 second = 1,000 milliseconds. |
| `STREAM_MEMORY_POOLS` (`src/queue_completion_actions.rs`) | `2` | The two concurrent resident memory pools held during backward receipt streaming: (1) the scratch I/O read chunk buffer and (2) the accumulated parsed receipt page. Partitions a tight active R16 memory ceiling evenly (`ceiling / 2`) while otherwise using `memory_budget::BudgetPolicy::runtime_limits().io_chunk_bytes` (`src/memory_budget.rs`). |
| `deadline_from` / `now_ms` (`src/queue_completion_actions.rs`) | `u64::MAX` saturation | Representational ceiling of unsigned 64-bit integer millisecond timestamps (`std::u64::MAX`), preventing overflow without capping `countdown_seconds`. |
| `SE_PRIVILEGE_ENABLED`, `TOKEN_QUERY`, `TOKEN_ADJUST_PRIVILEGES` (`crates/disc-os-ffi/src/platform_win.rs`) | `0x0000_0002`, `0x0008`, `0x0020` | Win32 platform header `winnt.h`. |
| `EWX_POWEROFF` (`crates/disc-os-ffi/src/platform_win.rs`) | `0x0000_0008` | Win32 platform header `winuser.h` (orderly power-off without `EWX_FORCE`). |
| `SHTDN_REASON_MAJOR_APPLICATION`, `SHTDN_REASON_FLAG_PLANNED` (`crates/disc-os-ffi/src/platform_win.rs`) | `0x0004_0000`, `0x8000_0000` | Win32 platform header `reason.h`. |
| `SetSuspendState(0, 0, 0)` (`crates/disc-os-ffi/src/platform_win.rs`) | `bHibernate = FALSE`, `bForce = FALSE`, `bWakeupEventsDisabled = FALSE` | Win32 platform header `powrprof.h`. |
| `Suspend(false)` / `PowerOff(false)` (`crates/disc-os-ffi/src/wayland_pipewire.rs`) | `interactive = false` | `org.freedesktop.login1(5)` D-Bus `org.freedesktop.login1.Manager` specification over `/run/dbus/system_bus_socket`. |
