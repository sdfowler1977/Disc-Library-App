# Completion actions

Open **Operations → Completion actions**. Choose **Convert** for a file or folder, or **Schedule** for a recording. Use **Fields ›** for the remaining options. Leave the action controls empty for a regular job. A failed, missed, cancelled or unchanged recording and a queue with any failed item skip all completion actions.

For a conversion, choose a source, a new file or destination folder, and a built-in or [saved profile](conversion-profiles.md). For a recording, enter a station URL or local media path and a start time in Unix seconds. An omitted start means now. Duration and repetition use seconds. For a weekly recording, set **Repeat every** to `604800`. Leave it blank for a single recording. A repeating schedule carries the selected actions into each occurrence. Cancel the upcoming job to end the series.

The app or the local service must be running during the recording window. The background worker uses the app's catalog and the **stream.scheduler_enabled**, **stream.scheduler_poll_secs** and **radio.scheduler_enabled** settings. It does not wake a sleeping computer. **Run due** processes currently due jobs on demand. **Recordings** shows the primary recording and its follow-up result separately.

When publication succeeds, the following steps run in order.

1. **Stop studio outputs** finalizes active recording and stream outputs. An idle studio reports zero stopped outputs. A standalone CLI can connect to the local running service through its runtime connection file.
2. **Next profile** and **Next profile destination** apply another saved or built-in profile to the exact published files, in deterministic order. Files already in either folder are never swept into this follow-up. No follow-up launches another round of actions.
3. **Eject disc** takes the mounted optical disc's root path. **Status** lists identified discs. The original disc must still be present when the drive opens.
4. **Power after completion** defaults to **None**. Select **Sleep** or **Shutdown**, enable **Confirm power**, and choose a positive countdown in seconds (default 60). Changing the power choice clears confirmation. Submitting a job clears both controls. A failed step prevents all later steps, including power.

During the countdown use **Cancel power** in the bottom bar on any page. A second CLI or RPC client using the same app data can query **Status** and cancel by request ID. The job owner stays running through the countdown. Cancellation leaves finished recordings and conversions in place. An interrupted countdown cannot resume or issue an OS request after restart. OS authorization and inhibitors still apply. A submitted request describes what the app asked the OS to do.

## Command line and RPC

```sh
disc-library --conversion-profiles save '{"name":"review","profile":"edit","overrides":{"codec":"prores_422","sidecars":false}}'
disc-library --scheduled-completion-actions convert '{"source":"incoming","output":"edits","profile":"edit","next_profile":"review","next_folder":"review-copies","workers":6}'
disc-library --scheduled-completion-actions schedule '{"source":"https://station.example/live","title":"Evening concert","start":1900000000,"duration":3600,"repeat_seconds":604800,"timeout_ms":15000,"folder":"recordings","stop_outputs":true}'
disc-library --scheduled-completion-actions jobs '{"offset":0,"limit":20}'
disc-library --scheduled-completion-actions run_due '{"workers":4}'
disc-library --scheduled-completion-actions cancel_recording '{"id":42}'
disc-library --scheduled-completion-actions status
disc-library --scheduled-completion-actions cancel_power '{"request_id":"ID from status"}'
```

The RPC method and tool are both `scheduled_completion_actions`. Send the same fields with `action` set to the subcommand. The profile converter's `apply` and the radio catalog's `schedule` also accept a nested `completion` object. For example, `--convert program.mp4 program.mov --profile edit --completion '{"next_profile":"review","next_folder":"review-copies"}'` keeps the full conversion editor's override and marker support.

The same object accepts `"eject_drive":"/media/Disc"` or an explicit power selection such as `"power":"sleep","confirm_power":true,"confirmation_seconds":120`. The timer begins after all requested writes and device actions finish. A power cancellation applies only to that occurrence. The recording remains playable if a subsequent action fails. Inspect `failed`, `errors`, `completion_result` and, for recording batches, `completion_failures`.

The settings entry accepts only `profile`, `workers` and `confirmation_seconds`. For example, use `--settings-set 'scheduled_completion_actions={"workers":0,"confirmation_seconds":90}'`. Explicit job fields take precedence. Automatic worker selection follows the current resource mode, including all usable cores in YOLO mode. Positive worker budgets are retained as requested. A queue starts workers only for available files.

## Research references

The [scheduling guide](https://audials.com/how-to/en/schedule-radio-recordings/) describes timed and weekly recording windows. The [batch conversion reference](https://www.bhphotovideo.com/c/product/1022093-REG/audials_usa_4260114250647_audials_one_11.html/overview) includes automatic shutdown on completion. The [conversion profile guide](https://manualzz.com/doc/28775170/audials-one-12-software-user-manual) describes processing recorded material with saved profiles.

The OS request adapters use the [session manager power methods](https://www.freedesktop.org/software/systemd/man/latest/org.freedesktop.login1.html), [orderly shutdown](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-exitwindowsex) and [suspend](https://learn.microsoft.com/en-us/windows/win32/api/powrprof/nf-powrprof-setsuspendstate).
