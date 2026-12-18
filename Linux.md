# Disc Library companion for x86-64 Linux

The Linux executable reads mounted discs and bridges a shared folder to an existing local ComfyUI server. The Windows app owns the queue, native MP4 conversion and publishing. The companion runs in a terminal. No background service is installed.

## Read a disc from Linux

Use a mounted, readable DVD or Blu-ray folder. Point the Windows **Recording intake** at the same shared directory and apply before staging files. Choose an empty, private intake folder so no existing recordings can be confused with new ones.

```sh
chmod +x disc-worker
./disc-worker --scan /media/dvd
./disc-worker --stage /media/dvd /mnt/intake 'Movie (Year)' 1
```

The number is the one-based row from the scan, sorted longest first. Single-clip Blu-ray features and DVD program chain sector ranges are supported. The worker writes a partial file, then publishes a complete stream without replacing an existing recording. If a read fails, a .part file may remain for inspection. The program does not unmount or eject discs.

## Connect an existing AI workflow

Use a distinct exchange folder. Both machines must be able to read and write it. The Windows side creates a numbered job directory and writes input.mp4 before publishing request.json. A worker receives a same-size SDR H.264 intermediate and a target size. This adds an encoding pass. Test a short sample and compare the final picture and sound.

1. Start with your own working ComfyUI video-to-video upscaling workflow and export its API-format graph. The companion takes the graph itself, without an outer prompt envelope. You need nodes capable of opening an absolute input path and saving a finished MP4 at the requested absolute output path. Confirm the workflow handles a full film in bounded batches and preserves audio, frame rate and duration.
2. Change the input path string to `{{input}}` and the final path string to `{{output}}`. Where integer dimensions are needed, use the quoted placeholders `"{{width}}"` and `"{{height}}"`. The bridge substitutes numbers before submission. If the graph supports only relative paths or filename prefixes, use an adapter that meets the file contract below. No particular model or third-party node package is bundled.
3. Start the worker with the port your local service actually uses. The example assumes 8188.

```sh
./disc-worker --worker /mnt/ai-exchange /path/to/video-api.json 8188
```

Use `--once` in place of `--worker` to claim a single pending job. For two GPUs, configure one server instance per GPU and run one worker per instance on its respective port. The instances choose their GPUs. Each worker claims one directory at a time. Two workers can take separate films. The companion does not split one movie across cards.

4. Choose **AI worker** and 1080p or 4K on Windows. Use **Apply**. Watch the first short job in both programs.

The worker only calls the local loopback server. It posts the API graph to /prompt and checks /history for that prompt ID. A successful workflow needs to create result.mp4. A failure marker stops the Windows job. Retry creates a fresh request. If the server is unavailable or a job is interrupted, inspect the exchange folder before cleaning up. Stopping a Windows job does not necessarily stop submitted work on the GPU.

## Use any other model or harness

The worker is optional. The file contract is the stable interface for a future model or agent.

- Wait for a numbered directory containing request.json, then claim it by atomically creating the claim directory. Skip jobs already claimed or carrying a cancel, complete or failed marker.
- Read the width and height from request.json. Use input.mp4 as a read-only source. Both are inside the job directory. Ignore any user-supplied alternate paths.
- Write result.mp4 with H.264 video at exactly the requested geometry and AAC sound. Close the file completely before creating the empty file named complete. Use failed if processing fails. Leave source and result files in place until Windows has finished verifying and publishing the movie.
- The Windows app checks media readability, size, codecs and duration. Those checks cannot verify artistic quality or whether the model improved every frame. Review the first result before enabling unattended imports.

The Windows MCP endpoint is a separate, optional read-only queue monitor for RLLM. The file exchange handles the video. The connector was tested with a simulated HTTP server. A real GPU workflow still needs configuration and validation on your hardware.
