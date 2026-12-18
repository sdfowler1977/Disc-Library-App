# Linux x86-64 processing service

The deployed service on Bodhi uses the Rust disc-node executable in ~/Disc-Library/engine. CPU is the default. GPU commands use the specified CUDA device through Bodhi's existing ComfyUI PyTorch environment. The Rust worker uses /usr/bin/ffprobe and /usr/bin/ffmpeg for media I/O and H.264/AAC. The only Python module supplied is a raw RGB frame adapter to Spandrel, NumPy and PyTorch. No package installation or ComfyUI HTTP server is needed on the configured Bodhi host.

## Service controls on Bodhi

```sh
systemctl --user status disc-library-node
systemctl --user restart disc-library-node
systemctl --user stop disc-library-node
```

Automatic startup is optional. The user unit can be enabled with `systemctl --user enable --now disc-library-node`. A headless system also needs a running user service manager. The unit limits the worker to 5 GB of host RAM and four CPU cores of total processing time. A CPU slot and two independent CUDA slots serialize work within each slot. GPU processing is selected per job. The service does not distribute a single movie over two cards.

## New host deployment

1. Extract into a new location so existing state and credentials are preserved. The systemd unit expects ~/Disc-Library. Set executable permissions on engine/disc-node, engine/disc-client and engine/disc-worker. Create the state directory with mode 700.
2. Standard and adaptive processing require the native FFmpeg programs above. Neural processing additionally requires a functioning ComfyUI environment with torch, spandrel, safetensors and NumPy. The default interpreter is ~/ComfyUI/venv/bin/python. Set DISC_TORCH to an absolute alternative in worker.env if necessary.
3. The default listener is loopback only. Set DISC_NODE_IP in worker.env to the machine's own Tailscale IPv4 address to accept private connections. DISC_ADVERTISE=1 additionally enables local multicast discovery. Omit this variable to disable advertising. No credentials are included in this package.
4. Install the supplied user unit into ~/.config/systemd/user and run systemctl --user daemon-reload followed by systemctl --user start disc-library-node. For manual use, run ./engine/disc-node from the Disc-Library directory with the desired environment variables.
5. The first run generates state/node.key with a private bearer secret. Use a trusted channel to create a .peer file with host IPv4 and port 18768 on the first line and the key on the second. Keep that file private. Select Pair file in Windows Connections, then Test link. Pairing is stored immediately. Apply saves the selected processing mode.
6. Monitor state/uploads and state/jobs. Files remain available for reconnect and verification. Job directories contain an engine.log file for failures. An interrupted job appears as stopped after restart. Submit the retained upload again. Only remove completed staging files after verifying the published copies.

## Model data

The included general.safetensors contains the parameters from the [official Real-ESRGAN compact x4 release](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) converted using weights-only loading. See engine/Model-License.txt. No upstream program was copied into the Windows application. This model processes individual frames with padded tiles, followed by bicubic resizing to the requested dimensions. Individual frame models may produce flicker or invented fine detail. Compare samples with Adaptive on the original movie.

The separate disc-worker executable retains the shared-folder ComfyUI workflow adapter and Linux optical staging. See Exchange.md. Do not run the exchange adapter on the direct MCP service's internal state directory.
