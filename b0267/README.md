# Record two B0267 boards on Jetson

Run these commands on the Jetson from the repository root. Each board supplies one 5120×800 GREY strip containing four 1280×800 views. The recorder uses `/dev/video0` as the reference and adjusts `/dev/video1` to follow it at the selected frame rate.

## Quick start

Use an ARM64 Jetson running JetPack 6 (Ubuntu 22.04) with working Arducam drivers and read/write access to both cameras. The build uses CMake 3.18+, Make, a C++17 compiler, OpenCV development files with JPEG, image processing and HighGUI support, `dpkg-deb` and the system CA certificates.

Build once after cloning, then run the recorder directly for each session. This example records five seconds of **H.264 at 45 fps**.

```sh
./b0267/build.sh
./b0267/record.sh --seconds 5
```

`build.sh` builds both tools. CMake uses installed B-CamSync and x264 development packages when available. For missing packages it downloads the native C++ SDK from the [B-CamSync ARM64 release](https://github.com/Brown-LEMS/B-CamSync/releases/tag/rolling) and the matching x264 headers and shared library from Ubuntu. It verifies each download against the SHA-256 hashes in [jetson-deps.cmake](jetson-deps.cmake) before extracting into `b0267/build/deps/`. Downloads need network access during the build. Keep the build directory to run both tools offline. Rerun `build.sh` after source changes.

## Local preview

Run the preview from the Jetson desktop. Recording also works over SSH without a graphical display.

```sh
./b0267/preview.sh
./b0267/preview.sh --fps 40 --exposure 400
```

One resizable window shows all eight views with `/dev/video0` on top and `/dev/video1` below. The preview shows live frames while B-CamSync aligns the cameras and writes no files. It uses the same `--fps` and `--exposure` settings as the recorder, defaulting to 45 fps and exposure 400. Press Q or Esc to release the cameras before starting a recording.

## Recording and verification

Both boards use the same frame rate. Choose 30, 40 or 45 fps with `--fps`. Pass the same number to `verify.sh` when checking a non-default rate. Verification is optional and needs FFmpeg's `ffprobe` for H.264 or GStreamer for MJPEG.

```sh
./b0267/record.sh --seconds 60 --out recordings/h264-demo
./b0267/verify.sh recordings/h264-demo

./b0267/record.sh --fps 40 --seconds 10 --out recordings/h264-40
./b0267/verify.sh recordings/h264-40 40

./b0267/record.sh --fps 30 --codec mjpeg --seconds 10 --out recordings/mjpeg-demo
./b0267/verify.sh recordings/mjpeg-demo 30
```

For continuous recording, omit `--seconds` and press Ctrl+C to finish pending pairs and close the files. Wait for `Saved N pairs` before removing storage. The default output directory is `recordings/YYYYMMDD-HHMMSS` under the current directory. An explicit `--out` must name a new directory. Check free space before long runs.

- `--seconds N` starts counting after B-CamSync reports ready. A 10-second run saves 300, 400 or 450 pairs at 30, 40 or 45 fps respectively.
- `--codec h264` is the default and uses two CPU encoders. `--crf N` sets the x264 constant rate factor from 1 through 51, default 23. Lower values retain more detail and generally increase file size.
- With `--codec mjpeg`, `--quality N` controls JPEG quality from 1 through 100, default 70.
- `--exposure N` sets both boards' V4L2 exposure control after streaming begins, default 400. The CLI accepts 1 through 1000. Keep the exposure short enough for the selected frame period.

## Files and checks

- `board0.mjpeg` and `board1.mjpeg` contain consecutive grayscale JPEGs in pair order. For playback with FFplay, use `ffplay -f mjpeg -framerate 30 recordings/mjpeg-demo/board0.mjpeg`.
- `board0.h264` and `board1.h264` contain Annex B elementary streams. Play with `ffplay recordings/h264-demo/board0.h264`. To seek to a specific frame, decode from the preceding keyframe. The maximum keyframe interval is two seconds at the selected rate.
- `pairs.csv` has one row per pair, starting at zero. For each board it gives the driver sequence, original V4L2 end-of-frame timestamp in nanoseconds, byte offset and encoded byte count. `delta_ns` is board 1 time minus board 0 time. Use these timestamps for timing analysis.
- `verify.sh` checks sequence continuity, cadence, timestamp differences, index offsets and file sizes. For H.264, it uses FFprobe to check the declared frame rate and compare decoded dimensions, packet positions and sizes with the index. For MJPEG, it uses GStreamer tools with `jpegparse` and `jpegdec` to check total decoded GRAY8 output sizes. The verifier defaults to 45 fps. For older 30 fps recordings, run `./b0267/verify.sh RECORDING_DIR 30`.

## Jetson Orin Nano measurements

A three-minute test with the fixed 45 fps build on the 15 W profile recorded 8,100 consecutive pairs at 5120×800 per board with exposure 400 and x264 CRF 23. Both streams decoded fully and used 682 MiB combined. Driver timestamps measured 44.97 fps on both boards and a 12 µs p95 absolute EOF difference. Separate 30 fps runs used 288 MiB for 60 seconds of H.264 and 176 MiB for 10 seconds of MJPEG at quality 70. Storage and encoding throughput depend on motion, detail and noise.

Each x264 encoder reads full-range grayscale directly, using the `ultrafast` preset, `zerolatency` tuning and three slice threads. Encoding runs concurrently across boards. Each stream emits one access unit per frame in capture order. The cameras continue supplying timing to B-CamSync during encoding and disk writes.

## Timing contract

The adapter targets the Arducam Jetson driver and B0267 mode tested on L4T R36.5. At startup it checks the sensor frame length against the selected rate (1,360 lines at 30 fps, 1,020 at 40 fps, 908 at 45 fps). It uses the Arducam private sensor ioctl to read frame length and applies only B-CamSync requests within ±2 lines (about 24.5 µs per line) through the follower's VTS low byte. The recorder restores the mode's saved rate and exposure on exit.

The [B-CamSync session](https://github.com/Brown-LEMS/B-CamSync/blob/main/docs/integration.md) receives original EOF timestamps and their mapping from the Tegra system counter to boot time. Capture continues during session shutdown so the library can restore baseline timing. A requested-stop warning from B-CamSync is expected after saving.

A dedicated writer saves both streams and the CSV in pair order. During storage stalls the queue grows on demand up to 2 GiB of encoded buffers. A `Slow write` message reports a pair that took at least 250 ms to write. Progress counts written pairs, so it can pause while capture continues.

Recording stops with an error on a frame discontinuity, loss of readiness, a pair over 1 ms apart, or a full queue. The error distinguishes an eight-frame raw capture backlog from a full encoded write queue. Inspect partial output with the verifier before using it. The measured differences describe driver EOF timing. Measuring optical exposure alignment requires a shared optical target.
