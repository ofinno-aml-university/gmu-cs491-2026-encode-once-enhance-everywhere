# Comparison interface

A local web page that plays the three anchors side by side, so you can see the difference:

1. **Direct encode**: the source encoded straight at the output size.
2. **Base + bicubic**: the low-resolution base rung, upscaled with bicubic.
3. **Base + neural**: the same base rung, upscaled with the model (FSRCNNX).

All three use the same delivered bitrate. The page shows their scores (VMAF, VMAF-NEG, PSNR-Y, SSIM,
bitrate, and frame rate), and a strip that shows which chain was picked for each segment.

## What is on the page

- **Synced playback.** One Play, Pause, and seek for all videos. The first video leads and the others
  follow it. If a follower drifts by more than half a frame, its speed is nudged (up to 10 percent)
  until it catches up. If it falls far behind (6 frames or more, like after a stall), it seeks back in
  line. If any video runs out of data, all of them pause until every one can play.
- **Frame stepping.** The arrow keys or the Frame buttons move all videos one frame. Pausing puts every
  video on the same frame, so a paused picture is a fair comparison.
- **Synced zoom (2x or 4x).** All videos zoom to the spot under the mouse and show real pixels, so you
  can compare the fine detail the upscalers make.
- **Scores overlay.** Bitrate, frame rate (and the frame rate the browser is really showing), and scores
  for the whole clip and for the current segment.
- **Segment strip.** One block per segment, colored by the chain that was picked. Click a block to jump
  to it. The video that matches the picked chain gets a green border.
- **Sync status.** The dot in the top right is green when the followers are within 1 frame of the leader.

Keys: `Space` play or pause, `Left` and `Right` one frame, `Z` zoom, `O` overlay.

## Why it is built this way

- **H.264 viewing copies.** Browsers don't reliably play x265 (Safari can, Chrome only on some hardware,
  and Firefox mostly can't). Every browser plays H.264, so each video gets a high-quality H.264 copy
  (CRF 18) for viewing. The bitrates and scores on screen always come from the real x265 files.
- **Flask server.** A browser can only skip around in a video if the server sends the file in parts
  (HTTP range requests). Python's built-in server can't do that. Flask can, it is small, it is Python
  like the rest of the project, and its BSD license fits our licensing rules.
- **Plain HTML, CSS, and JavaScript.** No framework, so it is easy for Ofinno to run and change.
- **The page only reads `session.json`.** Mock data and real pipeline outputs look the same to it, so
  the interface could be built before the other modules were done.

## Files

| File | What it does |
| --- | --- |
| `server.py` | Flask server: the page, `/api/session`, and `/videos/` with range requests |
| `session_data.py` | Joins the manifest and the harness CSV into `session.json`, and checks it |
| `viewing_copies.py` | Makes the H.264 viewing copies with FFmpeg |
| `build_session.py` | Command line: pipeline outputs in, session folder out |
| `make_demo_session.py` | Runs the pipeline on one clip (packager, model inference, scoring) and builds a session |
| `static/` | The page: `index.html`, `style.css`, and `app.js` |

Settings are in the `[interface]` section of `config.file`.

## Install

Python 3.12 and FFmpeg with libx264 and libx265 must be on your PATH. VMAF scores also need an FFmpeg
built with libvmaf (Homebrew's `ffmpeg` has it). Without libvmaf, the page shows PSNR-Y and SSIM.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install flask==3.1.3 werkzeug==3.1.9 numpy onnxruntime opencv-python-headless
```

The model is made with the converter in the repo root (it is LGPL, so it is not committed):

```bash
python fsrcnnx_to_onnx.py --variant 8-0-4-1 --out temp/fsrcnnx_x2_8-0-4-1.onnx
```

## Run it

Run every command from the repo root.

**1. Make a session from a clip** (any 1080p clip, like one from the Ofinno clip set):

```bash
PYTHONPATH=src python -m comparison_interface.make_demo_session \
    --clip temp/flower.y4m --genre nature \
    --model temp/fsrcnnx_x2_8-0-4-1.onnx --out temp/interface_flower
```

No clip at hand? `--test-clip-seconds 8` (in place of `--clip`) makes a synthetic 1080p test clip.

**2. Start the page:**

```bash
PYTHONPATH=src python -m comparison_interface.server --session temp/interface_flower --open
```

It opens at http://127.0.0.1:8050/. Stop it with `Ctrl+C`.

**From outputs other modules already made**, skip step 1 and use `build_session`:

```bash
PYTHONPATH=src python -m comparison_interface.build_session \
    --manifest path/to/manifest.json --measurements path/to/measurements.csv --rung 480p \
    --video direct=path/to/direct.mp4 --video bicubic=path/to/bicubic.y4m \
    --video neural=path/to/neural.y4m --out temp/interface_session
```

The measurements CSV is the one `evaluation_harness/run_metrics.py` writes.

## Session format

`session.json` is what the page reads. `build_session` writes it.

```json
{
  "version": "0.1",
  "clip_id": "sports_01",
  "genre": "sports",
  "rung_id": "480p",
  "frame_rate": "30000/1001",
  "frame_rate_fps": 29.97,
  "total_frames": 120,
  "videos": [
    { "anchor": "bicubic", "label": "Base + bicubic", "file": "videos/bicubic.mp4",
      "kbps": 392.0, "vmaf": 70.16, "vmaf_neg": 69.8, "psnr_y": 34.2, "ssim": null }
  ],
  "chains": [{ "chain_id": "sr2x", "anchor": "neural" }],
  "segments": [
    { "segment_id": 0, "start_frame": 0, "end_frame": 59, "start_s": 0.0, "end_s": 2.002,
      "chain_id": "sr2x", "scores": { "neural": { "psnr_y": 35.1 } } }
  ]
}
```

- `videos` is 1 to 4 entries, in page order. The first one leads playback.
- Any score can be `null` (for example VMAF without libvmaf). Scores with no value are not shown.
- `chain_id` in a segment comes from the manifest's `winner` key (what the delivery compiler reads).
- `scores` per segment is optional.

## Tests

```bash
python -m pytest tests/comparison_interface
```

The tests check reading and checking the manifest and CSV, the segment and frame math, that the server
sends videos in parts (206 replies), and that it never serves files outside the video folder.
