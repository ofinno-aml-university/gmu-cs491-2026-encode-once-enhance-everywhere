"""Run the pipeline on one clip and make a session for the comparison page.

This is task 3.2.4, testing the interface with real pipeline outputs. It uses
the team's modules instead of copies of them:

* packager.encode_rung makes the x265 base rung (two-pass, fixed GOP),
* model_inference.upscale_video runs the FSRCNNX model on the base rung,
* FFmpeg makes the direct encode (two-pass, same bitrate as the base) and the
  bicubic upscale, and measures PSNR-Y, SSIM, and VMAF/VMAF-NEG per frame
  (VMAF only when FFmpeg was built with libvmaf).

Then it cuts the clip into GOP-length segments, picks bicubic or neural for
each segment by score (like the packager's "winner" key), and writes a
manifest, a measurements CSV in the harness format, and the session folder.

Run from the repo root, with src on the path:
    PYTHONPATH=src python -m comparison_interface.make_demo_session \
        --clip temp/flower.y4m --genre nature --model fsrcnnx_x2_8-0-4-1.onnx \
        --out temp/interface_demo
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy
import onnxruntime

from common.config import load_config
from comparison_interface.build_session import build_session_folder
from model_inference.upscale_video import upscale_y4m_frames
from packager import frame_math
from packager.encode_rung import (
    build_ffmpeg_command,
    build_x265_params,
    encode_rung,
    probe_video,
    run_command,
)

ANCHORS = ("direct", "bicubic", "neural")
NEURAL_CHAIN = "sr2x"  # Chain name the delivery compiler reads as "use the model".
MEASURE_HEADER = (
    "clip genre anchor rung_id kbps within_tolerance psnr_y vmaf vmaf_neg ssim".split()
)
BATCH_FRAMES = 30  # Frames sent to the model at once, to keep memory low.
INF_PSNR = 100.0  # Identical frames give infinite PSNR. Cap it so means work.


def ffmpeg(*args):
    """Run FFmpeg with only errors printed, and stop with a clear error if it fails."""
    run_command(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)])


def has_libvmaf():
    """Say whether this FFmpeg can measure VMAF."""
    completed = subprocess.run(
        ["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True
    )
    return "libvmaf" in completed.stdout


def make_test_clip(path, seconds, frame_rate):
    """Make a synthetic 1080p test clip with fine detail, for when no clip is at hand.

    It is a Mandelbrot zoom, which has fine edges where upscalers differ.

    Side effects:
        Writes a .y4m file.
    """
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        f"mandelbrot=size=1920x1080:rate={frame_rate}",
        "-t",
        seconds,
        "-pix_fmt",
        "yuv420p",
        path,
    )


def make_reference(clip_path, reference_path, height):
    """Scale the source to the output height. Every anchor is scored against it."""
    ffmpeg(
        "-i", clip_path, "-vf", f"scale=-2:{height}:flags=bicubic", "-pix_fmt", "yuv420p",
        reference_path,
    )  # fmt: skip


def encode_direct(clip_path, output_path, height, target_kbps, config, work_dir):
    """Encode the source straight at the output height, two-pass, at the base bitrate.

    Returns:
        The achieved bitrate in kbps.
    """
    encoder_config = config["encoder"]
    gop = frame_math.gop_frames(
        probe_video(clip_path)["frame_rate"], encoder_config["gop_seconds"]
    )
    stats_file = (work_dir / "x265_direct.log").as_posix()
    for pass_number in (1, 2):
        params = build_x265_params(pass_number, gop, stats_file, encoder_config)
        out = output_path if pass_number == 2 else None
        run_command(
            build_ffmpeg_command(
                clip_path, out, height, round(target_kbps), params, encoder_config
            )
        )
    duration_s = probe_video(output_path)["duration_s"]
    return frame_math.bitrate_kbps(output_path.stat().st_size, duration_s)


def make_bicubic(base_path, output_path, width, height):
    """Upscale the base rung to the output size with bicubic, the anchor we compare against."""
    ffmpeg(
        "-i", base_path, "-vf", f"scale={width}:{height}:flags=bicubic",
        "-pix_fmt", "yuv420p", output_path,
    )  # fmt: skip


def make_neural(base_path, output_path, width, height, session):
    """Run the model on the base rung, shrink to the output size, and write a .y4m.

    The model doubles the size (480p to 960p), so the result is shrunk to the
    output size with area averaging, the same way the evaluation harness does.
    Frames are streamed in batches so a long clip does not fill memory.
    """
    base = probe_video(base_path)
    w, h = base["width"], base["height"]
    luma, chroma = w * h, (w // 2) * (h // 2)
    frame_bytes = luma + 2 * chroma
    sizes = [(width, height), (width // 2, height // 2), (width // 2, height // 2)]

    reader = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(base_path), "-f", "rawvideo",
         "-pix_fmt", "yuv420p", "-"],
        stdout=subprocess.PIPE,
    )  # fmt: skip
    writer = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p",
         "-s", f"{width}x{height}", "-r", str(base["frame_rate"]), "-i", "-",
         str(output_path)],
        stdin=subprocess.PIPE,
    )  # fmt: skip

    def flush(batch):
        """Upscale one batch of frames and write it to the output."""
        frames = numpy.stack(batch)
        planes = upscale_y4m_frames(
            frames[:, :luma].reshape(-1, h, w),
            frames[:, luma : luma + chroma].reshape(-1, h // 2, w // 2),
            frames[:, luma + chroma :].reshape(-1, h // 2, w // 2),
            session,
        )
        for index in range(len(batch)):
            for plane, size in zip(planes, sizes):
                resized = cv2.resize(plane[index], size, interpolation=cv2.INTER_AREA)
                writer.stdin.write(resized.tobytes())

    batch = []
    while True:
        data = reader.stdout.read(frame_bytes)
        if len(data) < frame_bytes:
            break
        batch.append(numpy.frombuffer(data, numpy.uint8))
        if len(batch) == BATCH_FRAMES:
            flush(batch)
            batch = []
    if batch:
        flush(batch)
    reader.stdout.close()
    writer.stdin.close()
    if reader.wait() != 0 or writer.wait() != 0:
        raise RuntimeError("FFmpeg failed while making the neural anchor")


def parse_stat_lines(path, key):
    """Read one value per frame from an FFmpeg psnr or ssim stats file.

    Parameters:
        path (Path): The stats file.
        key (str): The value to read, like "psnr_y" or "Y".

    Returns:
        A list of floats, one per frame. Infinite PSNR is capped at INF_PSNR.
    """
    values = []
    for line in Path(path).read_text().splitlines():
        text = line.split(f"{key}:")[1].split()[0]
        values.append(INF_PSNR if text == "inf" else float(text))
    return values


def frame_scores(distorted, reference, work_dir, use_vmaf):
    """Measure every frame of one anchor against the reference.

    Returns:
        A dict from score key (psnr_y, ssim, vmaf, vmaf_neg) to a list of
        per-frame values. VMAF keys are left out when use_vmaf is False.
    """
    psnr_log, ssim_log = work_dir / "psnr.log", work_dir / "ssim.log"
    graph = (
        "[0:v]split[d1][d2];[1:v]split[r1][r2];"
        f"[d1][r1]psnr=stats_file={psnr_log.as_posix()};"
        f"[d2][r2]ssim=stats_file={ssim_log.as_posix()}"
    )
    ffmpeg("-i", distorted, "-i", reference, "-lavfi", graph, "-f", "null", "-")
    scores = {
        "psnr_y": parse_stat_lines(psnr_log, "psnr_y"),
        "ssim": parse_stat_lines(ssim_log, "Y"),
    }
    if use_vmaf:
        for key, model in (("vmaf", "vmaf_v0.6.1"), ("vmaf_neg", "vmaf_v0.6.1neg")):
            log = work_dir / f"{key}.json"
            options = f"model=version={model}:log_path={log.as_posix()}:log_fmt=json"
            ffmpeg("-i", distorted, "-i", reference, "-lavfi", f"libvmaf={options}",
                   "-f", "null", "-")  # fmt: skip
            frames = json.loads(log.read_text())["frames"]
            scores[key] = [frame["metrics"]["vmaf"] for frame in frames]
    return scores


def mean(values):
    """Return the average of a list, rounded to 4 places."""
    return round(sum(values) / len(values), 4)


def pick_winner(segment_scores, key):
    """Pick the chain for one segment: neural only if it scores higher than bicubic."""
    neural, bicubic = segment_scores["neural"][key], segment_scores["bicubic"][key]
    return NEURAL_CHAIN if neural > bicubic else "bicubic"


def summarize_segments(scores, ranges, decision_key):
    """Average the per-frame scores over each segment and pick a chain for each.

    Parameters:
        scores (dict): {anchor: {score_key: [per-frame values]}}.
        ranges (list): (start_frame, end_frame) pairs from frame_math.
        decision_key (str): The score used to pick the chain, like "vmaf_neg".

    Returns:
        (segments, segment_scores): manifest segments with a winner, and
        {segment_id: {anchor: {score_key: mean}}} for the page.
    """
    segments, segment_scores = [], {}
    for segment_id, (start, end) in enumerate(ranges):
        per_anchor = {
            anchor: {key: mean(values[start : end + 1]) for key, values in keys.items()}
            for anchor, keys in scores.items()
        }
        segment_scores[segment_id] = per_anchor
        segments.append(
            {
                "segment_id": segment_id,
                "start_frame": start,
                "end_frame": end,
                "winner": pick_winner(per_anchor, decision_key),
            }
        )
    return segments, segment_scores


def write_measurements(path, clip_id, genre, rung, kbps, tolerance_ok, scores):
    """Write the clip means as a CSV in the evaluation harness's format, plus ssim."""
    with open(path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=MEASURE_HEADER)
        writer.writeheader()
        for anchor in ANCHORS:
            row = {"clip": clip_id, "genre": genre, "anchor": anchor, "rung_id": rung}
            row.update(
                kbps=round(kbps[anchor], 1), within_tolerance=tolerance_ok[anchor]
            )
            for key in ("psnr_y", "vmaf", "vmaf_neg", "ssim"):
                values = scores[anchor].get(key)
                row[key] = mean(values) if values else ""
            writer.writerow(row)


def make_demo_session(clip_path, genre, model_path, rung_id, out_dir, config):
    """Run the whole flow for one clip. Returns the Path of session.json.

    Side effects:
        Writes the anchors, manifest.json, measurements.csv,
        segment_scores.json, and the session (session.json and videos/) into
        out_dir. Big intermediate files go in out_dir/work.
    """
    out_dir, clip_path = Path(out_dir), Path(clip_path)
    work_dir = out_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    clip_id = clip_path.stem
    height = config["interface"]["demo_output_height"]
    tolerance = config["matching"]["bitrate_tolerance"]
    use_vmaf = has_libvmaf()

    print("1/6 Scaling the source to the output size (the reference)")
    reference = work_dir / "reference.y4m"
    make_reference(clip_path, reference, height)
    ref_info = probe_video(reference)
    width = ref_info["width"]

    print(f"2/6 Packager: encoding the {rung_id} x265 base rung")
    base = encode_rung(clip_path, work_dir / f"base_{rung_id}.mp4", config, rung_id)

    print(f"3/6 Direct x265 encode at {height}p, matched to {base.bitrate_kbps} kbps")
    direct = work_dir / "direct.mp4"
    direct_kbps = encode_direct(
        clip_path, direct, height, base.bitrate_kbps, config, work_dir
    )

    print("4/6 Bicubic upscale and model inference (FSRCNNX)")
    videos = {
        "direct": direct,
        "bicubic": work_dir / "bicubic.y4m",
        "neural": work_dir / "neural.y4m",
    }
    make_bicubic(base.file, videos["bicubic"], width, height)
    session = onnxruntime.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    make_neural(base.file, videos["neural"], width, height, session)

    print(f"5/6 Scoring every frame (VMAF {'on' if use_vmaf else 'off: no libvmaf'})")
    scores = {
        a: frame_scores(videos[a], reference, work_dir, use_vmaf) for a in ANCHORS
    }
    total_frames = len(scores["bicubic"]["psnr_y"])
    frame_rate = frame_math.parse_frame_rate(base.frame_rate)
    gop = frame_math.gop_frames(frame_rate, config["encoder"]["gop_seconds"])
    decision_key = "vmaf_neg" if use_vmaf else "psnr_y"
    segments, segment_scores = summarize_segments(
        scores, frame_math.segment_ranges(total_frames, gop), decision_key
    )

    source = probe_video(clip_path)
    manifest = {
        "version": "0.1",
        "clip_id": clip_id,
        "genre": genre,
        "width": source["width"],
        "height": source["height"],
        "frame_rate": base.frame_rate,
        "total_frames": total_frames,
        "encoder_settings": {
            "encoder": "x265",
            "preset": config["encoder"]["preset"],
            "rate_control": "2-pass",
            "gop_frames": gop,
        },
        "base_rungs": [
            {
                "rung_id": rung_id,
                "width": base.width,
                "height": base.height,
                "bitrate_kbps": base.bitrate_kbps,
                "file": Path(base.file).relative_to(out_dir).as_posix(),
            }
        ],
        "segments": segments,
        "chains": [
            {"chain_id": "bicubic", "steps": ["bicubic"]},
            {"chain_id": NEURAL_CHAIN, "steps": [Path(model_path).name]},
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out_dir / "segment_scores.json").write_text(json.dumps(segment_scores, indent=2))
    kbps = {
        "direct": direct_kbps,
        "bicubic": base.bitrate_kbps,
        "neural": base.bitrate_kbps,
    }
    tolerance_ok = {
        "direct": frame_math.within_tolerance(
            direct_kbps, base.bitrate_kbps, tolerance
        ),
        "bicubic": base.within_tolerance,
        "neural": base.within_tolerance,
    }
    write_measurements(
        out_dir / "measurements.csv",
        clip_id,
        genre,
        rung_id,
        kbps,
        tolerance_ok,
        scores,
    )

    print("6/6 Making H.264 viewing copies and session.json")
    return build_session_folder(
        out_dir / "manifest.json",
        out_dir / "measurements.csv",
        rung_id,
        [(anchor, videos[anchor]) for anchor in ANCHORS],
        out_dir,
        config,
        out_dir / "segment_scores.json",
    )


def main(argv=None):
    """Command line entry point. Returns 0 on success and 1 on a clear error."""
    parser = argparse.ArgumentParser(description="Make a demo session from one clip.")
    parser.add_argument("--clip", help="1080p source clip, such as a .y4m")
    parser.add_argument("--genre", default="unknown", help="content genre")
    parser.add_argument("--model", required=True, help="FSRCNNX x2 ONNX model")
    parser.add_argument("--rung", default="480p", help="base rung_id from the config")
    parser.add_argument("--out", required=True, help="folder for the session")
    parser.add_argument("--config", default="config.file", help="settings file")
    parser.add_argument(
        "--test-clip-seconds",
        type=int,
        help="no clip at hand: make a synthetic test clip this many seconds long",
    )
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        if not Path(args.model).is_file():
            raise FileNotFoundError(f"Model file not found: {args.model}")
        clip = args.clip
        if args.test_clip_seconds:
            clip = Path(args.out) / "work" / "synthetic_mandelbrot.y4m"
            clip.parent.mkdir(parents=True, exist_ok=True)
            make_test_clip(clip, args.test_clip_seconds, 30)
        if not clip:
            raise ValueError("Give --clip, or --test-clip-seconds for a synthetic clip")
        path = make_demo_session(
            clip, args.genre, args.model, args.rung, args.out, config
        )
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Done. Show it with:\n  PYTHONPATH=src python -m "
          f"comparison_interface.server --session {args.out} --open")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
