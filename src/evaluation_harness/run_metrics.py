"""Measure the three anchors at four rungs for one clip.

The base rungs come from encode_rung, so the benchmark measures the same
encodes the packager makes. Running a clip again replaces its old rows.
"""

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy
import onnxruntime

from common.config import load_config
from enhancer.upscale_video import upscale_y4m_frames
from packager import frame_math
from packager.encode_rung import (
    build_ffmpeg_command,
    build_x265_params,
    check_source_big_enough,
    encode_rung,
    probe_video,
    run_command,
)

REQUIRED_RUNGS = 4  # The BD-rate template needs exactly 4 points.
OUT_HEIGHT = 720  # Height every anchor is compared at.
HEADER = "clip genre anchor rung_id kbps within_tolerance psnr_y vmaf vmaf_neg".split()


def ffmpeg(*args):
    """Run FFmpeg with only errors printed."""
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    run_command(command + [str(arg) for arg in args])


def filter_path(path):
    """Return a path that is safe to put inside an FFmpeg filter string."""
    text = Path(path).as_posix()
    if ":" in text:
        raise ValueError(f"Path {text!r} has a colon, which breaks FFmpeg filters.")
    return text


def compare(distorted, reference, filter_text):
    """Run an FFmpeg quality filter that compares a video with its reference."""
    ffmpeg("-i", distorted, "-i", reference, "-lavfi", filter_text, "-f", "null", "-")


def measure(distorted, reference, work_dir):
    """Return the PSNR-Y, VMAF and VMAF-NEG scores for one distorted video."""
    log = filter_path(work_dir / "psnr.log")
    compare(distorted, reference, f"psnr=stats_file={log}")
    lines = Path(log).read_text().splitlines()
    values = [float(line.split("psnr_y:")[1].split()[0]) for line in lines]
    scores = {"psnr_y": sum(values) / len(values), "vmaf": None, "vmaf_neg": None}

    for key, model in (("vmaf", "vmaf_v0.6.1"), ("vmaf_neg", "vmaf_v0.6.1neg")):
        log = filter_path(work_dir / f"{key}.json")
        options = f"model=version={model}:log_path={log}:log_fmt=json"
        compare(
            distorted, reference, f"libvmaf={options}:n_threads={os.cpu_count()}"
        )
        pooled = json.loads(Path(log).read_text())["pooled_metrics"]
        scores[key] = pooled["vmaf"]["mean"]
    return {key: None if v is None else round(v, 4) for key, v in scores.items()}


def make_y4m(video_path, output_path, size=None):
    """Turn a video into a yuv420p .y4m file, bicubic scaled if size is "W:H"."""
    scale = ["-vf", f"scale={size}:flags=bicubic"] if size else []
    ffmpeg("-i", video_path, *scale, "-pix_fmt", "yuv420p", output_path)


def encode_direct(clip_path, output_path, target_kbps, config, rung_id):
    """Encode the source straight at the output height with two-pass bitrate."""
    encoder_config = config["encoder"]
    work_dir = Path(config["paths"]["work_dir"])
    stats_file = (work_dir / f"x265_direct_{rung_id}.log").as_posix()
    frame_rate = probe_video(clip_path)["frame_rate"]
    gop = frame_math.gop_frames(frame_rate, encoder_config["gop_seconds"])

    for pass_number in (1, 2):
        params = build_x265_params(pass_number, gop, stats_file, encoder_config)
        out = output_path if pass_number == 2 else None
        command = build_ffmpeg_command(
            clip_path, out, OUT_HEIGHT, target_kbps, params, encoder_config
        )
        run_command(command)
    duration = probe_video(output_path)["duration_s"]
    return frame_math.bitrate_kbps(output_path.stat().st_size, duration)


def enhance_video(base_path, output_path, width, height, session, work_dir):
    """Run the model on a base rung, shrink to the output size, write a .y4m."""
    base = probe_video(base_path)
    raw_in, raw_out = work_dir / "enhance_in.yuv", work_dir / "enhance_out.yuv"
    ffmpeg("-i", base_path, "-f", "rawvideo", "-pix_fmt", "yuv420p", raw_in)

    w, h = base["width"], base["height"]
    luma, chroma = w * h, (w // 2) * (h // 2)
    frames = numpy.fromfile(raw_in, numpy.uint8).reshape(-1, luma + 2 * chroma)
    planes = upscale_y4m_frames(
        frames[:, :luma].reshape(-1, h, w),
        frames[:, luma : luma + chroma].reshape(-1, h // 2, w // 2),
        frames[:, luma + chroma :].reshape(-1, h // 2, w // 2),
        session,
    )

    sizes = [(width, height)] + [(width // 2, height // 2)] * 2
    planes = [
        [cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in plane]
        for plane, size in zip(planes, sizes)
    ]
    with open(raw_out, "wb") as raw_file:
        for frame in zip(*planes):
            raw_file.write(b"".join(plane.tobytes() for plane in frame))

    raw_format = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}"]
    ffmpeg(*raw_format, "-r", base["frame_rate"], "-i", raw_out, output_path)


def measure_clip(clip_path, name, genre, rung_ids, session, config):
    """Measure all three anchors at every rung and return the rows."""
    work_dir = Path(config["paths"]["work_dir"]) / f"metrics_{name}"
    work_dir.mkdir(parents=True, exist_ok=True)
    tolerance = config["matching"]["bitrate_tolerance"]
    rows = []

    try:
        # The reference is the source at the output size, made once.
        reference = work_dir / "reference.y4m"
        make_y4m(clip_path, reference, f"-2:{OUT_HEIGHT}")
        size = probe_video(reference)
        width, height = size["width"], size["height"]

        for rung_id in rung_ids:
            print(f"[{name}] {rung_id}")

            # The base rung sets the delivered bitrate every anchor is held to.
            base_path = work_dir / f"base_{rung_id}.mp4"
            base = encode_rung(clip_path, base_path, config, rung_id)

            # Anchor 1: direct encode at the output height, at the base bitrate.
            direct_path = work_dir / f"direct_{rung_id}.mp4"
            direct_kbps = encode_direct(
                clip_path, direct_path, round(base.bitrate_kbps), config, rung_id
            )
            direct_ok = frame_math.within_tolerance(
                direct_kbps, base.bitrate_kbps, tolerance
            )

            # Anchor 2: bicubic upscale. Anchor 3: the enhancement chain.
            videos = {n: work_dir / f"{n}.y4m" for n in ("direct", "bicubic", "neural")}
            make_y4m(direct_path, videos["direct"])
            make_y4m(base_path, videos["bicubic"], f"{width}:{height}")
            enhance_video(base_path, videos["neural"], width, height, session, work_dir)

            anchors = [
                ("direct", direct_kbps, direct_ok),
                ("bicubic", base.bitrate_kbps, base.within_tolerance),
                ("neural", base.bitrate_kbps, base.within_tolerance),
            ]
            for anchor, kbps, within_tolerance in anchors:
                row = {"clip": name, "genre": genre, "anchor": anchor}
                row.update(rung_id=rung_id, kbps=round(kbps, 1))
                row.update(within_tolerance=within_tolerance)
                row.update(measure(videos[anchor], reference, work_dir))
                rows.append(row)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return rows


def save_rows(csv_path, name, rows):
    """Write the rows to the CSV, replacing any old rows for the same clip."""
    old = []
    if csv_path.exists():
        with open(csv_path, newline="") as csv_file:
            old = [row for row in csv.DictReader(csv_file) if row["clip"] != name]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(old + rows)


def main(argv=None):
    """Command line entry point. Returns 0 on success and 1 on a clear error."""
    parser = argparse.ArgumentParser(description="Measure the anchors for one clip.")
    parser.add_argument("--clip", required=True, help="source clip, such as a .y4m")
    parser.add_argument("--genre", required=True, help="content genre, such as sports")
    parser.add_argument("--rungs", nargs="+", required=True, help="4 rung_ids")
    parser.add_argument("--model", required=True, help="ONNX upscaling model")
    parser.add_argument("--csv", required=True, help="measurements CSV to add to")
    parser.add_argument("--config", default="config.file", help="settings file")
    args = parser.parse_args(argv)

    name, csv_path = Path(args.clip).stem, Path(args.csv)
    try:
        if len(set(args.rungs)) != REQUIRED_RUNGS:
            raise ValueError(f"Give {REQUIRED_RUNGS} different rung_ids")
        if not Path(args.model).is_file():
            raise FileNotFoundError(f"Model file not found: {args.model}")
        config = load_config(args.config)
        check_source_big_enough(probe_video(args.clip)["height"], OUT_HEIGHT)
        providers = ["CPUExecutionProvider"]
        session = onnxruntime.InferenceSession(args.model, providers=providers)
        rows = measure_clip(args.clip, name, args.genre, args.rungs, session, config)
        save_rows(csv_path, name, rows)
    except (RuntimeError, ValueError, KeyError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {len(rows)} rows for {name} to {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
