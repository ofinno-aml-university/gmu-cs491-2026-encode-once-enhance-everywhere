"""Build, check, save, and load the data the comparison page reads.

The page plays the anchors side by side and shows their scores, plus a strip
that shows which enhancement chain was picked for each segment. This module
joins the pipeline outputs into one session.json file:

* the packager's manifest (frame rate, segments, and chains),
* the evaluation harness's measurements CSV (bitrate, PSNR, VMAF, and VMAF-NEG),
* the viewing copies of each video (made by viewing_copies.py).

The page only reads session.json, so mock data and real pipeline outputs look
the same to it.
"""

import csv
import json
import math
from pathlib import Path

from packager.frame_math import parse_frame_rate

SESSION_VERSION = "0.1"
SESSION_FILE = "session.json"
VIDEO_DIR = "videos"

# Scores the page knows how to show. Any of them can be missing (None),
# for example VMAF when FFmpeg was built without libvmaf.
SCORE_KEYS = ("vmaf", "vmaf_neg", "psnr_y", "ssim")

ANCHOR_LABELS = {
    "direct": "Direct encode",
    "bicubic": "Base + bicubic",
    "neural": "Base + neural",
    "optimal": "Compiler output",
}

# The compiler writes the chosen chain into each segment as "winner".
# Older mock data used "chain_id", so both are read.
WINNER_KEYS = ("winner", "chain_id")


def load_json(path):
    """Read a JSON file and return its contents.

    Parameters:
        path (str or Path): The JSON file to read.

    Returns:
        The parsed JSON value, usually a dict.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not valid JSON.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error


def parse_score(text):
    """Turn one CSV cell into a float, or None when it is empty or not a number.

    Parameters:
        text (str or None): The cell text, like "78.25" or "".

    Returns:
        A float, or None for an empty cell, "None", "nan", or "n/a".
    """
    if text is None:
        return None
    text = str(text).strip()
    if text.lower() in ("", "none", "nan", "n/a"):
        return None
    value = float(text)
    return None if math.isnan(value) else value


def read_measurements(csv_path, clip_id, rung_id):
    """Read the harness CSV and return the scores of each anchor for one clip and rung.

    The CSV is the file evaluation_harness/run_metrics.py writes, with the
    columns clip, genre, anchor, rung_id, kbps, within_tolerance, psnr_y, vmaf,
    and vmaf_neg. An extra ssim column is used when it is there.

    Parameters:
        csv_path (str or Path): The measurements CSV.
        clip_id (str): The clip name, matched against the clip column.
        rung_id (str): The base rung, like "480p".

    Returns:
        A dict from anchor name to a dict with kbps and every key in SCORE_KEYS.

    Raises:
        FileNotFoundError: If the CSV does not exist.
        ValueError: If no rows match the clip and rung.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Measurements CSV not found: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    picked = [r for r in rows if r["clip"] == clip_id and r["rung_id"] == rung_id]
    if not picked:
        known = sorted({(r["clip"], r["rung_id"]) for r in rows})
        raise ValueError(
            f"No rows for clip {clip_id!r} at rung {rung_id!r} in {csv_path}. "
            f"Found: {known}"
        )

    measurements = {}
    for row in picked:
        scores = {"kbps": parse_score(row.get("kbps"))}
        scores.update({key: parse_score(row.get(key)) for key in SCORE_KEYS})
        measurements[row["anchor"]] = scores
    return measurements


def segment_winner(segment):
    """Return the chain picked for a segment, or None if nothing was picked yet.

    Parameters:
        segment (dict): One entry of the manifest's segments list.

    Returns:
        The chain_id string, or None.
    """
    for key in WINNER_KEYS:
        if segment.get(key):
            return str(segment[key])
    return None


def chain_anchor(chain_id):
    """Say which video shows a chain's result: bicubic or neural.

    Bicubic is the anchor we compare against. Every other chain runs a model,
    so it is shown on the neural video.

    Parameters:
        chain_id (str): A chain from the manifest, like "bicubic" or "sr2x".

    Returns:
        "bicubic" or "neural".
    """
    return "bicubic" if chain_id == "bicubic" else "neural"


def page_segments(manifest, segment_scores=None):
    """Turn the manifest's segments into the list the page draws on the strip.

    Frame numbers are kept, and start_s and end_s are added so the page can
    seek. end_s is the end of the last frame, so segments touch with no gap.

    Parameters:
        manifest (dict): The packager's manifest.
        segment_scores (dict or None): Optional scores for each segment, as
            {segment_id: {anchor: {score_key: value}}}. Keys can be int or str.

    Returns:
        A list of dicts with segment_id, start_frame, end_frame, start_s,
        end_s, chain_id, and scores.

    Raises:
        ValueError: If segments are missing, out of order, overlap, or leave gaps.
    """
    frame_rate = parse_frame_rate(manifest["frame_rate"])
    segments = manifest.get("segments") or []
    if not segments:
        raise ValueError("The manifest has no segments")

    segment_scores = {str(k): v for k, v in (segment_scores or {}).items()}
    result = []
    next_frame = 0
    for segment in segments:
        start, end = int(segment["start_frame"]), int(segment["end_frame"])
        if start != next_frame:
            raise ValueError(
                f"Segment {segment['segment_id']} starts at frame {start}, "
                f"expected {next_frame}. Segments must be in order with no gaps."
            )
        if end < start:
            raise ValueError(f"Segment {segment['segment_id']} ends before it starts")
        result.append(
            {
                "segment_id": segment["segment_id"],
                "start_frame": start,
                "end_frame": end,
                "start_s": round(float(start / frame_rate), 6),
                "end_s": round(float((end + 1) / frame_rate), 6),
                "chain_id": segment_winner(segment),
                "scores": segment_scores.get(str(segment["segment_id"]), {}),
            }
        )
        next_frame = end + 1
    return result


def build_session(manifest, measurements, videos, rung_id, segment_scores=None):
    """Join the manifest, the measurements, and the videos into one session dict.

    Parameters:
        manifest (dict): The packager's manifest.
        measurements (dict): From read_measurements, keyed by anchor.
        videos (list): Dicts with "anchor" and "file", where file is relative
            to the session folder, like "videos/neural.mp4". The order is the
            order on the page.
        rung_id (str): The base rung the anchors were made from.
        segment_scores (dict or None): Optional scores for each segment.

    Returns:
        The session dict that is saved as session.json.

    Raises:
        ValueError: If the inputs do not fit together.
    """
    frame_rate = parse_frame_rate(manifest["frame_rate"])
    page_videos = []
    for video in videos:
        anchor = video["anchor"]
        scores = measurements.get(anchor, {})
        entry = {
            "anchor": anchor,
            "label": video.get("label") or ANCHOR_LABELS.get(anchor, anchor),
            "file": video["file"],
            "kbps": scores.get("kbps"),
        }
        entry.update({key: scores.get(key) for key in SCORE_KEYS})
        page_videos.append(entry)

    chains = [
        {"chain_id": c["chain_id"], "anchor": chain_anchor(c["chain_id"])}
        for c in manifest.get("chains", [])
    ]
    session = {
        "version": SESSION_VERSION,
        "clip_id": manifest["clip_id"],
        "genre": manifest.get("genre", ""),
        "rung_id": rung_id,
        "frame_rate": manifest["frame_rate"],
        "frame_rate_fps": round(float(frame_rate), 4),
        "total_frames": int(manifest["total_frames"]),
        "videos": page_videos,
        "chains": chains,
        "segments": page_segments(manifest, segment_scores),
    }
    check_session(session)
    return session


def check_session(session, session_dir=None):
    """Stop with a clear error if a session cannot be shown on the page.

    Parameters:
        session (dict): A session dict, from build_session or session.json.
        session_dir (str, Path, or None): If given, also check that every
            video file exists inside this folder.

    Raises:
        ValueError: Listing every problem found.
    """
    problems = []
    for key in ("clip_id", "frame_rate", "total_frames", "videos", "segments"):
        if key not in session:
            problems.append(f"missing {key!r}")
    if problems:
        raise ValueError("Bad session: " + "; ".join(problems))

    videos = session["videos"]
    if not 1 <= len(videos) <= 4:
        problems.append(f"the page shows 1 to 4 videos, got {len(videos)}")
    anchors = [v["anchor"] for v in videos]
    if len(set(anchors)) != len(anchors):
        problems.append(f"each anchor can appear once, got {anchors}")

    for video in videos:
        file_path = Path(video["file"])
        if file_path.is_absolute() or ".." in file_path.parts:
            problems.append(f"{video['file']!r} must be a path inside the session")
        elif session_dir and not (Path(session_dir) / file_path).is_file():
            problems.append(f"video file not found: {Path(session_dir) / file_path}")

    last = session["segments"][-1]["end_frame"] if session["segments"] else -1
    if last + 1 != session["total_frames"]:
        problems.append(
            f"segments cover {last + 1} frames but the clip has "
            f"{session['total_frames']}"
        )
    if problems:
        raise ValueError("Bad session: " + "; ".join(problems))


def write_session(session, session_dir):
    """Save a session as session.json in a folder.

    Side effects:
        Creates the folder if needed and overwrites session.json.

    Parameters:
        session (dict): The session dict.
        session_dir (str or Path): The session folder.

    Returns:
        The Path of the written session.json.
    """
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    path = session_dir / SESSION_FILE
    path.write_text(json.dumps(session, indent=2) + "\n", encoding="utf-8")
    return path


def load_session(session_dir):
    """Read session.json from a folder and check it, including the video files.

    Parameters:
        session_dir (str or Path): The session folder.

    Returns:
        The session dict.

    Raises:
        FileNotFoundError: If session.json is missing.
        ValueError: If the session is not valid.
    """
    session = load_json(Path(session_dir) / SESSION_FILE)
    check_session(session, session_dir)
    return session
