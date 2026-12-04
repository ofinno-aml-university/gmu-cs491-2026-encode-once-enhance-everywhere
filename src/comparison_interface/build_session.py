"""Turn pipeline outputs into a session folder the comparison page can show.

It makes an H.264 viewing copy of each video and writes session.json, which
joins the packager's manifest with the evaluation harness's measurements.

Run from the repo root, with src on the path:
    PYTHONPATH=src python -m comparison_interface.build_session \
        --manifest temp/flower/manifest.json --measurements temp/measurements.csv \
        --rung 480p --video direct=temp/flower/direct.mp4 \
        --video bicubic=temp/flower/bicubic.y4m --video neural=temp/flower/neural.y4m \
        --out temp/interface_flower
"""

import argparse
import sys
from pathlib import Path

from common.config import load_config
from comparison_interface.session_data import (
    VIDEO_DIR,
    build_session,
    load_json,
    read_measurements,
    write_session,
)
from comparison_interface.viewing_copies import make_viewing_copy


def parse_video_args(pairs):
    """Turn "anchor=path" strings into (anchor, Path) pairs, keeping their order.

    Parameters:
        pairs (list of str): Like ["direct=temp/direct.mp4", "neural=temp/n.y4m"].

    Returns:
        A list of (anchor, Path) tuples.

    Raises:
        ValueError: If a pair has no "=" or the anchor is empty.
    """
    videos = []
    for pair in pairs:
        anchor, separator, path = pair.partition("=")
        if not separator or not anchor or not path:
            raise ValueError(f"Use anchor=path for --video, got {pair!r}")
        videos.append((anchor, Path(path)))
    return videos


def build_session_folder(
    manifest_path, measurements_path, rung_id, videos, out_dir, config, scores_path
):
    """Make the viewing copies and write session.json into out_dir.

    Side effects:
        Runs FFmpeg once per video and writes into out_dir.

    Parameters:
        manifest_path (str or Path): The packager's manifest.
        measurements_path (str or Path): The harness's measurements CSV.
        rung_id (str): The base rung the anchors came from, like "480p".
        videos (list): (anchor, Path) pairs, in the order the page shows them.
        out_dir (str or Path): The session folder to write.
        config (dict): The whole config file.
        scores_path (str, Path, or None): Optional JSON with scores per segment.

    Returns:
        The Path of session.json.
    """
    out_dir = Path(out_dir)
    manifest = load_json(manifest_path)
    measurements = read_measurements(measurements_path, manifest["clip_id"], rung_id)
    segment_scores = load_json(scores_path) if scores_path else None

    page_videos = []
    for anchor, source in videos:
        relative = Path(VIDEO_DIR) / f"{anchor}.mp4"
        print(f"Making viewing copy: {source} -> {out_dir / relative}")
        make_viewing_copy(source, out_dir / relative, config["interface"])
        page_videos.append({"anchor": anchor, "file": relative.as_posix()})

    session = build_session(
        manifest, measurements, page_videos, rung_id, segment_scores
    )
    return write_session(session, out_dir)


def main(argv=None):
    """Command line entry point. Returns 0 on success and 1 on a clear error."""
    parser = argparse.ArgumentParser(description="Make a comparison page session.")
    parser.add_argument("--manifest", required=True, help="packager manifest JSON")
    parser.add_argument("--measurements", required=True, help="harness CSV")
    parser.add_argument("--rung", required=True, help="base rung, such as 480p")
    parser.add_argument(
        "--video",
        action="append",
        required=True,
        help="anchor=path, once per video, in page order (1 to 4)",
    )
    parser.add_argument("--segment-scores", help="optional scores per segment JSON")
    parser.add_argument("--out", required=True, help="session folder to write")
    parser.add_argument("--config", default="config.file", help="settings file")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        path = build_session_folder(
            args.manifest,
            args.measurements,
            args.rung,
            parse_video_args(args.video),
            args.out,
            config,
            args.segment_scores,
        )
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
