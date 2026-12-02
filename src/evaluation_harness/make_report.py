"""Make the Tier 1 benchmark report from a measurements CSV.

It computes the BD-rate of the neural anchor against the bicubic anchor,
plots the rate-quality curves, and writes report.md. The BD-rate part is a
Python port of the bdrate and bdrint functions in Ofinno's
BDrate_template-psnr.xlsm.
"""

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save to a file, no window.
import matplotlib.pyplot as plt

N_RUNGS = 4  # The BD-rate template only works with exactly 4 points.
METRICS = {"vmaf": "VMAF", "vmaf_neg": "VMAF-NEG", "psnr_y": "PSNR-Y"}
COLORS = {"direct": "#555555", "bicubic": "#1f77b4", "neural": "#d62728"}


def pchipend(h1, h2, del1, del2):
    """Return the slope at the end of the curve (from the VBA pchipend)."""
    d = ((2 * h1 + h2) * del1 - h1 * del2) / (h1 + h2)
    if d * del1 < 0:
        return 0.0
    if del1 * del2 < 0 and abs(d) > abs(3 * del1):
        return 3 * del1
    return d


def bdrint(rate, dist, low, high):
    """Return the area under log10(rate) between quality low and high."""
    log_rate = [math.log10(r) for r in rate]
    h = [dist[i + 1] - dist[i] for i in range(3)]
    if any(step <= 0 for step in h):
        raise ValueError("Two rungs have the same quality, cannot fit a curve")
    delta = [(log_rate[i + 1] - log_rate[i]) / h[i] for i in range(3)]

    # Slope at each point. A turn or flat spot gets slope 0 (standard PCHIP).
    d = [pchipend(h[0], h[1], delta[0], delta[1]), 0.0, 0.0]
    for i in (1, 2):
        if delta[i - 1] * delta[i] > 0:
            d[i] = (3 * h[i - 1] + 3 * h[i]) / (
                (2 * h[i] + h[i - 1]) / delta[i - 1] + (h[i] + 2 * h[i - 1]) / delta[i]
            )
    d.append(pchipend(h[2], h[1], delta[2], delta[1]))

    c = [(3 * delta[i] - 2 * d[i] - d[i + 1]) / h[i] for i in range(3)]
    b = [(d[i] - 2 * delta[i] + d[i + 1]) / (h[i] * h[i]) for i in range(3)]

    total = 0.0
    for i in range(3):
        # Only count the part of this segment inside [low, high].
        s0 = min(max(dist[i], low), high) - dist[i]
        s1 = min(max(dist[i + 1], low), high) - dist[i]
        if s1 > s0:
            total += (s1 - s0) * log_rate[i] + (s1**2 - s0**2) * d[i] / 2
            total += (s1**3 - s0**3) * c[i] / 3 + (s1**4 - s0**4) * b[i] / 4
    return total


def bdrate(ref, test):
    """Return the BD-rate as a fraction. Negative means the test needs fewer bits.

    Each curve is a list of (quality, kbps) points.
    """
    ref, test = sorted(ref), sorted(test)
    low = max(ref[0][0], test[0][0])
    high = min(ref[-1][0], test[-1][0])
    if high <= low:
        raise ValueError("Curves do not overlap in quality")

    areas = []
    for points in (test, ref):
        dist, rate = zip(*points)
        areas.append(bdrint(rate, dist, low, high))
    return 10 ** ((areas[0] - areas[1]) / (high - low)) - 1


def load(path):
    """Read the CSV into a list of dicts, turning numbers into floats."""
    with open(path, newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    for row in rows:
        for key in ("kbps", "psnr_y", "vmaf", "vmaf_neg"):
            row[key] = float(row[key]) if row[key] else None
    return rows


def curve(rows, clip, anchor, metric):
    """Return the (score, kbps) points for one clip and anchor."""
    picked = [r for r in rows if r["clip"] == clip and r["anchor"] == anchor]
    if len(picked) != N_RUNGS:
        raise ValueError(f"{clip}/{anchor}: need {N_RUNGS} rungs, got {len(picked)}")
    return sorted((r[metric], r["kbps"]) for r in picked)


def plot_genre(rows, genre, metric, out_path):
    """Plot the rate-quality curves for one genre."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for clip in sorted({r["clip"] for r in rows if r["genre"] == genre}):
        for anchor, color in COLORS.items():
            scores, rates = zip(*curve(rows, clip, anchor, metric))
            label = anchor if clip == genre_clips(rows, genre)[0] else None
            ax.plot(rates, scores, color=color, marker="o", markersize=4, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("Delivered bitrate (kbps)")
    ax.set_ylabel(METRICS[metric])
    ax.set_title(genre)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def genre_clips(rows, genre):
    """Return the sorted clip names in one genre."""
    return sorted({r["clip"] for r in rows if r["genre"] == genre})


def percent(value):
    """Format a BD-rate fraction as a signed percent, or n/a."""
    return "n/a" if value is None else f"{value * 100:+.1f}%"


def table(columns, body):
    """Return a markdown table, followed by a blank line."""
    lines = ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
    return lines + ["| " + " | ".join(row) + " |" for row in body] + [""]


def make_report(csv_path, out_dir):
    """Read the measurements and write report.md and the figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load(csv_path)
    genres = sorted({r["genre"] for r in rows})
    clips = sorted({r["clip"] for r in rows})
    genre_of = {r["clip"]: r["genre"] for r in rows}

    # Skip metrics with no values, such as no VMAF if FFmpeg has no libvmaf.
    metrics = {k: v for k, v in METRICS.items() if any(r[k] is not None for r in rows)}
    if not metrics:
        raise ValueError("No metrics found in the CSV")

    # BD-rate of neural against bicubic, for every clip and metric.
    notes = []
    results = {}
    for clip in clips:
        for metric in metrics:
            ref = curve(rows, clip, "bicubic", metric)
            test = curve(rows, clip, "neural", metric)
            try:
                results[clip, metric] = bdrate(ref, test)
            except (ValueError, ZeroDivisionError) as error:
                notes.append(f"No {metrics[metric]} BD-rate for {clip}: {error}.")
                results[clip, metric] = None
            for name, points in (("bicubic", ref), ("neural", test)):
                rates = [kbps for _, kbps in points]
                if rates != sorted(rates):
                    notes.append(
                        f"{clip} {name} {metrics[metric]}: quality did not rise "
                        "with bitrate, so the BD-rate is not reliable."
                    )
    off = sorted({r["clip"] for r in rows if r["within_tolerance"] == "False"})
    if off:
        notes.append(f"Bitrate was outside the tolerance for {', '.join(off)}.")

    lines = [
        "# Tier 1 benchmark report",
        "",
        "Anchor 1 is a direct encode at the output size. Anchor 2 is the base "
        "rung upscaled with bicubic. Anchor 3 is the base rung run through the "
        "enhancement chain (RFP A.2). BD-rate is neural against bicubic, and a "
        "negative number means fewer bits for the same quality.",
        "",
        "## BD-rate by genre",
        "",
    ]

    body = []
    for genre in genres:
        row = [genre, str(len(genre_clips(rows, genre)))]
        for metric in metrics:
            values = [results[c, metric] for c in genre_clips(rows, genre)]
            values = [v for v in values if v is not None]
            row.append(percent(sum(values) / len(values) if values else None))
        body.append(row)
    lines += table(["Genre", "Clips"] + [f"{m}" for m in metrics.values()], body)

    lines += ["## BD-rate by clip", ""]
    body = [
        [clip, genre_of[clip]] + [percent(results[clip, m]) for m in metrics]
        for clip in clips
    ]
    lines += table(["Clip", "Genre"] + list(metrics.values()), body)

    lines += ["## Rate-quality curves", ""]
    for genre in genres:
        for metric in metrics:
            name = f"rq_{re.sub(r'[^A-Za-z0-9_-]+', '_', genre)}_{metric}.png"
            plot_genre(rows, genre, metric, out_dir / name)
            lines += [f"![{genre} {metrics[metric]}]({name})", ""]

    if notes:
        lines += ["## Notes", ""] + [f"- {note}" for note in notes] + [""]
    (out_dir / "report.md").write_text("\n".join(lines))


def main(argv=None):
    """Command line entry point. Returns 0 on success and 1 on a clear error."""
    parser = argparse.ArgumentParser(description="Make the Tier 1 benchmark report.")
    parser.add_argument("--csv", required=True, help="measurements CSV")
    parser.add_argument("--out", required=True, help="folder for the report")
    args = parser.parse_args(argv)

    try:
        make_report(args.csv, Path(args.out))
    except (ValueError, KeyError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {Path(args.out) / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
