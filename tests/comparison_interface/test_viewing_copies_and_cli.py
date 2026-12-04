"""Tests for the H.264 viewing copy command, the CLI helpers, and the demo math."""

import pytest

from comparison_interface.build_session import parse_video_args
from comparison_interface.make_demo_session import (
    parse_stat_lines,
    pick_winner,
    summarize_segments,
)
from comparison_interface.viewing_copies import build_h264_command


def test_h264_command_settings():
    command = build_h264_command("in.y4m", "out.mp4", 30, 18, "fast")
    assert command[0] == "ffmpeg"
    assert command[command.index("-c:v") + 1] == "libx264"
    assert command[command.index("-crf") + 1] == "18"
    assert command[command.index("-g") + 1] == "30"
    assert command[command.index("-pix_fmt") + 1] == "yuv420p"
    assert "+faststart" in command
    assert command[-1] == "out.mp4"


def test_parse_video_args_keeps_order():
    pairs = parse_video_args(["direct=a/direct.mp4", "neural=b/n.y4m"])
    assert [anchor for anchor, _ in pairs] == ["direct", "neural"]
    assert str(pairs[1][1]) == "b/n.y4m"


@pytest.mark.parametrize("bad", ["direct", "=a.mp4", "direct="])
def test_parse_video_args_rejects_bad_pairs(bad):
    with pytest.raises(ValueError):
        parse_video_args([bad])


def test_parse_stat_lines_reads_psnr_and_ssim(tmp_path):
    psnr = tmp_path / "psnr.log"
    psnr.write_text(
        "n:1 mse_avg:1.0 mse_y:1.0 psnr_avg:40.0 psnr_y:41.5 psnr_u:45.0\n"
        "n:2 mse_avg:0.0 mse_y:0.0 psnr_avg:inf psnr_y:inf psnr_u:inf\n"
    )
    assert parse_stat_lines(psnr, "psnr_y") == [41.5, 100.0]
    ssim = tmp_path / "ssim.log"
    ssim.write_text("n:1 Y:0.981200 U:0.99 V:0.99 All:0.98 (17.2)\n")
    assert parse_stat_lines(ssim, "Y") == [0.9812]


def test_pick_winner_needs_neural_to_be_better():
    assert pick_winner({"neural": {"v": 2}, "bicubic": {"v": 1}}, "v") == "sr2x"
    assert pick_winner({"neural": {"v": 1}, "bicubic": {"v": 1}}, "v") == "bicubic"


def test_summarize_segments_averages_each_segment():
    scores = {
        "bicubic": {"psnr_y": [30, 30, 30, 30]},
        "neural": {"psnr_y": [32, 32, 28, 28]},
    }
    segments, segment_scores = summarize_segments(scores, [(0, 1), (2, 3)], "psnr_y")
    assert [s["winner"] for s in segments] == ["sr2x", "bicubic"]
    assert segment_scores[0]["neural"]["psnr_y"] == 32
    assert segments[1] == {
        "segment_id": 1,
        "start_frame": 2,
        "end_frame": 3,
        "winner": "bicubic",
    }
