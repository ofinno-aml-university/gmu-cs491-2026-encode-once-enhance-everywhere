"""Tests for building and checking the comparison page's session data."""

import copy
import json
from pathlib import Path

import pytest

from comparison_interface import session_data

FIXTURES = Path(__file__).parent / "fixtures"
VIDEOS = [
    {"anchor": "direct", "file": "videos/direct.mp4"},
    {"anchor": "bicubic", "file": "videos/bicubic.mp4"},
    {"anchor": "neural", "file": "videos/neural.mp4"},
]


@pytest.fixture
def manifest():
    return json.loads((FIXTURES / "mock_manifest.json").read_text())


@pytest.fixture
def measurements():
    return session_data.read_measurements(
        FIXTURES / "mock_measurements.csv", "sports_01", "480p"
    )


def test_parse_score_handles_numbers_and_blanks():
    assert session_data.parse_score("78.25") == 78.25
    for blank in ("", None, "None", "nan", "n/a"):
        assert session_data.parse_score(blank) is None


def test_read_measurements_picks_one_clip_and_rung(measurements):
    assert set(measurements) == {"direct", "bicubic", "neural"}
    assert measurements["neural"]["vmaf"] == 73.2
    assert measurements["bicubic"]["kbps"] == 392.0
    assert measurements["direct"]["kbps"] == 395.2  # Not the 720p row.
    assert measurements["direct"]["ssim"] is None  # No ssim column in this CSV.


def test_read_measurements_says_what_it_found_when_nothing_matches():
    with pytest.raises(ValueError, match="sports_01"):
        session_data.read_measurements(
            FIXTURES / "mock_measurements.csv", "missing_clip", "480p"
        )


def test_read_measurements_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        session_data.read_measurements(tmp_path / "nope.csv", "a", "480p")


def test_segment_winner_reads_winner_or_chain_id():
    assert session_data.segment_winner({"winner": "sr2x"}) == "sr2x"
    assert session_data.segment_winner({"chain_id": "bicubic"}) == "bicubic"
    assert session_data.segment_winner({"segment_id": 0}) is None


def test_chain_anchor():
    assert session_data.chain_anchor("bicubic") == "bicubic"
    assert session_data.chain_anchor("sr2x") == "neural"


def test_page_segments_add_exact_seconds(manifest):
    segments = session_data.page_segments(manifest)
    assert [s["chain_id"] for s in segments] == ["sr2x", "bicubic"]
    # 60 frames at 30000/1001 fps is 2.002 seconds, and segments touch.
    assert segments[0]["start_s"] == 0
    assert segments[0]["end_s"] == pytest.approx(2.002)
    assert segments[1]["start_s"] == segments[0]["end_s"]
    assert segments[1]["end_s"] == pytest.approx(4.004)


def test_page_segments_attach_scores_with_int_or_str_keys(manifest):
    scores = {0: {"neural": {"vmaf": 80.0}}, "1": {"bicubic": {"vmaf": 70.0}}}
    segments = session_data.page_segments(manifest, scores)
    assert segments[0]["scores"]["neural"]["vmaf"] == 80.0
    assert segments[1]["scores"]["bicubic"]["vmaf"] == 70.0


def test_page_segments_reject_gaps(manifest):
    manifest["segments"][1]["start_frame"] = 61
    with pytest.raises(ValueError, match="no gaps"):
        session_data.page_segments(manifest)


def test_page_segments_reject_backwards_segment(manifest):
    manifest["segments"][0]["end_frame"] = -1
    with pytest.raises(ValueError):
        session_data.page_segments(manifest)


def test_page_segments_need_segments(manifest):
    manifest["segments"] = []
    with pytest.raises(ValueError, match="no segments"):
        session_data.page_segments(manifest)


def test_build_session_joins_everything(manifest, measurements):
    session = session_data.build_session(manifest, measurements, VIDEOS, "480p")
    assert session["clip_id"] == "sports_01"
    assert session["frame_rate_fps"] == pytest.approx(29.97, abs=0.001)
    assert [v["label"] for v in session["videos"]] == [
        "Direct encode",
        "Base + bicubic",
        "Base + neural",
    ]
    neural = session["videos"][2]
    assert neural["vmaf_neg"] == 71.4 and neural["kbps"] == 392.0
    assert {"chain_id": "sr2x", "anchor": "neural"} in session["chains"]


def test_build_session_keeps_missing_scores_as_none(manifest, measurements):
    videos = VIDEOS + [{"anchor": "optimal", "file": "videos/optimal.mp4"}]
    session = session_data.build_session(manifest, measurements, videos, "480p")
    optimal = session["videos"][3]
    assert optimal["label"] == "Compiler output"
    assert optimal["vmaf"] is None and optimal["kbps"] is None


def test_check_session_rejects_too_many_videos(manifest, measurements):
    videos = [{"anchor": f"a{i}", "file": f"videos/{i}.mp4"} for i in range(5)]
    with pytest.raises(ValueError, match="1 to 4"):
        session_data.build_session(manifest, measurements, videos, "480p")


def test_check_session_rejects_duplicate_anchor(manifest, measurements):
    with pytest.raises(ValueError, match="once"):
        session_data.build_session(manifest, measurements, VIDEOS + VIDEOS[:1], "480p")


def test_check_session_rejects_paths_outside_the_session(manifest, measurements):
    videos = copy.deepcopy(VIDEOS)
    videos[0]["file"] = "../secret.mp4"
    with pytest.raises(ValueError, match="inside the session"):
        session_data.build_session(manifest, measurements, videos, "480p")


def test_check_session_rejects_wrong_frame_count(manifest, measurements):
    manifest["total_frames"] = 150
    with pytest.raises(ValueError, match="120 frames"):
        session_data.build_session(manifest, measurements, VIDEOS, "480p")


def test_write_then_load_checks_video_files(tmp_path, manifest, measurements):
    session = session_data.build_session(manifest, measurements, VIDEOS, "480p")
    session_data.write_session(session, tmp_path)
    with pytest.raises(ValueError, match="video file not found"):
        session_data.load_session(tmp_path)

    (tmp_path / "videos").mkdir()
    for video in VIDEOS:
        (tmp_path / video["file"]).write_bytes(b"fake")
    assert session_data.load_session(tmp_path) == session


def test_load_json_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        session_data.load_json(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        session_data.load_json(bad)
