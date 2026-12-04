"""Tests for the comparison page server, mainly that videos are sent in parts."""

import json
from pathlib import Path

import pytest

from comparison_interface import session_data
from comparison_interface.server import create_app

FIXTURES = Path(__file__).parent / "fixtures"
VIDEO_BYTES = bytes(range(256)) * 40  # 10240 bytes of fake video.


@pytest.fixture
def session_dir(tmp_path):
    manifest = json.loads((FIXTURES / "mock_manifest.json").read_text())
    measurements = session_data.read_measurements(
        FIXTURES / "mock_measurements.csv", "sports_01", "480p"
    )
    videos = [
        {"anchor": a, "file": f"videos/{a}.mp4"}
        for a in ("direct", "bicubic", "neural")
    ]
    (tmp_path / "videos").mkdir()
    for video in videos:
        (tmp_path / video["file"]).write_bytes(VIDEO_BYTES)
    session = session_data.build_session(manifest, measurements, videos, "480p")
    session_data.write_session(session, tmp_path)
    return tmp_path


@pytest.fixture
def client(session_dir):
    return create_app(session_dir).test_client()


def test_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Comparison Interface" in response.data
    assert client.get("/static/app.js").status_code == 200


def test_session_api_returns_the_session(client):
    response = client.get("/api/session")
    assert response.status_code == 200
    assert response.get_json()["clip_id"] == "sports_01"


def test_session_api_gives_a_clear_error_when_broken(session_dir, client):
    (session_dir / "videos" / "neural.mp4").unlink()
    response = client.get("/api/session")
    assert response.status_code == 500
    assert "video file not found" in response.get_json()["error"]


def test_whole_video_is_sent_and_says_it_accepts_ranges(client):
    response = client.get("/videos/neural.mp4")
    assert response.status_code == 200
    assert response.data == VIDEO_BYTES
    assert response.headers["Accept-Ranges"] == "bytes"
    assert response.mimetype == "video/mp4"


def test_range_request_sends_only_that_part(client):
    response = client.get("/videos/neural.mp4", headers={"Range": "bytes=100-199"})
    assert response.status_code == 206
    assert response.data == VIDEO_BYTES[100:200]
    assert response.headers["Content-Range"] == f"bytes 100-199/{len(VIDEO_BYTES)}"


def test_open_ended_range_request(client):
    response = client.get("/videos/direct.mp4", headers={"Range": "bytes=10000-"})
    assert response.status_code == 206
    assert response.data == VIDEO_BYTES[10000:]


def test_missing_video_is_404(client):
    assert client.get("/videos/nope.mp4").status_code == 404


def test_cannot_leave_the_video_folder(client):
    assert client.get("/videos/../session.json").status_code == 404
    assert client.get("/videos/%2e%2e/session.json").status_code == 404
