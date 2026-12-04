"""Small local web server for the comparison page.

Flask was picked because it sends video files in parts (HTTP range requests),
so the browser can skip around, it is small, it is Python like the rest of the
project, and its BSD license fits our licensing rules. Python's built-in
server can't send files in parts, so seeking would not work with it.

Run from the repo root, with src on the path:
    PYTHONPATH=src python -m comparison_interface.server --session temp/interface_demo --open
"""

import argparse
import sys
import webbrowser
from pathlib import Path

from flask import Flask, abort, jsonify, send_from_directory

from common.config import load_config
from comparison_interface.session_data import VIDEO_DIR, load_session

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(session_dir):
    """Make the Flask app that serves the page, the session data, and the videos.

    Routes:
        GET /                  The comparison page.
        GET /static/<file>     The page's CSS and JavaScript.
        GET /api/session       session.json, checked before it is sent.
        GET /videos/<file>     A viewing copy, with range request support.

    Parameters:
        session_dir (str or Path): Folder with session.json and videos/.

    Returns:
        The Flask app.
    """
    session_dir = Path(session_dir).resolve()
    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
    app.config["SESSION_DIR"] = session_dir

    @app.get("/")
    def index():
        """Send the page."""
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/api/session")
    def session():
        """Send the session data, or a clear error the page can show."""
        try:
            return jsonify(load_session(session_dir))
        except (FileNotFoundError, ValueError, KeyError) as error:
            return jsonify({"error": str(error)}), 500

    @app.get(f"/{VIDEO_DIR}/<path:name>")
    def video(name):
        """Send a video. conditional=True turns on range requests (206 replies)."""
        video_dir = session_dir / VIDEO_DIR
        if not (video_dir / name).is_file():
            abort(404)
        return send_from_directory(video_dir, name, conditional=True)

    return app


def main(argv=None):
    """Command line entry point. Returns 0 on success and 1 on a clear error."""
    parser = argparse.ArgumentParser(description="Serve the comparison page.")
    parser.add_argument("--session", required=True, help="session folder to show")
    parser.add_argument("--config", default="config.file", help="settings file")
    parser.add_argument("--port", type=int, help="port, default from the config")
    parser.add_argument("--open", action="store_true", help="open the browser")
    args = parser.parse_args(argv)

    try:
        settings = load_config(args.config)["interface"]
        load_session(args.session)  # Fail now with a clear message, not in the page.
    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    host = settings["host"]
    port = args.port or settings["port"]
    url = f"http://{host}:{port}/"
    print(f"Comparison interface running at {url} (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    create_app(args.session).run(host=host, port=port, threaded=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
