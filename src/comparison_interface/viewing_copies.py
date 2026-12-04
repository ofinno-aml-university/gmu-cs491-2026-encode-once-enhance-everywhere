"""Make H.264 copies of the pipeline videos so every browser can play them.

Browsers do not reliably play x265: Safari can, Chrome only on some hardware,
and Firefox mostly can't. Every browser plays H.264, so each video gets a
high-quality H.264 copy for viewing. These copies are only for viewing. The
scores and bitrates on the page come from the real x265 files.
"""

from pathlib import Path

from packager.encode_rung import probe_video, run_command
from packager.frame_math import gop_frames


def build_h264_command(source_path, output_path, keyframe_frames, crf, preset):
    """Build the FFmpeg command that makes one H.264 viewing copy.

    Keyframes come at a fixed interval so seeking and frame stepping are
    quick. faststart puts the index at the front of the file, so the browser
    can start playing before it has the whole file.

    Parameters:
        source_path (str or Path): Any video FFmpeg can read (.mp4, .y4m, ...).
        output_path (str or Path): Where to write the .mp4.
        keyframe_frames (int): Frames between keyframes.
        crf (int): x264 quality. Lower is better. 18 looks the same as the source.
        preset (str): x264 speed preset, like "fast".

    Returns:
        The command as a list of strings.
    """
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source_path),
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-g",
        str(keyframe_frames),
        "-keyint_min",
        str(keyframe_frames),
        "-sc_threshold",
        "0",
        "-movflags",
        "+faststart",
        "-an",
        str(output_path),
    ]


def make_viewing_copy(source_path, output_path, interface_config):
    """Make one H.264 viewing copy with the settings from the config file.

    Side effects:
        Runs FFmpeg and writes output_path, creating its folder if needed.

    Parameters:
        source_path (str or Path): The pipeline video.
        output_path (str or Path): Where to write the .mp4.
        interface_config (dict): The [interface] section of the config file,
            with viewing_crf, viewing_preset, and keyframe_seconds.

    Returns:
        The Path of the viewing copy.

    Raises:
        FileNotFoundError: If the source video does not exist.
        RuntimeError: If FFmpeg fails.
    """
    source_path, output_path = Path(source_path), Path(output_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Video not found: {source_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frame_rate = probe_video(source_path)["frame_rate"]
    keyframes = gop_frames(frame_rate, interface_config["keyframe_seconds"])
    command = build_h264_command(
        source_path,
        output_path,
        keyframes,
        interface_config["viewing_crf"],
        interface_config["viewing_preset"],
    )
    run_command(command)
    return output_path
