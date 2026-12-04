"""Delivery Compiler module for generating baselines and compiling optimal video outputs.

Orchestrates Pass 1 baseline generation (540p HEVC anchor, 1080p Bicubic reference,
and 1080p AI upscaled reference via ONNX inference) and Pass 2 segment-optimal
video assembly based on decision manifests.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional
import numpy as np
import onnxruntime

# Modular import from model_inference component, with fallback for standalone test execution
try:
    from model_inference.upscale_video import upscale_y4m_frames
except ImportError:
    try:
        from src.model_inference.upscale_video import upscale_y4m_frames
    except ImportError:
        from upscale_video_dummy import upscale_y4m_frames


class DeliveryCompiler:
    """Orchestrates Pass 1 baseline generation and Pass 2 segment-optimal video assembly.

    Attributes:
        input_dir (str): Directory containing raw input videos.
        output_dir (str): Directory where generated and compiled videos are written.
        clip_root_name (str): Base filename without extension or suffixes.
        onnx_model_path (str): Path to the ONNX model file.
    """

    def __init__(
        self,
        input_dir: str,
        output_dir: str,
        clip_root_name: str,
        onnx_model_path: str = "fsrcnnx_x2_8-0-4-1.onnx",
    ) -> None:
        """Initialize file paths derived from the clip root name and I/O directories.

        Parameters:
            input_dir (str): Path to the input video directory.
            output_dir (str): Path to the output video directory.
            clip_root_name (str): Root identifier for the video clip (e.g., 'flower').
            onnx_model_path (str): Path to the ONNX model file for upscaling.
        """
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.clip_root_name = clip_root_name
        self.onnx_model_path = onnx_model_path
        self.session: Optional[onnxruntime.InferenceSession] = None
        os.makedirs(self.output_dir, exist_ok=True)

        self.raw_input_y4m = os.path.join(input_dir, f"{clip_root_name}.y4m")
        self.rung_540p_mp4 = os.path.join(output_dir, f"{clip_root_name}_rung540.mp4")
        self.bicubic_1080p_y4m = os.path.join(output_dir, f"{clip_root_name}_bicubic1080.y4m")
        self.ai_1080p_y4m = os.path.join(output_dir, f"{clip_root_name}_ai1080.y4m")
        self.optimal_y4m = os.path.join(output_dir, f"{clip_root_name}_optimal.y4m")
        self.optimal_mp4 = os.path.join(output_dir, f"{clip_root_name}_optimal.mp4")

    def _get_onnx_session(self) -> onnxruntime.InferenceSession:
        """Lazy load or initialize the ONNX Runtime inference session (GPU if available)."""
        if self.session is None:
            if not os.path.exists(self.onnx_model_path):
                raise FileNotFoundError(
                    f"ONNX model file not found at path: '{self.onnx_model_path}'"
                )
            available = onnxruntime.get_available_providers()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in available
                else ["CPUExecutionProvider"]
            )
            self.session = onnxruntime.InferenceSession(self.onnx_model_path, providers=providers)
        return self.session

    def execute(
        self,
        profile_path: str,
        manifest_path: Optional[str] = None,
        force_generate_anchor: bool = False,
    ) -> None:
        """Route execution between Pass 1 and Pass 2 based on Profile and Manifest state.

        Parameters:
            profile_path (str): Path to the JSON profile configuration file.
            manifest_path (str | None): Path to the JSON manifest file, or None.
            force_generate_anchor (bool): Force re-encoding of 540p anchor even if it exists.

        Raises:
            ValueError: If 'Base_Upscaling' is paired with a non-empty manifest, or if a
                compilation profile is missing a valid manifest.
        """
        with open(profile_path, "r", encoding="utf-8") as pf:
            profile: Dict[str, Any] = json.load(pf)

        profile_name = profile.get("profile_name")
        manifest_data: Dict[str, Any] = {}

        if manifest_path and os.path.exists(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as mf:
                content = mf.read().strip()
                if content:
                    manifest_data = json.loads(content)

        if profile_name == "Base_Upscaling":
            if manifest_data:
                raise ValueError(
                    "Manifest must be completely blank when running 'Base_Upscaling' profile."
                )
            self._pass_1_generate_baselines(profile, force_generate_anchor=force_generate_anchor)
        else:
            if not manifest_data:
                raise ValueError(
                    f"A populated Manifest is required for profile '{profile_name}'."
                )
            self._pass_2_compile_optimal(profile, manifest_data)

    def _pass_1_generate_baselines(
        self, profile: Dict[str, Any], force_generate_anchor: bool = False
    ) -> None:
        """Generate the 540p server anchor if needed, full Bicubic baseline, and full AI reference.

        Parameters:
            profile (dict): Parsed profile dictionary containing resolution, FPS, and GOP data.
            force_generate_anchor (bool): Force re-encoding of 540p anchor video.
        """
        fps: int = int(profile.get("target_fps", 30))
        gop_seconds: int = int(profile.get("gop_seconds", 2))
        gop_frames: int = fps * gop_seconds

        srv_w: int = int(profile["server_resolution"]["width"])
        srv_h: int = int(profile["server_resolution"]["height"])
        cli_w: int = int(profile["client_resolution"]["width"])
        cli_h: int = int(profile["client_resolution"]["height"])
        anchor_bitrate: str = str(profile.get("anchor_bitrate", "1100k"))

        # Step 1: Ensure 540p HEVC Anchor exists or encode via RTX 4090 NVENC (Fixed CBR)
        if force_generate_anchor or not os.path.exists(self.rung_540p_mp4):
            print(
                f"[PASS 1] Encoding 540p HEVC Anchor ({srv_w}x{srv_h} @ {anchor_bitrate} CBR) "
                f"-> {self.rung_540p_mp4}"
            )
            cmd_anchor = [
                "ffmpeg",
                "-y",
                "-i",
                self.raw_input_y4m,
                "-vf",
                f"scale={srv_w}:{srv_h}:flags=lanczos",
                "-c:v",
                "hevc_nvenc",
                "-gpu",
                "0",
                "-preset",
                "p5",
                "-rc",
                "cbr",
                "-b:v",
                anchor_bitrate,
                "-minrate",
                anchor_bitrate,
                "-maxrate",
                anchor_bitrate,
                "-bufsize",
                anchor_bitrate,
                "-g",
                str(gop_frames),
                "-bf",
                "0",
                self.rung_540p_mp4,
            ]
            subprocess.run(cmd_anchor, check=True)

        # Step 2: Generate full-length 1080p Bicubic reference Y4M
        print(f"[PASS 1] Generating 1080p Bicubic Baseline ({cli_w}x{cli_h}) -> {self.bicubic_1080p_y4m}")
        cmd_bicubic = [
            "ffmpeg",
            "-y",
            "-i",
            self.rung_540p_mp4,
            "-vf",
            f"scale={cli_w}:{cli_h}:flags=bicubic",
            "-pix_fmt",
            "yuv420p",
            self.bicubic_1080p_y4m,
        ]
        subprocess.run(cmd_bicubic, check=True)

        # Step 3: Stream 540p YUV420p frames into ONNX upscaler and pipe out 1080p Y4M
        print(f"[PASS 1] Generating 1080p AI Reference via ONNX -> {self.ai_1080p_y4m}")
        session = self._get_onnx_session()

        # noinspection SpellCheckingInspection
        read_process = subprocess.Popen(
            [
                "ffmpeg",
                "-i",
                self.rung_540p_mp4,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "-",
            ],
            stdout=subprocess.PIPE,
        )

        # noinspection SpellCheckingInspection
        write_process = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "-s",
                f"{cli_w}x{cli_h}",
                "-r",
                str(fps),
                "-i",
                "-",
                self.ai_1080p_y4m,
            ],
            stdin=subprocess.PIPE,
        )

        assert read_process.stdout is not None, "Failed to open ffmpeg stdout pipe for reading"
        assert write_process.stdin is not None, "Failed to open ffmpeg stdin pipe for writing"

        y_size = srv_w * srv_h
        uv_w = srv_w // 2
        uv_h = srv_h // 2
        uv_size = uv_w * uv_h
        frame_bytes_540p = y_size + (2 * uv_size)

        batch_y: List[np.ndarray] = []
        batch_u: List[np.ndarray] = []
        batch_v: List[np.ndarray] = []
        total_frames = 0
        ai_start_time = time.time()

        while True:
            in_bytes = read_process.stdout.read(frame_bytes_540p)
            if not in_bytes or len(in_bytes) < frame_bytes_540p:
                if batch_y:
                    self._process_and_write_batch(
                        batch_y, batch_u, batch_v, session, write_process
                    )
                break

            y_plane = np.frombuffer(in_bytes[0:y_size], dtype=np.uint8).reshape((srv_h, srv_w))
            u_plane = np.frombuffer(
                in_bytes[y_size : y_size + uv_size], dtype=np.uint8
            ).reshape((uv_h, uv_w))
            v_plane = np.frombuffer(in_bytes[y_size + uv_size :], dtype=np.uint8).reshape(
                (uv_h, uv_w)
            )

            batch_y.append(y_plane)
            batch_u.append(u_plane)
            batch_v.append(v_plane)
            total_frames += 1

            if len(batch_y) == gop_frames:
                self._process_and_write_batch(
                    batch_y, batch_u, batch_v, session, write_process
                )
                batch_y, batch_u, batch_v = [], [], []

        read_process.stdout.close()
        write_process.stdin.close()
        read_process.wait()
        write_process.wait()

        duration_s = time.time() - ai_start_time
        print(f"[PASS 1] Completed AI upscaling for {total_frames} frames in {duration_s:.2f}s.")

    @staticmethod
    def _process_and_write_batch(
        batch_y: List[np.ndarray],
        batch_u: List[np.ndarray],
        batch_v: List[np.ndarray],
        session: onnxruntime.InferenceSession,
        write_process: subprocess.Popen,
    ) -> None:
        """Stack frame lists into 3D NumPy arrays, call ONNX upscaling API, and write YUV bytes to pipe."""
        assert write_process.stdin is not None, "Write pipe stdin is closed or None"

        seg_y = np.stack(batch_y, axis=0)
        seg_u = np.stack(batch_u, axis=0)
        seg_v = np.stack(batch_v, axis=0)

        out_y, out_u, out_v = upscale_y4m_frames(
            seg_y,
            seg_u,
            seg_v,
            session=session,
            scale_factor=2,
        )

        for i in range(out_y.shape[0]):
            write_process.stdin.write(out_y[i].tobytes())
            write_process.stdin.write(out_u[i].tobytes())
            write_process.stdin.write(out_v[i].tobytes())

    def _pass_2_compile_optimal(
        self, profile: Dict[str, Any], manifest: Dict[str, Any]
    ) -> None:
        """Assemble optimal segments via binary Y4M stride-seeking and encode web MP4."""
        cli_w: int = int(manifest.get("width", profile["client_resolution"]["width"]))
        cli_h: int = int(manifest.get("height", profile["client_resolution"]["height"]))

        frame_bytes_1080p = int(cli_w * cli_h * 1.5)
        frame_stride = frame_bytes_1080p + 6

        print(f"[PASS 2] Assembling Optimal Upscale Y4M stream -> {self.optimal_y4m}")
        with (
            open(self.bicubic_1080p_y4m, "rb") as f_bicubic,
            open(self.ai_1080p_y4m, "rb") as f_ai,
            open(self.optimal_y4m, "wb") as f_out,
        ):
            header_bicubic = f_bicubic.readline()
            header_ai = f_ai.readline()

            # Measure actual per-frame header length (e.g., b"FRAME\n" = 6 vs b"FRAME\r\n" = 7)
            marker_bicubic = f_bicubic.readline()
            marker_ai = f_ai.readline()

            stride_bicubic = frame_bytes_1080p + len(marker_bicubic)
            stride_ai = frame_bytes_1080p + len(marker_ai)

            f_out.write(header_bicubic)

            segments = manifest.get("segments", [])
            for seg in segments:
                start_f: int = int(seg["start_frame"])
                end_f: int = int(seg["end_frame"])
                num_frames = (end_f - start_f) + 1
                winner: str = str(seg["winner"])

                if winner in ("sr2x", "ai", "ai_model", "fsrcnnx"):
                    source_file = f_ai
                    start_offset = len(header_ai) + (start_f * stride_ai)
                    read_len = stride_ai * num_frames
                else:
                    source_file = f_bicubic
                    start_offset = len(header_bicubic) + (start_f * stride_bicubic)
                    read_len = stride_bicubic * num_frames

                print(
                    f"  - Segment {seg.get('segment_index', '?')}: frames {start_f}..{end_f} "
                    f"({num_frames} frames) using winner: '{winner}'"
                )

                source_file.seek(start_offset)
                segment_data = source_file.read(read_len)
                f_out.write(segment_data)

        optimal_bitrate: str = str(profile.get("optimal_bitrate", "3000k"))
        print(
            f"[PASS 2] Compressing Optimal Upscale Y4M stream into final HEVC MP4 "
            f"({optimal_bitrate} CBR) -> {self.optimal_mp4}"
        )
        cmd_compress = [
            "ffmpeg",
            "-y",
            "-i",
            self.optimal_y4m,
            "-i",
            self.rung_540p_mp4,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "hevc_nvenc",
            "-gpu",
            "0",
            "-preset",
            "p5",
            "-rc",
            "cbr",
            "-b:v",
            optimal_bitrate,
            "-minrate",
            optimal_bitrate,
            "-maxrate",
            optimal_bitrate,
            "-bufsize",
            optimal_bitrate,
            "-c:a",
            "copy",
            self.optimal_mp4,
        ]
        subprocess.run(cmd_compress, check=True)
        print(f"[PASS 2] Successfully created optimal deliverable: {self.optimal_mp4}")


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for executing Delivery Compiler from command line."""
    parser = argparse.ArgumentParser(
        description="Delivery Compiler: Baseline generation and segment-optimal compilation."
    )
    parser.add_argument("--input", required=True, help="Input directory containing raw clip")
    parser.add_argument("--output", required=True, help="Output directory for generated files")
    parser.add_argument("--clip", required=True, help="Clip root name (e.g., 'flower')")
    parser.add_argument("--profile", required=True, help="Path to profile JSON configuration")
    parser.add_argument("--manifest", default=None, help="Path to decision manifest JSON")
    parser.add_argument(
        "--model", default="fsrcnnx_x2_8-0-4-1.onnx", help="Path to ONNX upscaling model"
    )

    args = parser.parse_args(argv)

    try:
        compiler = DeliveryCompiler(
            input_dir=args.input,
            output_dir=args.output,
            clip_root_name=args.clip,
            onnx_model_path=args.model,
        )
        compiler.execute(profile_path=args.profile, manifest_path=args.manifest)
    except Exception as exc:
        print(f"Error executing DeliveryCompiler: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
