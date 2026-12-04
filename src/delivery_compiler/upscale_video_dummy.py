"""Mock upscale_video module for standalone testing of DeliveryCompiler."""

import cv2
import numpy as np


def upscale_y4m_frames(
    y_frames: np.ndarray,
    u_frames: np.ndarray,
    v_frames: np.ndarray,
    session=None,
    scale_factor: int = 2,
):
    """Mock upscaler using OpenCV bicubic interpolation for standalone testing."""
    num_frames, h, w = y_frames.shape
    _, h_uv, w_uv = u_frames.shape

    out_h, out_w = h * scale_factor, w * scale_factor
    out_h_uv, out_w_uv = h_uv * scale_factor, w_uv * scale_factor

    y_out = np.empty((num_frames, out_h, out_w), dtype=np.uint8)
    u_out = np.empty((num_frames, out_h_uv, out_w_uv), dtype=np.uint8)
    v_out = np.empty((num_frames, out_h_uv, out_w_uv), dtype=np.uint8)

    for i in range(num_frames):
        y_out[i] = cv2.resize(y_frames[i], (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        u_out[i] = cv2.resize(u_frames[i], (out_w_uv, out_h_uv), interpolation=cv2.INTER_CUBIC)
        v_out[i] = cv2.resize(v_frames[i], (out_w_uv, out_h_uv), interpolation=cv2.INTER_CUBIC)

    return y_out, u_out, v_out
