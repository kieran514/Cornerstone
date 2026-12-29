"""Equirectangular 360° -> distortion-free rectilinear pinhole projection & long-sequence chunking.

Used by `tools/fetch_open_streets.py` and `notebooks/Cornerstone_Mapillary_Batch_Colab.ipynb`
to turn 360° GoPro Max / Insta360 street drives (Mapillary, Panoramax, KartaView) into clean
90° forward AND backward rectilinear views, and to split/chunk long multi-kilometre drives
without truncating or dropping whole streets over a single GPS gap.
"""
from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return math.hypot(
        (lon2 - lon1) * 111_195.0 * math.cos(math.radians(0.5 * (lat1 + lat2))),
        (lat2 - lat1) * 111_195.0,
    )


@lru_cache(maxsize=32)
def _pinhole_maps(
    in_h: int,
    in_w: int,
    yaw_deg: float,
    pitch_deg: float,
    hfov_deg: float,
    out_w: int,
    out_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute cv2.remap (map_x, map_y) for equirectangular -> rectilinear pinhole."""
    fx = (out_w * 0.5) / math.tan(math.radians(hfov_deg * 0.5))
    fy = fx
    cx, cy = (out_w - 1) * 0.5, (out_h - 1) * 0.5

    xs = (np.arange(out_w, dtype=np.float32) - cx) / fx
    ys = (np.arange(out_h, dtype=np.float32) - cy) / fy
    xx, yy = np.meshgrid(xs, ys)
    # Camera frame: +z forward, +x right, +y down -> unit ray
    zz = np.ones_like(xx)
    norm = np.sqrt(xx * xx + yy * yy + zz * zz)
    rx, ry, rz = xx / norm, yy / norm, zz / norm

    # Apply pitch (positive = look up -> rotate around +x so -y goes toward +z)
    pr = math.radians(pitch_deg)
    cp, sp = math.cos(pr), math.sin(pr)
    ry_p = ry * cp - rz * sp
    rz_p = ry * sp + rz * cp

    # Apply yaw (positive = look right -> rotate around +y)
    yr = math.radians(yaw_deg)
    cyw, syw = math.cos(yr), math.sin(yr)
    rx_w = rx * cyw + rz_p * syw
    rz_w = -rx * syw + rz_p * cyw

    lon = np.arctan2(rx_w, rz_w)  # [-pi, pi], 0 = center of equirectangular image
    lat = np.arcsin(np.clip(-ry_p, -1.0, 1.0))  # [-pi/2, pi/2], +pi/2 = zenith

    map_x = ((lon / math.pi + 1.0) * 0.5 * in_w).astype(np.float32) % float(in_w)
    map_y = np.clip((0.5 - lat / math.pi) * (in_h - 1), 0.0, in_h - 1.0).astype(np.float32)
    return map_x, map_y


def equirect_to_pinhole(
    img: np.ndarray,
    yaw_deg: float = 0.0,
    pitch_deg: float = -3.0,
    hfov_deg: float = 90.0,
    out_w: int = 960,
    out_h: int = 640,
) -> np.ndarray:
    """Extract a distortion-free rectilinear pinhole view from a 360° equirectangular image.

    `yaw_deg=0.0` is forward; `yaw_deg=180.0` is exact backward view (seamless wrap across seam).
    """
    in_h, in_w = img.shape[:2]
    map_x, map_y = _pinhole_maps(in_h, in_w, float(yaw_deg), float(pitch_deg), float(hfov_deg), int(out_w), int(out_h))
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def split_and_chunk_sequence(
    frs: list[dict],
    max_gap_m: float = 35.0,
    chunk_size: int = 120,
    overlap: int = 10,
    min_frames: int = 28,
) -> list[list[dict]]:
    """Split a frame sequence at GPS gaps (> max_gap_m) and chunk long runs with overlap.

    Avoids throwing away an entire multi-kilometre street because of one dropped frame,
    and avoids truncating long drives after the first 120 frames.
    """
    if len(frs) < min_frames:
        return []

    # Step 1: split at large spatial gaps
    runs: list[list[dict]] = []
    cur: list[dict] = [frs[0]]
    for prev, nxt in zip(frs, frs[1:]):
        d = haversine_m(prev["lat"], prev["lon"], nxt["lat"], nxt["lon"])
        if d > max_gap_m:
            if len(cur) >= min_frames:
                runs.append(cur)
            cur = [nxt]
        else:
            cur.append(nxt)
    if len(cur) >= min_frames:
        runs.append(cur)

    # Step 2: chunk long runs into overlapping windows of `chunk_size`
    chunks: list[list[dict]] = []
    step = max(1, chunk_size - overlap)
    for run in runs:
        if len(run) <= chunk_size:
            chunks.append(run)
            continue
        start = 0
        while start < len(run):
            end = min(len(run), start + chunk_size)
            seg = run[start:end]
            if len(seg) < min_frames:
                # Pull start back so the tail still forms a valid full-length segment
                seg = run[max(0, len(run) - chunk_size) : len(run)]
                if chunks and seg[0] is chunks[-1][0]:
                    break
                chunks.append(seg)
                break
            chunks.append(seg)
            if end >= len(run):
                break
            start += step
    return chunks
