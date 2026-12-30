"""Tests for 360° equirectangular -> 90° pinhole extraction (forward + backward) and
long-sequence gap-splitting / chunking."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from equirect import equirect_to_pinhole, split_and_chunk_sequence
from fetch_open_streets import _emit_direction_cands


def test_equirect_forward_and_backward_views():
    # Synthetic equirectangular image: center strip (yaw=0°) is bright red,
    # outer seam strips (yaw=±180°) are bright blue.
    h, w = 512, 1024
    pano = np.zeros((h, w, 3), dtype=np.uint8)
    pano[:, w // 2 - 80 : w // 2 + 80] = (0, 0, 255)  # BGR red at center (forward)
    pano[:, :80] = (255, 0, 0)  # BGR blue at -180° seam
    pano[:, w - 80 :] = (255, 0, 0)  # BGR blue at +180° seam

    fwd = equirect_to_pinhole(pano, yaw_deg=0.0, pitch_deg=0.0, hfov_deg=90.0, out_w=320, out_h=240)
    bwd = equirect_to_pinhole(pano, yaw_deg=180.0, pitch_deg=0.0, hfov_deg=90.0, out_w=320, out_h=240)

    assert fwd.shape == (240, 320, 3)
    assert bwd.shape == (240, 320, 3)
    # Center pixel of forward view is pure red; center pixel of backward view is pure blue (seamless wrap)
    assert fwd[120, 160, 2] > 240 and fwd[120, 160, 0] < 10
    assert bwd[120, 160, 0] > 240 and bwd[120, 160, 2] < 10


def _make_drive(n: int, step_m: float = 6.0, gap_at: int | None = None, gap_m: float = 60.0) -> list[dict]:
    frs = []
    lat = 52.4800
    lon = -1.8900
    dlat = step_m / 111_195.0
    for i in range(n):
        if gap_at is not None and i == gap_at:
            lat += gap_m / 111_195.0
        else:
            lat += dlat
        frs.append({
            "id": f"img_{i}",
            "lat": lat,
            "lon": lon,
            "t": 1718452800000 + i * 1000,  # 2024-06-15 12:00 UTC (high sun)
            "heading": 15.0,
            "url": f"https://example.com/{i}.jpg",
        })
    return frs


def test_long_sequence_chunking_recovers_truncated_tail():
    frs = _make_drive(350, step_m=6.0)
    chunks = split_and_chunk_sequence(frs, max_gap_m=35.0, chunk_size=120, overlap=10, min_frames=28)
    assert len(chunks) == 4
    assert chunks[0][0]["id"] == "img_0"
    assert chunks[-1][-1]["id"] == "img_349"
    # Overlap check between chunk 0 and chunk 1
    assert chunks[0][-10]["id"] == chunks[1][0]["id"]


def test_gap_splitting_preserves_both_halves():
    frs = _make_drive(100, step_m=6.0, gap_at=50, gap_m=60.0)
    chunks = split_and_chunk_sequence(frs, max_gap_m=35.0, chunk_size=120, overlap=10, min_frames=28)
    assert len(chunks) == 2
    assert len(chunks[0]) == 50
    assert len(chunks[1]) == 50


def test_pano_emits_forward_and_reversed_backward_candidates():
    frs = _make_drive(40, step_m=6.0)
    base = {"source": "panoramax", "seq": "abc", "creator": "u", "license": "CC-BY-SA-4.0", "date": "15 June 2024", "link": "https://x"}
    cands = _emit_direction_cands(base, "pmx", "abcdef12", 0, frs, is_pano=True)
    assert len(cands) == 2
    fwd, bwd = cands
    assert fwd["tag"].endswith("_gf0") and fwd["pano_yaw"] == 0.0
    assert bwd["tag"].endswith("_gb0") and bwd["pano_yaw"] == 180.0
    assert bwd["frames"][0]["id"] == frs[-1]["id"]
    assert bwd["frames"][-1]["id"] == frs[0]["id"]
    assert abs(bwd["frames"][0]["heading"] - 195.0) < 1e-6
