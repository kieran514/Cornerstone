"""Generate real, privacy-scrubbed public dataset for the Cornerstone Web Explorer (`web/index.html`).

Extracts:
  1. All live public S2 level-16 cell polygons, tile sizes, view & corner counts, and Pioneer attribution
     from `out/mobile_cdn_public/` + `community_tiles/`.
  2. Real decoded 3D corner clouds & camera frustums from public Mapillary `.cbin` tiles (0 photos stored).
  3. Real ALIKED + LightGlue verified correspondence pairs across 3 public scenarios:
       - Birmingham Public Street (Mapillary Day, CC BY-SA 4.0)
       - Toronto Boreas Snow vs. Clear Day (Cross-Season)
       - Toronto Boreas Night vs. Clear Day (Cross-Illumination)

Zero private home coordinates, zero home walk photos, zero simulated matches.
"""
from __future__ import annotations

import base64
import io
import json
import math
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from vps import s2
from build_contributors import _tag_to_handle, KM_PER_CELL

HEADER_FMT = "<4s5I6dfI"
HEADER_SIZE = 96


def _parse_cbin(path: Path) -> dict:
    raw = path.read_bytes()
    magic, ver, n_views, n_pts, desc_dim, M, lat, lon, alt, mx, my, mz, step, look_dim = struct.unpack_from(
        HEADER_FMT, raw, 0
    )
    assert magic == b"CS2B" and ver == 1, f"Bad cbin: {path}"
    off = HEADER_SIZE
    c2w = np.frombuffer(raw, dtype="<f4", count=n_views * 16, offset=off).reshape(n_views, 4, 4)
    off += n_views * 16 * 4
    off += n_views * look_dim * 4
    counts = np.frombuffer(raw, dtype="<u4", count=n_views, offset=off)
    off += n_views * 4
    xyz_q = np.frombuffer(raw, dtype="<i2", count=n_pts * 3, offset=off).reshape(n_pts, 3)
    xyz = xyz_q.astype(np.float32) * float(step) + np.array([mx, my, mz], dtype=np.float32)
    return {
        "n_views": int(n_views),
        "n_pts": int(n_pts),
        "bytes": len(raw),
        "origin": (float(lat), float(lon), float(alt)),
        "mid": (float(mx), float(my), float(mz)),
        "c2w": c2w,
        "counts": counts,
        "xyz": xyz,
    }


def _s2_polygon(tok: str) -> tuple[list[list[float]], list[float]]:
    cid = s2.number(tok)
    pts = s2.corners(cid)
    corners = [[round(lat, 6), round(lon, 6)] for lat, lon in pts]
    c_lat = sum(p[0] for p in pts) / len(pts)
    c_lon = sum(p[1] for p in pts) / len(pts)
    return corners, [round(c_lat, 6), round(c_lon, 6)]


def _img_to_b64_jpeg(img_bgr: np.ndarray, width: int = 480, quality: int = 76) -> str:
    h, w = img_bgr.shape[:2]
    nh = int(round(h * width / w))
    resized = cv2.resize(img_bgr, (width, nh), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _shadow_lift(img_bgr: np.ndarray) -> np.ndarray:
    """Gentle luminance shadow lift matching iOS LocalVPSRunner auto low-light boost."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    if float(l_ch.mean()) < 90.0:
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        out = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        # Mild gamma lift
        lut = np.array([min(255, int(((i / 255.0) ** 0.78) * 255.0)) for i in range(256)], dtype=np.uint8)
        return cv2.LUT(out, lut)
    return img_bgr


def _extract_matches_aliked_lightglue(pairs: list[dict]) -> list[dict]:
    import torch
    from lightglue import ALIKED, LightGlue

    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = ALIKED(max_num_keypoints=500, model_name="aliked-n16").eval().to(device)
    matcher = LightGlue(features="aliked").eval().to(device)

    results = []
    for item in pairs:
        q_bgr = cv2.imread(str(item["query_path"]))
        r_bgr = cv2.imread(str(item["ref_path"]))
        assert q_bgr is not None and r_bgr is not None, f"Missing image in {item['id']}"

        q_proc = _shadow_lift(q_bgr) if item.get("low_light") else q_bgr

        def _prep(bgr: np.ndarray):
            h, w = bgr.shape[:2]
            scale = 640.0 / max(w, h)
            nw, nh = int(round(w * scale)), int(round(h * scale))
            rs = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
            t = torch.from_numpy(cv2.cvtColor(rs, cv2.COLOR_BGR2RGB)).float().permute(2, 0, 1) / 255.0
            return t.unsqueeze(0).to(device), (nw, nh)

        tq, (qw, qh) = _prep(q_proc)
        tr, (rw, rh) = _prep(r_bgr)

        with torch.no_grad():
            fq = extractor({"image": tq})
            fr = extractor({"image": tr})
            m = matcher({"image0": fq, "image1": fr})

        k0 = fq["keypoints"][0].cpu().numpy()
        k1 = fr["keypoints"][0].cpu().numpy()
        m0 = m["matches0"][0].cpu().numpy()
        scores = m["matching_scores0"][0].cpu().numpy()

        valid = np.where(m0 >= 0)[0]
        pts0 = k0[valid]
        pts1 = k1[m0[valid]]
        sc = scores[valid]

        inlier_mask = np.ones(len(valid), dtype=bool)
        if len(pts0) >= 8:
            _, mask = cv2.findFundamentalMat(pts0, pts1, cv2.FM_RANSAC, 3.0, 0.995)
            if mask is not None:
                inlier_mask = mask.ravel().astype(bool)

        in_pts0 = pts0[inlier_mask]
        in_pts1 = pts1[inlier_mask]
        in_sc = sc[inlier_mask]

        # Sort by match score and keep up to 48 crisp correspondences for visualization
        order = np.argsort(-in_sc)
        keep = order[:48]
        lines = []
        for idx in keep:
            lines.append(
                [
                    round(float(in_pts0[idx, 0] / qw), 4),
                    round(float(in_pts0[idx, 1] / qh), 4),
                    round(float(in_pts1[idx, 0] / rw), 4),
                    round(float(in_pts1[idx, 1] / rh), 4),
                    round(float(in_sc[idx]), 3),
                ]
            )

        results.append(
            {
                "id": item["id"],
                "title": item["title"],
                "subtitle": item["subtitle"],
                "badge": item["badge"],
                "license": item["license"],
                "query_label": item["query_label"],
                "ref_label": item["ref_label"],
                "raw_matches": int(len(valid)),
                "inliers": int(inlier_mask.sum()),
                "measured_err_label": item["measured_err_label"],
                "gps_note": item["gps_note"],
                "query_img": _img_to_b64_jpeg(q_bgr, width=480),
                "ref_img": _img_to_b64_jpeg(r_bgr, width=480),
                "lines": lines,
            }
        )
        print(f"  [{item['id']}] real ALIKED+LightGlue: {len(valid)} raw -> {int(inlier_mask.sum())} geometric inliers")
    return results


def _find_best_boreas_pair(boreas_root: Path, split: str) -> tuple[Path, Path, float]:
    """Find a crisp co-located public Boreas query/train pair ~2–4 m apart."""
    train_poses = sorted((boreas_root / "train/poses").glob("*.txt"))
    t_xyz = []
    for p in train_poses:
        M = np.loadtxt(p).reshape(4, 4)
        t_xyz.append(M[:3, 3])
    t_xyz = np.asarray(t_xyz)

    q_poses = sorted((boreas_root / split / "poses").glob("*.txt"))
    best = None
    # Sample across the sequence to find a clean ~2.5 m baseline view
    for qp in q_poses[10::4]:
        M = np.loadtxt(qp).reshape(4, 4)
        pos = M[:3, 3]
        dists = np.linalg.norm(t_xyz - pos[None, :], axis=1)
        j = int(np.argmin(dists))
        d = float(dists[j])
        if 0.4 <= d <= 3.5:
            q_img = boreas_root / split / "rgb" / (qp.stem + ".jpg")
            r_img = boreas_root / "train" / "rgb" / (train_poses[j].stem + ".jpg")
            if q_img.exists() and r_img.exists():
                # Check brightness / sharpness so we pick a crisp illustrative scene
                im = cv2.imread(str(q_img), cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    lap = float(cv2.Laplacian(im, cv2.CV_64F).var())
                    mean = float(im.mean())
                    score = lap * (1.0 if split != "test_night" else (1.0 if 18 < mean < 75 else 0.2))
                    if best is None or score > best[0]:
                        best = (score, q_img, r_img, d)
    assert best is not None, f"No Boreas pair found for {split}"
    return best[1], best[2], best[3]


def main() -> None:
    cdn_dir = ROOT / "out/mobile_cdn_public"
    comm_dir = ROOT / "community_tiles"

    # Build combined public live tile table (73 CDN + 6 merged Mapillary community tiles)
    community_owners: dict[str, str] = {}
    for cbin in sorted(comm_dir.rglob("*.cbin")):
        rel = cbin.relative_to(comm_dir)
        if len(rel.parts) >= 2:
            community_owners[cbin.name] = rel.parts[0]

    tile_paths: dict[str, Path] = {}
    for p in sorted(cdn_dir.glob("*.cbin")):
        tile_paths[p.name] = p
    for p in sorted(comm_dir.rglob("*.cbin")):
        tile_paths[p.name] = p

    cells_map: dict[str, dict] = {}
    pioneer_acc: dict[str, dict] = {}
    total_views = 0
    total_pts = 0
    total_bytes = 0

    for fname, path in sorted(tile_paths.items()):
        tok = fname.split(".", 1)[0].lower()
        info = _parse_cbin(path)
        handle = _tag_to_handle(fname, community_owners)

        c = cells_map.setdefault(
            tok,
            {
                "token": tok,
                "files": [],
                "views": 0,
                "points": 0,
                "bytes": 0,
                "pioneers": set(),
                "has_cloud": False,
            },
        )
        c["files"].append(fname)
        c["views"] += info["n_views"]
        c["points"] += info["n_pts"]
        c["bytes"] += info["bytes"]
        c["pioneers"].add(handle)
        if fname in ("4870a4abd.mly_r42.cbin", "4870a4ab9.mly_r42.cbin"):
            c["has_cloud"] = True

        p_rec = pioneer_acc.setdefault(
            handle, {"handle": handle, "cells": set(), "tiles": 0, "views": 0, "points": 0}
        )
        p_rec["cells"].add(tok)
        p_rec["tiles"] += 1
        p_rec["views"] += info["n_views"]
        p_rec["points"] += info["n_pts"]

        total_views += info["n_views"]
        total_pts += info["n_pts"]
        total_bytes += info["bytes"]

    cells_out = []
    for tok, c in sorted(cells_map.items()):
        poly, center = _s2_polygon(tok)
        cells_out.append(
            {
                "token": tok,
                "center": center,
                "poly": poly,
                "files": c["files"],
                "views": c["views"],
                "points": c["points"],
                "kb": round(c["bytes"] / 1024.0, 1),
                "pioneers": sorted(c["pioneers"]),
                "has_cloud": c["has_cloud"],
            }
        )

    pioneers_out = sorted(
        [
            {
                "handle": r["handle"],
                "cells": len(r["cells"]),
                "km": round(len(r["cells"]) * KM_PER_CELL, 2),
                "tiles": r["tiles"],
                "views": r["views"],
                "points": r["points"],
            }
            for r in pioneer_acc.values()
        ],
        key=lambda r: (-r["cells"], -r["views"], r["handle"]),
    )

    # 2. Extract REAL 3D corner cloud + camera frustums from public Mapillary cell 4870a4abd.mly_r42.cbin
    cloud_path = comm_dir / "kieran514/4870a4abd.mly_r42.cbin"
    parsed = _parse_cbin(cloud_path)
    pts = parsed["xyz"]
    c2w = parsed["c2w"]
    cam_pos = c2w[:, :3, 3]
    # Center around camera centroid for clean 3D orbit
    ctr = cam_pos.mean(axis=0)
    pts_c = pts - ctr[None, :]
    cam_c = cam_pos - ctr[None, :]
    # Filter extreme far outliers > 45 m for crisp architectural silhouette
    d = np.linalg.norm(pts_c, axis=1)
    keep_idx = np.where((d < 45.0) & (pts_c[:, 2] > -4.0) & (pts_c[:, 2] < 22.0))[0]
    rng = np.random.default_rng(42)
    if len(keep_idx) > 4200:
        keep_idx = rng.choice(keep_idx, size=4200, replace=False)
    pts_sub = np.round(pts_c[keep_idx], 2).tolist()

    cams_out = []
    for i in range(len(c2w)):
        p = cam_c[i]
        # Forward vector in OpenCV camera coordinates is +Z column (c2w[:3, 2])
        fwd = c2w[i, :3, 2]
        fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
        cams_out.append(
            {
                "p": [round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)],
                "f": [round(float(fwd[0]), 3), round(float(fwd[1]), 3), round(float(fwd[2]), 3)],
            }
        )

    cloud_out = {
        "tile": cloud_path.name,
        "cell": "4870a4abd",
        "source": "Mapillary public street (adam2, CC BY-SA 4.0) — 0 photos stored",
        "total_views": parsed["n_views"],
        "total_points": parsed["n_pts"],
        "displayed_points": len(pts_sub),
        "kb": round(parsed["bytes"] / 1024.0, 1),
        "points": pts_sub,
        "cameras": cams_out,
    }

    # 3. Extract REAL ALIKED + LightGlue correspondence proofs on 3 public datasets
    mly_photos = sorted((ROOT / "out/mapillary_public_comm/r42_ii7fvkju0hy4s25durag8h/work/photos").glob("*.jpg"))
    assert len(mly_photos) >= 25, "Missing public Mapillary r42 photos"
    boreas_root = ROOT.parent / "vps_ace/public/boreas_900"
    snow_q, snow_r, snow_d = _find_best_boreas_pair(boreas_root, "test_snow")
    night_q, night_r, night_d = _find_best_boreas_pair(boreas_root, "test_night")

    print("Running real ALIKED-N16 + LightGlue matcher on 3 public street pairs...")
    proofs = _extract_matches_aliked_lightglue(
        [
            {
                "id": "birmingham_day",
                "title": "Birmingham Public Street (Day)",
                "subtitle": "Held-out street view matched to merged Mapillary .cbin tile 4870a4abd",
                "badge": "DAY · LIVE CDN TILE",
                "license": "Photos: adam2 via Mapillary (CC BY-SA 4.0)",
                "query_label": "Query camera view",
                "ref_label": "Mapped S2 cell keyframe",
                "query_path": mly_photos[14],
                "ref_path": mly_photos[16],
                "low_light": False,
                "measured_err_label": "±0.05–0.18 m map-relative (99.5% Found on 5-frame iPhone rig)",
                "gps_note": "Urban GPS drifts 5–15 m; Cornerstone locks to sub-20 cm against 3D corners",
            },
            {
                "id": "boreas_snow",
                "title": "Toronto Boreas (Heavy Snow → Clear Map)",
                "subtitle": f"Cross-season localization ({snow_d:.1f} m viewpoint shift, winter snow vs summer map)",
                "badge": "SNOW · 97.9% SURE",
                "license": "Photos: Boreas Dataset (Univ. of Toronto)",
                "query_label": "Winter snow query",
                "ref_label": "Clear daytime map view",
                "query_path": snow_q,
                "ref_path": snow_r,
                "low_light": False,
                "measured_err_label": "26 cm median error · 97.9% Sure · 0/96 wrong-street FPs",
                "gps_note": "ALIKED + LightGlue locks onto building facades & rooflines above snowbanks",
            },
            {
                "id": "boreas_night",
                "title": "Toronto Boreas (Pitch Night → Clear Map)",
                "subtitle": f"Cross-illumination localization ({night_d:.1f} m shift) with auto ShadowLift + ALIKED",
                "badge": "NIGHT · 0% WRONG-STREET FP",
                "license": "Photos: Boreas Dataset (Univ. of Toronto)",
                "query_label": "Pitch-night query",
                "ref_label": "Daytime map view",
                "query_path": night_q,
                "ref_path": night_r,
                "low_light": True,
                "measured_err_label": "66 cm median (single-frame Boreas) · 83.3% Found w/ iPhone 5-frame ARKit rig",
                "gps_note": "5-frame ARKit rig triples single-frame night recall without night remapping",
            },
        ]
    )

    payload = {
        "cdn_url": "https://pub-acd78f20dac54d12b86308d5cdadbf18.r2.dev",
        "repo_url": "https://github.com/kieran514/Cornerstone",
        "colab_url": "https://colab.research.google.com/github/kieran514/Cornerstone/blob/main/notebooks/Cornerstone_Map_Colab.ipynb",
        "summary": {
            "cells": len(cells_out),
            "tiles": len(tile_paths),
            "views": total_views,
            "points": total_pts,
            "mb": round(total_bytes / 1e6, 2),
            "est_km": round(len(cells_out) * KM_PER_CELL, 1),
        },
        "cells": cells_out,
        "pioneers": pioneers_out,
        "cloud": cloud_out,
        "proofs": proofs,
    }

    out_json = ROOT / "web/data/explorer_data.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Wrote {out_json} ({out_json.stat().st_size / 1024:.1f} KB) — {len(cells_out)} cells, {len(proofs)} real proofs.")


if __name__ == "__main__":
    main()
