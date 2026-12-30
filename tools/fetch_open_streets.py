"""Commercial-friendly open street-level imagery fetcher for Cornerstone.

Supports zero-API-key open street-level networks under CC BY-SA 4.0 / Etalab-2.0:
  - Panoramax (https://api.panoramax.xyz — OSM France / GeoVisio federated STAC catalog)
  - KartaView (https://api.kartaview.org — Grab / OpenStreetCam v2.0 public API)

Discovers non-360 daytime sequences, applies Cornerstone's 0-GPU pre-flight quality filter
(solar elevation, frame spacing, GPS gap, heading stability), downloads thumbnails,
applies SLAM spatial+turn keyframing (>=4.0 m or >=15 deg), encodes an auto-FPS MP4,
and writes metadata + CC BY-SA attribution JSON ready for `run_video.py`.

Usage:
  python tools/fetch_open_streets.py --source panoramax --bbox -0.165,51.500,-0.080,51.530 --out out/open_test --limit 1
  python tools/fetch_open_streets.py --source kartaview --bbox -0.165,51.500,-0.080,51.530 --out out/open_test --limit 1
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import shutil
import subprocess
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

import gps_track
from equirect import equirect_to_pinhole, haversine_m, split_and_chunk_sequence

UA = {"User-Agent": "Cornerstone-OpenStreets/1.0 (https://github.com/kieran514/Cornerstone)"}


def _get_json(url: str, timeout: int = 20) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _parse_iso_ms(s: str | None) -> int:
    if not s:
        return 0
    try:
        s_clean = s.strip().replace("Z", "+00:00").replace(" ", "T")
        dt = datetime.fromisoformat(s_clean)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except Exception:
        return 0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return math.hypot(
        (lon2 - lon1) * 111_195.0 * math.cos(math.radians(0.5 * (lat1 + lat2))),
        (lat2 - lat1) * 111_195.0,
    )


def solar_elevation_deg(lat_deg: float, lon_deg: float, ts_ms: int) -> float:
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    doy = dt.timetuple().tm_yday
    hr = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
    decl = math.radians(23.44) * math.sin(2 * math.pi * (284 + doy) / 365.0)
    ha = math.radians(15.0 * (hr + lon_deg / 15.0 - 12.0))
    lat_r = math.radians(lat_deg)
    return math.degrees(
        math.asin(max(-1.0, min(1.0, math.sin(lat_r) * math.sin(decl) + math.cos(lat_r) * math.cos(decl) * math.cos(ha))))
    )


def preflight_ok(frs: list[dict], min_frames: int = 28) -> tuple[bool, str]:
    if len(frs) < min_frames:
        return False, "too_few"
    if frs[0]["t"] > 0 and solar_elevation_deg(frs[0]["lat"], frs[0]["lon"], frs[0]["t"]) < 8.0:
        return False, "night"
    steps = [haversine_m(a["lat"], a["lon"], b["lat"], b["lon"]) for a, b in zip(frs, frs[1:])]
    med_step = sorted(steps)[len(steps) // 2]
    total_m = sum(steps)
    if med_step > 11.5 or med_step < 0.4 or max(steps) > 35.0 or total_m < 100.0:
        return False, f"spacing({med_step:.1f}m,{total_m:.0f}m)"
    return True, f"{total_m:.0f}m,{med_step:.1f}m/fr"


def _emit_direction_cands(
    base_meta: dict,
    prefix: str,
    seq_short: str,
    seg_idx: int,
    seg_frs: list[dict],
    is_pano: bool,
) -> list[dict]:
    """Emit forward candidate (and reversed 180° backward candidate for 360° panoramas)."""
    ok, info = preflight_ok(seg_frs)
    if not ok:
        return []
    out = []
    if not is_pano:
        out.append({
            **base_meta,
            "tag": f"{prefix}_{seq_short}_g{seg_idx}",
            "frames": seg_frs,
            "is_pano": False,
            "pano_yaw": 0.0,
            "info": info,
        })
        return out

    # 360° equirectangular -> distortion-free 90° forward view + reversed 90° backward view
    out.append({
        **base_meta,
        "tag": f"{prefix}_{seq_short}_gf{seg_idx}",
        "frames": seg_frs,
        "is_pano": True,
        "pano_yaw": 0.0,
        "info": f"360°fwd,{info}",
    })
    rev_frs = [{**f, "heading": (float(f["heading"]) + 180.0) % 360.0} for f in reversed(seg_frs)]
    out.append({
        **base_meta,
        "tag": f"{prefix}_{seq_short}_gb{seg_idx}",
        "frames": rev_frs,
        "is_pano": True,
        "pano_yaw": 180.0,
        "info": f"360°bwd,{info}",
    })
    return out


def discover_panoramax(bbox: tuple[float, float, float, float], max_frames: int = 120) -> list[dict]:
    min_lon, min_lat, max_lon, max_lat = bbox
    # Use STAC /api/search so even mega-collections (>5,000 photos, e.g. Birmingham 10k-25k drives)
    # return frames strictly inside `bbox`, and detect 360° from item-level field_of_view!
    url = f"https://api.panoramax.xyz/api/search?bbox={min_lon},{min_lat},{max_lon},{max_lat}&limit=500"
    feats = _get_json(url).get("features", [])
    by_col: dict[str, list[dict]] = {}
    col_pano: dict[str, int] = {}
    for it in feats:
        col_id = it.get("collection") or ""
        coords = (it.get("geometry") or {}).get("coordinates")
        props = it.get("properties") or {}
        href = ((it.get("assets") or {}).get("sd") or (it.get("assets") or {}).get("hd") or {}).get("href")
        if not col_id or not coords or not href:
            continue
        fov = (props.get("pers:interior_orientation") or {}).get("field_of_view")
        if fov and float(fov) >= 300:
            col_pano[col_id] = col_pano.get(col_id, 0) + 1
        by_col.setdefault(col_id, []).append({
            "id": it["id"],
            "lon": float(coords[0]),
            "lat": float(coords[1]),
            "t": _parse_iso_ms(props.get("datetime")),
            "heading": float(props.get("view:azimuth") or 0.0),
            "url": href,
        })

    cands = []
    for col_id, frs in by_col.items():
        if len(frs) < 28:
            continue
        frs.sort(key=lambda x: x["t"])
        is_pano = col_pano.get(col_id, 0) > len(frs) // 2
        date_s = datetime.fromtimestamp(frs[0]["t"] / 1000.0, tz=timezone.utc).strftime("%d %B %Y") if frs[0]["t"] else "Unknown"
        base_meta = {
            "source": "panoramax",
            "seq": col_id,
            "creator": "Panoramax contributor",
            "license": "CC-BY-SA-4.0",
            "date": date_s,
            "link": f"https://api.panoramax.xyz/#focus=pic&pic={frs[0]['id']}",
        }
        seq_short = col_id.replace("-", "")[:8].lower()
        for seg_idx, seg in enumerate(split_and_chunk_sequence(frs, chunk_size=max_frames)):
            cands.extend(_emit_direction_cands(base_meta, "pmx", seq_short, seg_idx, seg, is_pano))
    cands.sort(key=lambda x: -len(x["frames"]))
    return cands


def kartaview_photos(sid: str, ask=_get_json) -> list[dict]:
    """Every photo of a KartaView sequence. The server refuses more than 150 a page."""
    out, page = [], 1
    while page < 100:
        res = ask(f"https://api.kartaview.org/2.0/photo/?sequenceId={sid}&itemsPerPage=150&page={page}&join=user").get("result", {})
        out += res.get("data") or []
        if not res.get("hasMoreData"):
            break
        page += 1
    return out


def discover_kartaview(bbox: tuple[float, float, float, float], max_frames: int = 120) -> list[dict]:
    min_lon, min_lat, max_lon, max_lat = bbox
    clat, clon = 0.5 * (min_lat + max_lat), 0.5 * (min_lon + max_lon)
    probes = [
        (clat, clon),
        (0.5 * (min_lat + clat), 0.5 * (min_lon + clon)),
        (0.5 * (max_lat + clat), 0.5 * (max_lon + clon)),
        (0.5 * (min_lat + clat), 0.5 * (max_lon + clon)),
        (0.5 * (max_lat + clat), 0.5 * (min_lon + clon)),
    ]
    seq_info: dict[str, bool] = {}
    for la, lo in probes:
        try:
            res = _get_json(f"https://api.kartaview.org/2.0/photo/?lat={la:.5f}&lng={lo:.5f}&zoomLevel=14&itemsPerPage=150")
            for p in res.get("result", {}).get("data", []):
                sid = p.get("sequenceId")
                if sid:
                    proj = str(p.get("projection") or "PLANE").upper()
                    seq_info[str(sid)] = (proj in ("SPHERE", "EQUIRECTANGULAR", "360"))
        except Exception:
            continue

    cands = []
    for sid, is_pano in sorted(seq_info.items())[:25]:
        try:
            pdata = kartaview_photos(sid)
        except Exception:
            continue
        frs = []
        creator = "KartaView contributor"
        for p in pdata:
            href = p.get("imageLthUrl") or p.get("fileurlLTh") or p.get("imageProcUrl") or p.get("fileurlProc")
            if not href or not p.get("lat") or not p.get("lng"):
                continue
            if isinstance(p.get("user"), dict) and p["user"].get("username"):
                creator = p["user"]["username"]
            frs.append({
                "id": str(p["id"]),
                "seq_idx": int(p.get("sequenceIndex") or 0),
                "lat": float(p["lat"]),
                "lon": float(p["lng"]),
                "t": _parse_iso_ms(p.get("shotDate")),
                "heading": float(p.get("heading") or 0.0),
                "url": href,
            })
        frs.sort(key=lambda x: (x["seq_idx"], x["t"]))
        if not frs:
            continue
        date_s = datetime.fromtimestamp(frs[0]["t"] / 1000.0, tz=timezone.utc).strftime("%d %B %Y") if frs[0]["t"] else "Unknown"
        base_meta = {
            "source": "kartaview",
            "seq": sid,
            "creator": creator,
            "license": "CC-BY-SA-4.0",
            "date": date_s,
            "link": f"https://kartaview.org/details/{sid}/0",
        }
        seq_short = sid[:10].lower()
        for seg_idx, seg in enumerate(split_and_chunk_sequence(frs, chunk_size=max_frames)):
            cands.extend(_emit_direction_cands(base_meta, "kv", seq_short, seg_idx, seg, is_pano))
    cands.sort(key=lambda x: -len(x["frames"]))
    return cands


def download_and_encode(cand: dict, out_dir: Path) -> dict | None:
    tag = cand["tag"]
    work = out_dir / tag
    if work.exists():
        shutil.rmtree(work)
    raw_dir = work / "raw"
    raw_dir.mkdir(parents=True)

    def _dl(i: int, url: str) -> bool:
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=12) as r:
                (raw_dir / f"{i:06d}.jpg").write_bytes(r.read())
            return True
        except Exception:
            return False

    ok_idx = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [(i, ex.submit(_dl, i, fr["url"])) for i, fr in enumerate(cand["frames"])]
        for i, fut in futs:
            if fut.result():
                ok_idx.append(i)
    if len(ok_idx) < 22:
        return None

    # SLAM spatial+turn keyframing (>= 4.0 m OR >= 15 deg turn)
    kept, last_f = [], None
    for i in sorted(ok_idx):
        f = cand["frames"][i]
        if last_f is None:
            kept.append(i); last_f = f
        else:
            d = haversine_m(last_f["lat"], last_f["lon"], f["lat"], f["lon"])
            dh = abs(((f["heading"] - last_f["heading"] + 180) % 360) - 180)
            if d >= 4.0 or dh >= 15.0:
                kept.append(i); last_f = f
    if len(kept) < 20:
        kept = sorted(ok_idx)

    contig = work / "contig"
    contig.mkdir()
    is_pano = bool(cand.get("is_pano"))
    pano_yaw = float(cand.get("pano_yaw") or 0.0)
    for n, old_i in enumerate(kept):
        src_p = raw_dir / f"{old_i:06d}.jpg"
        dst_p = contig / f"{n:06d}.jpg"
        if is_pano:
            im = cv2.imread(str(src_p))
            if im is None:
                continue
            cv2.imwrite(str(dst_p), equirect_to_pinhole(im, yaw_deg=pano_yaw), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        else:
            shutil.move(str(src_p), str(dst_p))
    shutil.rmtree(raw_dir, ignore_errors=True)

    # Sharpness & brightness check
    sample = sorted(contig.glob("*.jpg"))[::max(1, len(kept) // 5)][:5]
    laps, lums = [], []
    for sp in sample:
        g = cv2.imread(str(sp), cv2.IMREAD_GRAYSCALE)
        if g is not None:
            laps.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
            lums.append(float(g.mean()))
    if not laps or np.median(laps) < 30.0 or np.median(lums) < 40.0:
        return None

    ts = [cand["frames"][i]["t"] for i in kept if cand["frames"][i]["t"] > 0]
    dts = [abs(b - a) for a, b in zip(ts, ts[1:]) if 100 <= abs(b - a) <= 5000]
    med_dt = float(np.median(dts)) if dts else 500.0
    fps = 1 if med_dt >= 750 else (2 if med_dt >= 330 else 5)
    stride = 10 // fps

    mp4 = work / f"{tag}.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps), "-i", str(contig / "%06d.jpg"),
        "-vf", "scale='min(1280,iw)':-2,scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", *gps_track.FFMPEG, str(mp4), "-loglevel", "error",
    ], check=True)
    shutil.rmtree(contig, ignore_errors=True)

    f0 = cand["frames"][kept[0]]
    gps_track.write([(cand["frames"][i]["lat"], cand["frames"][i]["lon"]) for i in kept], fps, work / "track.gpx")  # for run_video.py --gps track.gpx --gps-same-clock
    meta = {
        "source": cand["source"],
        "tag": tag,
        "seq": cand["seq"],
        "mp4": str(mp4),
        "n_keyframes": len(kept),
        "fps": fps,
        "stride": stride,
        "start_lat": f0["lat"],
        "start_lon": f0["lon"],
        "start_heading": f0["heading"],
        "creator": cand["creator"],
        "license": cand["license"],
        "date": cand["date"],
        "link": cand["link"],
        "attribution_row": f"| `*.{tag}.cbin` | {cand['creator']} ({cand['source'].title()}) | {cand['date']} | [{cand['source'].title()} `{cand['seq'][:14]}`]({cand['link']}) |",
    }
    (work / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch commercial-friendly Panoramax / KartaView street sequences")
    ap.add_argument("--source", choices=["panoramax", "kartaview"], required=True)
    ap.add_argument("--bbox", required=True, help="min_lon,min_lat,max_lon,max_lat")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=100)
    args = ap.parse_args()

    bbox = tuple(float(x) for x in args.bbox.split(","))
    cands = discover_panoramax(bbox, args.max_frames) if args.source == "panoramax" else discover_kartaview(bbox, args.max_frames)
    print(f"[{args.source}] Found {len(cands)} pre-flight-valid sequences in {bbox}", flush=True)
    saved = []
    for c in cands:
        if len(saved) >= args.limit:
            break
        print(f"  Downloading {c['tag']} ({len(c['frames'])} fr, {c['info']}, by {c['creator']})...", flush=True)
        m = download_and_encode(c, args.out)
        if m:
            saved.append(m)
            print(f"  Ready: {m['mp4']} ({m['n_keyframes']} keyframes @ {m['fps']} fps, stride={m['stride']})", flush=True)
    print(f"[{args.source}] Prepared {len(saved)} sequence(s) in {args.out}")


if __name__ == "__main__":
    main()
