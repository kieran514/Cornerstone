"""Full 897-photo real-revisit evaluation of Cornerstone-VPS on a live outdoor walk.

Evaluates:
1. Root-cause diagnosis of frames #01..#25 (dashcam-only start zone): DINOv2 retrieval vs LightGlue matching.
2. Offline replay of all 897 live portrait photos across 4 maps:
   - out/birmingham_all/vps_s2_comm    (unified walk + 6 dashcams, commercial ALIKED-500 PQ-32, aspect+2pt)
   - out/birmingham_mended/vps_s2_comm (walk-only commercial ALIKED-500 PQ-32, aspect+2pt)
   - out/birmingham_mended/vps_s2_res  (walk-only upgraded research SuperPoint-256 PQ-32, aspect+2pt)
   - out/birmingham_mended/vps_s2      (walk-only legacy research SuperPoint-256 PQ-32, legacy DINOv2 + AP3P)
3. Route attribution (walk vs dashcam d02..d19) on unified map to quantify walk-vs-dashcam seam offsets.
4. End-to-end Fusion.swift replay (compiled Swift binary) on each map + foliage-ablated seasonal stress test.
5. JPEG compression ablation (960x1280 Q85 vs 800px Q70 vs 640px Q65) on 100 strided frames for mobile data savings.
"""
import json, math, os, subprocess, sys, tempfile, time
from pathlib import Path
import cv2, numpy as np, torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
from vps.tiles import Tiles, SURE
from vps.build_map import enu_projection_scales
from vps import s2

WALK_DIR = (Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "phone/app-2026-12-27-15-36-40")
SWIFTC = os.environ.get("SWIFTC") or os.path.join(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2])), "iosbuild/swift/usr/bin/swiftc")
FUSION_SWIFT = ROOT / "ios/Sources/CornerstoneLive/Fusion.swift"
OUT_JSON = ROOT / "experiments/selfteach/logs/real_walk_897_results.json"


def compile_fusion_runner(bin_path: Path):
    driver = r'''
import Foundation

struct Event: Decodable {
    let t: Double
    let vio: [Double]
    let gps: [Double]
    let vps: [Double]?  // [lat, lon, h, yaw, corners]
}

struct OutRow: Encodable {
    let source: String
    let lat: Double?
    let lon: Double?
    let err: Double
    let agreeing: Int
    let sinceFix: Double
}

let data = FileHandle.standardInput.readDataToEndOfFile()
let events = try JSONDecoder().decode([Event].self, from: data)
let f = Fusion()
var out: [OutRow] = []
for ev in events {
    let v = Vio(a: ev.vio[0], b: ev.vio[1], up: ev.vio[2], yaw: ev.vio[3])
    f.moved(v, t: ev.t)
    if ev.gps[2] > 0 && ev.gps[2] < 100 {
        f.sawGPS(lat: ev.gps[0], lon: ev.gps[1], accuracy: ev.gps[2], at: v)
    }
    if let vp = ev.vps {
        f.sawVPS(lat: vp[0], lon: vp[1], up: vp[2], yaw: vp[3], corners: Int(vp[4]), at: v)
    }
    if let a = f.now(), let o = f.origin {
        let w = o.world(a.p)
        out.append(OutRow(source: a.source.rawValue, lat: w.lat, lon: w.lon, err: a.error, agreeing: f.agreeing, sinceFix: a.sinceFix.isFinite ? a.sinceFix : -1.0))
    } else {
        out.append(OutRow(source: "Waiting for GPS", lat: nil, lon: nil, err: 999.0, agreeing: 0, sinceFix: -1.0))
    }
}
let enc = try JSONEncoder().encode(out)
FileHandle.standardOutput.write(enc)
'''
    td = Path(tempfile.mkdtemp(prefix="fusion_build_"))
    driver_path = td / "main.swift"
    driver_path.write_text(driver)
    try:
        res = subprocess.run(
            [SWIFTC, "-O", str(FUSION_SWIFT), str(driver_path), "-o", str(bin_path), "-module-cache-path", str(td / "cache")],
            capture_output=True, text=True
        )
        if res.returncode != 0:
            raise RuntimeError(f"swiftc failed:\n{res.stderr}\n{res.stdout}")
    finally:
        import shutil
        shutil.rmtree(td, ignore_errors=True)


def run_fusion(bin_path: Path, rows, vps_answers, sure_min=SURE):
    events = []
    for r, ans in zip(rows, vps_answers):
        m = json.loads(r["meta"])
        vp = None
        if ans is not None and ans["corners"] >= sure_min and ans["lat"] is not None:
            vp = [ans["lat"], ans["lon"], ans["height"], ans["yaw"], float(ans["corners"])]
        events.append({"t": r["time"], "vio": m["vio"], "gps": m["gps"][:3], "vps": vp})
    proc = subprocess.run(
        [str(bin_path)], input=json.dumps(events), text=True, capture_output=True, check=True
    )
    fused = json.loads(proc.stdout)
    # Compute trajectory quality metrics
    lat0 = json.loads(rows[0]["meta"])["gps"][0]
    kx, ky = enu_projection_scales(lat0)
    lon0 = json.loads(rows[0]["meta"])["gps"][1]
    n = len(fused)
    locked = [i for i, f in enumerate(fused) if f["source"] == "VPS and VIO"]
    first_lock = locked[0] + 1 if locked else None
    first_lock_s = (rows[locked[0]]["time"] - rows[0]["time"]) if locked else None
    # Step smoothness: |fused_step| vs |vio_step| while locked
    step_diffs = []
    raw_vs_fused = []
    raw_vs_fused_50 = []
    jumps_2m = 0
    for i in range(1, n):
        if fused[i]["source"] == "VPS and VIO" and fused[i - 1]["source"] == "VPS and VIO":
            m0 = json.loads(rows[i - 1]["meta"])["vio"]
            m1 = json.loads(rows[i]["meta"])["vio"]
            dvio = math.hypot(m1[0] - m0[0], m1[1] - m0[1])
            de = (fused[i]["lon"] - fused[i - 1]["lon"]) * kx
            dn = (fused[i]["lat"] - fused[i - 1]["lat"]) * ky
            dfus = math.hypot(de, dn)
            sd = abs(dfus - dvio)
            step_diffs.append(sd)
            if sd > 2.0:
                jumps_2m += 1
    for i, (f, ans) in enumerate(zip(fused, vps_answers)):
        if f["source"] == "VPS and VIO" and ans is not None and ans["corners"] >= sure_min and ans["lat"] is not None:
            err = math.hypot((ans["lon"] - f["lon"]) * kx, (ans["lat"] - f["lat"]) * ky)
            raw_vs_fused.append(err)
            if ans["corners"] >= 50:
                raw_vs_fused_50.append(err)
    return {
        "locked_n": len(locked),
        "locked_pct": round(100.0 * len(locked) / n, 1),
        "first_lock_frame": first_lock,
        "first_lock_s": round(first_lock_s, 1) if first_lock_s is not None else None,
        "step_diff_med_cm": round(100.0 * float(np.median(step_diffs)), 1) if step_diffs else None,
        "step_diff_p90_cm": round(100.0 * float(np.percentile(step_diffs, 90)), 1) if step_diffs else None,
        "step_jumps_gt2m": jumps_2m,
        "raw_vs_fused_med_cm": round(100.0 * float(np.median(raw_vs_fused)), 1) if raw_vs_fused else None,
        "raw_vs_fused_p90_cm": round(100.0 * float(np.percentile(raw_vs_fused, 90)), 1) if raw_vs_fused else None,
        "raw_vs_fused_50_med_cm": round(100.0 * float(np.median(raw_vs_fused_50)), 1) if raw_vs_fused_50 else None,
        "raw_gt2m_n": int(sum(1 for e in raw_vs_fused if e > 2.0)),
    }


def diagnose_start_frames(rows, tiles_comm):
    print("\n=== PART 1: DIAGNOSING FRAMES #01..#25 (DASHCAM-ONLY START ZONE) ===", flush=True)
    # Build per-area view->route tag mapping when loading area
    diag = []
    for i in range(25):
        r = rows[i]
        m = json.loads(r["meta"])
        glat, glon, gacc = m["gps"][0], m["gps"][1], max(5.0, float(m["gps"][2]))
        err = min(max(40.0, 2.5 * gacc), 120.0)
        fov = float(r["fov"])
        up = m.get("up")
        g_cam = np.asarray(up, float) if up is not None else None
        im = cv2.imread(str(WALK_DIR / f"{r['photo']:05d}.jpg"))
        h, w = im.shape[:2]
        f_px = w / 2.0 / math.tan(math.radians(fov / 2.0))
        K = np.array([[f_px, 0, w / 2.0], [0, f_px, h / 2.0], [0, 0, 1.0]])

        area = tiles_comm.area(glat, glon, err)
        # Reconstruct route tag per view in area by reading the same glob order as Tiles.area
        toks = tuple(t for t in map(s2.token, s2.around(glat, glon, err, tiles_comm.I["level"])) if t in tiles_comm.have)
        files = [fp for t in toks for fp in sorted(tiles_comm.dir.glob(f"{t}*.npz"))]
        v_tags = []
        v_yaws = []
        for fp in files:
            parts = fp.name.split(".")
            tag = parts[1] if len(parts) >= 3 else "main"
            z = np.load(fp)
            c2w = z["c2w"]
            for j in range(len(c2w)):
                v_tags.append(tag)
                fwd = c2w[j, :3, 2]
                v_yaws.append(math.degrees(math.atan2(float(fwd[0]), float(fwd[1]))) % 360.0)

        # DINOv2 cosine scores across all views in area
        look_q = tiles_comm.eyes.look(im)
        scores = (area.L @ look_q).cpu().numpy()
        top9 = np.argsort(-scores)[:9]
        top20 = np.argsort(-scores)[:20]

        # How many of top9 / top20 are within 30 deg of phone yaw (~95 deg)?
        top9_tags = [v_tags[j] for j in top9]
        top9_al = sum(1 for j in top9 if abs(((v_yaws[j] - 95.0 + 180) % 360) - 180) < 40)
        top20_al = sum(1 for j in top20 if abs(((v_yaws[j] - 95.0 + 180) % 360) - 180) < 40)
        # Rank of the BEST aligned d19 view within 30m of GPS!
        kx, ky = enu_projection_scales(area.origin[0])
        q_xy = np.array([(glon - area.origin[1]) * kx, (glat - area.origin[0]) * ky])
        c_xy = area.C[:, :2, 3]
        dists = np.linalg.norm(c_xy - q_xy, axis=1)
        al_mask = np.array([
            (dists[j] < 35.0) and (abs(((v_yaws[j] - 95.0 + 180) % 360) - 180) < 35)
            for j in range(len(v_tags))
        ])
        order = np.argsort(-scores)
        rank_of = np.empty(len(order), int)
        rank_of[order] = np.arange(len(order))
        al_idx = np.flatnonzero(al_mask)
        best_al_rank = int(np.min(rank_of[al_idx])) if len(al_idx) else -1
        best_al_score = float(np.max(scores[al_idx])) if len(al_idx) else -1.0
        top1_score = float(scores[top9[0]])

        # Test matching: (a) standard top9, (b) top20 (sturdy-like), (c) oracle closest aligned views!
        g = tiles_comm.eyes.points(im)
        T9, n9, p9 = area.locate(im, K, g=g, g_cam=g_cam)
        # Oracle: force the 9 closest aligned views within 35m!
        if len(al_idx):
            or_J = [int(j) for j in al_idx[np.argsort(dists[al_idx])[:9]]]
            Tor, nor = area.nine(g, or_J, K, g_cam=g_cam)
        else:
            nor = 0
        # Top-20 matching
        T20, n20 = area.nine(g, [int(j) for j in top20], K, g_cam=g_cam)

        print(f"  #{i+1:02d}: top1_sim={top1_score:.3f} bestAl_sim={best_al_score:.3f}(rank={best_al_rank:3d}/{len(scores)}) "
              f"top9_al={top9_al}/9 top20_al={top20_al}/20 | top9_c={n9:2d} top20_c={n20:2d} oracle_c={nor:2d} | tags[:5]={top9_tags[:5]}", flush=True)
        diag.append({
            "photo": r["photo"], "top1_sim": round(top1_score, 3), "best_al_sim": round(best_al_score, 3),
            "best_al_rank": best_al_rank, "n_views": len(scores), "top9_al": top9_al, "top20_al": top20_al,
            "top9_c": int(n9), "top20_c": int(n20), "oracle_c": int(nor),
        })
    return diag


def replay_map(name, map_dir, rows, use_up=True, track_routes=False):
    print(f"\n=== REPLAYING 897 PHOTOS ON {name} ({map_dir.name}, use_up={use_up}) ===", flush=True)
    t_load = time.time()
    tiles = Tiles(map_dir, sturdy=False, max_areas=12)
    print(f"  Loaded Tiles ({tiles.extractor}, aspect_look={tiles.aspect_look}) in {time.time()-t_load:.1f}s", flush=True)

    # Pre-cache route tags per S2 cell token if requested
    area_route_cache = {}
    def get_view_tags(glat, glon, err):
        toks = tuple(t for t in map(s2.token, s2.around(glat, glon, err, tiles.I["level"])) if t in tiles.have)
        if toks in area_route_cache:
            return area_route_cache[toks]
        files = [fp for t in toks for fp in sorted(tiles.dir.glob(f"{t}*.npz"))]
        tags = []
        for fp in files:
            parts = fp.name.split(".")
            tag = parts[1] if len(parts) >= 3 else "main"
            n_views = len(np.load(fp)["c2w"])
            tags.extend([tag] * n_views)
        area_route_cache[toks] = tags
        return tags

    answers = []
    latencies = []
    route_wins = {}
    t_start = time.time()
    for idx_i, r in enumerate(rows):
        m = json.loads(r["meta"])
        glat, glon, gacc = float(m["gps"][0]), float(m["gps"][1]), max(5.0, float(m["gps"][2]))
        err = min(max(40.0, 2.5 * gacc), 120.0)
        fov = float(r["fov"])
        g_cam = np.asarray(m["up"], float) if (use_up and m.get("up") is not None) else None
        im = cv2.imread(str(WALK_DIR / f"{r['photo']:05d}.jpg"))

        ts = time.perf_counter()
        place, T, n, passes = tiles.locate(im, glat, glon, fov, error=err, g_cam=g_cam)
        ms = (time.perf_counter() - ts) * 1000.0
        latencies.append(ms)

        win_tag = None
        if place is not None and T is not None:
            yaw = float(math.degrees(math.atan2(T[0, 2], T[1, 2])) % 360.0)
            if track_routes:
                area = tiles.area(glat, glon, err)
                tags = get_view_tags(glat, glon, err)
                # Find nearest view in area to solved T
                d_v = np.linalg.norm(area.C[:, :3, 3] - (T[:3, 3] - area.mid), axis=1)
                win_tag = tags[int(np.argmin(d_v))]
                if n >= SURE:
                    route_wins[win_tag] = route_wins.get(win_tag, 0) + 1
            answers.append({
                "found": True, "corners": int(n), "passes": int(passes), "ms": round(ms, 1),
                "lat": float(place[0]), "lon": float(place[1]), "height": float(place[2]),
                "yaw": yaw, "tag": win_tag,
            })
        else:
            answers.append({
                "found": False, "corners": 0, "passes": int(passes), "ms": round(ms, 1),
                "lat": None, "lon": None, "height": None, "yaw": None, "tag": None,
            })
        if (idx_i + 1) % 200 == 0 or idx_i == len(rows) - 1:
            f_so = sum(1 for a in answers if a["found"])
            s_so = sum(1 for a in answers if a["corners"] >= SURE)
            print(f"  [{idx_i+1:3d}/897] found={f_so} ({100*f_so/(idx_i+1):.1f}%), sure20={s_so} ({100*s_so/(idx_i+1):.1f}%), med_ms={np.median(latencies):.0f}ms, elapsed={time.time()-t_start:.0f}s", flush=True)

    # Summary stats
    N = len(answers)
    found = [a for a in answers if a["found"]]
    sure20 = [a for a in answers if a["corners"] >= 20]
    sure30 = [a for a in answers if a["corners"] >= 30]
    pass1 = [a for a in sure20 if a["passes"] == 1]
    summary = {
        "name": name,
        "map_dir": str(map_dir),
        "extractor": tiles.extractor,
        "aspect_look": tiles.aspect_look,
        "use_up": use_up,
        "n_frames": N,
        "found_n": len(found),
        "found_pct": round(100.0 * len(found) / N, 1),
        "sure20_n": len(sure20),
        "sure20_pct": round(100.0 * len(sure20) / N, 1),
        "sure30_n": len(sure30),
        "sure30_pct": round(100.0 * len(sure30) / N, 1),
        "pass1_of_sure20_pct": round(100.0 * len(pass1) / max(1, len(sure20)), 1),
        "corners_med_sure20": int(np.median([a["corners"] for a in sure20])) if sure20 else 0,
        "corners_p90_sure20": int(np.percentile([a["corners"] for a in sure20], 90)) if sure20 else 0,
        "ms_med_all": round(float(np.median(latencies)), 1),
        "ms_med_sure20": round(float(np.median([a["ms"] for a in sure20])), 1) if sure20 else 0,
        "route_wins_sure20": route_wins,
    }
    # Free GPU memory before next map
    del tiles
    torch.cuda.empty_cache()
    return summary, answers


def compression_ablation(rows, map_dir):
    print("\n=== PART 3: MOBILE DATA COMPRESSION ABLATION (90 STRIDED FRAMES) ===", flush=True)
    tiles = Tiles(map_dir, sturdy=False, max_areas=8)
    sample_idx = list(range(25, len(rows), 10))[:90]
    configs = [
        ("orig_960x1280_Q85", None, None),
        ("max800_Q75", 800, 75),
        ("max800_Q65", 800, 65),
        ("max640_Q70", 640, 70),
    ]
    res = {}
    for cname, max_side, qual in configs:
        sizes = []
        found_n = sure_n = 0
        corns = []
        ms_list = []
        for idx_i in sample_idx:
            r = rows[idx_i]
            m = json.loads(r["meta"])
            glat, glon, gacc = float(m["gps"][0]), float(m["gps"][1]), max(5.0, float(m["gps"][2]))
            err = min(max(40.0, 2.5 * gacc), 120.0)
            fov = float(r["fov"])
            g_cam = np.asarray(m["up"], float) if m.get("up") is not None else None
            jp = WALK_DIR / f"{r['photo']:05d}.jpg"
            if max_side is None:
                sizes.append(jp.stat().st_size)
                im = cv2.imread(str(jp))
            else:
                im0 = cv2.imread(str(jp))
                h, w = im0.shape[:2]
                sc = min(1.0, max_side / max(h, w))
                im1 = cv2.resize(im0, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", im1, [int(cv2.IMWRITE_JPEG_QUALITY), qual])
                sizes.append(len(buf))
                im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            ts = time.perf_counter()
            place, T, n, _ = tiles.locate(im, glat, glon, fov, error=err, g_cam=g_cam)
            ms_list.append((time.perf_counter() - ts) * 1000.0)
            if place is not None:
                found_n += 1
                if n >= SURE:
                    sure_n += 1
                    corns.append(n)
        avg_kb = float(np.mean(sizes)) / 1024.0
        est_mb_897 = avg_kb * 897 / 1024.0
        res[cname] = {
            "avg_kb": round(avg_kb, 1),
            "est_mb_walk": round(est_mb_897, 1),
            "found_pct": round(100.0 * found_n / len(sample_idx), 1),
            "sure20_pct": round(100.0 * sure_n / len(sample_idx), 1),
            "med_corners": int(np.median(corns)) if corns else 0,
            "med_ms": round(float(np.median(ms_list)), 1),
        }
        print(f"  {cname:20s}: {avg_kb:5.1f} KB/photo (~{est_mb_897:5.1f} MB/walk) | found={res[cname]['found_pct']:5.1f}% sure={res[cname]['sure20_pct']:5.1f}% med_c={res[cname]['med_corners']:2d} ms={res[cname]['med_ms']:.0f}", flush=True)
    del tiles
    torch.cuda.empty_cache()
    return res


def main():
    torch.set_grad_enabled(False)
    rows = [json.loads(line) for line in (WALK_DIR / "answers.jsonl").read_text().splitlines() if line.strip()]
    print(f"Loaded {len(rows)} live walk frames from {WALK_DIR}", flush=True)

    # Compile Swift Fusion binary
    fusion_bin = Path("/tmp/fusion_replay_bin")
    compile_fusion_runner(fusion_bin)
    print(f"Compiled Swift Fusion binary at {fusion_bin}", flush=True)

    # First: diagnose start frames on unified commercial map
    tiles_diag = Tiles(ROOT / "out/birmingham_all/vps_s2_comm", sturdy=False, max_areas=8)
    start_diag = diagnose_start_frames(rows, tiles_diag)
    del tiles_diag
    torch.cuda.empty_cache()

    # Second: replay all 4 maps (all 897 frames, using raw GPS!)
    map_specs = [
        ("unified_comm_al500", ROOT / "out/birmingham_all/vps_s2_comm", True, True),
        ("walk_comm_al500", ROOT / "out/birmingham_mended/vps_s2_comm", True, False),
        ("walk_res_sp256_up", ROOT / "out/birmingham_mended/vps_s2_res", True, False),
        ("walk_legacy_sp256", ROOT / "out/birmingham_mended/vps_s2", False, False),
    ]
    results = {"start_diag": start_diag, "maps": {}}
    saved_answers = {}
    for name, mdir, use_up, track_r in map_specs:
        summ, ans = replay_map(name, mdir, rows, use_up=use_up, track_routes=track_r)
        summ["fusion_sure20"] = run_fusion(fusion_bin, rows, ans, sure_min=20)
        summ["fusion_sure30"] = run_fusion(fusion_bin, rows, ans, sure_min=30)
        # Also evaluate walk-only zone (frames #26..#897, i.e., inside walk map!)
        walk_ans = ans[25:]
        summ["walk_zone_found_pct"] = round(100.0 * sum(1 for a in walk_ans if a["found"]) / len(walk_ans), 1)
        summ["walk_zone_sure20_pct"] = round(100.0 * sum(1 for a in walk_ans if a["corners"] >= 20) / len(walk_ans), 1)
        results["maps"][name] = summ
        saved_answers[name] = ans
        print(f"  => {name}: ALL sure20={summ['sure20_pct']}% (walk-zone {summ['walk_zone_sure20_pct']}%) | "
              f"Fusion20 lock={summ['fusion_sure20']['locked_pct']}% stepMed={summ['fusion_sure20']['step_diff_med_cm']}cm "
              f"rawMed={summ['fusion_sure20']['raw_vs_fused_med_cm']}cm jumps>2m={summ['fusion_sure20']['step_jumps_gt2m']} | "
              f"Fusion30 lock={summ['fusion_sure30']['locked_pct']}% stepMed={summ['fusion_sure30']['step_diff_med_cm']}cm", flush=True)

    # Third: Seasonal foliage ablation on live walk answers (simulate losing 100% of green+branch corners!)
    print("\n=== PART 2B: SEASONAL FOLIAGE LOSS SIMULATION (FUSION.SWIFT) ===", flush=True)
    # Recompute per-frame non-foliage corner counts from live answers.jsonl
    live_ans = []
    veg_ablated_ans = []
    veg_50_ablated_ans = []
    for r in rows:
        if r.get("sure"):
            a = {"found": True, "corners": int(r["corners"]), "lat": r["lat"], "lon": r["lon"], "height": r["height"], "yaw": r["yaw"]}
            live_ans.append(a)
            # Compute exact vegetation fraction for this frame
            jp = WALK_DIR / f"{r['photo']:05d}.jpg"
            im = cv2.imread(str(jp))
            h, w = im.shape[:2]
            f_px = w / 2.0 / math.tan(math.radians(float(r["fov"]) / 2.0))
            pts = np.asarray(r.get("points") or [], dtype=np.float64)
            vf = 0.0
            if pts.ndim == 2 and pts.shape[1] == 3 and len(pts) > 0:
                pts = pts[pts[:, 2] > 0.5]
                u = np.round(f_px * pts[:, 0] / pts[:, 2] + w / 2.0).astype(int)
                v = np.round(f_px * pts[:, 1] / pts[:, 2] + h / 2.0).astype(int)
                inb = (u >= 5) & (u < w - 5) & (v >= 5) & (v < h - 5)
                u, v = u[inb], v[inb]
                if len(u):
                    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
                    nv = 0
                    for ui, vi in zip(u, v):
                        pb = im[vi - 5:vi + 6, ui - 5:ui + 6].astype(np.float32)
                        ph = hsv[vi - 5:vi + 6, ui - 5:ui + 6]
                        B, G, R = pb[:, :, 0], pb[:, :, 1], pb[:, :, 2]
                        exg = (2 * G - R - B) / (R + G + B + 1e-5)
                        H_ch, S_ch, V_ch = ph[:, :, 0], ph[:, :, 1], ph[:, :, 2]
                        is_g = ((H_ch >= 22) & (H_ch <= 95) & (S_ch >= 28) & (V_ch >= 20)) | (exg > 0.05)
                        is_br = (vi < h * 0.55) & (np.mean(V_ch > 180) > 0.25) & (np.mean(V_ch < 95) > 0.20)
                        if float(np.mean(is_g)) >= 0.30 or is_br:
                            nv += 1
                    vf = nv / len(u)
            c_no_veg = int(round(r["corners"] * (1.0 - vf)))
            c_half_veg = int(round(r["corners"] * (1.0 - 0.5 * vf)))
            veg_ablated_ans.append(dict(a, corners=c_no_veg))
            veg_50_ablated_ans.append(dict(a, corners=c_half_veg))
        else:
            none_a = {"found": False, "corners": 0, "lat": None, "lon": None, "height": None, "yaw": None}
            live_ans.append(none_a)
            veg_ablated_ans.append(none_a)
            veg_50_ablated_ans.append(none_a)

    f_live = run_fusion(fusion_bin, rows, live_ans, sure_min=20)
    f_half = run_fusion(fusion_bin, rows, veg_50_ablated_ans, sure_min=20)
    f_zero = run_fusion(fusion_bin, rows, veg_ablated_ans, sure_min=20)
    results["seasonal_ablation"] = {
        "live_all_corners": {"sure20_n": sum(1 for a in live_ans if a["corners"] >= 20), "fusion": f_live},
        "lose_50pct_foliage": {"sure20_n": sum(1 for a in veg_50_ablated_ans if a["corners"] >= 20), "fusion": f_half},
        "lose_100pct_foliage": {"sure20_n": sum(1 for a in veg_ablated_ans if a["corners"] >= 20), "fusion": f_zero},
    }
    print(f"  Live (100% corners):   sure20={results['seasonal_ablation']['live_all_corners']['sure20_n']}/897 | Fusion lock={f_live['locked_pct']}% stepMed={f_live['step_diff_med_cm']}cm", flush=True)
    print(f"  Lose 50% foliage pts:  sure20={results['seasonal_ablation']['lose_50pct_foliage']['sure20_n']}/897 | Fusion lock={f_half['locked_pct']}% stepMed={f_half['step_diff_med_cm']}cm", flush=True)
    print(f"  Lose 100% foliage pts: sure20={results['seasonal_ablation']['lose_100pct_foliage']['sure20_n']}/897 | Fusion lock={f_zero['locked_pct']}% stepMed={f_zero['step_diff_med_cm']}cm", flush=True)

    # Fourth: Mobile data compression ablation
    results["compression_ablation"] = compression_ablation(rows, ROOT / "out/birmingham_all/vps_s2_comm")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
