"""Build a unified interactive Three.js 3D viewer showing all packed S2 corner maps together on an OSM / Satellite ground map.

Usage:
  PYTHONPATH=.:tools python tools/all_maps_3d.py out/birmingham_all/vps_s2_comm --out out/all_maps_3d.html
  PYTHONPATH=.:tools python tools/all_maps_3d.py out/birmingham_mended/vps_s2 out/birmingham_drives/vps_s2 --out out/all_maps_3d.html
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]

from vps import s2
from vps.build_map import enu_projection_scales
from vps.corner_map import STEP


PALETTE = [
    "#2563eb",  # walk (blue)
    "#10b981",  # walk_rev (emerald)
    "#ef4444",  # d02 (red)
    "#06b6d4",  # d03 (cyan)
    "#f59e0b",  # d15 (amber)
    "#8b5cf6",  # d17 (violet)
    "#ec4899",  # d18 (pink)
    "#f97316",  # d19 (orange)
    "#84cc16",
    "#6366f1",
]


def _latlon_to_tile(lat: float, lon: float, z: int):
    n = 1 << z
    x = int(math.floor((lon + 180.0) / 360.0 * n))
    lat_r = math.radians(lat)
    y = int(math.floor((1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n))
    return x, y


def _tile_corner_latlon(tx: int, ty: int, z: int):
    n = float(1 << z)
    lon = tx / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * ty / n))))
    return lat, lon


def build_osm_tiles(ref: np.ndarray, kx: float, ky: float, all_cams_enu: np.ndarray, pad_m: float = 180.0):
    """Build Web Mercator OSM tile quads in local ENU metres with per-tile ground elevation."""
    e_min, n_min = float(all_cams_enu[:, 0].min()) - pad_m, float(all_cams_enu[:, 1].min()) - pad_m
    e_max, n_max = float(all_cams_enu[:, 0].max()) + pad_m, float(all_cams_enu[:, 1].max()) + pad_m
    span = max(e_max - e_min, n_max - n_min)
    # Pick zoom so total tile count stays fast (~30-90 tiles) while staying crisp
    zoom = 17 if span < 2800 else (16 if span < 6500 else 15)

    lat_s = float(ref[0]) + n_min / ky
    lat_n = float(ref[0]) + n_max / ky
    lon_w = float(ref[1]) + e_min / kx
    lon_e = float(ref[1]) + e_max / kx

    x0, y0 = _latlon_to_tile(lat_n, lon_w, zoom)
    x1, y1 = _latlon_to_tile(lat_s, lon_e, zoom)
    # Cap tile count if very wide
    while (x1 - x0 + 1) * (y1 - y0 + 1) > 140 and zoom > 13:
        zoom -= 1
        x0, y0 = _latlon_to_tile(lat_n, lon_w, zoom)
        x1, y1 = _latlon_to_tile(lat_s, lon_e, zoom)

    # Global fallback ground height (camera height - 1.6 m)
    z_fallback = float(np.percentile(all_cams_enu[:, 2], 10)) - 1.6
    tiles = []
    for tx in range(x0, x1 + 1):
        for ty in range(y0, y1 + 1):
            # 4 corners: NW, NE, SE, SW
            c_ll = [
                _tile_corner_latlon(tx, ty, zoom),
                _tile_corner_latlon(tx + 1, ty, zoom),
                _tile_corner_latlon(tx + 1, ty + 1, zoom),
                _tile_corner_latlon(tx, ty + 1, zoom),
            ]
            c_en = [[round((lo - float(ref[1])) * kx, 2), round((la - float(ref[0])) * ky, 2)] for la, lo in c_ll]
            # Per-tile ground elevation from nearby cameras so rolling terrain aligns under 3D walls
            ce = 0.5 * (c_en[0][0] + c_en[2][0])
            cn = 0.5 * (c_en[0][1] + c_en[2][1])
            d2 = (all_cams_enu[:, 0] - ce) ** 2 + (all_cams_enu[:, 1] - cn) ** 2
            near = all_cams_enu[d2 < 350.0 ** 2, 2]
            if len(near) >= 3:
                yt = float(np.median(near)) - 1.65
            else:
                # Nearest 10 cameras
                k = np.argsort(d2)[: min(10, len(d2))]
                yt = float(np.median(all_cams_enu[k, 2])) - 1.65 if len(k) else z_fallback
            tiles.append([tx, ty, round(yt, 2), c_en[0][0], c_en[0][1], c_en[1][0], c_en[1][1], c_en[2][0], c_en[2][1], c_en[3][0], c_en[3][1]])
    return zoom, tiles


def load_groups(map_dirs: List[Path], max_pts_per_group: int = 120_000):
    """Load all .npz S2 cells from one or more folders, grouped by route tag (e.g. walk, walk_rev, d03, d19)."""
    entries = []
    total_bytes = 0
    for d in map_dirs:
        idx_p = d / "index.json"
        idx = json.loads(idx_p.read_text()) if idx_p.exists() else {}
        level = int(idx.get("level", 16))
        ext = idx.get("extractor", "superpoint")
        asp = bool(idx.get("aspect_look", False))
        for f in sorted(d.glob("*.npz")):
            if f.name in ("views.npz", "visits.npz"):
                continue
            total_bytes += f.stat().st_size
            parts = f.stem.split(".")
            token = parts[0]
            tag = parts[1] if len(parts) > 1 else d.parent.name
            entries.append((tag, token, level, ext, asp, f))

    if not entries:
        raise SystemExit("No S2 cell .npz files found in the given folders.")

    origins = []
    for _, _, _, _, _, f in entries:
        with np.load(f) as z:
            origins.append(z["origin"].astype(np.float64))
    ref = np.median(np.stack(origins, axis=0), axis=0)
    kx, ky = enu_projection_scales(float(ref[0]))

    groups: Dict[str, dict] = {}
    s2_boxes = {}

    for tag, token, level, ext, asp, f in entries:
        g = groups.setdefault(tag, dict(pts=[], cams=[], cells=set(), bytes=0, extractor=ext, aspect_look=asp))
        g["cells"].add(token)
        g["bytes"] += f.stat().st_size
        with np.load(f) as z:
            orig = z["origin"].astype(np.float64)
            mid = z["mid"].astype(np.float64)
            shift = np.array([(orig[1] - ref[1]) * kx, (orig[0] - ref[0]) * ky, orig[2] - ref[2]]) + mid
            x = z["x"].astype(np.float64) * STEP + shift
            c = z["c2w"][:, :3, 3].astype(np.float64) + shift
            g["pts"].append(x)
            g["cams"].append(c)
        if token not in s2_boxes:
            cid = int(token, 16) << (4 * (16 - len(token)))
            corners = np.asarray(s2.corners(cid), dtype=np.float64)  # (4, 2) lat, lon
            xy = np.c_[(corners[:, 1] - ref[1]) * kx, (corners[:, 0] - ref[0]) * ky]
            s2_boxes[token] = xy.tolist()

    def sort_key(t):
        if t == "walk":
            return (0, t)
        if t == "walk_rev":
            return (1, t)
        if t == "d19":
            return (2, t)
        return (3, t)

    rng = np.random.default_rng(0)
    out_groups = []
    all_z = []
    all_cams_enu = []
    for gi, tag in enumerate(sorted(groups.keys(), key=sort_key)):
        g = groups[tag]
        pts = np.concatenate(g["pts"], axis=0) if g["pts"] else np.zeros((0, 3))
        cams = np.concatenate(g["cams"], axis=0) if g["cams"] else np.zeros((0, 3))
        if len(cams):
            all_cams_enu.append(cams)
        n_total = len(pts)
        if len(pts) > max_pts_per_group:
            sel = rng.choice(len(pts), max_pts_per_group, replace=False)
            pts = pts[sel]
        if len(pts):
            all_z.append(pts[:, 2])
        # Convert ENU (E, N, U) -> Three.js (x=E, y=U, z=-N)
        pts_gl = np.c_[pts[:, 0], pts[:, 2], -pts[:, 1]].astype(np.float32)
        cams_gl = np.c_[cams[:, 0], cams[:, 2], -cams[:, 1]].astype(np.float32)
        center = cams_gl.mean(0).tolist() if len(cams_gl) else [0.0, 0.0, 0.0]
        span = float(np.linalg.norm(cams_gl.max(0) - cams_gl.min(0))) if len(cams_gl) > 1 else 0.0
        out_groups.append(dict(
            name=tag,
            color=PALETTE[gi % len(PALETTE)],
            n_corners=int(n_total),
            n_shown=int(len(pts_gl)),
            n_views=int(len(cams_gl)),
            n_cells=len(g["cells"]),
            mb=round(g["bytes"] / 1e6, 2),
            extractor=g["extractor"],
            aspect_look=g["aspect_look"],
            center=center,
            span_m=round(span, 0),
            pts_b64=base64.b64encode(pts_gl.tobytes()).decode("ascii"),
            cams_b64=base64.b64encode(cams_gl.tobytes()).decode("ascii"),
        ))

    cams_cat = np.concatenate(all_cams_enu, axis=0) if all_cams_enu else np.zeros((1, 3))
    zoom, osm_tiles = build_osm_tiles(ref, kx, ky, cams_cat)
    z_all = np.concatenate(all_z) if all_z else np.array([0.0, 10.0])
    z_lo, z_hi = float(np.percentile(z_all, 2)), float(np.percentile(z_all, 98))
    return dict(
        groups=out_groups,
        cells=list(s2_boxes.values()),
        osm_zoom=zoom,
        osm_tiles=osm_tiles,
        z_range=[z_lo, max(z_hi, z_lo + 1.0)],
        total_mb=round(total_bytes / 1e6, 2),
        total_cells=len(s2_boxes),
    )


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cornerstone-VPS: 3D Reconstructions on OpenStreetMap</title>
<style>
:root{--bg:#0f172a;--panel:rgba(15,23,42,.92);--ink:#f1f5f9;--soft:#94a3b8;--line:#334155;--acc:#38bdf8}
*{box-sizing:border-box}body{margin:0;height:100vh;overflow:hidden;font:13px/1.45 system-ui,-apple-system,sans-serif;color:var(--ink);background:var(--bg)}
canvas{display:block;position:fixed;inset:0;touch-action:none}
#panel{position:fixed;top:12px;left:12px;width:min(355px,calc(100vw - 24px));max-height:calc(100vh - 24px);overflow:auto;background:var(--panel);backdrop-filter:blur(10px);border:1px solid var(--line);border-radius:10px;padding:14px;display:grid;gap:10px}
h1{font-size:15px;margin:0;display:flex;justify-content:space-between;align-items:center;gap:6px}
.btns{display:flex;gap:5px}
.sub{color:var(--soft);font-size:12px}
.row{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:5px 6px;border-radius:6px;background:rgba(255,255,255,.03)}
.row label{display:flex;align-items:center;gap:7px;cursor:pointer;flex:1;min-width:0}
.dot{width:10px;height:10px;border-radius:50%;flex:none}
.meta{color:var(--soft);font-size:11px;font-variant-numeric:tabular-nums}
button,select{font:inherit;font-size:11px;padding:4px 8px;border:1px solid var(--line);border-radius:5px;background:#1e293b;color:var(--ink);cursor:pointer}
button:hover,select:hover{border-color:var(--acc);color:var(--acc)}
.ctrl{display:flex;flex-wrap:wrap;gap:9px;align-items:center;padding-top:8px;border-top:1px solid var(--line)}
.ctrl label{display:flex;align-items:center;gap:5px;cursor:pointer;font-size:12px}
input[type=range]{width:84px;accent-color:var(--acc)}
#hud{position:fixed;right:12px;bottom:12px;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 12px;font-size:12px;color:var(--soft)}
</style>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.160.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.160.0/examples/jsm/"}}</script>
</head><body>
<div id="panel">
  <h1>
    <span>Cornerstone 3D + OSM</span>
    <span class="btns">
      <button id="topDown">Top-Down</button>
      <button id="fitAll">Fit All</button>
    </span>
  </h1>
  <div class="sub" id="summary"></div>
  <div class="ctrl" style="border-top:none;padding-top:0">
    <label>Map
      <select id="basemap">
        <option value="osm" selected>OpenStreetMap</option>
        <option value="dark">Carto Dark</option>
        <option value="sat">Satellite (Esri)</option>
        <option value="none">Off</option>
      </select>
    </label>
    <label>Map alpha <input type="range" id="mapAlpha" min="0.15" max="1.0" step="0.05" value="0.9"></label>
    <label>Map Z <input type="range" id="mapOffset" min="-15" max="15" step="0.5" value="0"></label>
  </div>
  <div id="routes" style="display:grid;gap:6px"></div>
  <div class="ctrl">
    <label><input type="checkbox" id="showCams" checked>Views</label>
    <label><input type="checkbox" id="showCells">S2 cells</label>
    <label><input type="checkbox" id="colorHeight">Height colors</label>
    <label>Pt size <input type="range" id="ptSize" min="0.5" max="5.0" step="0.1" value="1.8"></label>
  </div>
</div>
<div id="hud">Drag: orbit &middot; Right-drag: pan &middot; Scroll: zoom &middot; Map tiles &copy; OpenStreetMap / Esri</div>
<script>window.MAPDATA = /*DATA*/;</script>
<script type="module">
import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const D = window.MAPDATA;
const R = new T.WebGLRenderer({antialias:true});
R.setPixelRatio(Math.min(devicePixelRatio, 2));
document.body.prepend(R.domElement);

const S = new T.Scene();
S.background = new T.Color(0x0b1220);
const C = new T.PerspectiveCamera(55, 1, 0.5, 25000);
const O = new OrbitControls(C, R.domElement);
O.enableDamping = true; O.maxPolarAngle = Math.PI * 0.495;

function resize(){ R.setSize(innerWidth, innerHeight); C.aspect = innerWidth / innerHeight; C.updateProjectionMatrix(); }
addEventListener('resize', resize); resize();

function b64ToF32(s){
  const bin = atob(s), buf = new Uint8Array(bin.length);
  for(let i=0;i<bin.length;i++) buf[i] = bin.charCodeAt(i);
  return new Float32Array(buf.buffer);
}

function heightColor(y, lo, hi){
  const t = Math.max(0, Math.min(1, (y - lo) / (hi - lo)));
  const c = new T.Color(); c.setHSL(0.66 - 0.62 * t, 0.85, 0.55);
  return c;
}

// Ground OSM / Dark / Satellite basemap tiles positioned in local ENU metres
const tileGroup = new T.Group();
S.add(tileGroup);
const texLoader = new T.TextureLoader();
texLoader.setCrossOrigin('anonymous');
const tileMeshes = [];

function tileUrl(style, z, x, y){
  if(style === 'osm') return `https://tile.openstreetmap.org/${z}/${x}/${y}.png`;
  if(style === 'dark') return `https://a.basemaps.cartocdn.com/dark_all/${z}/${x}/${y}@2x.png`;
  if(style === 'sat') return `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${z}/${y}/${x}`;
  return null;
}

for(const t of D.osm_tiles){
  const [tx, ty, yGround, nwE, nwN, neE, neN, seE, seN, swE, swN] = t;
  // Convert ENU (E, N) -> Three.js (x=E, y=yGround, z=-N)
  const w = [[nwE, -nwN], [neE, -neN], [seE, -seN], [swE, -swN]];
  const geo = new T.BufferGeometry();
  geo.setAttribute('position', new T.Float32BufferAttribute(
    [0,3,1, 1,3,2].flatMap(i => [w[i][0], yGround, w[i][1]]), 3
  ));
  geo.setAttribute('uv', new T.Float32BufferAttribute([0,1, 0,0, 1,1, 1,1, 0,0, 1,0], 2));
  const mat = new T.MeshBasicMaterial({color:0x1e293b, side:T.DoubleSide, transparent:true, opacity:0.9, depthWrite:false});
  const mesh = new T.Mesh(geo, mat);
  mesh.renderOrder = -10;
  tileGroup.add(mesh);
  tileMeshes.push({tx, ty, mat});
}

function loadBasemap(style){
  tileGroup.visible = style !== 'none';
  if(style === 'none') return;
  for(const tm of tileMeshes){
    const url = tileUrl(style, D.osm_zoom, tm.tx, tm.ty);
    texLoader.load(url, tex => {
      tex.colorSpace = T.SRGBColorSpace;
      tex.anisotropy = R.capabilities.getMaxAnisotropy();
      if(tm.mat.map) tm.mat.map.dispose();
      tm.mat.map = tex;
      tm.mat.color.set(0xffffff);
      tm.mat.needsUpdate = true;
    });
  }
}
loadBasemap('osm');

// S2 cell wireframes (off by default so OSM shines clearly)
const cellGroup = new T.Group();
cellGroup.visible = false;
const cellMat = new T.LineBasicMaterial({color:0x38bdf8, transparent:true, opacity:0.55});
const yCell = D.z_range[0] - 0.5;
for(const box of D.cells){
  const verts = [];
  for(let i=0;i<4;i++){ const a = box[i], b = box[(i+1)%4]; verts.push(a[0], yCell, -a[1], b[0], yCell, -b[1]); }
  const g = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(verts, 3));
  cellGroup.add(new T.LineSegments(g, cellMat));
}
S.add(cellGroup);

const objs = [];
const allBounds = new T.Box3();
const routesEl = document.getElementById('routes');
let totalCorners = 0, totalViews = 0;

for(const g of D.groups){
  totalCorners += g.n_corners; totalViews += g.n_views;
  const pts = b64ToF32(g.pts_b64);
  const cams = b64ToF32(g.cams_b64);

  const pGeo = new T.BufferGeometry();
  pGeo.setAttribute('position', new T.BufferAttribute(pts, 3));
  const cRoute = new Float32Array(pts.length), cHeight = new Float32Array(pts.length);
  const baseCol = new T.Color(g.color);
  for(let i=0;i<pts.length;i+=3){
    cRoute[i]=baseCol.r; cRoute[i+1]=baseCol.g; cRoute[i+2]=baseCol.b;
    const hc = heightColor(pts[i+1], D.z_range[0], D.z_range[1]);
    cHeight[i]=hc.r; cHeight[i+1]=hc.g; cHeight[i+2]=hc.b;
  }
  pGeo.setAttribute('color', new T.BufferAttribute(cRoute, 3));
  pGeo.computeBoundingBox();
  if(pts.length) allBounds.union(pGeo.boundingBox);

  const pMat = new T.PointsMaterial({size:1.8, vertexColors:true, sizeAttenuation:true, transparent:true, opacity:0.92});
  const pCloud = new T.Points(pGeo, pMat);
  S.add(pCloud);

  const cGeo = new T.BufferGeometry();
  cGeo.setAttribute('position', new T.BufferAttribute(cams, 3));
  const cMat = new T.PointsMaterial({size:4.2, color:0xffffff, sizeAttenuation:true});
  const cCloud = new T.Points(cGeo, cMat);
  S.add(cCloud);

  objs.push({g, pCloud, cCloud, pGeo, pMat, cRoute, cHeight});

  const row = document.createElement('div'); row.className = 'row';
  row.innerHTML = `<label><input type="checkbox" checked><span class="dot" style="background:${g.color}"></span><div><div><b>${g.name}</b> <span class="meta">[${g.extractor}]</span></div><div class="meta">${g.n_views} views &middot; ${(g.n_corners/1000).toFixed(0)}k pts &middot; ${g.n_cells} cells &middot; ${g.mb} MB</div></div></label><button>Focus</button>`;
  row.querySelector('input').onchange = e => { pCloud.visible = e.target.checked; cCloud.visible = e.target.checked && document.getElementById('showCams').checked; };
  row.querySelector('button').onclick = () => focusBox(pGeo.boundingBox, false);
  routesEl.appendChild(row);
}

document.getElementById('summary').textContent =
  `${D.groups.length} routes · ${D.total_cells} S2 cells · ${totalViews.toLocaleString()} views · ${(totalCorners/1000).toFixed(0)}k 3D corners · ${D.total_mb} MB (OSM z${D.osm_zoom})`;

function focusBox(box, topDown=false){
  if(!box || box.isEmpty()) return;
  const ctr = box.getCenter(new T.Vector3());
  const sz = box.getSize(new T.Vector3()).length();
  O.target.copy(ctr);
  if(topDown){
    C.position.set(ctr.x, ctr.y + Math.max(sz * 0.9, 250), ctr.z + 0.01);
  } else {
    C.position.set(ctr.x + sz * 0.35, ctr.y + Math.max(sz * 0.50, 90), ctr.z + sz * 0.35);
  }
  O.update();
}

// Start focused cleanly on the walks + fused d19 area so the alignment pops right away!
const walkObj = objs.find(o => o.g.name === 'walk');
focusBox(walkObj ? walkObj.pGeo.boundingBox : allBounds, false);

document.getElementById('fitAll').onclick = () => focusBox(allBounds, false);
document.getElementById('topDown').onclick = () => {
  const b = new T.Box3();
  objs.forEach(o => { if(o.pCloud.visible && o.pGeo.boundingBox) b.union(o.pGeo.boundingBox); });
  focusBox(b.isEmpty() ? allBounds : b, true);
};
document.getElementById('basemap').onchange = e => loadBasemap(e.target.value);
document.getElementById('mapAlpha').oninput = e => { const a = parseFloat(e.target.value); tileMeshes.forEach(tm => { tm.mat.opacity = a; }); };
document.getElementById('mapOffset').oninput = e => { tileGroup.position.y = parseFloat(e.target.value); };
document.getElementById('showCams').onchange = e => objs.forEach(o => { o.cCloud.visible = e.target.checked && o.pCloud.visible; });
document.getElementById('showCells').onchange = e => { cellGroup.visible = e.target.checked; };
document.getElementById('ptSize').oninput = e => { const s = parseFloat(e.target.value); objs.forEach(o => { o.pMat.size = s; }); };
document.getElementById('colorHeight').onchange = e => {
  const byH = e.target.checked;
  objs.forEach(o => { o.pGeo.setAttribute('color', new T.BufferAttribute(byH ? o.cHeight : o.cRoute, 3)); o.pGeo.attributes.color.needsUpdate = true; });
};

(function loop(){ requestAnimationFrame(loop); O.update(); R.render(S, C); })();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("maps", nargs="+", type=Path, help="One or more S2 corner map folders")
    ap.add_argument("--out", type=Path, default=ROOT / "out/all_maps_3d.html")
    ap.add_argument("--max-pts", type=int, default=120_000, help="Max 3D points per route in HTML")
    args = ap.parse_args()

    data = load_groups(args.maps, max_pts_per_group=args.max_pts)
    html = HTML_TEMPLATE.replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB) with {len(data['groups'])} routes, {data['total_cells']} S2 cells, {len(data['osm_tiles'])} OSM z{data['osm_zoom']} tiles", flush=True)


if __name__ == "__main__":
    main()
