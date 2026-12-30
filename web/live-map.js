// Shared by index.html and ios-preview.html: the live list of mapped squares, where each square is, and safe text.
const CDN = "https://tiles.kieransaunders.com";
const KM_PER_CELL = 0.16;  // as in tools/build_contributors.py

const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);  // names come from other people

// Google's S2 grid, as in vps/s2.py: a cell's four corners as [latitude, longitude], in order round it. Null if the token is not a cell.
const S2_IJ = [[0, 1, 3, 2], [0, 2, 3, 1], [3, 2, 0, 1], [3, 1, 0, 2]], S2_TURN = [1, 0, 0, 3];
function s2Corners(token) {
  if (typeof token !== "string" || !/^[0-9a-f]{1,16}$/.test(token)) return null;
  const bits = BigInt("0x" + token.padEnd(16, "0")).toString(2).padStart(64, "0");
  const n = (bits.lastIndexOf("1") - 3) / 2, face = parseInt(bits.slice(0, 3), 2);
  if (!Number.isInteger(n) || n < 0 || face > 5) return null;
  let o = face & 1, i = 0, j = 0;
  for (let k = 0; k < n; k++) {
    const q = parseInt(bits.substr(3 + 2 * k, 2), 2), w = S2_IJ[o][q];
    i = 2 * i + (w >> 1); j = 2 * j + (w & 1); o ^= S2_TURN[q];
  }
  const uv = s => s >= 0.5 ? (4 * s * s - 1) / 3 : (1 - 4 * (1 - s) ** 2) / 3, deg = 180 / Math.PI;
  return [[0, 0], [1, 0], [1, 1], [0, 1]].map(([a, b]) => {
    const u = uv((i + a) / 2 ** n), v = uv((j + b) / 2 ** n);
    const [x, y, z] = [[1, u, v], [-u, 1, v], [-u, -v, 1], [-1, -v, -u], [v, -1, -u], [v, u, -1]][face];
    return [Math.atan2(z, Math.hypot(x, y)) * deg, Math.atan2(y, x) * deg];
  });
}

const count = v => Number.isFinite(v) && v >= 0 ? v : null;

// What a tile was made from, by its name: <cell>.<tag>.cbin
function tileSource(file) {
  const m = /^[^.]+\.(mly|pmx|kv)_/.exec(file);
  return m ? { mly: "Mapillary", pmx: "Panoramax", kv: "KartaView" }[m[1]] : "Own recording";
}

// index.json in the shape the pages use. Null if there is no usable square in it.
function readIndex(raw) {
  if (!raw || !Array.isArray(raw.cells)) return null;
  const files = raw.files || {}, stats = raw.tile_stats || {};
  const cells = [...new Set(raw.cells)].filter(s2Corners).map(token => {
    const names = (Array.isArray(files[token]) ? files[token] : []).filter(f => typeof f === "string");
    const known = names.map(f => stats[f]).filter(s => s && count(s.views) !== null && count(s.points) !== null && count(s.bytes) !== null);
    const all = names.length > 0 && known.length === names.length, sum = k => all ? known.reduce((a, s) => a + s[k], 0) : null;
    return { token, files: names, views: sum("views"), points: sum("points"), kb: all ? sum("bytes") / 1024 : null,
             pioneers: all ? [...new Set(known.map(s => s.by).filter(b => typeof b === "string"))] : [] };
  });
  if (!cells.length) return null;
  const tiles = cells.reduce((a, c) => a + c.files.length, 0), views = count(raw.total_views), points = count(raw.total_points);
  // The .cbin layout fixes the size: 96 bytes a tile, 1604 a view, 38 a corner
  const mb = views === null || points === null ? null : (96 * tiles + 1604 * views + 38 * points) / 1e6;
  return { cells, tiles, views, points, mb, counted: cells.every(c => c.views !== null) };
}

async function getJson(url, seconds = 10) {
  const stop = new AbortController(), timer = setTimeout(() => stop.abort(), seconds * 1000);
  try {
    const r = await fetch(url, { signal: stop.signal });
    if (!r.ok) throw new Error(`${url} answered ${r.status}`);
    return await r.json();
  } finally { clearTimeout(timer); }
}

// The leaderboard, tidied. Before index.json has counts for every tile, contributors.json only counted the newest ones:
// a single contributor then gets the map's own total, and several get none.
function readPioneers(raw, live) {
  if (!raw || !Array.isArray(raw.pioneers) || !raw.pioneers.length) return null;
  return raw.pioneers.filter(p => p && typeof p.handle === "string").map(p => ({
    handle: p.handle, cells: count(p.cells), km: count(p.km),
    points: live.counted ? count(p.points) : raw.pioneers.length === 1 ? live.points : null,
  }));
}

// { cells, tiles, views, points, mb, pioneers } from the live map, or null if it can't be loaded
async function loadLive() {
  const [index, people] = await Promise.all([getJson(CDN + "/index.json"), getJson(CDN + "/contributors.json").catch(() => null)]);
  const live = readIndex(index);
  if (!live) throw new Error("index.json has no squares");
  live.pioneers = readPioneers(people, live);
  if (live.pioneers && live.pioneers.length === 1) live.cells.forEach(c => { if (!c.pioneers.length) c.pioneers = [live.pioneers[0].handle]; });
  return live;
}

// The copy saved with the site, in the same shape
function readSaved(data) {
  return { cells: data.cells, tiles: data.summary.tiles, views: data.summary.views, points: data.summary.points, mb: data.summary.mb, pioneers: data.pioneers, counted: true };
}

// Loaded from here and not from a <script> tag, so that a page without it still works
function loadLeaflet() {
  return new Promise((ok, no) => {
    const s = document.createElement("script");
    s.src = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"; s.integrity = "sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo="; s.crossOrigin = "";
    s.onload = () => ok(window.L); s.onerror = () => no(new Error("The map library did not load"));
    document.head.append(s);
  });
}

// Runs one part of a page. If it fails, the others carry on and `failed` says so to the visitor.
async function section(run, failed) {
  try { await run(); } catch (e) { console.error(e); if (failed) failed(e); }
}
