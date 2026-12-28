"""Fused drives against what the fusion never saw: known end points, and staying on a road at speed."""
from offroad import *
from local_anchors import load_anchors
W = json.loads((D / "places.json").read_text()); END = W.get("places") or W; R = Roads(); P = load_anchors(D); b, a = [], []
for f in sorted(F.glob("trip*.npz")):
    t = int(f.stem[4:]); z = np.load(f); o = np.load(M / f.stem / str(z["source"])); g = P.get(W["trips"][str(t)][1]); g = xy_of([g])[0] if g else None; r = []
    same = np.isin(o["frame"], z["frame"]); o = {k: o[k][same] for k in ("ll", "frame")}  # the same photos on both sides
    for q in (o, z): x = xy_of(q["ll"]); s, m, v, w = moving_off(q["frame"], x, R); r.append((np.linalg.norm(x[-1] - g) if g is not None else np.nan, s, w, np.median(R.away(x))))
    b.append(r[0][0]); a.append(r[1][0]); print(f"trip {t:2d}: end off by {r[0][0]:3.0f} -> {r[1][0]:3.0f} m | off-road at speed {r[0][1]:4.1f} -> {r[1][1]:4.1f} s (worst {r[0][2]:.0f} -> {r[1][2]:.0f} m) | to road centre {r[0][3]:.1f} -> {r[1][3]:.1f} m")
print(f"end error, median {np.nanmedian(b):.0f} -> {np.nanmedian(a):.0f} m, worst {np.nanmax(b):.0f} -> {np.nanmax(a):.0f} m")
