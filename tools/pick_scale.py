"""Rule fixed before any result: lowest mean 2D ATE (causal, 3 seeds, drive 0020, position-only start)."""
from mom_metrics import *
import json
S = {"sw2": (0.02, 0.02), "sw05": (0.005, 0.005), "sw025": (0.0025, 0.0025), "sw01": (0.001, 0.001), "swj": (0.001, 0.02)}
best = []
for t, (s, j) in S.items():
    a = [np.mean([metric(np.load(OUT / f"navpf_0020_loopmap_{t}{x}_{k}.npz")) for k in range(3)], 0) for x in ("", "sm")]
    print(f"scale noise {s}, at joins {j}: causal", np.round(a[0], 1), "| smoothed", np.round(a[1], 1), flush=True)
    best.append((a[0][0], s, j))
_, s, j = min(best)
(OUT / "logs/navpf2_config.json").write_text(json.dumps(dict(sigma=s, join=j)))
print("CHOSEN", s, j)
