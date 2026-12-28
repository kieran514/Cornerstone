"""Live progress of tools/revisit.py. Read-only: closing it does not stop the runs."""
import subprocess
import sys
import time
from pathlib import Path

from tqdm import tqdm

LOG = Path(__file__).parent.parent / "experiments/selfteach/logs/revisit.log"
ARMS = ("street_fused", "control_fused", "street_rel", "street_gt")
RUNS = [("original weights", 60)] + [(f"{a}, seed {s}", 280) for s in (1, 2) for a in ARMS]
total = sum(t for _, t in RUNS)
bar = tqdm(total=total, bar_format="{desc} {percentage:3.0f}%|{bar}|{postfix}", dynamic_ncols=True)
shown, done, since, missing = 0, 0, None, 0
while True:
    lines = [l for l in LOG.read_text().split("\n") if l.strip()] if LOG.exists() else []
    for line in lines[shown:]:
        bar.write(line)
    shown = len(lines)
    if "REVISITDONE" in lines:
        bar.n = total
        bar.set_description_str("All runs finished")
        bar.refresh()
        break
    out = subprocess.run(["ps", "-eo", "etimes,args"], capture_output=True, text=True).stdout
    found = [int(l.split()[0]) for l in out.split("\n") if "tools/revisit.py run" in l and "python" in l.split()[1]]
    missing = 0 if found else missing + 1
    if missing > 10:
        bar.write("The runs have failed or stopped.")
        break
    if found:
        results = [l for l in lines if " seed " in l and "longitudinal" in l]
        spent = sum(int(l.rsplit(",", 1)[1].split()[0]) for l in results)
        k = min(len(results), len(RUNS) - 1)
        bar.n = sum(t for _, t in RUNS[:k]) + min(max(found[0] - spent, 0), 0.97 * RUNS[k][1])
        bar.set_description_str(f"Run {k + 1}/{len(RUNS)} {RUNS[k][0]}")
        bar.set_postfix_str(f"about {(total - bar.n) / 60:.0f} min left")
        bar.refresh()
    if "--once" in sys.argv:
        break
    time.sleep(2)
bar.close()
