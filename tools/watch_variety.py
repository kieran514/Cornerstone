"""Live progress of tools/variety.py. Read-only: closing it does not stop the runs.

The position within a run is estimated from its expected duration.
"""
import subprocess
import sys
import time
from pathlib import Path

from tqdm import tqdm

LOG = Path(__file__).parent.parent / "experiments/selfteach/logs/variety.log"
EXPECTED = dict(one=365, A=275, B=265, C=280)  # seconds
RUNS = [(f, s) for s in (0, 1) for f in EXPECTED]
total = sum(EXPECTED[f] for f, _ in RUNS)


def elapsed():
    out = subprocess.run(["ps", "-eo", "etimes,args"], capture_output=True, text=True).stdout
    for line in out.split("\n"):
        w = line.split()
        if "tools/variety.py" in w and "run" in w and "python" in w[1]:
            return int(w[0])


bar = tqdm(total=total, bar_format="{desc} {percentage:3.0f}%|{bar}|{postfix}", dynamic_ncols=True)
shown, waiting = 0, 0
while True:
    lines = [l for l in LOG.read_text().split("\n") if l.strip()] if LOG.exists() else []
    for line in lines[shown:]:
        bar.write(line)
    shown = len(lines)
    if "VARIETYDONE" in lines:
        bar.n = total
        bar.set_description_str("All runs finished")
        bar.refresh()
        break
    seconds = elapsed()
    noise = subprocess.run(["pgrep", "-f", "tools/odometry_noise.py"], capture_output=True).returncode == 0
    if noise:
        bar.set_description_str("Odometry-noise test first (about 10 min), then 8 runs")
        bar.refresh()
        if "--once" in sys.argv:
            break
        time.sleep(2)
        continue
    waiting = waiting + 1 if seconds is None else 0
    if seconds is None and waiting < 15:
        time.sleep(2)
        continue
    if seconds is None:
        bar.write("The runs have failed or stopped.")
        break
    results = [l for l in lines if " seed " in l and "held-out" in l]
    spent = sum(int(l.rsplit(",", 1)[1].split()[0]) for l in results)
    k = min(len(results), len(RUNS) - 1)
    f, s = RUNS[k]
    bar.n = sum(EXPECTED[g] for g, _ in RUNS[:k]) + min(max(seconds - spent, 0), 0.97 * EXPECTED[f])
    bar.set_description_str(f"Run {k + 1}/{len(RUNS)} {'one drive' if f == 'one' else 'several drives, held-out group ' + f}, seed {s + 1}")
    bar.set_postfix_str(f"about {(total - bar.n) / 60:.0f} min left")
    bar.refresh()
    if "--once" in sys.argv:
        break
    time.sleep(2)
bar.close()
