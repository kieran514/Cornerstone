"""Live progress of the experiments. Read-only: closing it does not stop them.

The position within a run is estimated from its typical duration.
"""
import subprocess
import sys
import time
from pathlib import Path

from tqdm import tqdm

OUT = Path(__file__).parent.parent / "experiments/selfteach"
STAGES = []  # name, seconds, text of the process, file and time after which it is done
for run in ("gt2_unf_0", "fused2_unf_0", "gt2_unf_1", "fused2_unf_1"):
    STAGES += [(f"train {run}", 260), (f"eval {run}", 220)]
total = sum(s for _, s in STAGES)


def current():
    """Name and seconds since the start of the current run."""
    out = subprocess.run(["ps", "-eo", "etimes,args"], capture_output=True, text=True)
    for line in out.stdout.split("\n"):
        w = line.split()
        if len(w) < 3 or "python" not in w[1]:
            continue
        if "tools/check_unfrozen.py" in w:
            return "check", int(w[0])
        if "tools/selfteach.py" in w:
            k = w.index("tools/selfteach.py") + 1
            name = w[k]
            if "--arm" in w:
                seed = w[w.index("--seed") + 1] if "--seed" in w else "0"
                name += f" {w[w.index('--arm') + 1]}_{seed}"
            return name, int(w[0])
    return None, 0


def logs():
    files = [OUT / "logs/queue3.log"]
    text = "".join(f.read_text() for f in files if f.exists())
    return [l for l in text.split("\n") if l.strip()]


bar = tqdm(total=total, bar_format="{desc} {percentage:3.0f}%|{bar}|{postfix}", dynamic_ncols=True)
shown, idle, names = 0, 0, [n for n, _ in STAGES]
while True:
    lines = logs()
    for line in lines[shown:]:
        bar.write(line)
    shown = len(lines)
    if "QUEUEDONE" in lines:
        bar.n = total
        bar.set_description_str("All runs finished")
        bar.refresh()
        break
    name, seconds = current()
    idle = 0 if name in names else idle + 1
    if any("FAILED" in l for l in lines) or idle > 30:
        bar.write("A run has failed or stopped.")
        break
    if name in names:
        k = names.index(name)
        bar.n = sum(s for _, s in STAGES[:k]) + min(seconds, 0.97 * STAGES[k][1])
        bar.set_description_str(f"Step {k + 1}/{len(STAGES)} {name}")
        bar.set_postfix_str(f"about {(total - bar.n) / 60:.0f} min left")
        bar.refresh()
    if "--once" in sys.argv:
        break
    time.sleep(2)
bar.close()
