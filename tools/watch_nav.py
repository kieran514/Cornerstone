"""Progress of the navigation runs. Read-only: Ctrl+C stops nothing."""
import sys
import time
from pathlib import Path

from tqdm import tqdm

L = Path(__file__).parent.parent / "experiments/selfteach/logs"
KM = {"0018": 2.2, "0033": 1.7, "0027": 3.7, "0020": 1.2, "0101": 1.3}
COST = dict(rtk=1, fixed=1, plain=2.3, gated=3.3)
jobs = (L / "nav_jobs.txt").read_text().strip().split("\n")
work = [KM[j.split()[0]] * COST[j.split()[1]] for j in jobs]
bar, seen = tqdm(total=round(sum(work), 1), bar_format="{percentage:3.0f}%|{bar}| {elapsed} watching, {postfix}"), 0
while True:
    lines = [l for l in (L / "nav.log").read_text().split("\n") if " photos, " in l or "FAILED" in l]
    for l in lines[seen:]:
        tqdm.write(l.split(" photos, ")[0].rsplit(":", 1)[0] + ": " + l.split("| ")[-1] if " photos, " in l else l)
    seen = len(lines)
    bar.n = sum(work[:seen])
    bar.set_postfix_str(f"{seen} of {len(jobs)} runs done" + (f", now {jobs[seen]}" if seen < len(jobs) else ""))
    bar.refresh()
    if seen >= len(jobs) or "FAILED" in "".join(lines) or "--once" in sys.argv:
        break
    time.sleep(5)
