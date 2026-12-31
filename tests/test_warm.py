"""The worker that runs the mapping scripts for many streets in one process (tools/warm.py)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from warm import Worker, kept


@pytest.fixture
def worker():
    w = Worker()
    yield w
    w.close()


def script(folder, text, name="job.py"):
    f = folder / name
    f.write_text(text)
    return f


LOADS = "import os, sys; from warm import kept; print(kept('net', lambda: print('LOADED') or os.getpid()), sys.argv[1:])"


def test_networks_load_once_for_all_streets(worker, tmp_path):
    f = script(tmp_path, LOADS)
    first, second = worker.run([f, "a", 1]), worker.run([f, "b"])
    assert "LOADED" in first and "['a', '1']" in first
    assert "LOADED" not in second and "['b']" in second
    assert first.splitlines()[-1].split()[0] == second.split()[0] != str(os.getpid())


def test_scripts_still_load_for_themselves_outside_a_worker():
    made = []
    kept("x", lambda: made.append(1)), kept("x", lambda: made.append(1))
    assert len(made) == 2


def test_failed_street_does_not_stop_the_next(worker, tmp_path):
    with pytest.raises(RuntimeError, match="map refused"):
        worker.run([script(tmp_path, "raise SystemExit('map refused')")])
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        worker.run([script(tmp_path, "1 / 0")])
    pid = worker.process.pid
    assert "fine" in worker.run([script(tmp_path, "print('fine'); raise SystemExit(0)")])
    assert worker.process.pid == pid


def test_nothing_leaks_from_one_job_to_the_next(worker, tmp_path):
    f = script(tmp_path, "import os, sys; print(os.environ.get('HEAL'), sys.argv[1:], 'left' in globals(), str(sys.path).count('elsewhere')); left = 1; os.environ['HEAL'] = 'x'; sys.path.append('elsewhere')")
    assert worker.run([f, "one"], {**os.environ, "HEAL": "1"}).split("\n")[0] == "1 ['one'] False 0"
    assert worker.run([f]).split("\n")[0] == "None [] False 0"


def test_output_of_programs_the_script_starts_is_returned_too(worker, tmp_path):
    f = script(tmp_path, "import subprocess; print('before', flush=True); subprocess.run(['echo', 'from a program'], check=True)")
    assert worker.run([f]) == "before\nfrom a program\n"


@pytest.mark.parametrize("trouble", ["os._exit(9)", "raise RuntimeError('CUDA out of memory')"])
def test_crash_or_full_gpu_is_tried_again_in_a_fresh_process(worker, tmp_path, trouble):
    f = script(tmp_path, f"import os, sys\nif 'warm' in sys.modules: {trouble}\nprint('done alone')")
    assert "done alone" in worker.run([f])
    assert worker.process is None  # its networks are off the GPU
    assert "ok" in worker.run([script(tmp_path, "print('ok')", "next.py")])  # and it starts again for the next street


def test_scripts_inside_scripts_run_in_the_same_worker(worker, tmp_path):
    inner = script(tmp_path, "import os, beside; print('inner', os.getpid(), beside.x, os.environ['A'])", "inner.py")
    script(tmp_path, "x = 7", "beside.py")
    outer = script(tmp_path, f"import os, sys; from warm import run_script; print('outer', os.getpid()); run_script(sys.executable, [{str(inner)!r}], {{**os.environ, 'A': 'b'}}); print('A' in os.environ)")
    said = worker.run([outer]).split()
    assert said[0] == "outer" and said[2] == "inner" and said[1] == said[3] and said[4:] == ["7", "b", "False"]


def test_run_script_outside_a_worker_is_an_ordinary_process(tmp_path):
    import subprocess
    from warm import run_script

    with pytest.raises(subprocess.CalledProcessError):
        run_script(sys.executable, [script(tmp_path, "raise SystemExit('no')")])


def test_a_program_that_reads_stdin_does_not_swallow_the_next_job(worker, tmp_path):
    f = script(tmp_path, "import subprocess, sys; print(repr(subprocess.run(['cat'], capture_output=True, text=True).stdout), repr(sys.stdin.read()))")
    assert worker.run([f]) == "'' ''\n"
    assert worker.run([f]) == "'' ''\n"


def test_memory_of_the_other_kept_networks_is_known(worker, tmp_path):
    """MapAnything's batch size follows the free GPU memory, and changes its result: it must not see what else is kept."""
    fake = "import sys, types; import warm; c = types.SimpleNamespace(n=0, is_available=lambda: True, is_initialized=lambda: False); c.memory_allocated = lambda: c.n; real = sys.modules.get('torch'); sys.modules['torch'] = types.SimpleNamespace(cuda=c)\n"
    f = script(tmp_path, fake + "def load(b): c.n += b; return b\nwarm.kept('mapanything', lambda: load(100)); warm.kept('eyes', lambda: load(7)); warm.kept('eyes', lambda: load(7)); warm.kept('compass', lambda: load(5)); print(warm.others('mapanything'))\nif real: sys.modules['torch'] = real")
    assert worker.run([f]).strip() == "12"
    import warm
    assert warm.others("mapanything") == 0


def test_second_try_starts_without_what_the_first_left(worker, tmp_path):
    f = script(tmp_path, "import os, sys; from pathlib import Path; d = Path(sys.argv[1]); print('found', d.exists()); d.mkdir(exist_ok=True); 'warm' in sys.modules and sys.modules['warm']._inside and os._exit(1)")
    assert "found False" in worker.run([f, tmp_path / "scene"], clean=tmp_path / "scene")
    assert "found True" in worker.run([f, tmp_path / "scene"])


def test_torch_settings_do_not_reach_the_next_script(worker, tmp_path):
    """MapAnything switches on a less exact matrix product when it is imported. Left on, it changed every tile."""
    pytest.importorskip("torch")
    show = "print(torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision(), torch.is_grad_enabled(), torch.get_default_dtype(), torch.get_num_threads())"
    look = script(tmp_path, "import torch; " + show, "look.py")
    spoil = script(tmp_path, "import torch; torch.backends.cuda.matmul.allow_tf32 = True; torch.set_grad_enabled(False); torch.set_default_dtype(torch.float64); torch.set_num_threads(1)", "spoil.py")
    fresh = subprocess.run([sys.executable, str(look)], capture_output=True, text=True, check=True).stdout.strip()
    worker.run([spoil])
    assert worker.run([look]).strip() == fresh
    outer = script(tmp_path, f"import sys, torch; from warm import run_script; run_script(sys.executable, [{str(spoil)!r}]); " + show, "outer.py")
    assert worker.run([outer]).strip() == fresh  # a script inside a script does not spoil the one around it either
