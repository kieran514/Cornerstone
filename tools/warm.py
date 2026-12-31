"""Run the mapping scripts for many streets in ONE process, so Python, torch and the networks load once instead of once per step.

The scripts stay ordinary scripts (python run_video.py ... still works). A worker runs them inside itself, one job at a time, and
whatever they ask for through kept() stays on the GPU for the next street. MapAnything alone takes longer to load than to run on one street.

    from warm import Worker
    w = Worker()
    print(w.run(["run_video.py", "--video", "drive.mp4", ...]))      # the script's output; RuntimeError if it failed
    w.close()

If a job runs out of GPU memory or kills the worker, it is run again the old way, in a fresh process with nothing else loaded.
"""
from __future__ import annotations

import gc
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_KEPT: dict = {}
_BYTES: dict = {}  # how much GPU memory each of them took
_OTHERS: dict = {}  # inside a worker: workers of other Pythons (a separate one for bundle adjustment, say)
_FRESH: dict = {}  # torch's settings in a new process
_inside = False  # True in a worker process


def kept(key, make):
    """make(), or in a worker the one made for an earlier street."""
    if not _inside:
        return make()
    if key not in _KEPT:
        before = _on_gpu()
        _KEPT[key] = make()
        _BYTES[key] = _on_gpu() - before
    return _KEPT[key]


def _on_gpu():
    torch = sys.modules.get("torch")
    return torch.cuda.memory_allocated() if torch is not None and torch.cuda.is_available() else 0


def others(key):
    """Bytes of GPU memory held by what is kept besides `key`: 0 outside a worker."""
    return sum(n for k, n in _BYTES.items() if k != key)


def run_script(python, argv, env=None):
    """Run a script of this repo with `python`: as its own process, or inside the worker if this is one. Raises if it fails."""
    if not _inside:
        subprocess.run([python, "-W", "ignore", *map(str, argv)], check=True, env=env)
    elif Path(python).absolute() == Path(sys.executable).absolute():  # not resolve(): a venv's python links to the system's
        _run_here([str(a) for a in argv], env)
    else:
        if python not in _OTHERS:
            _OTHERS[python] = Worker(python)
        print(_OTHERS[python].run(argv, env), flush=True)


def _torch_settings():
    """The settings of torch that hold for a whole process and change what networks give, as {name: (value, how to set it)}."""
    import torch

    cuda, cudnn = torch.backends.cuda, torch.backends.cudnn
    of = lambda where, name: (getattr(where, name), lambda v: setattr(where, name, v))
    return {
        "matmul precision": (torch.get_float32_matmul_precision(), torch.set_float32_matmul_precision),
        "matmul tf32": of(cuda.matmul, "allow_tf32"),  # after the precision, which sets this one too
        "conv tf32": of(cudnn, "allow_tf32"),
        "cudnn benchmark": of(cudnn, "benchmark"),
        "cudnn deterministic": of(cudnn, "deterministic"),
        "flash attention": (cuda.flash_sdp_enabled(), cuda.enable_flash_sdp),
        "memory-efficient attention": (cuda.mem_efficient_sdp_enabled(), cuda.enable_mem_efficient_sdp),
        "plain attention": (cuda.math_sdp_enabled(), cuda.enable_math_sdp),
        "dtype": (torch.get_default_dtype(), torch.set_default_dtype),
        "gradients": (torch.is_grad_enabled(), torch.set_grad_enabled),
        "threads": (torch.get_num_threads(), torch.set_num_threads),
    }


def _set_torch(values):
    for name, (now, set_it) in _torch_settings().items():
        if name in values and now != values[name]:
            set_it(values[name])


def _new_process_torch():
    """Torch as a new process has it. MapAnything switches on a less exact matrix product when it is imported, and that must not reach the next script."""
    try:
        import torch
    except ImportError:
        return None
    before = {name: value for name, (value, _) in _torch_settings().items()}
    if not _FRESH:  # the worker's first script: nothing has changed them yet
        _FRESH.update(before)
    _set_torch(_FRESH)
    return before


def _run_here(argv, env=None):
    """The script as __main__ in this process, with its own arguments, environment, folder on the path and torch settings."""
    before = sys.argv, sys.path[:], dict(os.environ)
    settings = _new_process_torch()
    try:
        if env is not None:
            os.environ.clear()
            os.environ.update(env)
        extra = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        sys.argv, sys.path[:0] = argv, [str(Path(argv[0]).resolve().parent), *extra]
        runpy.run_path(argv[0], run_name="__main__")
    except SystemExit as e:  # sys.exit() and sys.exit(0) are not failures
        if e.code not in (None, 0):
            raise
    finally:
        sys.argv, sys.path[:] = before[0], before[1]
        os.environ.clear()
        os.environ.update(before[2])
        if settings is not None:
            _set_torch(settings)


def _tidy():
    """Give back what the last job left; kept() networks stay."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def _serve():
    """One JSON job per line on stdin; one JSON answer per line on the original stdout. Everything a job prints goes to its log file."""
    global _inside
    _inside = True
    jobs, answers = os.fdopen(os.dup(0)), os.fdopen(os.dup(1), "w")
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)  # ffmpeg reads its stdin, and would swallow the next job
    for line in jobs:
        job = json.loads(line)
        log = os.open(job["log"], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.dup2(log, 1), os.dup2(log, 2)
        os.close(log)
        t, ok = time.time(), True
        try:
            _run_here(job["argv"], job["env"])
        except SystemExit as e:
            ok = False
            print(e.code, flush=True)
        except BaseException:  # the job's failure is its caller's business, not the worker's end
            ok = False
            traceback.print_exc()
        sys.stdout.flush(), sys.stderr.flush()
        _tidy()
        answers.write(json.dumps(dict(ok=ok, seconds=time.time() - t)) + "\n")
        answers.flush()
    for w in _OTHERS.values():
        w.close()


class Worker:
    def __init__(self, python=sys.executable):
        self.python, self.process, self.seconds = str(python), None, 0.0

    def _start(self, env):
        self.process = subprocess.Popen([self.python, "-W", "ignore", str(Path(__file__).resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT, env=env)

    def run(self, argv, env=None, clean=None):
        """Everything the script printed. self.seconds is how long it took. argv[0] is the script, from the repo's top folder.
        clean: the folder it makes. A second try starts without it: going on from half of it gives a slightly different result."""
        argv, env = [str(a) for a in argv], dict(os.environ if env is None else env)
        t = time.time()
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "log"
            if self.process is None or self.process.poll() is not None:
                self._start(env)
            try:
                self.process.stdin.write(json.dumps(dict(argv=argv, env=env, log=str(log))) + "\n")
                self.process.stdin.flush()
                answer = self.process.stdout.readline()
            except (BrokenPipeError, OSError):
                answer = ""
            said = log.read_text(errors="replace") if log.exists() else ""
        ok = bool(answer) and json.loads(answer)["ok"]
        if not ok and (not answer or "out of memory" in said.lower()):
            self.close()  # frees the GPU
            print(f"  {argv[0]}: {'out of GPU memory' if answer else 'the worker stopped'}; trying again in a fresh process", flush=True)
            if clean:
                shutil.rmtree(clean, ignore_errors=True)
            r = subprocess.run([self.python, "-W", "ignore", *argv], env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            ok, said = r.returncode == 0, r.stdout
        self.seconds = time.time() - t
        if not ok:
            raise RuntimeError(f"{argv[0]} failed:\n" + "\n".join(said.strip().splitlines()[-8:]))
        return said

    def close(self):
        if self.process is None:
            return
        try:
            self.process.stdin.close()
            self.process.wait(20)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()
        self.process = None


if __name__ == "__main__":
    sys.modules["warm"] = sys.modules["__main__"]  # scripts that import warm get this one, with what it keeps
    _serve()
