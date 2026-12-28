"""Where the mapping steps find their Python and model code.

tools/setup_mapping.sh makes .venv-mapping, and .venv-ba for bundle adjustment. To use your own instead, set these in the
shell, or in local_paths.json at the top of the repo (git-ignored):
  MAPANYTHING_PY    Python with MapAnything and UniCeption       (run_video.py step 2)
  MAPANYTHING_REPO  a MapAnything source folder, if not installed
  BA_PYTHON         Python with pycolmap and torch 2.14          (vps/whole_walk.py, vps/refine.py)"""
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL = ROOT / "local_paths.json"
HELP = "Set up mapping with: bash tools/setup_mapping.sh   (then: source .venv-mapping/bin/activate)"


def setting(name):
    """From the shell, else from local_paths.json, else None."""
    if os.environ.get(name):
        return os.environ[name]
    return json.loads(LOCAL.read_text()).get(name) if LOCAL.exists() else None


def ba_python():
    """The Python for bundle adjustment: BA_PYTHON, else .venv-ba."""
    made = ROOT / ".venv-ba/bin/python"
    return str(made) if made.is_file() and not setting("BA_PYTHON") else python_with("pycolmap", "BA_PYTHON")


def python_with(module, name):
    """A Python that can import `module`: the one set as `name`, else this one."""
    chosen = setting(name)
    if chosen:
        if not Path(chosen).expanduser().is_file():
            raise SystemExit(f"{name} points to {chosen}, which does not exist.\n{HELP}")
        return str(Path(chosen).expanduser())
    if importlib.util.find_spec(module) is None:
        raise SystemExit(f"This step needs the Python package '{module}', and it is not installed here.\n{HELP}")
    return sys.executable


def mapanything():
    """(python, environment) to run tools/mapanything_loop.py with."""
    repo = setting("MAPANYTHING_REPO")
    if repo and not (Path(repo).expanduser() / "mapanything").is_dir():
        raise SystemExit(f"MAPANYTHING_REPO points to {repo}, which has no mapanything folder.\n{HELP}")
    if repo and not setting("MAPANYTHING_PY"):
        python = sys.executable
    else:
        python = python_with("mapanything", "MAPANYTHING_PY")
    env = dict(os.environ)
    if repo:
        env["PYTHONPATH"] = os.pathsep.join(q for q in (str(Path(repo).expanduser()), env.get("PYTHONPATH", "")) if q)
    return python, env


def dinov2_small():
    """DINOv2 ViT-S/14 from torch.hub: the downloaded copy if there is one (works offline), else downloaded once."""
    import torch

    copy = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    if copy.is_dir():
        return torch.hub.load(str(copy), "dinov2_vits14", source="local", verbose=False)
    return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
