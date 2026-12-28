"""Is this computer ready to map a street? Says what is missing and how to fix it.
python tools/check_mapping.py               looks only
python tools/check_mapping.py --download    also fetches the models that are missing"""
import argparse
import importlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import mapping_env

problems = []


def check(name, test):
    try:
        print(f"  ok       {name}{test() or ''}", flush=True)
    except (Exception, SystemExit) as e:
        lines = (str(e) or type(e).__name__).strip().splitlines()
        print(f"  MISSING  {name}: {lines[0][:160]}", flush=True)
        problems.append(name)


def program(name):
    if not shutil.which(name):
        raise RuntimeError("not installed (Ubuntu: sudo apt install ffmpeg)")


def gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch sees no NVIDIA GPU; every mapping step needs one")
    torch.zeros(1, device="cuda") + 1  # fails if this PyTorch build is too old for the card
    memory = torch.cuda.get_device_properties(0).total_memory / 2**30
    if memory < 11:
        raise RuntimeError(f"{memory:.0f} GB of GPU memory; 12 GB is the smallest tested")
    return f": {torch.cuda.get_device_name(0)}, {memory:.0f} GB"


def imports(python, code, env=None):
    r = subprocess.run([python, "-W", "ignore", "-c", code], capture_output=True, text=True, env=env)
    if r.returncode:
        raise RuntimeError((r.stderr.strip().splitlines() or ["failed"])[-1])


def reconstruction():
    python, env = mapping_env.mapanything()
    imports(python, "from mapanything.models import MapAnything; from mapanything.utils.image import load_images; import uniception, cv2", env)


def reconstruction_weights(download):
    python, env = mapping_env.mapanything()
    imports(python, f"from huggingface_hub import snapshot_download as s; s('facebook/map-anything-apache', local_files_only={not download})", env)


def compass():
    f = ROOT / "experiments/selfteach/autocompass_v2/best.pt"
    if not f.is_file():
        raise RuntimeError(f"{f.relative_to(ROOT)} is not there; tools/setup_mapping.sh downloads it")
    import torch

    torch.load(f, map_location="cpu", weights_only=True)["model"]


def hub_models(download):
    import torch

    hub = Path(torch.hub.get_dir())
    if not download and not (hub / "facebookresearch_dinov2_main").is_dir():
        raise RuntimeError("not downloaded yet; add --download")
    if download:
        from lightglue import ALIKED, LightGlue
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn

        mapping_env.dinov2_small()
        torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", verbose=False)
        ALIKED(), LightGlue(features="aliked")
        fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    print(f"Mapping setup ({sys.executable})")
    for name in ("ffmpeg", "ffprobe"):
        check(name, lambda name=name: program(name))
    check("GPU", gpu)
    for module in ("cv2", "scipy", "pydantic", "lightglue", "torchvision", "pytorch_lightning", "torchmetrics", "omegaconf", "rtree"):
        check(module, lambda module=module: importlib.import_module(module) and None)
    check("MapAnything", reconstruction)
    check("MapAnything weights", lambda: reconstruction_weights(a.download))
    check("bundle adjustment (pycolmap)", lambda: imports(mapping_env.ba_python(), "import pycolmap, scipy, cv2, torch; torch.cuda._compile_kernel"))
    check("Cornerstone-Compass v2 weights", compass)
    check("DINOv2, ALIKED, LightGlue and people/vehicle masking weights", lambda: hub_models(a.download))
    if problems:
        raise SystemExit(f"\n{len(problems)} missing. {mapping_env.HELP}")
    print("\nEverything is ready.")


if __name__ == "__main__":
    main()
