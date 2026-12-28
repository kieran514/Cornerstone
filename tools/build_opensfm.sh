#!/usr/bin/env bash
# Build OpenSfM (needed only by prepare_mgl.sh) into .conda-prep. Usage: build_opensfm.sh <OpenSfM checkout>
# Checkout: https://github.com/mapillary/OpenSfM at e1e288039273fe1b2bcab609db167c9b1440e944 with submodules
# and tools/opensfm.patch applied. Environment: mamba env create -p .conda-prep -f <checkout>/conda.yml
set -euo pipefail
E="$(cd "$(dirname "$0")/.." && pwd)/.conda-prep"
export PATH="$E/bin:$PATH" CONDA_PREFIX="$E" CMAKE_PREFIX_PATH="$E" PYTHONNOUSERSITE=1
export CXX="$E/bin/x86_64-conda-linux-gnu-g++" CC="$E/bin/x86_64-conda-linux-gnu-cc" CMAKE_BUILD_PARALLEL_LEVEL=10
export CPLUS_INCLUDE_PATH="$E/include:$E/include/eigen3" LIBRARY_PATH="$E/lib" LDFLAGS="-Wl,-rpath,$E/lib -L$E/lib"
uv pip install --python "$E/bin/python" "setuptools<75" wheel "torch==2.5.1+cpu" "torchvision==0.20.1+cpu" "numpy<2" "pytorch-lightning<2.5" torchmetrics omegaconf hydra-core Pillow tqdm matplotlib "plotly<6" scipy lxml rtree httpx aiolimiter scikit-learn "urllib3>=2" requests scikit-build-core pybind11 ninja --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
cd "$1" && uv pip install --python "$E/bin/python" --reinstall-package opensfm --no-build-isolation .
