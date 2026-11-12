#!/bin/bash
# Setup script for this project's Claude Code cloud environment (CPU only, no GPU).
# Paste the whole file into the environment's "Setup script" box on claude.ai/code.
# It should finish in under ~5 minutes so the environment can be cached.
# Not tested in the cloud yet: if an install fails, fix this file and paste it again.

export PIP_BREAK_SYSTEM_PACKAGES=1      # Ubuntu 24.04 system Python is "externally managed"
export PIP_DISABLE_PIP_VERSION_CHECK=1
PIP="python3 -m pip install --quiet"

# CPU-only PyTorch: much smaller than the default CUDA wheels.
$PIP --index-url https://download.pytorch.org/whl/cpu torch torchvision || true
$PIP ultralytics transformers onnx onnxruntime pandas matplotlib tqdm requests || true

# The VM has no display: swap in headless OpenCV so cv2 imports without libGL.
python3 -m pip uninstall -y -q opencv-python || true
$PIP opencv-python-headless || true

python3 -c "import torch, ultralytics, cv2; print('torch', torch.__version__, '| ultralytics', ultralytics.__version__, '| cv2', cv2.__version__)" || true
exit 0
