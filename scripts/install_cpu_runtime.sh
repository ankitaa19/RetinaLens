#!/usr/bin/env sh
# Resolve ordinary packages from PyPI, then install only Torch wheels from the
# official PyTorch CPU index. Avoids searching that wheel index for filelock.
set -eu
PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" -m pip install --upgrade -c constraints.txt "setuptools>=84.2.1" "filelock>=4.3.3"
"$PYTHON_BIN" -m pip install -c constraints.txt -r requirements-runtime-base.txt
"$PYTHON_BIN" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu \
  "torch==2.15.0" "torchvision==0.29.2"
"$PYTHON_BIN" -m pip check
