#!/bin/bash
# Build the Linux wheel: compile the C scorer (python/macboost/_infer.c) and
# package it as a py3-none-manylinux wheel. Runs INSIDE a
# quay.io/pypa/manylinux_2_28_{x86_64,aarch64} container with the repo
# mounted at /io (see the workflows); needs no Swift and no Metal.
#   docker run --rm -v "$PWD":/io quay.io/pypa/manylinux_2_28_aarch64 \
#       /io/scripts/build_linux_wheel.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ARCH=$(uname -m)
PY=${PY:-/opt/python/cp313-cp313/bin/python}

# No -ffast-math anywhere: the scorer's comparisons and rintf must be IEEE.
gcc -O2 -std=c99 -fPIC -shared -fvisibility=hidden -Wall -Wextra \
    -o python/macboost/libmacboost_infer.so python/macboost/_infer.c -lm
rm -f python/macboost/libmacboostc.dylib        # Metal core is Mac-only

cd python
rm -rf dist build raw ./*.egg-info
"$PY" -m pip install --quiet --upgrade build wheel
"$PY" -m build --wheel --outdir raw .
# The shared library is Python-version independent (ctypes, no CPython
# ABI), so keep the py3-none tag and only make the platform specific.
"$PY" -m wheel tags --remove --platform-tag "linux_${ARCH}" raw/*.whl
auditwheel repair --plat "manylinux_2_28_${ARCH}" -w dist raw/*.whl
rm -rf raw build ./*.egg-info
ls -la dist/
