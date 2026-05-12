#!/usr/bin/env bash
# Build llama-cpp-python from source with CUDA enabled and AVX-512 disabled.
#
# Why: abetlen's prebuilt cu124 wheels use AVX-512 (ZMM registers).
# WSL2 doesn't expose AVX-512 even on capable CPUs → SIGILL at import.
# Building from source with -DGGML_NATIVE=OFF + -DGGML_AVX512=OFF avoids this.
#
# Prerequisites (run once):
#   sudo apt-get update && sudo apt-get install -y cuda-toolkit-12-4
#
# Usage (from repo root):
#   bash scripts/build-llama-cuda.sh

set -euo pipefail

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"
LLAMA_VERSION="0.3.22"
# Ada Lovelace = sm_89 (RTX 4080 SUPER)
CUDA_ARCH="89"

if [[ ! -x "${CUDA_HOME}/bin/nvcc" ]]; then
  echo "ERROR: nvcc not found at ${CUDA_HOME}/bin/nvcc"
  echo "Install with: sudo apt-get install -y cuda-toolkit-12-4"
  exit 1
fi

echo "nvcc: $("${CUDA_HOME}/bin/nvcc" --version | head -1)"
echo "Building llama-cpp-python==${LLAMA_VERSION} with CUDA, no AVX-512..."

CUDA_HOME="${CUDA_HOME}" \
CMAKE_ARGS="-DGGML_CUDA=ON -DGGML_NATIVE=OFF -DGGML_AVX512=OFF -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}" \
  .venv/bin/pip install "llama-cpp-python==${LLAMA_VERSION}" \
    --no-binary llama-cpp-python \
    --force-reinstall \
    --index-url https://pypi.org/simple/

echo "Done. Test with:"
echo "  .venv/bin/python -c \"from llama_cpp import Llama; print('OK')\""
