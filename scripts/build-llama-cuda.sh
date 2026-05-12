#!/usr/bin/env bash
# Build llama-cpp-python from source with CUDA enabled and AVX-512 disabled.
#
# Why two flags:
#   -DGGML_AVX512=OFF + -DGGML_NATIVE=OFF
#     abetlen's prebuilt cu124 wheels use AVX-512 (ZMM registers) which WSL2
#     doesn't expose -> SIGILL at Llama() init. Building without AVX-512 fixes it.
#
# Why cuda-toolkit-12-8 specifically (not 12-4 or 12-5):
#   CMake's FindCUDAToolkit probes /usr/lib/wsl/lib/libcuda.so (the WSL CUDA
#   shim) for the system CUDA version and gets back 12.8.93 — regardless of
#   what toolkit you have installed. It then looks for libcudart.so.12.8 in
#   the toolkit's lib64. Installing cuda-toolkit-12-8 puts libcudart where
#   cmake expects it. (12-5 or 12-4 would give "missing CUDA_CUDART".)
#
# Prerequisites (run once):
#   wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
#   sudo dpkg -i cuda-keyring_1.1-1_all.deb
#   sudo apt-get update && sudo apt-get install -y cuda-toolkit-12-8
#
# Usage (from repo root):
#   bash scripts/build-llama-cuda.sh

set -euo pipefail

LLAMA_VERSION="0.3.22"
# Ada Lovelace = sm_89 (RTX 4080 SUPER)
CUDA_ARCH="89"

# Prefer the 12.8 toolkit if installed (matches WSL2 shim version).
# Falls back to whatever cuda-1?.? is highest otherwise.
if [[ -z "${CUDA_HOME:-}" ]]; then
  if [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then
    CUDA_HOME=/usr/local/cuda-12.8
  else
    CUDA_HOME=$(ls -d /usr/local/cuda-1?.* 2>/dev/null | sort -V | tail -1 || true)
  fi
fi

if [[ -z "${CUDA_HOME:-}" || ! -x "${CUDA_HOME}/bin/nvcc" ]]; then
  echo "ERROR: nvcc not found."
  echo "  sudo apt-get install -y cuda-toolkit-12-8"
  exit 1
fi

# Warn if toolkit version != WSL shim version (cmake will fail later).
TOOLKIT_VER=$("${CUDA_HOME}/bin/nvcc" --version | grep -oP 'release \K[0-9]+\.[0-9]+')
if [[ "${TOOLKIT_VER}" != "12.8" ]]; then
  echo "WARNING: toolkit is ${TOOLKIT_VER} but WSL2 cmake will look for 12.8 libs."
  echo "         If build fails with 'missing CUDA_CUDART', install cuda-toolkit-12-8."
fi

echo "CUDA_HOME: ${CUDA_HOME}"
echo "nvcc:      $("${CUDA_HOME}/bin/nvcc" --version | grep release)"
echo "Building llama-cpp-python==${LLAMA_VERSION} with CUDA (sm_${CUDA_ARCH}), no AVX-512..."

# uv caches built wheels; clear so we don't reinstall a stale CPU-only build.
uv cache clean llama-cpp-python 2>/dev/null || true

export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export CUDA_PATH="${CUDA_HOME}"
export CUDACXX="${CUDA_HOME}/bin/nvcc"

CMAKE_ARGS="-DGGML_CUDA=ON -DGGML_NATIVE=OFF -DGGML_AVX512=OFF -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}" \
UV_NO_CACHE=1 \
  uv pip install "llama-cpp-python==${LLAMA_VERSION}" \
    --no-binary llama-cpp-python \
    --reinstall

echo ""
echo "Done. Verify GPU is detected:"
echo "  .venv/bin/python -c \"from llama_cpp import Llama; llm = Llama('models/Qwen2.5-7B-Instruct-Q4_K_M.gguf', n_gpu_layers=1, n_ctx=128, verbose=True)\""
