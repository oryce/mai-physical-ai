#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export ROCR_VISIBLE_DEVICES=0 JAX_PLATFORMS=rocm
export XLA_PYTHON_CLIENT_MEM_FRACTION=.23 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=4 MUJOCO_GL=egl
export JAX_COMPILATION_CACHE_DIR="$PWD/.jax-cache"
.venv/bin/python -u evaluate.py logs/baseline/model_79.pt logs/shorter/model_39.pt \
    logs/box_target_strong/model_79.pt logs/qpos_strong/model_79.pt logs/floor_strong/model_79.pt \
    logs/default_reference/model_1000.pt
