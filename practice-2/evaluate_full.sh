#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export ROCR_VISIBLE_DEVICES=0 JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export XLA_PYTHON_CLIENT_MEM_FRACTION=.23 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=3 MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=true
export JAX_COMPILATION_CACHE_DIR="$PWD/.jax-cache"
if (( $# == 0 )); then
    set -- logs/full_scale_64/model_1000.pt logs/full_box_target_retry1/model_1000.pt \
        logs/full_qpos/model_1000.pt logs/full_floor_rocm_retry1/model_1000.pt
fi
.venv/bin/python -u evaluate.py "$@"
