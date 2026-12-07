#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export ROCR_VISIBLE_DEVICES=0 JAX_PLATFORMS=rocm
export XLA_PYTHON_CLIENT_MEM_FRACTION=.23 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=4 MUJOCO_GL=egl
export JAX_COMPILATION_CACHE_DIR="$PWD/.jax-cache"
run() {
    local name="$1" iterations="$2"
    shift 2
    mkdir -p "logs/$name"
    .venv/bin/python -u train.py --device cpu --seed 1 --num_envs 64 \
        --exp_name "$name" --max_iters "$iterations" "$@" > "logs/$name/console.log" 2>&1
}
run baseline 80
run shorter 40
run box_target_strong 80 --reward-scale box_target 40.0
run qpos_strong 80 --reward-scale robot_target_qpos 30.0
run floor_strong 80 --reward-scale no_floor_collision 2.5
