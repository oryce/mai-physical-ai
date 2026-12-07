#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export ROCR_VISIBLE_DEVICES=0 JAX_PLATFORMS=rocm
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-.80}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MUJOCO_GL=egl
export JAX_COMPILATION_CACHE_DIR="$PWD/.jax-cache"
run() {
    local variant="$1" num_envs="$2"
    shift 2
    local output="logs/$variant"
    if [[ -e "$output/console.log" ]]; then
        printf 'Run already has logs: %s\n' "$output" >&2
        return 1
    fi
    mkdir -p "$output"
    .venv/bin/python -u train.py --device cpu --seed 1 --num_envs "$num_envs" \
        --exp_name "$variant" --max_iters 1001 "$@" > "$output/console.log" 2>&1
}
case "${1:-}" in
    scale) run full_scale_64 64 ;;
    box) run full_box_target 4096 --reward-scale box_target 40.0 ;;
    qpos) run full_qpos 4096 --reward-scale robot_target_qpos 30.0 ;;
    floor) run full_floor 4096 --reward-scale no_floor_collision 2.5 ;;
    floor-rocm-retry) run full_floor_rocm_retry1 4096 --reward-scale no_floor_collision 2.5 ;;
    *) printf 'Usage: %s {scale|box|qpos|floor|floor-rocm-retry}\n' "$0" >&2; exit 2 ;;
esac
