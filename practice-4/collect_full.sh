#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/ap-physiclaai-4"
export DRI_PRIME=pci-0000_12_00_0 HIP_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
device=/sys/bus/pci/devices/0000:12:00.0
limit=$(<"$device/mem_info_vram_total")
for split in train_10k eval; do
    if [[ -e "dataset/$split" ]]; then
        printf 'Dataset already exists: %s\n' "$split" >&2
        exit 1
    fi
done
for split in train_10k eval; do
    if [[ "$split" == train_10k ]]; then
        episodes=10000 seed=42
    else
        episodes=200 seed=100
    fi
    log="../evidence/collect-$split.log"
    command=(../.venv/bin/python -u ../run_egl.py collect_data.py --device cpu
        --checkpoint checkpoints/rl_expert.pt --num_episodes "$episodes"
        --save_dir "dataset/$split" --only_success --seed "$seed" --format lerobot)
    {
        printf 'Started %s, DRI_PRIME=%s, iGPU VRAM limit=%s bytes\n' "$(date -Is)" "$DRI_PRIME" "$limit"
        printf '%q ' "${command[@]}"
        printf '\n'
    } > "$log"
    "${command[@]}" >> "$log" 2>&1 &
    pid=$!
    peak=0
    while kill -0 "$pid" 2>/dev/null; do
        used=$(<"$device/mem_info_vram_used")
        if (( used > peak )); then
            peak=$used
            printf '%s iGPU VRAM high-water mark %s bytes\n' "$(date -Is)" "$peak" >> "../evidence/collect-$split-vram.log"
        fi
        if (( used >= limit )); then
            printf 'iGPU VRAM reached capacity. Stopping collection PID %s.\n' "$pid" | tee -a "$log"
            kill -INT "$pid"
            wait "$pid" || true
            exit 1
        fi
        sleep 1
    done
    wait "$pid"
done
