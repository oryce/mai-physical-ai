#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
usage=/sys/class/drm/card1/device/mem_info_vram_used
capacity=/sys/class/drm/card1/device/mem_info_vram_total
output=logs/full_qpos
bc_active() {
    ps -eo args= | awk '/^[^ ]*python([0-9.]*)? -u train_bc[.]py( |$)/ {found=1} END {exit !found}'
}
until ! bc_active && (( $(<"$usage") <= $(<"$capacity") * 23 / 100 )); do
    sleep 30
done
# Confirm the GPU stayed available between training processes.
sleep 30
while bc_active || (( $(<"$usage") > $(<"$capacity") * 23 / 100 )); do
    sleep 30
done
mkdir -p "$output"
if [[ -e "$output/console.log" ]]; then
    printf 'Run already has logs: %s\n' "$output" >&2
    exit 1
fi
printf 'time,used_bytes\n%s,%s\n' "$(date -Is)" "$(<"$usage")" > "$output/vram.csv"
PRACTICE2_RECORD_NONFINITE=1 XLA_PYTHON_CLIENT_MEM_FRACTION=.75 JAX_LOG_COMPILES=true bash run_full.sh qpos &
trainer=$!
trap 'kill "$trainer" 2>/dev/null || true' EXIT
while kill -0 "$trainer" 2>/dev/null; do
    printf '%s,%s\n' "$(date -Is)" "$(<"$usage")" >> "$output/vram.csv"
    if [[ ! -s "$output/warm_throughput.json" ]] && [[ -s "$output/config.json" ]]; then
        if data=$(.venv/bin/python warm_throughput.py "$output" 2>/dev/null); then
            printf '%s\n' "$data" > "$output/warm_throughput.json"
        fi
    fi
    sleep 4
done
wait "$trainer"
