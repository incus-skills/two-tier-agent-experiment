#!/usr/bin/env bash
set -euo pipefail
command -v nvidia-smi >/dev/null || { echo "nvidia-smi is required" >&2; exit 2; }
output="${1:-results/vram.csv}"
mkdir -p "$(dirname "$output")"
printf 'timestamp_utc,memory_used_mib\n' > "$output"
while true; do
  timestamp="$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ)"
  memory="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  printf '%s,%s\n' "$timestamp" "$memory" >> "$output"
  sleep 0.1
done
