#!/usr/bin/env bash
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
: "${JOB:?job directory required}"
test -s "$JOB/test_inputs.json" && test -s "$JOB/front.json" || exit 66
worker="$(cd "$(dirname "$0")" && pwd)"
mode="${1:-full}"
exec 9>>"$JOB/post.lock"
flock -n 9 || exit 73
case "$mode" in
    front_only|full_only|full|no_search) ;;
    *) echo "expected front_only, full_only, full or no_search" >&2; exit 64 ;;
esac
"${PYTHON:-python3}" -Bu "$worker/post_cpu.py" "$mode"
if [[ "$mode" != front_only ]]; then
    "${PYTHON:-python3}" -Bu "$worker/post_gpu.py" "$mode"
fi
