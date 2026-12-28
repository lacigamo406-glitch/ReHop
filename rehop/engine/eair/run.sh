#!/usr/bin/env bash
set -euo pipefail
umask 077
here="$(cd -- "$(dirname -- "$0")" && pwd)"
: "${JOB:?Set JOB to an absolute directory with test_inputs.json}"
: "${SEVEN:?Set SEVEN to the local reader checkpoint directory}"
: "${CONTRIEVER:?Set CONTRIEVER to the local retriever directory}"
: "${CUDA_VISIBLE_DEVICES:?Select one GPU}"
[[ "$JOB" == /* && -f "$JOB/test_inputs.json" && -d "$SEVEN" && -d "$CONTRIEVER" ]]
exec 9>"$JOB/eair.lock"
flock -n 9 || exit 73
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RUN_INPUTS="$JOB/test_inputs.json"
exec "${PYTHON:-python3}" -Bu "$here/plain.py"
