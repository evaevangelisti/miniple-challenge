#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source .venv/bin/activate
export OMP_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
export CUDA_VISIBLE_DEVICES=0

corpus=data/ultrafineweb_3b
run_directory=runs/trackA-3090
resume_arguments=()
if [[ ${1:-} == --resume && $# == 1 ]]; then
    resume_arguments=(--resume "$run_directory/latest.pt")
elif (( $# != 0 )); then
    echo "Usage: bash run-track-a.sh [--resume]" >&2
    exit 2
fi

if (( ${#resume_arguments[@]} == 0 )); then
    mkdir -p runs
    mkdir "$run_directory"
    cp run-track-a.sh "$run_directory/launch.sh"
    cp "$corpus/metadata.json" "$run_directory/data-metadata.json"
    python -m pip freeze > "$run_directory/environment.txt"
    nvidia-smi > "$run_directory/gpu.txt"
    (
        cd "$corpus"
        sha256sum -c ../../baselines/3b/data.sha256
    ) | tee "$run_directory/data-check.txt"
fi

python -u train.py \
    --data-dir "$corpus" --out-dir "$run_directory" \
    --stage1-tokens 2100000000 --decay-tokens 900000000 \
    --mix-start-tokens 1500000000 \
    --micro-batch 20 --grad-accum 2 --seq-len 2048 \
    --lr 7.2e-4 --muon-lr 8e-4 --warmup-tokens 20316160 \
    --sampled-softmax off --dtype bf16 --attn flash --loss-backend liger \
    --compile --compile-mode max-autotune-no-cudagraphs \
    --eval-interval 500 --eval-sequences 128 --save-interval 500 \
    --seed 1337 "${resume_arguments[@]}" 2>&1 | tee -a "$run_directory/train.log"
