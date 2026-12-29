#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source .venv/bin/activate
export OMP_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
export CUDA_VISIBLE_DEVICES=0

corpus=data/ultrafineweb_3b
run_directory=runs/trackA-3090-adamw-pr360-14336
source_directory=source-adamw-pr360-14336
resume_arguments=()
if [[ ${1:-} == --resume && $# == 1 ]]; then
    resume_arguments=(--resume "$run_directory/latest.pt")
elif (( $# != 0 )); then
    echo "Usage: bash run-track-a-adamw-pr360-14336.sh [--resume]" >&2
    exit 2
fi

if (( ${#resume_arguments[@]} == 0 )); then
    mkdir -p runs
    mkdir "$run_directory"
    cp run-track-a-adamw-pr360-14336.sh "$run_directory/launch.sh"
    cp initial-softmax-candidates.patch "$run_directory/"
    cp "$source_directory/sampled_softmax.py" "$run_directory/"
    cp "$corpus/metadata.json" "$run_directory/data-metadata.json"
    python -m pip freeze > "$run_directory/environment.txt"
    nvidia-smi > "$run_directory/gpu.txt"
    (
        cd "$corpus"
        sha256sum -c ../../baselines/3b/data.sha256
    ) | tee "$run_directory/data-check.txt"
fi

( time python -u "$source_directory/train.py" \
    --data-dir "$corpus" --out-dir "$run_directory" \
    --stage1-tokens 2100000000 --decay-tokens 900000000 \
    --mix-start-tokens 1500000000 \
    --micro-batch 20 --grad-accum 4 --seq-len 2048 \
    --lr 7.2e-4 --muon-lr 8e-4 --warmup-tokens 10000000 \
    --sampled-softmax pr360 --full-softmax-at-decay --dtype bf16 --attn flash --loss-backend liger \
    --compile --compile-mode max-autotune-no-cudagraphs \
    --eval-interval 250 --eval-sequences 128 --save-interval 250 \
    --seed 1337 "${resume_arguments[@]}" ) 2>&1 | tee -a "$run_directory/train.log"

python -u scripts/evaluate_loss.py \
    --checkpoint "$run_directory/final_l3_mix.pt" \
    --data-dir baselines/validation --device cuda --dtype bf16 --batch-size 20 \
    --out "$run_directory/validation.json" 2>&1 | tee -a "$run_directory/frozen-validation.log"
