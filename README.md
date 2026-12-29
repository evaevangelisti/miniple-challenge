# MiniPLE Challenge

Evaluate a higher AdamW peak learning rate on MiniPLE Challenge Track A.

## Installation

Requires Linux x86-64, Python 3.12, an RTX 3090, and a driver compatible with CUDA 12.8. Run these commands from the submission checkout to install the pinned [course model](https://github.com/spindro/miniple-challenge/blob/9d61d150b88e394cb5d67ce49965136ca7e7f387/model.py) and the [recorded environment](results/environment.txt).

```sh
git clone --branch v1.1.0 --single-branch https://github.com/spindro/miniple-challenge.git course
git -C course checkout --detach 9d61d150b88e394cb5d67ce49965136ca7e7f387
cd course
bash scripts/install.sh
.venv/bin/python -m pip install -r requirements-eval.txt
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r ../results/environment.txt
```

## Usage

Run the following commands from `course/`.

### Prepare the data

If the canonical corpus is already available in `data/ultrafineweb_3b`, skip to the checksum check.

```sh
python3.12 -m venv .venv-prepare
.venv-prepare/bin/python -m pip install -r ../scripts/requirements-prepare.txt
.venv-prepare/bin/python -u prepare_data.py --out-dir data/ultrafineweb_3b
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
.venv/bin/python train.py --data-dir data/ultrafineweb_3b --validate-data-only
```

### Train and evaluate

```sh
cp ../scripts/run-track-a-adamw-lr.sh .
bash run-track-a-adamw-lr.sh
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate.py \
  --checkpoint runs/trackA-3090-adamw-lr/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 8 \
  --out runs/trackA-3090-adamw-lr/evaluation.json
```

| Parameter | Value |
| --- | --- |
| AdamW peak learning rate | `0.00072` (baseline `0.00060`) |
| Muon peak learning rate | `0.00080` |
| Effective batch | 163,840 tokens |
| Training budget | 2,999,910,400 tokens |
| Seed | 1337 |
| Checkpoint interval | 250 updates |

The launcher verifies the data hashes, trains from scratch, and evaluates the final checkpoint. Use `bash run-track-a-adamw-lr.sh --resume` to resume your own interrupted run.

### Evaluate the submitted checkpoint

Place the submitted `final_l3_mix.pt` in `course/`.

```sh
sha256sum --check ../results/checkpoint.sha256
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate_loss.py \
  --checkpoint final_l3_mix.pt --data-dir baselines/validation \
  --device cuda --dtype bf16 --batch-size 20 --out submitted-validation.json
```

## Results

At 2,999,910,400 training tokens, validation CE decreased from 3.008244 to 3.004925 (ΔCE −0.003319).

[Validation curve](results/validation-curve.md) · [Frozen CE](results/validation.json) · [Zero-shot benchmarks](results/evaluation.json)
