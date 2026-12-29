# MiniPLE Challenge

Improve MiniPLE's validation cross-entropy at a fixed training budget by increasing AdamW's peak learning rate.

## Installation

Requires Linux x86-64, Python 3.12, an NVIDIA RTX 3090, and a driver compatible with PyTorch's CUDA 12.8 build. Run these commands from the submission checkout.

```sh
git clone --branch v1.1.0 --single-branch https://github.com/spindro/miniple-challenge.git course
git -C course checkout --detach 9d61d150b88e394cb5d67ce49965136ca7e7f387
cd course
bash scripts/install.sh
.venv/bin/python -m pip install -r requirements-eval.txt
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r ../results/environment.txt
```

The [pinned course release](https://github.com/spindro/miniple-challenge/tree/9d61d150b88e394cb5d67ce49965136ca7e7f387) provides the trainer, tokenizer, frozen validation set, and baseline. The [environment snapshot](results/environment.txt) records the packages used on the RTX 3090.

## Usage

### Prepare the training data

From `course/`, build the corpus in the preparation environment and verify its bytes before starting training. Skip preparation if the canonical corpus is already available at `data/ultrafineweb_3b`.

```sh
python3.12 -m venv .venv-prepare
.venv-prepare/bin/python -m pip install -r ../scripts/requirements-prepare.txt
.venv-prepare/bin/python -u prepare_data.py --out-dir data/ultrafineweb_3b
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
.venv/bin/python train.py --data-dir data/ultrafineweb_3b --validate-data-only
```

### Train and evaluate

From `course/`, copy the original launcher to the location it expects and start the run.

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

The launcher verifies the data hashes, starts from random initialization, and scores the final checkpoint with the frozen full-vocabulary evaluator. Use `bash run-track-a-adamw-lr.sh --resume` to resume your own interrupted reproduction.

### Evaluate the submitted checkpoint

Place the submitted `final_l3_mix.pt` from the course artifact storage in `course/`. From that directory, verify the artifact and run the frozen evaluation.

```sh
sha256sum --check ../results/checkpoint.sha256
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate_loss.py \
  --checkpoint final_l3_mix.pt --data-dir baselines/validation \
  --device cuda --dtype bf16 --batch-size 20 --out submitted-validation.json
```

## Results

| Configuration | Training tokens | Frozen CE | ΔCE |
| --- | ---: | ---: | ---: |
| Assignment baseline | 2,999,910,400 | 3.008244 | — |
| AdamW peak LR 0.00072 | 2,999,910,400 | **3.004925** | **−0.003319** |

The candidate uses 146,496,016 parameters and took 10 h 59 min 45 s on one RTX 3090. The comparison uses the frozen development set and seed 1337.

See the [equal-token CE table](results/validation-curve.md), [training plot](results/losses.svg), [raw metrics](results/metrics.jsonl), [frozen loss](results/validation.json), [four zero-shot benchmarks](results/evaluation.json), and [experiment ledger](results/experiments.md).

## License

MIT for the original submission files. The [course code and data references](https://github.com/spindro/miniple-challenge) are obtained separately.
