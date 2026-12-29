# MiniPLE Challenge

Evaluate a higher AdamW peak learning rate on MiniPLE Challenge Track A.

## Installation

Requires Linux x86-64, Python 3.12, and an RTX 3090. Follow the [setup instructions](docs/reproduction.md#installation) to install the pinned course code and [prepare the training data](docs/reproduction.md#prepare-the-training-data).

## Usage

```sh
cd course
cp ../scripts/run-track-a-adamw-lr.sh .
bash run-track-a-adamw-lr.sh
```

The run uses the [course model](https://github.com/spindro/miniple-challenge/blob/9d61d150b88e394cb5d67ce49965136ca7e7f387/model.py) with AdamW's peak learning rate raised from `0.00060` to `0.00072`. At 2,999,910,400 training tokens, validation CE decreased from 3.008244 to 3.004925 (ΔCE −0.003319).

[Validation results](results/validation-curve.md) · [Checkpoint evaluation](docs/reproduction.md#evaluate-the-submitted-checkpoint) · [MIT license](LICENSE)
