# Experiment Ledger

All listed full runs trained on one RTX 3090 for 2,999,910,400 tokens. The official baseline CE was 3.008244.

| Configuration | Frozen CE | ΔCE | Training hours |
| --- | ---: | ---: | ---: |
| Combined changes | 3.012717 | +0.004473 | 12.23 |
| Half batch | 3.011656 | +0.003412 | 11.24 |
| AdamW 0.00072 + full softmax from the first update | 3.006923 | -0.001321 | 11.95 |
| AdamW 0.00072 + 14,336 initial sampled-softmax candidates | 3.004865 | -0.003379 | 11.12 |
| AdamW 0.00072 (submitted) | 3.004925 | -0.003319 | 11.00 |
| AdamW 0.00072 + 14,336 candidates + top-1 MoE | 3.008133 | -0.000111 | 11.05 |

The listed full runs account for about 68.58 training GPU-hours. The candidate-count and MoE timings use the trainer log boundary. The total excludes data preparation, interrupted setup attempts, evaluations, and local screening. The MoE row records the remote frozen result. Its raw full-run log is unavailable in this checkout.

Proxy experiments used shorter token budgets and different batch geometry. The [individual screen](screening.md) and [selected combinations](screening-combinations.md) include negative and positive results. The proxy deltas are relative to their own controls.
