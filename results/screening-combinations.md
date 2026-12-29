# Combinations

We chose five promising changes so we could test every combination in 32 runs per scale.

Baseline CE was 7.07885 for pilot and 5.21962 for large.

| Changes | Pilot ΔCE | Large ΔCE |
|---|---:|---:|
| Half batch, higher AdamW LR, double warmup, full softmax | -0.15843 | -0.25255 |
| Half batch, higher AdamW LR, double warmup, full softmax, evenly spaced global layers, no attention sinks, hard MTP, top-1 MoE | -0.16537 | -0.24346 |
| Half batch, higher AdamW LR, double warmup, full softmax, evenly spaced global layers | -0.15834 | -0.23637 |
| Half batch, higher AdamW LR, full softmax | -0.16026 | -0.22922 |
| Evenly spaced global layers, double warmup | +0.00415 | +0.00989 |
