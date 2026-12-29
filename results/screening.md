# Experiments

- Cut PLE width from 8 to 6 and widened the FFN from 384 to 640.\
  ΔCE +0.01346
- Cut PLE width from 8 to 6 with the FFN at 384.\
  ΔCE +0.01733
- Moved the switch to full softmax from 71.9% to 57.0% of training.\
  ΔCE -0.00208
- Used full softmax from the first update.\
  ΔCE -0.03709
- Lowered the Muon peak learning rate from 8e-4 to 6.4e-4.\
  ΔCE -0.00074
- Raised the Muon peak learning rate from 8e-4 to 9.6e-4.\
  ΔCE -0.00132
- Raised the AdamW peak learning rate from 6e-4 to 7.2e-4.\
  ΔCE -0.04047
- Raised the AdamW peak learning rate from 6e-4 to 7.2e-4 at 18 layers.\
  ΔCE -0.03695
- Enabled RoPE in the global attention layers.\
  ΔCE +0.06027
- Widened the local attention window from 256 to 512 tokens.\
  ΔCE +0.01348
- Moved global attention from layers 1, 2, 6, 10, 14, 18 to 3, 6, 9, 12, 15, 18.\
  ΔCE -0.04505
- Reduced global attention from six layers to four at layers 1, 6, 12, and 18.\
  ΔCE -0.01419
- Doubled warmup from 83,456 to 166,912 tokens.\
  ΔCE -0.03668
- Doubled warmup from 82,944 to 165,888 tokens at 18 layers.\
  ΔCE -0.01109
- Switched from linear to cosine cooldown.\
  ΔCE +0.00676
- Raised initial sampled-softmax candidates from 10,240 to 14,336.\
  ΔCE -0.02245
- Removed the learned attention sinks.\
  ΔCE -0.02113
- Removed the static PLE lookup.\
  ΔCE +0.01974
- Removed the projected PLE input.\
  ΔCE -0.00442
- Shared one PLE table across layers and widened the FFN from 384 to 1,152.\
  ΔCE -0.00052
- Switched from ReLU² to SwiGLU and cut FFN width from 384 to 256.\
  ΔCE -0.00079
- Moved FFN widths from 384 per layer to 288, 288, 480, and 480.\
  ΔCE +0.01572
- Increased depth from 18 to 20 layers and narrowed the model from 128 to 112.\
  ΔCE +0.01147
- Changed FFN output initialization from zero to normal with a standard deviation of 0.002.\
  ΔCE -0.00274
- Raised attention dropout from 0 to 0.05.\
  ΔCE -0.00173
- Replaced Muon with AdamW for hidden matrices.\
  ΔCE +0.10956
- Halved the effective batch from 8,192 to 4,096 tokens per update.\
  ΔCE -0.13252
- Averaged five checkpoints from the final 5% of training.\
  ΔCE +0.00163
- Added a 16,384-bucket causal bigram table and cut PLE width from 8 to 6.\
  ΔCE +0.01035
- Switched from bigrams to trigrams with the same table size.\
  ΔCE +0.00192
- Added a hard MTP head for the second next token with weight 0.1.\
  ΔCE -0.01180
- Switched from hard MTP to Soft-MTP with the same head and weight.\
  ΔCE +0.00021
- Replaced two dense FFNs with four top-1 experts each.\
  ΔCE -0.01322
- Changed MoE routing from one to two experts per token.\
  ΔCE +0.00645
