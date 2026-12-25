# Byte-Level Transformer Language Model

A decoder-only transformer written from basic PyTorch layers and trained on Sanskrit text as raw UTF-8 bytes, followed by LoRA, DoRA, NF4 quantization, DPO, PPO and GRPO.

![Test bits per byte against context length](figures/length_generalization.png)

## Results

| Experiment | Result |
|---|---|
| Model | 10.8M parameters; RoPE, RMSNorm, SwiGLU, KV cache |
| Validation bits per byte | RoPE 0.741, absolute positions 0.755, bigram baseline 1.857 |
| NF4 quantization | 43.3 MB to 6.4 MB; 0.741 to 0.746 bits per byte |
| English adaptation (validation bits per byte) | LoRA r = 16: 3.79; full fine-tuning: 1.80 |

Alignment on a synthetic corpus of 12 shell-command templates (3.5M-parameter policy, 1,000 validation prompts):

| Method | Exact match | KL from the fine-tuned model |
|---|---|---|
| Supervised fine-tuning | 100% | 0 |
| DPO, β = 0.5 | 97.0% | 0.459 |
| PPO | 99.7% | 0.277 |
| GRPO, verifier reward | 99.7% | 0.048 |

Supervised fine-tuning already solves this task, so the comparison shows how far each method moves the policy, not a gain in accuracy. GRPO trained on the learned reward model instead of the verifier drops to a mean verifier reward of 0.883, a small example of reward hacking.

![Verifier reward during training](figures/alignment_reward.png)
![RoPE and absolute position training curves](figures/rope_vs_absolute.png)

## Running it

```bash
pip install -r requirements.txt
jupyter lab byte_transformer_lm.ipynb
```

The [Itihasa corpus](https://huggingface.co/datasets/rahular/itihasa) downloads automatically. The saved outputs come from my original run on an NVIDIA RTX 5000 Ada. No generated shell command is ever executed.

## References

- Su et al. (2021), [RoFormer](https://arxiv.org/abs/2104.09864)
- Hu et al. (2021), [LoRA](https://arxiv.org/abs/2106.09685)
- Dettmers et al. (2023), [QLoRA](https://arxiv.org/abs/2305.14314)
- Rafailov et al. (2023), [DPO](https://arxiv.org/abs/2305.18290)
- Shao et al. (2024), [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300)

## Notes

Written for the *Advanced Deep Representation Learning* course at the Indian Institute of Science, 2026. Datasets and checkpoints are not included.
