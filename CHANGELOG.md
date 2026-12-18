# Changelog

## 0.1.1 (2026-12-17)

- **Faster decode:** attention for passes of up to 4 tokens is now split across many workgroups (k_mqa_part, then k_mqa_merge). Before, it ran one workgroup per token. Decode is 10-20% faster at 1,024-12,000 tokens of context. Answers are unchanged.
- **Fixed:** about half of all runs could fail right after loading with "an illegal memory access". Blocks whose next layer has no experts left their shortcut-norm arguments uninitialized, and the first residual kernel read address 0.

## 0.1.0 (2026-12-17)

First release.
