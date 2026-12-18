# Changelog

## 0.1.2 (2026-12-17)

- **Faster drafting:** the drafter scores its proposals with a 4-bit copy of the output head (made from the int8 head at load), which reads half the bytes. The target still verifies every drafted token over the int8 head, so answers are unchanged. With 2 drafts, decode is 7-9% faster (for example, 54.5 instead of 50.2 tokens/s at 1,024 tokens of context). Accepted tokens per step are the same as with the int8 head. It uses 464 MiB more memory.

## 0.1.1 (2026-12-17)

- **Faster decode:** attention for passes of up to 4 tokens is now split across many workgroups (k_mqa_part, then k_mqa_merge). Before, it ran one workgroup per token. Decode is 10-20% faster at 1,024-12,000 tokens of context. Answers are unchanged.
- **Fixed:** about half of all runs could fail right after loading with "an illegal memory access". Blocks whose next layer has no experts left their shortcut-norm arguments uninitialized, and the first residual kernel read address 0.

## 0.1.0 (2026-12-17)

First release.
