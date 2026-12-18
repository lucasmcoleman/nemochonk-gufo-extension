# Changelog

## 0.1.12 (2026-12-18)

- `extension.json` asks for extension API 0.3.115 (was 0.3.113). That is the first API revision with gufo's tool-call fix, so an install by API version no longer lands on a gufo whose tool calls fail; only one gufo main commit (`0c66c415`) has API 0.3.115 without the fix. Code unchanged.

## 0.1.11 (2026-12-18)

- No gufo patch any more: the tool-call fix merged upstream as gufo#2141 (`cea9eab`), identical to the patch this repo shipped. Use gufo `cea9eab` or later. `patches/` is removed. Built against gufo main `3d8c00cc` with no patch.
- README: states exactly when the 4-bit copy is used: every batch of 1 to 4 tokens, which includes a prompt chunk of 1 to 4 tokens, not decode alone. Checked with prompts ending in chunks of 1, 2, 3 and 4 tokens: only the logprobs computed in that final chunk change, everything before it is byte-identical to 8 bits, and drafted text matches undrafted text on all runs. The 92.7% agreement figure is labelled as the separate `sim` measurement.
- `tests/oracle.cpp`: `NEMOCHONK_CHUNK` sets the prompt chunk, for these checks.

## 0.1.10 (2026-12-18)

- `NEMOCHONK_DENSE4` is read strictly. In 0.1.9 any set value, `0` and empty included, turned the 4-bit option on. Now unset, empty or `0` keeps 8 bits, `1` and `sim` select the option, and anything else stops the engine with an error. `tests/options_test.cpp` covers these cases. Outputs are unchanged: byte-identical to 0.1.5 by default and to 0.1.9 with `NEMOCHONK_DENSE4=1`.

## 0.1.9 (2026-12-18)

- Opt-in 4-bit dense weights for decode: `NEMOCHONK_DENSE4=1` adds 4-bit copies (signed nibbles, a bf16 scale per 32 chosen by a least-squares search) of the GDP and MQA input projections, shared experts, dense FFNs, router and expert latents. Decode without drafts goes from 35.5 to 46.0 tokens/s at 1,024 tokens of context; with 2 drafts at 12,000, from 61.9 to 70.1. Memory grows by 1.92 GB. Quality and the groups left at 8 bits are in the README. `NEMOCHONK_DENSE4=sim` writes the 4-bit values into the 8-bit weights, for quality checks.
- The default is unchanged: the golden outputs are byte-identical to 0.1.5's.

## 0.1.8 (2026-12-18)

- Decode slows less at long context. The attention key pick runs as one block per token, and decode has only 1 to 4 tokens, so it waited on memory. It now uses 1,024 threads with 4 loads in flight each and picks each radix byte with a block scan instead of a serial loop. It picks the same keys: the golden outputs are byte-identical, and a micro-benchmark matches entry for entry. One pick at 131,072 positions takes 0.145 ms instead of 0.476 ms. After a 131,072-token prompt, a decode step takes 30.63 ms instead of 32.91 ms without drafts, and 2 drafts give 59.0 tokens/s instead of 56.1. Through `gufo serve`, decode after 243,047 tokens runs at 52.7 tokens/s instead of 46.6, and the first token comes after 236.8 s instead of 242.7 s. Speed up to 12,000 tokens is unchanged.

## 0.1.7 (2026-12-18)

- Long prompts read faster. The attention key pick (`k_mqa_pick`) now reads each token's scores in coalesced passes and places the chosen keys with wave ballots, where 0.1.6 had each thread walk its own slice. It picks the same keys: the golden outputs are byte-identical, and a micro-benchmark matches 0.1.6 entry for entry at 5,000 to 240,000 positions, ties included. At 243,047 tokens the first token comes after 242.7 s instead of 567.7 s; at 126,047 tokens, 111.9 s instead of 143.7 s. Speed up to 12,000 tokens is unchanged.
- Long context is measured: with `--context 262144` (59,589 MiB of GTT), a needle test finds all three needles at 126,047 and 243,047 tokens.
- `patches/gufo-tool-calls-without-close.patch` now matches gufo#2141 after its fixes for gufo's per-file line cap and extension-API check. It touches `json_constraint.cpp` and its test only. Behavior is the same.
- `tests/oracle.cpp`: `NEMOCHONK_CONTEXT` sets the engine's context, for profiles of long prompts.
- The tool-call patch is proposed upstream as [gufo#2141](https://github.com/gufo-org/gufo/pull/2141). The shipped patch now matches it (its test is wrapped to gufo's 80 columns; the fix itself is unchanged).

## 0.1.6 (2026-12-18)

- **Tool calls work through `gufo serve`.** Every request with tools failed with HTTP 400 ("a tool syntax needs open and close literals"): gufo requires a closing marker after a call, and NemoChonk's calls end with their JSON object. `patches/gufo-tool-calls-without-close.patch` lets gufo accept a format with no close when its arguments are one JSON object after a name marker, and adds a check to gufo's `json_constraint_test` that fails without the patch. With it, a call and the answer from the tool's result work, streamed and not.
- The README's `gufo serve` and memory numbers are now measured on 0.1.5: a 40,227-token prompt reaches its first token after 33.8 s (was 62.4 s on 0.1.0), and loading takes 57,437 MiB of GTT.
- No engine change: outputs are as in 0.1.5.

## 0.1.5 (2026-12-17)

- **Faster prefill attention:** a token's selected keys now go through LDS in coalesced stages of 256 keys x 64 dims, and its values 64 keys at a time with their probabilities, so the block's 8 waves share them instead of each reading them from memory. Every dot product and sum keeps its order. 256 tokens against 2,048 selected keys out of 8,192 went from 5.95 to 2.18 ms (micro-benchmark), and attention's share of an 8,192-token prompt dropped from 2,451 to 1,075 ms.
- **Wave reductions** (`wave_sum`, `wave_max`) use DPP and `permlanex16` instead of `__shfl_xor`, which went through the LDS unit: the same butterfly, so the same sums. The Gated DeltaProduct scan, which reduces 36 times per token, got 27% faster.
- Prompts are read 6-16% faster than 0.1.4 at 1,024-12,000 tokens (1,263 instead of 1,092 tokens/s at 12,000). Every output is bit for bit as before, and decode is unchanged.

## 0.1.4 (2026-12-17)

- **Faster prefill, MoE experts:** the routed experts' GEMMs for prompt passes now run 256 rows per block of 8 waves and share the pairs' activations through LDS, double buffered. Each block decodes its FP4 weights to int8 once into LDS, and keeps the scales there as floats, instead of each half-wave decoding the same weights. The down projection went from 17.3 to 7.7 ms per 2,048-token pass, and the up projection from 10.0 to 8.2 ms.
- **Gated DeltaProduct scan:** it loads all of a batch's inputs before using any, carries the convolution's last inputs in registers, keeps the gates in LDS and batches 8 tokens instead of 4. The scan is about 10% faster.
- Prompts are read 20-29% faster than 0.1.3 at 1,024-12,000 tokens (for example 1,092 instead of 909 tokens/s at 12,000). Every output is bit for bit as before, and decode is unchanged.

## 0.1.3 (2026-12-17)

- **Faster prefill:** the int8 GEMM that prompt passes use (more than 4 tokens) now stages weights and activations through LDS in 128 x 128 tiles, double buffered, instead of each wave reading its own from memory. On the largest matrix (18,528 x 3,072) it went from 9.8 to 22.6 TOPS. Prompts are read 33-37% faster at 1,024-12,000 tokens (for example 914 instead of 675 tokens/s at 1,024). The arithmetic is the same, in the same order, so every output is bit for bit as before.

## 0.1.2 (2026-12-17)

- **Faster drafting:** the drafter scores its proposals with a 4-bit copy of the output head (made from the int8 head at load), which reads half the bytes. The target still verifies every drafted token over the int8 head, so answers are unchanged. With 2 drafts, decode is 7-9% faster (for example, 54.5 instead of 50.2 tokens/s at 1,024 tokens of context). Accepted tokens per step are the same as with the int8 head. It uses 464 MiB more memory.

## 0.1.1 (2026-12-17)

- **Faster decode:** attention for passes of up to 4 tokens is now split across many workgroups (k_mqa_part, then k_mqa_merge). Before, it ran one workgroup per token. Decode is 10-20% faster at 1,024-12,000 tokens of context. Answers are unchanged.
- **Fixed:** about half of all runs could fail right after loading with "an illegal memory access". Blocks whose next layer has no experts left their shortcut-norm arguments uninitialized, and the first residual kernel read address 0.

## 0.1.0 (2026-12-17)

First release.
