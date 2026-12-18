# nemochonk-gufo-extension

This is a [gufo](https://github.com/gufo-org/gufo) extension (id `nemochonk`). It serves Mistral's [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on one AMD Strix Halo GPU (gfx1151), and uses the model's own MTP layer to draft tokens.

It reads the model's released safetensors folder as it is. There is no GGUF and no conversion step.

**Status:** 0.1.10, experimental. It handles text, plus tool calls in the model's own format (these need a small gufo patch, see Build). It has been tested on one machine only: a Ryzen AI Max+ 395 (gfx1151, 128 GB) with ROCm 7.2.2 and gufo v0.43.0-7 (`4b866ba6`, extension API 0.3.113 or later).

## Numbers

The tables come from the engine test tool (`tests/oracle.cpp`), not gufo's HTTP API. They are greedy, for one sequence at a time, on the machine above.

Decode speed in tokens/s, by prompt length and by number of drafted tokens:

| Prompt tokens | 0 drafts | 1 draft | 2 drafts (default) | 3 drafts |
| --- | --- | --- | --- | --- |
| 128 | 35.4 | 50.7 | **53.7** | 52.6 |
| 1,024 | 35.4 | 49.5 | **55.0** | 50.9 |
| 4,096 | 34.6 | 49.7 | **49.5** | 46.8 |
| 12,000 | 34.4 | 53.4 | **61.5** | 62.6 |

Prefill (time to read the prompt):

| Prompt tokens | Time | Tokens/s |
| --- | --- | --- |
| 1,024 | 0.8 s | 1,243 |
| 4,096 | 3.1 s | 1,313 |
| 12,000 | 9.5 s | 1,263 |

**Through `gufo serve` (0.1.5):** a 40,227-token prompt read at 1,194.6 tokens/s, so the first token came after 33.8 s. Decode then ran at 54.7 tokens/s with 2 drafts. Of 1,650 drafted tokens, 1,220 were accepted (74%). A 30,641-token prompt read at 1,233.5 tokens/s (first token after 24.9 s).

**Memory:** 57,437 MiB of GTT once loaded, with `gufo serve --context 65536 --sessions 1`, and 59,589 MiB with `--context 262144` (measured on 0.1.5).

**Long context (0.1.8, `--context 262144`):** asked for three bins hidden at 10%, 50% and 90% of an inventory, the model found all three in a 126,047-token prompt and in a 243,047-token prompt. The first token came after 110.1 s (1,145.7 tokens/s) and 236.8 s (1,026.7 tokens/s). Decode ran at 57.7 and 52.7 tokens/s. 0.1.6 took 143.7 s and 567.7 s to the first token for the same prompts.

## Correctness

I compared 0.1.0 with a bf16 vLLM run of the same weights (Mistral's vLLM with ROCm patches) on 4 prompts of 5 to 4,651 tokens. Later releases give the same answers on these prompts: 0.1.1 matches 0.1.0's greedy text, top choices and perplexity (to 4 decimals), and 0.1.1 to 0.1.5 give bit-for-bit identical outputs.

- **Greedy text:** the first 16 generated tokens match on all 4 prompts.
- **Perplexity:** within -1.58% to +0.73% of vLLM's.
- **Top choice:** the same at 95.9% to 100% of positions (4,459 of 4,651 on the longest prompt).

**Drafting:** with 1, 2 or 3 drafts, the 64 generated tokens match the undrafted run on every prompt (12 of 12 runs).

## Build

Apply the tool-call patch to gufo (see Limits), configure gufo with the extension folder, then build gufo:

```sh
git -C gufo apply /path/to/nemochonk-gufo-extension/patches/gufo-tool-calls-without-close.patch
cmake -S gufo -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENGINE_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DGPU_TARGETS=gfx1151 \
  -DGUFO_EXTENSIONS="qwen;nemochonk" -DGUFO_EXTENSION_DIRS=/path/to/nemochonk-gufo-extension
ninja -C build gufo
```

## Run

```sh
build/gufo serve llm --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --context 65536 --sessions 1 --speculative mtp
```

The default is 2 drafts per step, the fastest setting in the table above up to 4,096 tokens of context. At 12,000, 3 drafts is 1.8% faster (62.6 against 61.5 tokens/s). The MTP layer was trained for 3.

### Faster decode with 4-bit dense weights (opt-in)

```sh
NEMOCHONK_DENSE4=1 build/gufo serve llm --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --context 65536 --sessions 1 --speculative mtp
```

Decode reads the dense weights (attention projections, shared experts, dense FFNs, the router and expert latents) once per token, at 8 bits. `NEMOCHONK_DENSE4=1` adds a 4-bit copy of most of them, used for every batch of 1 to 4 tokens: each decode step, each check of drafts, and a prompt chunk of 1 to 4 tokens (a short prompt, or the end of a prompt 1 to 4 tokens past a multiple of the 2,048-token chunk). Longer prompt chunks are read at 8 bits. It uses 1.92 GB more memory. Measured on 0.1.9 with the engine test tool:

| Context | 0 drafts | 2 drafts | 3 drafts |
| ---: | ---: | ---: | ---: |
| 128 | 35.6 → 46.2 | 53.7 → 63.6 | |
| 1,024 | 35.5 → 46.0 | 54.9 → 63.4 | |
| 4,096 | 34.9 → 45.2 | 49.7 → 58.6 | |
| 12,000 | 34.8 → 45.1 | 61.9 → 70.1 | 62.9 → 72.0 |

Tokens/s, 8-bit → 4-bit.

It costs some accuracy. In a separate measurement with the 4-bit values used in every batch (`sim`), the longest test prompt (4,651 tokens) scores 0.94% worse perplexity than vLLM (0.73% at 8 bits), and the top choice matches vLLM at 92.7% of positions (95.9% at 8 bits). With the option as shipped, greedy text matches vLLM for all 16 tokens on 3 of the 4 test prompts, and drafted text matches undrafted text on all 12 runs. The attention output projections and the output head stay at 8 bits: at 4 bits, either set of output projections alone made the long prompt's perplexity more than 50% worse (with a plain max/7 scale), and the head lowered top-choice agreement. `NEMOCHONK_DENSE4=sim` puts the 4-bit values into every path, for checking quality. Unset, empty or `0` keeps 8 bits; any other value stops the engine with an error.

## Limits

- **gfx1151 only.** The kernels use RDNA 3.5 WMMA instructions and were written for this chip.
- **One request at a time.** Only `--sessions 1` was measured. More sessions are untested.
- **Reasoning is always on.** The model knows three efforts: low, high and max. A request that turns reasoning off gets low, and a request that doesn't set it gets high (the model card's default).
- **Tool calls need a gufo patch.** gufo refuses a tool format without a closing marker, and NemoChonk's calls have none: `[TOOL_CALLS]name[ARGS]{...}` ends with its JSON object. `patches/gufo-tool-calls-without-close.patch` (made against gufo `4b866ba6`) accepts such a format and adds a check to gufo's `json_constraint_test`. The same change is proposed upstream in [gufo#2141](https://github.com/gufo-org/gufo/pull/2141); once it merges, the patch step goes away. Tested through `gufo serve` with one tool: the call, then the answer from the tool's result, streamed and not. Parallel calls are checked in the grammar test only.
- **Long prompts take a while to the first token.** Prefill runs at about 1,240-1,310 tokens/s up to 12,000 tokens (0.1.5, table above) and about 1,030 tokens/s at 243,047 tokens (0.1.8). Through `gufo serve`, a 40,227-token prompt waited 33.8 s (0.1.5) and a 243,047-token prompt 236.8 s (0.1.8).
- **The weights are a preview.** Their licence is Mistral's; see the model card.

## Tests

- `tests/text_test.cpp`: checks the chat format and tokenizer against token ids that `mistral_common` produced.
- `tests/options_test.cpp`: checks how `NEMOCHONK_DENSE4` is read. No GPU needed: `c++ -std=c++23 tests/options_test.cpp -o options_test && ./options_test`.
- `tests/oracle.cpp` with `tests/build_oracle.sh`: engine checks and the benchmark above. This needs a gufo checkout and its build tree next to this folder.
- The tool-call patch adds `TestToolSyntaxWithoutClose` to gufo's `json_constraint_test`: configure gufo with `-DBUILD_TESTING=ON`, then `ninja -C build json_constraint_test && build/json_constraint_test`.

## Licence

MIT. Parts come from other MIT projects:

- **Kernel layouts:** follow gufo's own kernels (gufo contributors).
- **JSON and pre-tokenizer code:** from [inkling2-gufo](https://github.com/headbouyJB/inkling2-gufo).
- **Prompt-cache adapter:** follows [mimo-v26-gufo-extension](https://github.com/felladrin/mimo-v26-gufo-extension).
- **Tool-call patch:** [gufochonk](https://github.com/boomskats/gufochonk) patches gufo the same way for this model.

Their licences are in `LICENSE` and `third_party/`.
