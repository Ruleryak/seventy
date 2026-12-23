# Mixture-of-experts models

seventy serves these mixture-of-experts models:

- Qwen3.6-35B-A3B (`Qwen3_5MoeForConditionalGeneration`): 256 experts, 8 per token, 3B active parameters.
- Qwen3.8 Flash-Next (`Qwen4ExpForConditionalGeneration`): 512 experts, 10 per token.
- Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`): the Flash-Next architecture with 256 experts, 8 per token,
  3B active parameters.
- Mistral 5 Nano (`NemoChonkForCausalLM`): 512 experts, 10 per token, 95B parameters, 7B active; text and images.
- Inkling 2 Mini (`Inkling2LoopForConditionalGeneration`): 128 experts, 8 per token; layers 6 to 17 run 3 times for
  each token; text and images.
- MiniCPM5-15B-A2.5B (`MiniCPM5MoEForCausalLM`): 160 experts, 16 per token, and a shared expert; 2.5B active
  parameters; text only.

The [MiniCPM5](#minicpm5) section also has the steps for the dense MiniCPM5-2B and MiniCPM5-1B.

The **Models** page of the panel has recommended checkpoints with a one-click download. The engine options of this
page (not the environment variables) are also in **Advanced** on the **Start** page. The commands below use the
environment of the [quickstart](../README.md#quickstart).

## Checkpoints

| Model | Checkpoint | Format |
|---|---|---|
| Qwen3.8 Flash-Next | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | ModelOpt: routed experts NVFP4, attention, Gated DeltaNet and shared experts MXFP8, n-gram table NVFP4; 95 GiB with all 512 experts |
| Qwen3.8 Flash-Next | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (IQ3_XXS) | GGUF, all 512 experts |
| Qwen3.8 Flash-Next Coder | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` (IQ1_M) | GGUF, 256 of the 512 experts of each layer |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B` | BF16; the n-gram table (41 GB) in host memory; 3 or 4 GPUs of 32 GB |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B-FP8` | routed experts in block-scaled FP8 (kept in FP8 on the GPUs), the n-gram table FP8 in host memory (20.5 GB), the rest BF16 |
| Qwen4-35B-A3B | `RadixArk/Qwen4-35B-A3B-NVFP4` | ModelOpt: routed experts NVFP4, the n-gram table FP8 in host memory (20.5 GB), the rest BF16; 26.4 GB on the GPUs: one 32 GB GPU (455,000 KV tokens without a drafter, 606,000 with `--dense-q8`), or 2 or more |
| Qwen4-35B-A3B | `RadixArk/Qwen4-35B-A3B-Dflash2` | DFlash2 drafter (BF16, 0.8 GB) for the Qwen4-35B-A3B checkpoints |
| Qwen4-35B-A3B | `unsloth/Qwen4-35B-A3B-GGUF` (UD-Q4_K_XL) | GGUF with the MTP layer in the model file; 37.2 GB with the vision projector file, of which the n-gram table (11.5 GB) is in host memory; one 32 GB GPU, or 2 or more |
| Qwen3.6-35B-A3B | `nvidia/Qwen3.6-35B-A3B-NVFP4` | ModelOpt: routed and shared experts and the output head NVFP4, attention and Gated DeltaNet FP8, the MTP layer BF16; 23.5 GB |
| Qwen3.6-35B-A3B | `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` (UD-Q4_K_M, UD-Q4_K_XL, MXFP4_MOE) | GGUF with the MTP layer in the file |
| Qwen3.6-35B-A3B | `empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` (Q4_K_M) | GGUF with the MTP layer in the file; 21.7 GB |
| Qwen3.6-35B-A3B | `empero-ai/Qwen3.8-35B-A3B-Distill` | BF16, 3 or more 32 GB GPUs |
| Mistral 5 Nano | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | Mistral's format: routed experts MXFP4; attention, indexer, shared experts and dense FFN layers BF16 with one scale per 32 values for FP8 E4M3 (FP16 on the GPUs, FP8 with `--nano-fp8`); the rest BF16; 63 GB, with its MTP layer and its vision encoder; 3 or 4 GPUs of 32 GB |
| Mistral 5 Nano | `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` (MXFP4) | GGUF: routed experts MXFP4, the rest Q8_0 (53.4 GB), the MTP layer in a separate file (3.5 GB), the vision projector Q8_0 (1.8 GB); 3 or 4 GPUs of 32 GB |
| Mistral 5 Nano | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (UD-Q3_K_XL, UD-IQ2_XXS) | GGUF: routed experts MXFP4, K-quants or i-quants by layer, the rest Q8_0, K-quants and BF16 (UD-Q3_K_XL 49.9 GB, UD-IQ2_XXS 26.8 GB), the MTP layer in a separate file (Q8_0, 3.5 GB), the vision projector BF16 (3.4 GB); UD-Q3_K_XL: tested on 3 GPUs of 32 GB, and on 2 with `--expert-offload 0.3`; UD-IQ2_XXS: tested on 2, 3 and 4 |
| Mistral 5 Nano | `AtomicChat/NemoChonk-Nano-95B-A7B-GGUF` (Q3_K_M) | GGUF: experts Q3_K and Q4_K, the rest K-quants (47.6 GB), no MTP layer (the panel adds ggml-org's MTP file), the vision projector BF16 (3.4 GB); tested on 3 GPUs of 32 GB |
| Mistral 5 Nano | `antirez/mistral-5-nano-gguf` (Q8_0-IQ2_XXS-Q2_K) | DwarfStar's GGUF (`mistral5`): experts IQ2_XXS and Q2_K, the rest Q8_0, the MTP layer in the file (36.3 GB); no vision projector in the repository (unsloth's `mmproj-BF16.gguf` works with it); tested on 3 GPUs of 32 GB |
| Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini` | ModelOpt: routed experts NVFP4 (MXFP8 in layers 20 to 23, FP16 on the GPUs), the rest BF16, the DSpark drafter in `mtp.safetensors`; 21.5 GiB on one GPU; 1 to 4 GPUs |
| Inkling 2 Mini | `incoai/Inkling-2-Mini-DFlash2` | DFlash2 drafter (BF16, 1.0 GB) |
| Inkling 2 Mini | `unsloth/Inkling-2-Mini-GGUF` (UD-Q4_K_XL) | GGUF: experts NVFP4 (Q8_0 in layers 20 to 23), the rest Q8_0 and BF16; 17.6 GB; the vision projector BF16 (0.64 GB); tested on 1 to 4 GPUs |
| Inkling 2 Mini | `unsloth/Inkling-2-Mini-GGUF` (UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_M, UD-Q8_K_XL) | GGUF: experts in i-quants, K-quants, NVFP4 or Q8_0 with unsloth's per-expert factors; 7.8 to 22.9 GB; each tested on 1 GPU with images and the DFlash2 drafter (UD-Q8_K_XL: a KV cache of 63,680 tokens on one 32 GB GPU) |
| Inkling 2 Mini | `ggml-org/Inkling-2-Mini-GGUF` (NVFP4) | GGUF: experts NVFP4 (Q8_0 in layers 20 to 23), the rest Q8_0; 17.6 GB; tested on 1 and 2 GPUs (with unsloth's vision projector file, and on 2 with its own) |
| Inkling 2 Mini | `lmstudio-community/Inkling-2-Mini-GGUF` (Q4_K_M) | GGUF: Q4_K, Q5_0, Q6_K and Q8_0; tested on 1 GPU |
| MiniCPM5-15B-A2.5B | `openbmb/MiniCPM5-15B-A2.5B` | BF16, 30 GB; 2 to 4 GPUs of 32 GB |
| MiniCPM5-15B-A2.5B | `openbmb/MiniCPM5-15B-A2.5B-GGUF` (Q4_K_M, Q8_0) | GGUF, 9.1 GB (Q4_K_M) or 16.0 GB (Q8_0); 1 GPU |
| MiniCPM5-15B-A2.5B | `openbmb/MiniCPM5-15B-A2.5B-DSpark` | DSpark drafter (BF16, 0.9 GB), tested with the BF16 checkpoint and the GGUF Q4_K_M |

The empero-ai checkpoints are Qwen3.6-35B-A3B distilled from Qwen3.8.

## Qwen4-35B-A3B

The panel recommends two Qwen4 checkpoints. Each runs on one 32 GB GPU or more:
- `RadixArk/Qwen4-35B-A3B-NVFP4`, the target of the DFlash2 drafter: 21 GB of free host memory.
- unsloth's UD-Q4_K_XL GGUF: 12 GB of free host memory.

The BF16 and FP8 checkpoints need 3 or 4 GPUs of 32 GB.

The NVFP4 checkpoint on one GPU with the DFlash2 drafter:

```bash
~/seventy-env/bin/seventy engine --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --draft-model RadixArk/Qwen4-35B-A3B-Dflash2 --gpus 0
```

The FP8 checkpoint on 4 GPUs with the MTP drafter:

```bash
~/seventy-env/bin/seventy engine --model Qwen/Qwen4-35B-A3B-FP8 --gpus 0,1,2,3 --draft-model mtp
```

The BF16 checkpoint on 4 GPUs with the MTP drafter:

```bash
~/seventy-env/bin/seventy engine --model Qwen/Qwen4-35B-A3B --gpus 0,1,2,3 --draft-model mtp
```

### The MTP layer of 2026-12-07

Qwen replaced the MTP layer of Qwen4-35B-A3B on 2026-12-07. `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen4-35B-A3B-FP8`,
`RadixArk/Qwen4-35B-A3B-NVFP4` and `unsloth/Qwen4-35B-A3B-GGUF` have the new layer since that day. The main model
did not change. With the first layer, the later drafts of a step are seldom accepted: drafts accepted per position on
a code prompt (NVFP4, 1 GPU, 4 drafts, greedy) 0.93 / 0.65 / 0.19 / 0.09 with the first layer, 0.90 / 0.81 / 0.66 /
0.57 with the new layer. When a checkpoint has the first layer, the engine writes a notice when it starts.

To get the new layer:

- A model ID on the command line (`--model Qwen/Qwen4-35B-A3B-FP8`): the engine downloads the changed files when it
  starts.
- A folder made with `hf download`: run the same `hf download` command again. It downloads only the changed files.
- Panel: on the Installed tab, **Check for updates**, then **Update** (only the changed files).
- Command line: `seventy update-model MODEL --fetch` (only the changed files).

### The n-gram table

The GPUs never hold the n-gram table. `--ngram-table` (panel: **N-gram table** in **Advanced**) sets how they read it:

| Mode | Host memory | Effect |
|---|---|---|
| `preload` | the whole table, pinned | Read once when the model loads. The fastest. |
| `mapped` | the rows in use, in the page cache | Each step reads its rows from the model file. The system gives the memory back when other programs need it. |
| `stream` | almost none | Each step reads its rows from the model file, and the system does not keep them. The slowest; a fast NVMe disk helps. |
| `auto` (default) | | `preload` when the table takes at most half of the free host memory, else `mapped`. |

With `mapped` or `stream`, keep the model on a local disk. A network disk makes every step wait.

### The GGUF model of Qwen4-35B-A3B without the panel

Start the engine on one GPU with the MTP drafter. The engine downloads the UD-Q4_K_XL files (36.2 GB; they hold the
MTP layer), the vision projector file (0.9 GB), and the configuration, the chat encoding, the tokenizer and the image
settings of `Qwen/Qwen4-35B-A3B` into one model folder ([GGUF checkpoints](ADVANCED.md#gguf-checkpoints)):

```bash
~/seventy-env/bin/seventy engine --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --gpus 0 --draft-model mtp
```

You can run the command again: the engine does not download again the files that it has.

### DFlash2 or MTP

`RadixArk/Qwen4-35B-A3B-Dflash2` drafts 7 tokens per step (a block of 8). It is faster than the MTP layer for code
and math, and slower for chat, tool calls and other languages. When it is downloaded, the panel selects it by default
only for `RadixArk/Qwen4-35B-A3B-NVFP4`; for the other Qwen4 checkpoints it selects the MTP layer.

Tokens per second of 4 streams (DFlash2 / MTP), seventy 1.9.2, the model's sampling settings, 32 prompts of each
kind, thinking off unless noted:

| Prompts | NVFP4, 4 GPUs (250 W) | NVFP4, 1 GPU (300 W) | UD-Q4_K_XL GGUF, 1 GPU (300 W) |
|---|---|---|---|
| Code (HumanEval) | 539 / 409 | 361 / 304 | 381 / 348 |
| Code (HumanEval), thinking on | 524 / 397 | 333 / 304 | 353 / 351 |
| Tool calls (BFCL) | 257 / 290 | 152 / 198 | 173 / 237 |
| Stories (WritingPrompts) | 256 / 310 | 154 / 250 | 160 / 283 |
| Turkish, Portuguese, Yoruba (Aya) | 263 / 311 | 154 / 256 | 165 / 288 |
| Arabic, Chinese, Telugu (Aya) | 290 / 331 | 184 / 270 | 188 / 310 |

Tokens per second of all streams, 2,000 tokens of context, 256 tokens per request, thinking off, greedy decoding,
mean of two runs:

| Checkpoint | GPUs | Drafter | 1 stream | 4 streams | 8 streams |
|---|---|---|---:|---:|---:|
| UD-Q4_K_XL GGUF | 1 (300 W) | MTP (3 drafts) | 162 | 415 | 557 |
| UD-Q4_K_XL GGUF | 1 (300 W) | DFlash2 | 199 | 427 | 590 |
| NVFP4 | 1 (300 W) | DFlash2 | 151 | 386 | 573 |
| NVFP4, `--dense-q8` | 1 (300 W) | DFlash2 | 172 | 384 | 546 |
| NVFP4 | 4 (250 W) | DFlash2 | 185 | 396 | 604 |
| FP8 | 4 (250 W) | MTP (3 drafts) | 155 | 369 | 498 |
| BF16 | 4 (250 W) | MTP (3 drafts) | 156 | 376 | 496 |

Prompt reading speed stays almost constant with prompt length: on one GPU (300 W) with the GGUF model, about 4,800
tokens/s at 8,000 tokens and 4,300 tokens/s at 200,000 tokens.

## Qwen3.8 Flash-Next

Flash-Next is trained for 262,144 tokens. `--yarn-factor 2` doubles the context (it applies to every request, short
ones too):

```bash
~/seventy-env/bin/seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --gpus 0,1,2,3 --yarn-factor 2 \
  --max-model-len 524288
```

On 4 GPUs, the two GPUs that share a KV head keep half of its tokens each, so the KV cache holds about 1.8 times the
tokens. `SEVENTY_KV_SPLIT=0` turns this off.

### The GGUF model of Flash-Next without the panel

Start the engine on 4 GPUs with MTP. The engine downloads the IQ3_XXS files (75.8 GB), the vision projector file
(0.9 GB), and the configuration, the tokenizer and the image settings of `Qwen/Qwen3.8-Flash-Next` into one model
folder ([GGUF checkpoints](ADVANCED.md#gguf-checkpoints)). The ISTA files have no MTP layer: with
`--draft-model mtp`, the engine also downloads the MTP file of `ggml-org/Qwen3.8-Flash-Next-GGUF`
(`mtp-Qwen3.8-Flash-Next-Q8_0.gguf`, 4.1 GB).

```bash
~/seventy-env/bin/seventy engine --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS --gpus 0,1,2,3 \
  --draft-model mtp
```

Or without MTP (the engine does not download the MTP file):

```bash
~/seventy-env/bin/seventy engine --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS --gpus 0,1,2,3
```

You can run each command again: the engine does not download again the files that it has. The engine reads all GGUF
files (about 80 GB) at each start; from the page cache, loading takes about 2 minutes.

## Mistral 5 Nano

Mistral 5 Nano needs 3 GPUs of 32 GB, or fewer with part of its experts in host memory (`--expert-offload`, slower
decoding; see [Experts in host memory](#experts-in-host-memory)). Tested: 2 GPUs with `--expert-offload 0.25`
(Mistral's checkpoint, ggml-org's MXFP4 build); 1 GPU with `--expert-offload 0.8` (Mistral's checkpoint) or
`--expert-offload 0.25` (unsloth's UD-IQ2_XXS, which also runs on 2 GPUs without it). 4 GPUs decode faster and have a
larger KV cache. The CPU can also compute the experts in host memory
([The CPU computes the experts in host memory](#the-cpu-computes-the-experts-in-host-memory)). The start and request
commands are in [Run Mistral 5 Nano](../README.md#run-mistral-5-nano).

- The KV cache of each GPU holds about 1.7 million tokens on 3 GPUs and 2.5 million on 4 (with MTP; 2.9 million on 4
  GPUs without MTP). This is more than the 1,048,576-token context of one request.
- The MTP layer drafts 3 tokens per step (`--mtp-tokens`).
- With the checkpoint in the page cache, the engine on 4 GPUs is ready 60 to 140 s after the start.
- Prefill on 3 GPUs (250 W, INT8 KV cache, real text) reads 9,400 to 9,800 tokens per second for prompts of 7,900 to
  129,000 tokens. The first token comes after 0.8 s for a prompt of 7,900 tokens, 3.2 s for 31,000 tokens and 13.7 s
  for 129,000 tokens.
- Contexts are tested up to 917,000 tokens (4 GPUs, MTP): the model finds a fact at 10 %, 50 % and 90 % of a
  917,000-token prompt (each reply after 282 to 332 s), at 60 % of a 199,000-token prompt and at 35 % of a
  498,000-token prompt. The time to the first token was 27.8 s at 199,000 tokens and 99.5 s at 498,000 tokens
  (before the prefill changes of 2.0.0).
- Images are tested on 3 and 4 GPUs, with the checkpoint and with the GGUF build.
- The vision tower takes 3.3 GB, divided over the GPUs (about 1.1 GB per GPU on 3 GPUs). `--no-vision` gives this
  memory to the KV cache. Image sizes and limits: [Images](ADVANCED.md#images).
- `--vision-precision fp32` computes the vision tower in FP32: 0.02 % off the exact image embeddings instead of about
  3 %, at 4.5 to 5.3 times the time per image ([Tune the engine](ADVANCED.md#tune-the-engine)).

`--dense-q8` keeps the FP16 weights in Q8_0 blocks: the Gated DeltaProduct and latent projections and the output
head (the router stays FP16). This uses 0.9 GiB less memory per GPU on 3 GPUs, which goes to the KV cache. On
3 GPUs, over two prompts (the first 420 tokens of an earlier DESIGN.md of seventy and the first 296 tokens of
`seventy/split.py`), the KL divergence from the FP16 model's next-token distribution (all logits of each prompt
position) has a mean of 0.0019 and 0.0020 nats per token (at most 0.032), and the most likely token stays the same
at 97.4 % and 97.0 % of the positions. For Mistral 5 Nano, it is a memory option, not a speed option: with MTP, the
drafts are accepted less often (43 % instead of 48 %), so the speed stays the same (4 GPUs, one stream: 217 tokens
per second with it, 219 without it).

### The GGUF model of Mistral 5 Nano without the panel

seventy reads the GGUF files of llama.cpp's `nemochonk` architecture: routed experts in MXFP4 (as released), in
K-quants (Q2_K to Q8_0) or in i-quants (IQ1_S to IQ4_XS), often a different type per layer, as in unsloth's UD files.
A model split into several files (`-00001-of-0000n.gguf`) is read from all of them. It also reads the `mistral5`
files of DwarfStar (`antirez/mistral-5-nano-gguf`), which keep the layout of the Mistral checkpoint.

Start the engine on 3 GPUs with MTP. The engine downloads the model file, the vision projector file of the repository,
the MTP file when the model file has no MTP layer, and `params.json` and `tekken.json` of the Mistral checkpoint into
one model folder ([GGUF checkpoints](ADVANCED.md#gguf-checkpoints)). Do one of these:

- ggml-org's MXFP4 build (58.7 GB: experts MXFP4, the rest Q8_0):

  ```bash
  ~/seventy-env/bin/seventy engine --model ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF:MXFP4 --gpus 0,1,2 \
    --draft-model mtp
  ```

- unsloth's UD-Q3_K_XL build (56.8 GB: experts MXFP4, IQ3_S and IQ3_XXS; the rest Q8_0, Q6_K and BF16):

  ```bash
  ~/seventy-env/bin/seventy engine --model unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-Q3_K_XL --gpus 0,1,2 \
    --draft-model mtp
  ```

- unsloth's UD-IQ2_XXS build (33.7 GB: experts IQ2_XXS, IQ2_XS, IQ2_S and IQ1_S; the rest Q8_0 and K-quants):

  ```bash
  ~/seventy-env/bin/seventy engine --model unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-IQ2_XXS --gpus 0,1,2 \
    --draft-model mtp
  ```

- AtomicChat's Q3_K_M build (54.5 GB: experts Q3_K and Q4_K, the rest K-quants). It has no MTP layer: the engine
  downloads the MTP file of ggml-org's build:

  ```bash
  ~/seventy-env/bin/seventy engine --model AtomicChat/NemoChonk-Nano-95B-A7B-GGUF:Q3_K_M --gpus 0,1,2 --draft-model mtp
  ```

- grokked-it's IQ3_M build (48.5 GB: experts IQ3_S and Q4_K, the rest Q8_0, the MTP layer in the model file), with
  its own vision projector file:

  ```bash
  ~/seventy-env/bin/seventy engine --model grokked-it/Mistral-5-Nano-95B-A7B-Preview-GGUF:IQ3_M --gpus 0,1,2 \
    --draft-model mtp
  ```

- antirez's DwarfStar build Q8_0-IQ2_XXS-Q2_K (39.6 GB: experts IQ2_XXS and Q2_K, the rest Q8_0, the MTP layer in the
  model file). Its repository has no vision projector file, so the model reads text only. For images, first download
  unsloth's projector file into the model folder:

  ```bash
  ~/seventy-env/bin/hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF mmproj-BF16.gguf \
    --local-dir ~/.local/state/seventy/models/mistral-5-nano-gguf-IQ2_XXS-Q2_K
  ```

  Then start the engine:

  ```bash
  ~/seventy-env/bin/seventy engine --model antirez/mistral-5-nano-gguf:Q8_0-IQ2_XXS-Q2_K --gpus 0,1,2 --draft-model mtp
  ```

- foobarbif's B70 build MXFP4_MOE (57.0 GB: two files, experts MXFP4 as released, the rest Q8_0, the MTP layer in the
  model file). Its repository has no vision projector file, so the model reads text only. For images, first download
  ggml-org's projector file into the model folder:

  ```bash
  ~/seventy-env/bin/hf download ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF \
    mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
    --local-dir ~/.local/state/seventy/models/Mistral-5-Nano-NemoChonk-95B-A7B-B70-GGUF-MXFP4_MOE
  ```

  Then start the engine:

  ```bash
  ~/seventy-env/bin/seventy engine --model foobarbif/Mistral-5-Nano-NemoChonk-95B-A7B-B70-GGUF:MXFP4_MOE --gpus 0,1,2 \
    --draft-model mtp
  ```

- detectivevoke's Concise v2 IQ1_M build (30.4 GB: a fine-tune that thinks less; experts IQ1_M, the rest Q8_0, the
  MTP layer in the model file). Its repository has no vision projector file, so the model reads text only. For
  images, first download unsloth's projector file into the model folder:

  ```bash
  ~/seventy-env/bin/hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF mmproj-BF16.gguf \
    --local-dir ~/.local/state/seventy/models/Mistral-5-Nano-Concise-GGUF-IQ1_M
  ```

  Then start the engine:

  ```bash
  ~/seventy-env/bin/seventy engine --model detectivevoke/Mistral-5-Nano-Concise-GGUF:IQ1_M --gpus 0,1,2 \
    --draft-model mtp
  ```

The model folder is in `~/.local/state/seventy/models` (with `SEVENTY_HOME` set: in `$SEVENTY_HOME/models`); the
engine prints its path. On 4 GPUs, give `--gpus 0,1,2,3`. For text only, add `--no-vision`: the engine does not
download the vision projector file.

Speed on 3 GPUs (250 W) with MTP: 1, 4 and 8 streams of 256 tokens (greedy) after the same 305-token prompt,
tokens per second of all streams together; llama.cpp (sm_70 build, `-fa on -np 8`) on the same file and GPUs:

| Build | Size | KV tokens per GPU | seventy, 1 / 4 / 8 streams | llama.cpp, 1 / 4 / 8 streams |
|---|---:|---:|---|---|
| ggml-org MXFP4 | 53.4 GB | 1,683,152 | 288 / 768 / 1,150 | 56 / 138 / 170 |
| unsloth UD-Q3_K_XL | 49.9 GB | 1,841,840 | 230 / 639 / 977 | 61 / 105 / 173 |
| unsloth UD-IQ2_XXS | 26.8 GB | 3,163,456 | 242 / 651 / 946 | 60 / 94 / 158 |
| AtomicChat Q3_K_M | 47.6 GB | 1,969,776 | 241 / 643 / 911 | 64 / 105 / 158 |
| antirez Q8_0-IQ2_XXS-Q2_K | 36.3 GB | 2,986,896 | 234 / 650 / 894 | 55 / 101 / 183 |
| foobarbif B70 MXFP4_MOE | 55.2 GB | 1,689,232 | 295 / 787 / 1,189 | 57 / 107 / 174 |
| grokked-it IQ3_M | 45.1 GB | 2,256,400 | 194 / 501 / 735 | 54 / 94 / 153 |
| detectivevoke Concise v2 IQ1_M | 27.0 GB | 3,326,064 | 300 / 811 / 1,192 | 52 / 96 / 155 |

On 2 GPUs, UD-IQ2_XXS holds 2,299,312 KV tokens per GPU (with MTP and images) and decodes 211 / 590 / 781 tokens
per second; on 4 GPUs, 3,646,640 KV tokens per GPU and 271 / 762 / 1,113 tokens per second. UD-Q3_K_XL runs on 2
GPUs with 30 % of its experts in host memory (`--expert-offload 0.3`): 1,464,448 KV tokens per GPU, 58 / 159 / 240
tokens per second.

The i-quant experts read fewer bytes than MXFP4, but their decoding takes more GPU work: at 1 / 4 / 8 streams the other
builds decode 15 to 22 % slower than ggml-org's MXFP4 build (grokked-it's IQ3_M 33 to 36 % slower), and detectivevoke's
IQ1_M build, which has the fewest expert bytes, 4 to 6 % faster. seventy computes the products of the dequantized values
exactly (FP16 activations, FP32 sums). Against llama.cpp on the same file (which rounds the activations to 8 bits),
seventy picks llama.cpp's greedy token at 161 of 163 positions with either unsloth build, and at 159 of 163 with
AtomicChat's Q3_K_M (the median difference of the log-probabilities of llama.cpp's three best tokens: 0.03 to 0.04).
AtomicChat's build has no MTP layer: the panel adds the MTP file of ggml-org's build (tested: 41 % of the drafts
accepted, 2.25 tokens per step). llama.cpp does not read antirez's DwarfStar file; its llama.cpp column is a copy of
the same blocks in the `nemochonk` layout. Against it, seventy picks llama.cpp's greedy token at 159 of 163 positions
(median difference 0.05); its MTP layer accepts 42 % of the drafts (2.27 tokens per step).

foobarbif's B70 build, grokked-it's IQ3_M build and detectivevoke's Concise v2 (a fine-tune that thinks less) keep the
MTP layer in the model file. Against llama.cpp on the same file, seventy picks llama.cpp's greedy token at all 163
positions with the B70 build (median difference 0.03), at 161 of 163 with IQ3_M (0.04) and at 191 of 192 with
Concise IQ1_M (0.06). Their MTP layers accept 41 % (B70), 32 % (IQ3_M: the MTP layer's experts are IQ3_S too) and 47 %
(Concise) of the drafts. The IQ3_S experts decode slower than the other block formats. With all three, chat, a tool
call and an image (B70 with ggml-org's projector file, Concise with unsloth's, IQ3_M with its own) work; with Concise
IQ1_M, which its author marks as "emergency only", the model alone writes a malformed tool call (llama.cpp too, without
its tool-call grammar); with the grammar of the call ([constrained decoding](ADVANCED.md#tune-the-engine)) seventy gives
`get_weather` with `{"city": "Lyon"}`, the reply of llama.cpp's server on the same file. A code request spent all its
tokens on thinking. The checksums of the downloaded files are those of their repositories.

You can run each command again: the engine and `hf download` do not download again the files that they have. A model
folder holds one model: the engine refuses a folder with the files of more than one model, and names them. Without
the vision projector file, the KV
cache of each GPU holds about 1.8 million tokens on 3 GPUs with ggml-org's build (with MTP). From a network disk,
the GGUF model on 3 GPUs took 610 s to start.

### One GPU of 12 GB

unsloth's UD-IQ2_XXS build of Mistral 5 Nano runs on one GPU of 12 GB of compute capability 7.0 (for example a
TITAN V) with 95 % of its experts in host memory (21 GiB, page-locked) and no drafter.

On the panel: on **Models**, select **Download** next to **GGUF UD-IQ2_XXS**. On **Start** (**Guided**), select the
model and 1 GPU. The plan keeps 95 % of the experts in host memory, leaves the MTP drafter out (its layer and experts
do not fit next to the experts; with most experts in host memory, drafts are not faster), runs 4 streams and sets the
context to what the KV cache holds.

Without the panel:

1. Make the model folder with the UD-IQ2_XXS files, as in
   [The GGUF model of Mistral 5 Nano without the panel](#the-gguf-model-of-mistral-5-nano-without-the-panel).
2. Start the engine. Do one of these:

   - The panel's start (the GPU copies the experts that a step needs from host memory):

     ```bash
     ~/seventy-env/bin/seventy engine --model ./nano-gguf --gpus 0 --expert-offload 0.95 \
       --max-num-seqs 4 --max-model-len 204800
     ```

   - The same with the CPU computing the experts in host memory in decoding steps
     ([The CPU computes the experts in host memory](#the-cpu-computes-the-experts-in-host-memory)):

     ```bash
     ~/seventy-env/bin/seventy engine --model ./nano-gguf --gpus 0 --expert-offload 0.95 \
       --max-num-seqs 4 --max-model-len 204800 --expert-compute cpu
     ```

The options of llama.cpp for this case and the options of seventy that do the same:

| llama.cpp | seventy |
|---|---|
| `-cmoe`, `-ncmoe N`, `-ot exps=CPU` (experts in host memory) | `--expert-offload` (the panel: up to 0.95) |
| `--load-mode none` (experts in locked memory) | always: the experts in host memory are page-locked |
| The CPU computes the host experts for small batches | `--expert-compute cpu` (decoding steps) |
| `--moe-cache-mib`, `--moe-cache-fit` (a GPU cache of host experts) | 16 GPU slots per layer and the expert profile, without a setting |
| `-ctk q8_0 -ctv q8_0` | the INT8 KV cache (default) |
| `-c`, `-np`, `-ub` | `--max-model-len`, `--max-num-seqs`, `--prefill-budget` |
| `--no-mmproj` | `--no-vision` (3.3 GB more for the KV cache) |
| `--fit` (options from the free memory) | the panel's plan and Guided |

Limits:

- The panel's estimate gives no start with the default settings on one 12 GB GPU for the builds with MXFP4 or
  UD-Q3_K_XL experts.
- seventy runs only on GPUs of compute capability 7.0. A GPU of 12 GB of another kind (for example an RTX 3060) is
  refused, by the panel and by the engine.

## Inkling 2 Mini

Inkling 2 Mini runs on 1 to 4 GPUs of 32 GB. The start and request commands are in
[Run Inkling 2 Mini](../README.md#run-inkling-2-mini). Its vision tower takes 0.64 GB; `--no-vision` gives this memory
to the KV cache. Images are tested on 1, 2, 3 and 4 GPUs, with and without the DFlash2 drafter. Image sizes and
limits: [Images](ADVANCED.md#images).

### DFlash2 or DSpark

`incoai/Inkling-2-Mini-DFlash2` drafts 7 tokens per step (a block of 8). The model's own DSpark drafter
(`--draft-model mtp`) drafts 2 tokens per step by default (`--mtp-tokens` 1 to 7); with more, its later drafts are
seldom accepted and each verify row reads more experts. When the DFlash2 drafter is downloaded, the panel selects
it; else it selects the DSpark drafter.

In a GGUF folder, the DSpark drafter is a GGUF file beside the model file (`--draft-model mtp`). The panel's download
of an unsloth build adds `dspark-Inkling-2-Mini-Q8_0.gguf`. seventy reads the two layouts of unsloth's drafter files:
the mainline layout of llama.cpp (`dspark-Inkling-2-Mini-Q8_0.gguf`, and
`dspark/dspark-Inkling-2-Mini-BF16-mainline.gguf_file` renamed to `.gguf`), whose Markov head is folded with the
head of the original model, and unsloth's own layout
(`dspark/dspark-Inkling-2-Mini-BF16.gguf`, `dspark-Inkling-2-Mini-Q8_0_Old.gguf`). The BF16 file of unsloth's layout
holds the values of `mtp.safetensors` bit for bit, so it drafts the same tokens. You can also put `mtp.safetensors`
of the Hugging Face model in the GGUF folder: the folder stays a GGUF model, and the drafter reads `mtp.safetensors`
before a GGUF drafter file. With every step verifying drafts (`SEVENTY_SPEC_ADAPTIVE=0 SEVENTY_SPEC_PLAIN=0`), the
engine on the NVFP4 checkpoint gives the same replies and the same drafts, accepted drafts and verify steps on each
of 6 greedy chat requests (2 drafts per step) with `mtp.safetensors` (in two runs) and with unsloth's BF16 file:
55.9 % of the drafts accepted. The mainline Q8_0 file gives the same replies with 56.0 %. On unsloth's UD-Q4_K_XL,
57.6 % to 57.8 % of the drafts are accepted with each of the three files and 57.8 % with `mtp.safetensors` beside it.

On one GPU, the DFlash2 drafter makes one stream faster. At 4 streams of chat prompts, its verify steps give fewer
tokens per second than plain decode steps, so the engine takes plain steps there by itself
([plain steps](ADVANCED.md#plain-steps)) and runs at about the speed of no drafter.

Tokens per second of all streams (engine step times, 4 chat prompts, temperature 1, 384 tokens per request, 250 W).
The rows of 2, 3 and 4 GPUs come from another 4-GPU machine with the same GPUs (4 x V100-SXM2 32 GB, NVLink, 250 W):

| GPUs | Drafter | 1 stream | 4 streams | 8 streams |
|---|---|---:|---:|---:|
| 1 | none | 71.4 | 183.0 | 266.9 |
| 1 | DFlash2 | 97.7 | 180.6 | 278.0 |
| 1 | DSpark, 2 drafts | 85.4 | 191.3 | 268.2 |
| 1 | DSpark, 7 drafts | 66.0 | 142.6 | |
| 2 | none | 80.9 | 225.4 | 347.4 |
| 2 | DFlash2 | 127.9 | 208.8 | 372.8 |
| 3 | none | 86.9 | 252.4 | 403.9 |
| 3 | DFlash2 | 142.5 | 258.9 | 412.5 |
| 4 | none | 93.8 | 283.3 | 454.4 |
| 4 | DFlash2 | 154.8 | 287.7 | 451.7 |

Tokens per verify step (with the bonus token), one GPU, one stream, temperature 1, up to 1,024 tokens per reply:
DFlash2 4.13, DSpark (7 drafts) 3.70. The four prompts: three questions of the GSM8K test set (Janet's ducks, Josh's
house, James's sprints), each with "Please reason step by step, and put your final answer within \boxed{}.", and a
request for a Python function `has_close_elements(numbers: list[float], threshold: float) -> bool` (a HumanEval
task). With the method of the card of `incoai/Inkling-2-Mini-DFlash2` (the first 20 problems of the GSM8K test set
with that suffix, temperature 1, up to 4,096 tokens, 7 drafts), the DSpark drafter gives 3.51 tokens per verify step
(the card's DSpark number on all of GSM8K: 3.52).

### The GGUF model of Inkling 2 Mini without the panel

Start the engine on one GPU with the DFlash2 drafter. The engine downloads the UD-Q4_K_XL file (17.6 GB), the vision
projector file (0.64 GB), and the configuration, the chat template and the tokenizer of
`thinkingmachines/Inkling-2-Mini` into one model folder ([GGUF checkpoints](ADVANCED.md#gguf-checkpoints)):

```bash
~/seventy-env/bin/seventy engine --model unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL --gpus 0 \
  --draft-model incoai/Inkling-2-Mini-DFlash2
```

Or, for text only, without the vision projector file:

```bash
~/seventy-env/bin/seventy engine --model unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL --gpus 0 \
  --draft-model incoai/Inkling-2-Mini-DFlash2 --no-vision
```

The same projector file gives images to the GGUF builds of Inkling 2 Mini whose repository has none: download it
into their model folder. You can run each command again: the engine does not download again the files that it has.

## MiniCPM5

MiniCPM5-15B-A2.5B has a dense first layer and 27 mixture-of-experts layers, attention with 32 query heads and 2 KV
heads. Its configuration gives a context of up to 524,288 tokens. seventy is tested with contexts of up to
128,000 tokens (GGUF Q4_K_M, one GPU) and up to 499,500 tokens (BF16, 4 GPUs). In a needle test (one fact in a long
prompt, greedy, thinking off), the model finds the fact in a prompt of 245,700 tokens at 10 %, 50 % and 90 % depth.
In a prompt of 499,500 tokens, it finds the fact at 90 % depth but not at 10 % depth (about 450,000 tokens back). The
earlier prefill kernel gives the same reply, so this is a limit of the model. The panel recommends the BF16
checkpoint and OpenBMB's GGUF Q4_K_M, each with the DSpark drafter `openbmb/MiniCPM5-15B-A2.5B-DSpark`. The start
and request commands of the BF16 checkpoint are in [Run MiniCPM5](../README.md#run-minicpm5).

On one 32 GB GPU with the DSpark drafter and 8 streams, the BF16 checkpoint leaves a KV cache of about 32,000 tokens,
and the GGUF Q4_K_M about 1.37 million.

### DSpark

The DSpark drafter drafts 7 tokens per step and gives each draft a confidence. The engine verifies only as many of
them as pay off at the current speed of the GPUs: 2, 3, 4, 6 or 8 rows per sequence
([adaptive verify rows](ADVANCED.md#adaptive-verify-rows)). The drafter also serves the GGUF files of the model
(tested with Q4_K_M and Q8_0).
`openbmb/MiniCPM5-2B-DSpark` is the drafter of MiniCPM5-2B. seventy also reads OpenBMB's GGUF files of the two
drafters (`openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF`, `openbmb/MiniCPM5-2B-DSpark-GGUF`): give the folder of the GGUF
file to `--draft-model`. They hold the same BF16 values. With all 8 rows verified and no plain steps
(`SEVENTY_SPEC_ADAPTIVE=0 SEVENTY_SPEC_PLAIN=0`), the GGUF and the safetensors drafter give the same replies and the
same drafts, accepted drafts and steps on each of 6 greedy chat requests (GGUF Q8_0 targets, 15B and 2B).

### The GGUF model of MiniCPM5 without the panel

Start the engine on one GPU with the DSpark drafter. The engine downloads the GGUF file and the configuration, the
tokenizer and the chat template of `openbmb/MiniCPM5-15B-A2.5B` into one model folder
([GGUF checkpoints](ADVANCED.md#gguf-checkpoints)). Q4_K_M (9.1 GB):

```bash
~/seventy-env/bin/seventy engine --model openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M --gpus 0 \
  --draft-model openbmb/MiniCPM5-15B-A2.5B-DSpark
```

Q8_0 (16.0 GB):

```bash
~/seventy-env/bin/seventy engine --model openbmb/MiniCPM5-15B-A2.5B-GGUF:Q8_0 --gpus 0 \
  --draft-model openbmb/MiniCPM5-15B-A2.5B-DSpark
```

You can run each command again: the engine does not download again the files that it has.

### MiniCPM5-2B and MiniCPM5-1B

The dense MiniCPM5-2B and MiniCPM5-1B take the same steps with their own repositories. Each runs on one GPU.

MiniCPM5-2B Q8_0 with its DSpark drafter:

```bash
~/seventy-env/bin/seventy engine --model openbmb/MiniCPM5-2B-GGUF:Q8_0 --gpus 0 --draft-model openbmb/MiniCPM5-2B-DSpark
```

MiniCPM5-1B Q8_0 without a drafter:

```bash
~/seventy-env/bin/seventy engine --model openbmb/MiniCPM5-1B-GGUF:Q8_0 --gpus 0
```

You can run each command again: the engine does not download again the files that it has.

## Experts in host memory

`--expert-offload F` keeps the share F of each GPU's routed experts in host memory. This frees GPU memory for the KV
cache, or runs a model on GPUs that cannot hold all of its experts. The MTP layer's experts stay on the GPUs.

- It works for experts in every format: NVFP4, MXFP4, FP8, BF16, FP16, MXFP8 (Inkling 2 Mini) and GGUF, also with
  `--gguf-int8`. The experts move in the form that the GPU keeps them: FP8 experts in FP8, BF16, MXFP8 and GGUF float
  experts in FP16. The replies are the same as with all experts on the GPUs.
- Inkling 2 Mini: layers 6 to 17 run 3 times
  for each token, and each pass can pick other experts. These layers get 16 GPU slots for each pass (48), so the
  experts of all three passes stay on the GPU for the next token. The extra slots take at most half of the GPU memory
  that the share frees in a layer: on one GPU 1.6 GiB at `--expert-offload 0.5`, 1.2 GiB at 0.9. The replies are the
  same as without offload. Tokens per second on one GPU (engine step times, 4 chat prompts, temperature 1, 256 tokens
  per request; GPU memory from the memory model):

  | `--expert-offload` | GPU memory | 1 stream | 4 streams | 8 streams |
  |---|---|---:|---:|---:|
  | 0 | | 72.1 | 184.9 | 261.4 |
  | 0.5 | 3.2 GiB less | 48.3 | 63.8 | 79.0 |
  | 0.9 | 7.5 GiB less | 20.7 | 18.1 | 20.4 |

  With 8 slots per pass (`SEVENTY_EXPERT_POOL=8`): 43.4, 51.3 and 56.3 tokens per second at 0.5 (3.9 GiB less), 18.3,
  15.9 and 17.6 at 0.9 (7.8 GiB less). The DFlash2 drafter's verify steps pick more experts, so with offload it was not
  faster than no drafter (8 slots, 0.5: 38.7, 50.6 and 58.7 tokens per second). A prompt of 8,192 tokens takes 2.1,
  2.1 and 2.25 s at 0, 0.5 and 0.9.
- Each MoE layer keeps 16 GPU slots per GPU in which the experts in host memory take turns (`SEVENTY_EXPERT_POOL`
  sets the count). Flash-Next and the Flash-Next Coder keep 8: 16 is not measured for them. The slots come out of the
  experts that stay on the GPUs. Tokens per second with 8 and 16 slots, no drafter (engine step times, 4 chat
  prompts, temperature 1, 256 tokens per request; the same replies with 8 and 16 slots):

  | Model | GPUs | `--expert-offload` | slots | 1 stream | 4 streams | 8 streams |
  |---|---:|---:|---:|---:|---:|---:|
  | Mistral 5 Nano (official) | 3 | 0.25 | 8 | 70.2 | 93.8 | 111.0 |
  | Mistral 5 Nano (official) | 3 | 0.25 | 16 | 81.5 | 125.5 | 151.6 |
  | Mistral 5 Nano (official) | 3 | 0.5 | 8 | 46.8 | 57.7 | 66.6 |
  | Mistral 5 Nano (official) | 3 | 0.5 | 16 | 55.4 | 67.4 | 76.5 |
  | Qwen4-35B-A3B (RadixArk NVFP4) | 1 | 0.5 | 8 | 37.5 | 43.8 | 52.3 |
  | Qwen4-35B-A3B (RadixArk NVFP4) | 1 | 0.5 | 16 | 44.3 | 53.1 | 59.8 |
  | Qwen4-35B-A3B (unsloth UD-Q4_K_XL) | 1 | 0.5 | 8 | 38.6 | 37.3 | 44.0 |
  | Qwen4-35B-A3B (unsloth UD-Q4_K_XL) | 1 | 0.5 | 16 | 43.2 | 40.9 | 46.1 |
  | Qwen3.6-35B-A3B (unsloth UD-Q4_K_XL) | 1 | 0.5 | 8 | 41.1 | 42.9 | 50.5 |
  | Qwen3.6-35B-A3B (unsloth UD-Q4_K_XL) | 1 | 0.5 | 16 | 48.1 | 50.7 | 56.7 |

- The most used experts stay on the GPUs, by an expert profile. Flash-Next, the Flash-Next Coder and Inkling 2 Mini
  have built-in profiles. The other models (Mistral 5 Nano, Qwen4, Qwen3.6-35B-A3B, MiniCPM5) have none: without
  `--expert-profile` the experts with the lowest numbers stay on the GPUs, and the panel's plan says so.
- Each step copies the experts that it needs from host memory over PCIe, and each layer waits for the GPU with the
  most misses. Decoding gets slower as the share grows. Flash-Next on four 16 GB GPUs needs about 60 % of its experts
  in host memory.
- `--expert-profile FILE` places the experts by FILE and adds the counts of the run to FILE when the engine stops.
  A FILE of another model or version, or a file that is not a profile, stops the start with the reason.
  Run once without offload to learn the profile of your work, then use it with offload:

  ```bash
  ~/seventy-env/bin/seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --gpus 0,1,2,3 \
    --expert-profile ~/fn-experts.json
  ```

  ```bash
  ~/seventy-env/bin/seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --gpus 0,1,2,3 \
    --expert-offload 0.25 --expert-profile ~/fn-experts.json
  ```

### Experts on disk

`--expert-disk S` keeps the share S of the experts in host memory (`--expert-offload`) in the model files. Use it for a
model that is larger than the GPUs and the host memory together. Host memory keeps the other experts (the most used
first, then the most recently used) and a buffer of one layer. When a step needs an expert that is not in host
memory, the engine reads it from the GGUF file. It reads with several requests in flight, without the page cache, and
it writes nothing to the disk. On the panel: **Experts on disk** under **Experts in host memory** (**Start**,
**Advanced**, **GPUs and memory**; off by default). The plan shows the host memory and the bytes that stay in the
files.

1. Keep the GGUF files on a local SSD (an NVMe SSD reads several GB/s; a network share is much slower).
2. Start the engine. Do one of these:

   - Half of the experts in host memory stay in the file:

     ```bash
     ~/seventy-env/bin/seventy engine --model ./model-gguf --gpus 0 --expert-offload 0.5 --expert-disk 0.5
     ```

   - All of them stay in the file (the least host memory):

     ```bash
     ~/seventy-env/bin/seventy engine --model ./model-gguf --gpus 0 --expert-offload 0.5 --expert-disk 1
     ```

Limits:

- GGUF builds of the Qwen and MiniCPM5 mixture-of-experts models. Not Mistral 5 Nano, not Inkling 2 Mini, not NVFP4
  or MXFP4 checkpoints, not with `--expert-compute cpu`: the engine stops before it loads the model, with the reason.
- The replies are the same as with all of these experts in host memory, at the same GPU count.
- Decoding is as fast as the disk reads the experts that the GPU slots and the host memory do not hold. Prompt steps
  read every expert of a layer that is not in host memory. Two SATA SSDs in RAID 1 read 0.70 to 0.78 GB/s with 4 to
  16 reads in flight (0.26 to 0.64 GB/s with one). The engine's `/metrics` give the reads
  (`seventy:expert_disk_reads_total`, `seventy:expert_disk_read_bytes_total`).
- A read that fails stops the engine with the reason.

### The CPU computes the experts in host memory

With experts in host memory, the CPU can compute them in decoding steps (`--expert-compute cpu`). The GPU then does
not copy them over PCIe; it computes the experts in its own memory at the same time. Prompt steps still read the
experts in host memory over PCIe. On the panel, the switch is **CPU computes the host experts** under **Experts in
host memory** (**Start**, **Advanced**, **GPUs and memory**; off by default).

The option is for GGUF builds of Mistral 5 Nano, Qwen3.6-35B-A3B, Qwen4-35B-A3B, MiniCPM5 and Inkling 2 Mini, NVFP4
checkpoints of the Qwen models and of Inkling 2 Mini, and Mistral's checkpoint of Mistral 5 Nano, on one or more
GPUs. The experts stay in host memory once: the GPU reads the CPU's copy in prompt steps.

Start the engine. With a GGUF build of Mistral 5 Nano by its name, for example unsloth's UD-IQ2_XXS, the engine makes
the model folder as in
[The GGUF model of Mistral 5 Nano without the panel](#the-gguf-model-of-mistral-5-nano-without-the-panel). Do one of
these:

- Mistral 5 Nano (GGUF), one GPU, all experts in host memory (the least GPU memory):

  ```bash
  ~/seventy-env/bin/seventy engine --model unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-IQ2_XXS --gpus 0 \
    --expert-offload 1 --expert-compute cpu
  ```

- The same, with less GPU memory (7.4 GB of a 32 GB V100 in use, a KV cache of 597,152 tokens; the same speed):

  ```bash
  ~/seventy-env/bin/seventy engine --model unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-IQ2_XXS --gpus 0 \
    --expert-offload 1 --expert-compute cpu --gpu-memory-utilization 0.3
  ```

- Mistral 5 Nano (GGUF), one GPU, half of the experts in host memory. The GPU's half is a cache of the experts that
  the last tokens used (see the GPU expert cache below):

  ```bash
  ~/seventy-env/bin/seventy engine --model unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-IQ2_XXS --gpus 0 \
    --expert-offload 0.5 --expert-compute cpu
  ```

- Mistral's checkpoint of Mistral 5 Nano, one GPU:

  ```bash
  ~/seventy-env/bin/seventy engine --model mistralai/NemoChonk-Nano-95B-A7B-Preview --gpus 0 \
    --expert-offload 0.6 --expert-compute cpu
  ```

- Another model, for example Qwen4-35B-A3B UD-Q4_K_XL
  ([its GGUF folder](#the-gguf-model-of-qwen4-35b-a3b-without-the-panel)), one GPU:

  ```bash
  ~/seventy-env/bin/seventy engine --model ./qwen4-gguf/UD-Q4_K_XL --gpus 0 \
    --expert-offload 0.5 --expert-compute cpu
  ```

- Several GPUs, for example two. The engine of each GPU computes its own experts on its own part of the CPU cores:

  ```bash
  ~/seventy-env/bin/seventy engine --model unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-IQ2_XXS --gpus 0,1 \
    --expert-offload 0.5 --expert-compute cpu
  ```

The GPU expert cache (GGUF builds of Mistral 5 Nano, below 100 % in host memory): in each layer, the experts that
stay on the GPU are a cache of the experts that the last tokens used. The GPU computes the picks of the experts in the
cache, the CPU the others at the same time, and a copy in the background brings experts that the CPU computed into the
cache in place of the least recently used ones. Host memory then holds all experts of these layers.
`SEVENTY_CPU_EXPERT_POOL` sets the cache: `all` (the default: the whole GPU share), a number of slots per layer (the
rest of the GPU share keeps fixed experts), or `off` (no cache: the GPU share keeps fixed experts, and host memory
holds only the experts in host memory). The cache computes with the CPU's numbers, so at one setting the replies do
not depend on which experts the cache holds. Another setting can give other replies: fixed experts on the GPU and
`off` compute with other numerics.

Speed of Mistral 5 Nano GGUF builds on one V100 32 GB with two Xeon Gold 6244 (8 cores each, one memory channel each:
28 GB/s read together), no MTP, no images, one stream: four short prompts and one prompt of 3,947 tokens (`--max-num-seqs 4 --no-vision
--host-cache-gib 1`, no other work on the machine). Without the option, each layer keeps 16 GPU slots in which the
experts in host memory take turns; with all experts in host memory it has no slots. llama.cpp 76559a2 ran three
prompts of 3,600 to 3,900 tokens with `-ngl 99 -t 16 -lm none`.

| Build | Engine, options | Decode tok/s | Prompt tok/s |
|---|---|---:|---:|
| UD-IQ2_XXS | `--expert-offload 1 --expert-compute cpu` | 30.3 to 31.3 | 268 |
| UD-IQ2_XXS | `--expert-offload 1` | 15.2 to 15.4 | 264 |
| UD-IQ2_XXS | `--expert-offload 0.95 --expert-compute cpu`, `SEVENTY_CPU_EXPERT_POOL=off` | 30.9 to 31.4 | 299 |
| UD-IQ2_XXS | `--expert-offload 0.95` | 24.1 to 27.8 | 292 |
| UD-IQ2_XXS | `--expert-offload 0.5 --expert-compute cpu`, `SEVENTY_CPU_EXPERT_POOL=off` | 45.9 to 53.3 | 457 |
| UD-IQ2_XXS | `--expert-offload 0.5` | 41.5 to 47.2 | 494 |
| UD-IQ2_XXS | llama.cpp `-cmoe` (all experts on the CPU) | 17.9 to 18.4 | 283 to 298 |
| UD-Q3_K_XL | `--expert-offload 1 --expert-compute cpu` | 24.3 to 25.0 | 212 |
| UD-Q3_K_XL | `--expert-offload 0.55 --expert-compute cpu`, `SEVENTY_CPU_EXPERT_POOL=off` | 36.0 to 36.8 | 361 |
| UD-Q3_K_XL | `--expert-offload 0.55` | 25.7 to 32.1 | 467 |
| UD-Q3_K_XL | llama.cpp `-cmoe` | 7.4 to 10.6 | 164 to 176 |
| UD-Q3_K_XL | llama.cpp `-cmoe --moe-cache-fit` (a GPU cache of 22.8 GB; 31.6 GB in use) | 39.4 to 53.2 | 645 to 906 |

Limits:

- `--expert-offload` above 0. The engine refuses other models and checkpoints (for example a BF16 checkpoint: its
  experts would be twice in host memory) before it loads the model, with the reason.
- An x86-64 CPU with AVX2, FMA, F16C and BMI2. A CPU with AVX-512 uses a faster library (the AVX2 library is 20 to
  25 % slower per layer on the CPU above).
- The speed depends on the CPU's memory bandwidth and on free cores: other programs that use the CPU make decoding
  slower (17.9 to 22.9 tokens per second for UD-IQ2_XXS with all experts in host memory while other processes loaded
  models). On several GPUs, the engines of the GPUs share the cores and the memory bandwidth.
- The gain is largest with all experts in host memory. With a smaller share, the GPU keeps the experts that the last
  tokens used, and the GPU path gets closer.
- The MTP drafter: its verify steps read about 2.3 times the experts of a plain step. With all experts in host
  memory it gave 25.2 to 37.3 tokens per second (30 to 35 without it).
- The CPU uses the weights and number formats of the GPU's kernels (FP16 activations, FP32 sums, the GPU's FP16
  roundings); the order of the sums differs, and SwiGLU and SiTU-GLU use the CPU's `exp` and `tanh`. The replies
  repeat exactly from run to run at one share, and the GPU expert cache does not change them. Against the GPU path,
  3 of 5 greedy replies of Mistral 5 Nano were the same over 129 to 257 tokens; the 2 others changed where two tokens
  were almost tied (log-probability gaps of 0.003 and 0.04). Another share also changes the order of the sums.
- The CPU computes the expert layers of the types of the exact GPU products (IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS,
  IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, MXFP4, Q2_0, Q2_K, Q3_K, Q4_K, Q5_0, Q5_K, Q6_K, Q8_0) and NVFP4. Layers with
  experts of other types (for example Q4_0) stay on the GPU path with their 16 GPU slots; the engine says so once in
  its log, and the panel's plan counts them. The engine refuses a build in which no layer can use the CPU, before it
  loads the model.
- The GPU expert cache: GGUF builds of Mistral 5 Nano only. Layers whose experts the GPU keeps as Q6_K tiles or as
  planes (Q6_K, Q8_0, IQ4_NL, Q2_0) and Q5_0 layers have no cache; the CPU computes all their experts in host memory.
  The published Nano builds have none of these layers.

## Limits

- Experts in host memory are copied to the GPU when a step needs them, except with `--expert-compute cpu` (decoding
  steps only).
- Flash-Next drafts with its MTP layer. seventy has no DFlash2 drafter for Flash-Next, and it does not read GGUF
  drafter files (`dflash-*.gguf`).
- Mistral 5 Nano: images, no videos (tested on 3 and 4 GPUs). seventy reads the GGUF builds of llama.cpp's
  `nemochonk` architecture, with experts in any GGUF block format that it reads (engine runs: ggml-org's MXFP4,
  unsloth's UD-Q3_K_XL and UD-IQ2_XXS, AtomicChat's Q3_K_M, foobarbif's B70 MXFP4_MOE, grokked-it's IQ3_M and
  detectivevoke's Concise v2 IQ1_M), and the `mistral5` files of DwarfStar (engine run: antirez's
  Q8_0-IQ2_XXS-Q2_K). Its contexts are tested up to 917,000 tokens.
- Mistral 5 Nano: seventy does not read Basalt files (`*.basalt`, for example `jesdga/Mistral-5-Nano-Basalt`), the
  container of the Basalt engine. Use the official checkpoint (the same routed-expert bits) or ggml-org's MXFP4 GGUF
  build.
- Inkling 2 Mini: images, no videos (tested on 1 to 4 GPUs). The GGUF files are tested with images on 1 to 4 GPUs
  (ggml-org's NVFP4 on 1 and 2, unsloth's UD-Q4_K_XL on 2, 3 and 4, both with unsloth's vision projector file;
  ggml-org's NVFP4 also with ggml-org's projector file on 2). lmstudio's Q4_K_M and every other UD file of unsloth
  (IQ1_S to Q8_K_XL) are tested on 1 GPU.
- seventy does not read integer weights: GPTQ, AWQ, AutoRound, and compressed-tensors in the INT formats
  (`pack-quantized`) or the `mixed-precision` format. The Models check and the engine refuse these checkpoints with
  the reason, also when their config.json names another format. They also refuse drafters with quantized weights.
  Use the GGUF build of the same model and size. Few people use integer builds of the new models (Hub downloads in
  the 30 days to 2026-12-21):

  | Model | GPTQ, AWQ, AutoRound and INT builds | GGUF builds | GGUF build of the same size (runs) |
  |---|---:|---:|---|
  | Mistral 5 Nano | 193 (6 repositories) | 4,983,399 | unsloth UD-Q3_K_XL, 49.9 GB (the W3A16 build: 47.2 GB) |
  | Inkling 2 Mini | 7,982 (18) | 26,237,042 | unsloth UD-Q4_K_M, 16.6 GB, or ggml-org NVFP4, 17.6 GB (W4A16: 16.6 GB) |
  | MiniCPM5-15B-A2.5B | 9,842 (6), of which openbmb's AWQ (`-GPTQ`) 9,052 | 867,474, of which openbmb's 358,249 | openbmb Q4_K_M, 9.1 GB (openbmb's AWQ: 8.6 GB) |
  | MiniCPM5-2B | 939 (7) | 1,116,676 | openbmb Q4_K_M, 1.6 GB, or Q8_0, 2.7 GB (AWQ: 2.1 GB) |
  | MiniCPM5-1B | 63 (4) | 316,448 | openbmb Q8_0, 1.2 GB (AWQ: 1.2 GB) |
- MXFP8 weights (Flash-Next attention, Gated DeltaNet and shared experts) are kept as FP8 with their scale per 32
  values (exact). `--mxfp8-rows` keeps them as FP8 with one scale per row, which rounds a few of the smallest values.
