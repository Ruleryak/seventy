# seventy

seventy is an inference engine for NVIDIA V100 (sm_70) GPUs. It serves several model families: Qwen (the dense
Qwen3.8-27B, the Qwen4-35B-A3B and Qwen3.6-35B-A3B mixtures of experts, and Qwen3.8 Flash-Next), Mistral 5 Nano,
Inkling 2 Mini and MiniCPM5. It serves an OpenAI-compatible API and has a control panel in the browser.

**Status:** version 2.0.1, tested on 4 Tesla V100-SXM2-32GB GPUs with NVLink. The release notes list the other
tested systems.

- The design is in [docs/DESIGN.md](docs/DESIGN.md).
- To build and test the code, see [docs/DEVELOPING.md](docs/DEVELOPING.md).

## Models

seventy serves these architectures:

- Qwen:
  - `Qwen3_5ForConditionalGeneration`: Qwen3.8-27B and smaller dense models such as Qwen3.5-2B to 9B (text, images
    and videos).
  - `Qwen3_5MoeForConditionalGeneration`: Qwen3.6-35B-A3B, a mixture of experts with 3B active parameters.
  - `Qwen4ExpForConditionalGeneration`: Qwen3.8 Flash-Next, a mixture of experts with 512 experts per layer (text,
    images and videos).
  - `Qwen4MoeForConditionalGeneration`: Qwen4-35B-A3B, the same architecture as Flash-Next with 256 experts per layer
    and 3B active parameters (text, images and videos).
- Mistral 5 Nano: `NemoChonkForCausalLM`, a mixture of experts with 512 experts per layer, 95B parameters and 7B
  active (text and images; see [Run Mistral 5 Nano](#run-mistral-5-nano)).
- Inkling 2 Mini of Thinking Machines: `Inkling2LoopForConditionalGeneration`, a mixture of experts with 128 experts
  per layer whose middle layers run 3 times for each token (text and images; see
  [Run Inkling 2 Mini](#run-inkling-2-mini)).
- MiniCPM5 of OpenBMB (see [Run MiniCPM5](#run-minicpm5)):
  - `MiniCPM5MoEForCausalLM`: MiniCPM5-15B-A2.5B, a mixture of experts with 160 experts per layer and 2.5B active
    parameters (text).
  - `LlamaForCausalLM` with heads of 128 values: the dense MiniCPM5-2B and MiniCPM5-1B (text; tested with their
    GGUF Q8_0 files).

It reads NVFP4 weights (compressed-tensors, also mixed with FP8 per channel, and ModelOpt), FP8 weights (ModelOpt,
and the block-scaled FP8 of
Hugging Face checkpoints: routed experts stay FP8 on the GPUs, other weights FP16), BF16 and FP16 weights, Mistral's checkpoint format (MXFP4
experts), and llama.cpp GGUF files in 22 block formats ([GGUF checkpoints](docs/ADVANCED.md#gguf-checkpoints)). A
DFlash2 drafter, a DSpark drafter or the model's MTP layer makes decoding faster (speculative decoding).
[docs/MOE.md](docs/MOE.md) covers the mixture-of-experts models and expert offload to host memory. A loop adapter
runs the middle layers of Qwen3.8-27B, Qwen3.6-35B-A3B or Qwen3.8 Flash-Next several times for each token
([recurrent depth](docs/ADVANCED.md#recurrent-depth-loop-adapters)).

The **Models** page of the control panel lists the recommended builds of each model family with the GPU counts of
your machine that they fit, and the models on the machine (with **Remove**). It checks any Hugging Face repository or
local folder before you add it, and searches the Hub.

<details>
<summary>Tested models</summary>

GPUs: the number of 32 GB GPUs, unless the row names another size.

| Model | Checkpoint | Format | GPUs | Drafter |
|---|---|---|---|---|
| Qwen3.8-27B | `QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4` | NVFP4; text, images, videos | 1 to 4 | `incoai/Qwen3.8-27B-DFlash2`, or the MTP layer |
| Qwen3.8-27B | `unsloth/Qwen3.8-27B-GGUF` (UD-Q4_K_M) | GGUF, with the vision projector | 1 | the MTP layer in the file |
| Qwen3.5-4B, 9B and 2B, distilled from Qwen3.8 | `empero-ai/Qwen3.8-4B-Distill`, `empero-ai/Qwen3.8-9B-Distill`, `empero-ai/Qwen3.8-2B-Distill` | BF16 | 16 GB GPUs | the 9B: the MTP layer |
| Qwen3.5-2B, distilled from Qwen3.8 | `empero-ai/Qwen3.8-2B-Distill-GGUF` (Q8_0) | GGUF | 1 | the MTP layer in the file |
| Qwen3.6-35B-A3B | `nvidia/Qwen3.6-35B-A3B-NVFP4` | NVFP4; text, images, videos | 1 to 4 | `incoai/Qwen3.6-35B-A3B-DFlash2`, or the MTP layer |
| Qwen3.6-35B-A3B | `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` (UD-Q4_K_M, UD-Q4_K_XL, MXFP4_MOE) | GGUF, with the vision projector | 1 | the MTP layer in the file |
| Qwen3.6-35B-A3B, distilled from Qwen3.8 | `empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` (Q4_K_M) | GGUF | 1 to 4 | the MTP layer in the file |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B` | BF16; text, images, videos | 3 or 4 | the MTP layer |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B-FP8` | block-scaled FP8 experts (FP8 on the GPUs) | 3 or 4 | the MTP layer |
| Qwen4-35B-A3B | `RadixArk/Qwen4-35B-A3B-NVFP4` | NVFP4 experts (ModelOpt) | 1 to 4 (on 1 GPU, `--dense-q8` gives more KV cache) | `RadixArk/Qwen4-35B-A3B-Dflash2`, or the MTP layer |
| Qwen4-35B-A3B | `unsloth/Qwen4-35B-A3B-GGUF` (UD-Q4_K_XL) | GGUF, with the vision projector | 1 to 4 | the MTP layer in the file, or `RadixArk/Qwen4-35B-A3B-Dflash2` |
| Qwen3.8 Flash-Next | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | NVFP4; text, images, videos | 4, or 3 with `--expert-offload 0.25` | the MTP layer |
| Qwen3.8 Flash-Next | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (IQ3_XXS) | GGUF | 3 or 4 | the MTP layer of `ggml-org/Qwen3.8-Flash-Next-GGUF` |
| Qwen3.8 Flash-Next Coder | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` (IQ1_M) | GGUF, 256 of the 512 experts of each layer | 1 to 4 (1 GPU: 1 or 2 streams, `--prefill-budget 2048`, `--expert-offload 0.1` and `--max-image-pixels 4194304`, or `--no-vision` and `--expert-offload 0.05`) | the MTP layer of `ggml-org/Qwen3.8-Flash-Next-GGUF` |
| Mistral 5 Nano | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | Mistral's format: MXFP4 experts, the rest BF16; text, images | text: 3 or 4, 2 with `--expert-offload 0.25`, or 1 with `--expert-offload 0.8`; images: 3 or 4 | the MTP layer |
| Mistral 5 Nano | `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` (MXFP4) | GGUF: MXFP4 experts, the rest Q8_0; with the vision projector (Q8_0) | 3 or 4, or 2 with `--expert-offload 0.25` | the MTP file of the repository |
| Mistral 5 Nano | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (UD-Q3_K_XL, UD-IQ2_XXS) | GGUF: experts MXFP4, K-quants or i-quants (a type per layer); with the vision projector (BF16) | UD-Q3_K_XL: 3, 2 with `--expert-offload 0.3`, or 1 with `--expert-offload 0.55`; UD-IQ2_XXS: 2, 3 or 4, or 1 with `--expert-offload 0.25` | the MTP file of the repository |
| Mistral 5 Nano | `AtomicChat/NemoChonk-Nano-95B-A7B-GGUF` (Q3_K_M), `antirez/mistral-5-nano-gguf` (Q8_0-IQ2_XXS-Q2_K) | GGUF: K-quants (AtomicChat), DwarfStar's `mistral5` layout with IQ2_XXS and Q2_K experts (antirez); images with a BF16 vision projector | 3 | ggml-org's MTP file (AtomicChat), the MTP layer in the file (antirez) |
| Mistral 5 Nano | `foobarbif/Mistral-5-Nano-NemoChonk-95B-A7B-B70-GGUF` (MXFP4_MOE), `grokked-it/Mistral-5-Nano-95B-A7B-Preview-GGUF` (IQ3_M), `detectivevoke/Mistral-5-Nano-Concise-GGUF` (IQ1_M, a fine-tune) | GGUF: experts MXFP4, IQ3_S or IQ1_M; images with a vision projector (grokked-it's own, else ggml-org's or unsloth's) | 3 | the MTP layer in the file |
| Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini` | NVFP4 (ModelOpt); text, images | 1 to 4 | `incoai/Inkling-2-Mini-DFlash2`, or the DSpark drafter of the checkpoint (`mtp.safetensors`) |
| Inkling 2 Mini | `unsloth/Inkling-2-Mini-GGUF` (UD-Q4_K_XL), `ggml-org/Inkling-2-Mini-GGUF` (NVFP4), `lmstudio-community/Inkling-2-Mini-GGUF` (Q4_K_M) | GGUF; text with each build on 1 GPU; images with the vision projector of `unsloth/Inkling-2-Mini-GGUF` (`mmproj-BF16.gguf`), tested with NVFP4 on 1 and 2 GPUs and with UD-Q4_K_XL on 2, 3 and 4; ggml-org's NVFP4 also with its own projector (2 GPUs) | 1 to 4 | `incoai/Inkling-2-Mini-DFlash2` (tested with UD-Q4_K_XL) |
| MiniCPM5-15B-A2.5B | `openbmb/MiniCPM5-15B-A2.5B` | BF16; text | 2 to 4 (also 1, with a KV cache of 32,000 tokens) | `openbmb/MiniCPM5-15B-A2.5B-DSpark` |
| MiniCPM5-15B-A2.5B | `openbmb/MiniCPM5-15B-A2.5B-GGUF` (Q4_K_M, Q8_0) | GGUF; text | 1 | `openbmb/MiniCPM5-15B-A2.5B-DSpark` (tested with Q4_K_M) |
| MiniCPM5-2B | `openbmb/MiniCPM5-2B-GGUF` (Q8_0) | GGUF, dense; text | 1 | `openbmb/MiniCPM5-2B-DSpark` |
| MiniCPM5-1B | `openbmb/MiniCPM5-1B-GGUF` (Q8_0) | GGUF, dense; text | 1 | none |

A GGUF model reads images through its vision projector file (`mmproj-*.gguf`) in the model folder (Qwen models also
read videos). Without this file, the model reads text only. The panel downloads the projector file with the model
when the repository has one.

| Loop adapter | Model | GPUs |
|---|---|---|
| `sliderforthewin/Looped-Qwen3.8-27B` (v3.1) | Qwen3.8-27B (NVFP4, BF16 and GGUF checkpoints) | 1 to 4 |
| `sliderforthewin/Looped-Qwen3.8-Flash-Next` (ckpt_final) | Qwen3.8 Flash-Next | 4 |
| `SV212/Qwen3.6-35B-A3B-Looped` (PEFT) | Qwen3.6-35B-A3B (NVFP4 and GGUF checkpoints) | 1 to 4 |

</details>

To check a checkpoint folder before you start it:

```
seventy check-model /path/to/checkpoint
```

To check a downloaded model for files that changed on the Hub (a model ID in the Hugging Face cache, a snapshot
folder of the cache, or a GGUF folder that the panel made), and then download only these files:

```
seventy update-model Qwen/Qwen4-35B-A3B
seventy update-model Qwen/Qwen4-35B-A3B --fetch
```

`--fetch` downloads into a staging folder and checks the hash of each file; the model changes only when every file
passes, and then the old files leave the cache. A failed update leaves the model as it was, so you can run it again.
`--fetch` refuses a model that an engine uses, and an engine does not start with a model while its update runs. A
model in the cache moves to the folder of the new revision; the command prints it, and the panel's saved start
settings use it.

## Speed

These charts show the speed of seventy 1.10.0 on the 4 Tesla V100-SXM2-32GB GPUs of the test machine: tensor
parallel 4, NVLink between all GPUs, 250 W per GPU (300 W is faster), INT8 KV cache. Select a model to see its charts
and tables.

- Each request makes 1,024 tokens with thinking on and the model's recommended sampling settings (temperature 1.0,
  top_p 0.95, top_k 20).
- Each cell is four runs with four tasks: an explanation, a design note in prose, a function in code, and a
  step-by-step calculation. A drafter accepts more drafts on code and math than on prose, so the mix gives a typical
  speed.
- Each run has a fixed sampling seed, so the same code gives the same numbers.

<details>
<summary><b>Qwen4-35B-A3B</b><br>Select to show the charts and tables.</summary>

Mixture of experts `RadixArk/Qwen4-35B-A3B-NVFP4`, with the DFlash2 drafter `RadixArk/Qwen4-35B-A3B-Dflash2`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-qwen4-35b-a3b-total-dark.svg">
  <img alt="Qwen4-35B-A3B: Total decode speed in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-qwen4-35b-a3b-total-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-qwen4-35b-a3b-stream-dark.svg">
  <img alt="Qwen4-35B-A3B: Decode speed per stream in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-qwen4-35b-a3b-stream-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-qwen4-35b-a3b-prefill-dark.svg">
  <img alt="Qwen4-35B-A3B: Prefill speed in tokens per second for prompts from 2K to 256K tokens" src="docs/images/speed-qwen4-35b-a3b-prefill-light.svg">
</picture>

| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |
|---:|---:|---:|---:|
| 2,000 | 1 | 161 | 161 |
| 2,000 | 4 | 89 | 349 |
| 2,000 | 8 | 68 | 537 |
| 32,000 | 1 | 138 | 138 |
| 32,000 | 4 | 84 | 331 |
| 32,000 | 8 | 66 | 523 |
| 100,000 | 1 | 138 | 138 |
| 100,000 | 4 | 77 | 300 |
| 100,000 | 8 | 62 | 489 |
| 256,000 | 1 | 136 | 136 |
| 256,000 | 4 | 66 | 262 |
| 256,000 | 8 | 54 | 426 |

| Prompt (tokens) | Prefill tokens/s | Time to the first token |
|---:|---:|---:|
| 2,000 | 8,693 | 0.2 s |
| 32,000 | 13,334 | 2.4 s |
| 100,000 | 12,489 | 8.0 s |
| 256,000 | 9,098 | 28.1 s |

</details>

<details>
<summary><b>Qwen3.8 Flash-Next</b><br>Select to show the charts and tables.</summary>

Mixture of experts `nvidia/Qwen3.8-Flash-Next-FP4-Local`, with its MTP layer as the drafter.

**All experts on the GPUs.** The KV cache holds 1.96M tokens. 8 streams at 256,000 tokens of context need 2.05M
tokens, so that cell is not measured.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-total-dark.svg">
  <img alt="Qwen3.8 Flash-Next: Total decode speed in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-flash-next-total-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-stream-dark.svg">
  <img alt="Qwen3.8 Flash-Next: Decode speed per stream in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-flash-next-stream-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-prefill-dark.svg">
  <img alt="Qwen3.8 Flash-Next: Prefill speed in tokens per second for prompts from 2K to 256K tokens" src="docs/images/speed-flash-next-prefill-light.svg">
</picture>

| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |
|---:|---:|---:|---:|
| 2,000 | 1 | 119 | 119 |
| 2,000 | 4 | 71 | 282 |
| 2,000 | 8 | 54 | 431 |
| 32,000 | 1 | 114 | 114 |
| 32,000 | 4 | 68 | 271 |
| 32,000 | 8 | 53 | 428 |
| 100,000 | 1 | 117 | 117 |
| 100,000 | 4 | 68 | 269 |
| 100,000 | 8 | 51 | 407 |
| 256,000 | 1 | 105 | 105 |
| 256,000 | 4 | 61 | 238 |

| Prompt (tokens) | Prefill tokens/s | Time to the first token |
|---:|---:|---:|
| 2,000 | 4,602 | 0.4 s |
| 32,000 | 7,037 | 4.5 s |
| 100,000 | 6,680 | 15.0 s |
| 256,000 | 5,325 | 48.1 s |

</details>

<details>
<summary><b>Qwen3.8 Flash-Next, 25 % of the experts in host memory</b><br>Select to show the charts and tables.</summary>

Mixture of experts `nvidia/Qwen3.8-Flash-Next-FP4-Local`, with its MTP layer as the drafter.

**25 % of the experts in host memory** (`--expert-offload 0.25`). The KV cache holds 2.93M tokens, so 8 streams at
256,000 tokens of context fit. Each step copies the experts that it needs from host memory over PCIe, so the cost
grows with the number of streams.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-offload-total-dark.svg">
  <img alt="Qwen3.8 Flash-Next with 25 % of the experts in host memory: Total decode speed in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-flash-next-offload-total-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-offload-stream-dark.svg">
  <img alt="Qwen3.8 Flash-Next with 25 % of the experts in host memory: Decode speed per stream in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-flash-next-offload-stream-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-offload-prefill-dark.svg">
  <img alt="Qwen3.8 Flash-Next with 25 % of the experts in host memory: Prefill speed in tokens per second for prompts from 2K to 256K tokens" src="docs/images/speed-flash-next-offload-prefill-light.svg">
</picture>

| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |
|---:|---:|---:|---:|
| 2,000 | 1 | 102 | 102 |
| 2,000 | 4 | 52 | 206 |
| 2,000 | 8 | 36 | 283 |
| 32,000 | 1 | 100 | 100 |
| 32,000 | 4 | 53 | 209 |
| 32,000 | 8 | 37 | 298 |
| 100,000 | 1 | 103 | 103 |
| 100,000 | 4 | 53 | 211 |
| 100,000 | 8 | 37 | 296 |
| 256,000 | 1 | 93 | 93 |
| 256,000 | 4 | 49 | 192 |
| 256,000 | 8 | 34 | 267 |

| Prompt (tokens) | Prefill tokens/s | Time to the first token |
|---:|---:|---:|
| 2,000 | 2,417 | 0.8 s |
| 32,000 | 6,677 | 4.8 s |
| 100,000 | 6,282 | 15.9 s |
| 256,000 | 5,128 | 49.9 s |

</details>

<details>
<summary><b>Qwen3.8-27B</b><br>Select to show the charts and tables.</summary>

Dense model `QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4`, with the DFlash2 drafter.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-27b-total-dark.svg">
  <img alt="Qwen3.8-27B: Total decode speed in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-27b-total-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-27b-stream-dark.svg">
  <img alt="Qwen3.8-27B: Decode speed per stream in tokens per second for 1, 4 and 8 streams from 2K to 256K tokens of context" src="docs/images/speed-27b-stream-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-27b-prefill-dark.svg">
  <img alt="Qwen3.8-27B: Prefill speed in tokens per second for prompts from 2K to 256K tokens" src="docs/images/speed-27b-prefill-light.svg">
</picture>

| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |
|---:|---:|---:|---:|
| 2,000 | 1 | 280 | 280 |
| 2,000 | 4 | 187 | 750 |
| 2,000 | 8 | 135 | 1,069 |
| 32,000 | 1 | 208 | 208 |
| 32,000 | 4 | 145 | 577 |
| 32,000 | 8 | 104 | 824 |
| 100,000 | 1 | 193 | 193 |
| 100,000 | 4 | 109 | 434 |
| 100,000 | 8 | 74 | 588 |
| 256,000 | 1 | 156 | 156 |
| 256,000 | 4 | 73 | 295 |
| 256,000 | 8 | 44 | 345 |

| Prompt (tokens) | Prefill tokens/s | Time to the first token |
|---:|---:|---:|
| 2,000 | 3,974 | 0.5 s |
| 32,000 | 4,112 | 7.8 s |
| 100,000 | 3,284 | 30.4 s |
| 256,000 | 2,220 | 115.3 s |

</details>

**Mistral 5 Nano**: the speed charts of this model come in a later update of this page.

**Inkling 2 Mini**: the speed charts of this model come in a later update of this page.

**MiniCPM5-15B-A2.5B**: the speed charts of this model come in a later update of this page.

- A stream is one request. With 4 streams, 4 requests run at the same time.
- In the decode tests, the prompt is in the prefix cache. Thus the decode tests measure only the generation of tokens.
- In the prefill test, the prompt is not in the cache.
- Each point is the mean of the four runs of a cell. The bar shows their range.
- To measure your own GPUs, see "Speed charts" in [docs/DEVELOPING.md](docs/DEVELOPING.md).

## Quickstart

Start with the control panel to download a model, choose your GPUs, and run the engine.

You need Linux x86_64 (glibc 2.28 or later) and NVIDIA V100 GPUs with a working driver
([Requirements](docs/ADVANCED.md#requirements)). You do not need a CUDA toolkit or a compiler. uv installs Python 3.12
if necessary. To run seventy in Docker instead, you need Docker and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
and you skip steps 1 and 2.

### 1. Install uv

Skip this step if you already have a recent version of [uv](https://docs.astral.sh/uv/getting-started/installation/),
or if you use Docker.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

### 2. Install seventy

Run as your normal user:

```bash
uv venv --python 3.12 ~/seventy-env &&
uv pip install --python ~/seventy-env --torch-backend=cu129 \
  "seventy @ https://github.com/Ruleryak/seventy/releases/download/v2.0.1/seventy-2.0.1-py3-none-manylinux_2_28_x86_64.whl" &&
~/seventy-env/bin/seventy info
```

Check the reported GPUs, driver, and kernel library before continuing.

### 3. Start the control panel

If your browser is on the GPU machine:

```bash
~/seventy-env/bin/seventy panel
```

Open [http://127.0.0.1:8270/](http://127.0.0.1:8270/).

If your browser is on another computer, use this command instead:

```bash
~/seventy-env/bin/seventy panel --host 0.0.0.0
```

Open the URL printed in the terminal, with the address of the computer that runs seventy.

With Docker, if your browser is on the GPU machine:

```bash
docker run -d --name seventy --gpus all --ipc host -p 127.0.0.1:8270:8270 -p 127.0.0.1:8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface -v seventy-state:/state cr.hf.co/ruleryak/seventy:2.0.1
```

With Docker, if your browser is on another computer:

```bash
docker run -d --name seventy --gpus all --ipc host -p 8270:8270 -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface -v seventy-state:/state cr.hf.co/ruleryak/seventy:2.0.1
```

Open [http://127.0.0.1:8270/](http://127.0.0.1:8270/), or the address of the computer that runs seventy on port 8270.
The container log (`docker logs seventy`) says the same: inside a container the panel does not know the address of
the computer.

- The image ([cr.hf.co/ruleryak/seventy](https://huggingface.co/containers/Ruleryak/seventy)) holds seventy,
  Python and PyTorch. [docker/Dockerfile](docker/Dockerfile) builds it.
- Models go to your Hugging Face cache (`~/.cache/huggingface`), as without Docker. The panel settings and history
  stay in the `seventy-state` volume.
- To upgrade, remove the container (`docker rm -f seventy`) and run the command with the new version.

In the panel:

1. Open **Models**. The **Recommended** tab lists the builds of each model family. A column for each GPU count of your
   machine tells if the build fits. Select **Download** next to a build. What each model needs:
   - Qwen3.8-27B: one 32 GB GPU, or two 16 GB GPUs.
   - Qwen3.6-35B-A3B: one 32 GB GPU, or two 16 GB GPUs without the vision tower or with 2 streams.
   - Qwen4-35B-A3B: one 32 GB GPU, and 21 GB of free host memory (NVFP4) or 12 GB (UD-Q4_K_XL GGUF).
   - Qwen3.8 Flash-Next: four 32 GB GPUs (its Coder release: one).
   - Mistral 5 Nano: three or four 32 GB GPUs, or one or two with part of the experts in host memory (see
     [Mistral 5 Nano](docs/MOE.md#mistral-5-nano)).
   - Inkling 2 Mini: one 32 GB GPU. Two to four GPUs are faster.
   - MiniCPM5-15B-A2.5B: two 32 GB GPUs (BF16), or one GPU (GGUF Q4_K_M).

   When the download is done, the build shows **On this machine**. To use a DFlash2 or DSpark drafter, also select
   **Download** next to it.
2. Open **Start**. In **Guided**, one sentence holds the main choices: the model, the GPUs, what the engine is for,
   speed or exactness, and thinking. Select an underlined part of the sentence to change it.
3. Look at **What you get**: the room of each conversation with 1 to 32 streams, and the memory of one GPU. Then
   select **Start engine**.

The Start page selects the drafter by the model family:

- Qwen: a downloaded DFlash2 drafter that fits the model, else the MTP layer of the model (no download). The
  RadixArk drafter for Qwen4 is the default only for `RadixArk/Qwen4-35B-A3B-NVFP4`.
- Mistral 5 Nano: the MTP layer of the model.
- Inkling 2 Mini: the DFlash2 drafter when it is downloaded, else the DSpark drafter of the model (no download).
- MiniCPM5: the downloaded DSpark drafter.

**Advanced** on the Start page has every engine option, in seven sections. There you can change the drafter or
select **None** (see [Draft with the MTP layer of the model](docs/ADVANCED.md#draft-with-the-mtp-layer-of-the-model)).
A value that is different from the Guided choice is an override; its **Remove** goes back to the Guided value.
**Change it in Guided** opens the Guided choice that sets an option. The **?** next to each option tells what it
changes.

To add another model, open **Models** and then **Find and import**:

- **Check a Hub repository**: enter the Hugging Face repository and select **Check**. The panel tells you if seventy
  can serve the model and on how many of your GPUs it fits with the drafter that Start picks. For a GGUF repository,
  it lists the variants; for a variant that **Recommended** does not list, the fit shows on **Installed** after the
  download. Then select **Download**.
- **Search the Hub**: enter words of the model name and select **Search**. Select **Check** next to a result.
- **Import a folder**: enter a model folder, or a folder of model folders, that is already on the machine. Select
  **Check**, then **Add folder**. The panel does not copy the files.

**Installed** lists the models on the machine. **Remove** shows the files that it deletes and asks before it deletes
them. You cannot remove a model while the engine, the saved start settings or a download uses it.

**Check for updates** compares the files of a model in the Hugging Face cache, or of a GGUF build that the panel
downloaded, with the newest revision on the Hub. It reads no model file: the cache names each file by its hash. When
files changed, select **Update** to download only these files. The old files leave the cache, and the saved start
settings use the updated model. You cannot update a model while an engine uses it, and you cannot start the engine
with a model while its update runs. A failed update leaves the model as it was. The tooltip of the button lists the
files and their sizes. The panel does not know the Hub repository of a folder that you added, so it cannot check
it.

The panel connects to the Hugging Face Hub only when you select **Check**, **Search**, **Download**, **Check for
updates** or **Update**.

The **Dashboard** shows the speed, the requests, the KV cache and the GPUs (here 6 streams at 32K tokens of
context):

![The Dashboard of the control panel: tokens per second, requests, time to first token, KV cache in use, tokens per verify step, GPU utilization and GPU power](docs/images/panel-dashboard-dark.png)

**Show Totals** adds a row of totals since the engine started: tokens, requests, uptime, prompt tokens computed and
from the cache, tokens per step and GPU energy. **Reset Totals** starts the totals and the charts again from zero.

Keep the panel running. To run it in the background and at boot, see
[Run the panel as a service](docs/ADVANCED.md#run-the-panel-as-a-service).

### 4. Send a request

When the engine is ready, run this in another terminal on the GPU machine:

```bash
curl --fail-with-body -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.8-27B-QUASAR-NVFP4",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

## Run Mistral 5 Nano

Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 63 GB) is a mixture-of-experts model with 95B parameters,
of which 7B are active for each token. It needs 3 GPUs of 32 GB, or 2 with a quarter of its experts in host
memory (`--expert-offload 0.25`, slower decoding; tested with text). 4 GPUs decode faster and have a larger KV cache.
seventy reads its text model, its MTP layer and its vision encoder (images; tested on 3 and 4 GPUs).

License: the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md).
You can use the model free of charge. You must get a commercial license from Mistral before you use it if you
operate a Model as a Service business (you give other people access to the model, for example through an API), or
if the revenue of your company and its affiliates is more than 1 billion US dollars in any 12 months in a row.

In the panel: on **Models**, select **Download** next to **Mistral 5 Nano**. On **Start**, select the model and 3 or
4 GPUs. The Start page selects the MTP layer of the model as the drafter.

Without the panel:

1. Download the checkpoint (63 GB):

   ```bash
   ~/seventy-env/bin/hf download mistralai/NemoChonk-Nano-95B-A7B-Preview
   ```

2. Start the engine on 4 GPUs with the MTP layer as the drafter:

   ```bash
   ~/seventy-env/bin/seventy engine --model mistralai/NemoChonk-Nano-95B-A7B-Preview --gpus 0,1,2,3 --draft-model mtp
   ```

   Or on 3 GPUs:

   ```bash
   ~/seventy-env/bin/seventy engine --model mistralai/NemoChonk-Nano-95B-A7B-Preview --gpus 0,1,2 --draft-model mtp
   ```

3. Send a request. `reasoning_effort` sets how much the model thinks: `low`, `high` (the default) or `max`. The
   OpenAI values `none` and `minimal` give `low`, `medium` gives `high`, and `xhigh` gives `max`.

   ```bash
   curl --fail-with-body -sS http://127.0.0.1:8000/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{
       "model": "NemoChonk-Nano-95B-A7B-Preview",
       "messages": [{"role": "user", "content": "Say hello in one sentence."}],
       "reasoning_effort": "low"
     }'
   ```

4. Send an image. Replace `photo.jpg` with the path of your image file:

   ```bash
   {
     printf '{"model": "NemoChonk-Nano-95B-A7B-Preview", "reasoning_effort": "low",'
     printf ' "messages": [{"role": "user", "content": ['
     printf '{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'
     base64 -w 0 photo.jpg
     printf '"}}, {"type": "text", "text": "What is in this image?"}]}]}'
   } | curl --fail-with-body -sS http://127.0.0.1:8000/v1/chat/completions \
     -H 'Content-Type: application/json' --data-binary @-
   ```

The reply has the thinking in `reasoning_content` (and `reasoning`). Without sampling values in the request, the
engine samples as the model card tells: temperature 1.0, top_p 1.0, min_p 0.005. Image sizes and limits:
[Images](docs/ADVANCED.md#images). For the GGUF files, `--dense-q8` and the limits, see
[docs/MOE.md](docs/MOE.md#mistral-5-nano).

## Run Inkling 2 Mini

`thinkingmachines/Inkling-2-Mini` (NVFP4, 20.2 GB) runs on 1 to 4 GPUs of 32 GB. seventy reads its text model and its
vision tower (images; tested on 1 to 4 GPUs).

In the panel:

1. On **Models**, download **Inkling 2 Mini** and the drafter `incoai/Inkling-2-Mini-DFlash2` (1.0 GB).
2. On **Start**, choose the model and the GPUs. The drafter is the DFlash2 drafter when it is on the machine, else
   the model's own DSpark drafter.

Without the panel, use one of these commands. With a model ID, the engine downloads missing files.

One GPU with the DFlash2 drafter:

```bash
~/seventy-env/bin/seventy engine \
  --model thinkingmachines/Inkling-2-Mini \
  --draft-model incoai/Inkling-2-Mini-DFlash2 \
  --gpus 0
```

Four GPUs with the DFlash2 drafter:

```bash
~/seventy-env/bin/seventy engine \
  --model thinkingmachines/Inkling-2-Mini \
  --draft-model incoai/Inkling-2-Mini-DFlash2 \
  --gpus 0,1,2,3
```

One GPU with the model's own DSpark drafter (`mtp.safetensors`, no extra download; 2 drafts per step by default,
`--mtp-tokens` 1 to 7):

```bash
~/seventy-env/bin/seventy engine \
  --model thinkingmachines/Inkling-2-Mini \
  --draft-model mtp \
  --gpus 0
```

On one GPU, the DFlash2 drafter makes one stream 1.37 times faster than no drafter, and the DSpark drafter 1.2
times. With 4 or 8 streams, both run at about the speed of no drafter or faster: the engine takes plain decode steps
when the drafts do not pay ([DFlash2 or DSpark](docs/MOE.md#dflash2-or-dspark)).

Reasoning effort: a request's `reasoning_effort` is `none`, `minimal`, `low`, `medium`, `high` (the default), `xhigh`
or `max`. `"chat_template_kwargs": {"enable_thinking": false}` sets `none`; the model can still think a little. The
thinking is in the reply's `reasoning_content`.

```bash
curl --fail-with-body -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Inkling-2-Mini",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "reasoning_effort": "low"
  }'
```

To send an image, replace `photo.jpg` with the path of your image file:

```bash
{
  printf '{"model": "Inkling-2-Mini", "reasoning_effort": "low",'
  printf ' "messages": [{"role": "user", "content": ['
  printf '{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'
  base64 -w 0 photo.jpg
  printf '"}}, {"type": "text", "text": "What is in this image?"}]}]}'
} | curl --fail-with-body -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @-
```

Image sizes and limits: [Images](docs/ADVANCED.md#images). Drafters, GGUF files and limits:
[docs/MOE.md](docs/MOE.md#inkling-2-mini).

## Run MiniCPM5

`openbmb/MiniCPM5-15B-A2.5B` (BF16, 30 GB) runs on 2 to 4 GPUs of 32 GB. OpenBMB's GGUF files of the model run on one
GPU. The DSpark drafter `openbmb/MiniCPM5-15B-A2.5B-DSpark` (0.9 GB) serves both (tested with BF16 and the GGUF
Q4_K_M).

In the panel:

1. On **Models**, download **MiniCPM5-15B-A2.5B** (the BF16 checkpoint or the GGUF Q4_K_M) and its DSpark drafter.
2. On **Start**, choose the model and the GPUs. The Start page selects the DSpark drafter.

Without the panel, use one of these commands. With a model ID, the engine downloads missing files.

Two GPUs with the DSpark drafter:

```bash
~/seventy-env/bin/seventy engine --model openbmb/MiniCPM5-15B-A2.5B --gpus 0,1 \
  --draft-model openbmb/MiniCPM5-15B-A2.5B-DSpark
```

Four GPUs with the DSpark drafter:

```bash
~/seventy-env/bin/seventy engine --model openbmb/MiniCPM5-15B-A2.5B --gpus 0,1,2,3 \
  --draft-model openbmb/MiniCPM5-15B-A2.5B-DSpark
```

Four GPUs without a drafter:

```bash
~/seventy-env/bin/seventy engine --model openbmb/MiniCPM5-15B-A2.5B --gpus 0,1,2,3
```

Thinking is on by default. A request turns it off with `"chat_template_kwargs": {"enable_thinking": false}`. The
reasoning comes back in `reasoning_content`, and tool calls in `tool_calls`.

```bash
curl --fail-with-body -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "MiniCPM5-15B-A2.5B",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

The GGUF files, the DSpark drafter, and the dense MiniCPM5-2B and MiniCPM5-1B: [docs/MOE.md](docs/MOE.md#minicpm5).

## Advanced installation, startup and tuning

[docs/ADVANCED.md](docs/ADVANCED.md): requirements, installation with pip, the engine without the panel, 16 GB GPUs,
three GPUs, engine options, images, model downloads, network access, and the panel as a service.

## Use the API

The API base URL on the GPU machine is `http://127.0.0.1:8000/v1`. For a client on another computer, see
[Allow API access from another computer](docs/ADVANCED.md#allow-api-access-from-another-computer).
`/v1/models` gives the model name of the running engine.

- To turn thinking off for one request, add `"chat_template_kwargs": {"enable_thinking": false}` to the JSON body
  (as in the quickstart).
- Mistral 5 Nano and Inkling 2 Mini take `reasoning_effort` (see [Run Mistral 5 Nano](#run-mistral-5-nano) and
  [Run Inkling 2 Mini](#run-inkling-2-mini)). Qwen4-35B-A3B takes `off`, `low`, `high` (the default) or `xhigh`. The
  OpenAI values `none` and `minimal` give `off` and `low`, and `medium` gives `high`.
- Qwen models, Mistral 5 Nano and Inkling 2 Mini read images: an `image_url` part with a `data:` (base64) or
  `http(s):` URL, as in [Run Mistral 5 Nano](#run-mistral-5-nano). Qwen models also read videos (`video_url` parts).
  Sizes and limits: [Images](docs/ADVANCED.md#images).
- For streaming, add `"stream": true` and use curl's `--no-buffer` option.
- A tool call whose arguments are not JSON, or have a value that the tool's schema does not allow (for example text
  for an `integer` parameter), comes back with an `error` field that gives the reason. `/metrics` counts these calls
  in `seventy:invalid_tool_calls_total`.
- Mistral 5 Nano takes the requests that Mistral's request validation takes: the last message is a user or tool
  message, or an assistant message that the request continues (`"continue_final_message": true`, or `"prefix": true`
  on that message); tool call ids have 9 letters and digits (as in the replies), and the tool results answer the
  calls of the assistant message before them.

| Endpoint | Purpose |
| --- | --- |
| `/v1/chat/completions` | OpenAI-compatible chat, including streaming, tools, images, and videos |
| `/v1/completions` | OpenAI-compatible text completions |
| `/v1/models` | Available model information |
| `/tokenize` | Tokenization |
| `/detokenize` | Detokenization |
| `/health` | Engine health |
| `/metrics` | Prometheus metrics |
| `/info` | Engine settings, memory, and slower paths with their reasons (`fallbacks`, also on the panel dashboard) |

## Credits

seventy uses methods from these projects. Each source file that holds such a method names the project at the code
that uses it.

| Project | What seventy uses | License |
|---|---|---|
| [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM), a fork of [vLLM](https://github.com/vllm-project/vllm) | The push protocol of its tensor-parallel all-reduce for sm_70: the data in a slot is also its ready flag (`csrc/allreduce.cu`); the split-D structure of its sm_70 D256 prefill attention (`flash_attention_splitd` in `csrc/flash_attention.cu`); vLLM's rules of the request fields `bad_words` and `repetition_detection` (`seventy/engine/sampling.py`) | Apache-2.0 |
| [DeepSpec](https://github.com/deepseek-ai/DeepSpec) | The layout of the DSpark drafter and its Markov head (`seventy/model/dspark.py`) | MIT |
| [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | The split of the chunked gated delta rule into a sequential state recurrence and parallel chunk outputs (`csrc/gdn_chunk.cu`, and the chunked Gated DeltaProduct in `csrc/gdp_chunk.cu`) | MIT |
| [ggml](https://github.com/ggml-org/llama.cpp) (llama.cpp) | The GGUF file format, its block formats, their dequantization and the i-quant lookup tables (`seventy/gguf.py`, `seventy/gguf_tables.py`, `csrc/gguf.cu`, `csrc/gguf_tables.cuh`); the block definitions and the int8 dot products of its CUDA backend, copied with their license (`csrc/ggml/`), and the method of its `mul_mat_vec_q` kernel and its Q8_1 activations (`csrc/gguf_mmvq.cu`); the 16-entry table lookup of its `get_int_from_table_16` for 4-bit values (`csrc/gguf_gemv.cu`); the tensor names and the changes of its GGUF converters for Mistral 5 Nano, Inkling 2 and MiniCPM5 and of their vision projector files, and its MXFP4 nibble order (`seventy/gguf_nemochonk.py`, `seventy/gguf_inkling2.py`, `seventy/gguf_minicpm5.py`, `seventy/mxfp4.py`); parts of its Mistral 5 Nano and Inkling 2 models (`seventy/model/nemochonk.py`, `seventy/model/nemochonk_mtp.py`, `seventy/model/inkling2.py`, `seventy/ops/dsa.py`, `csrc/dsa.cu`); the reply format of MiniCPM5 (`seventy/api/minicpm5_chat.py`); its sampler chain of the server's request fields: penalties, DRY (ported in llama.cpp from Koboldcpp, original author pi6am), top_n_sigma, typical, XTC, dynamic temperature, mirostat, adaptive-p (`seventy/engine/chain.py`); the tool-call grammars of its chat parsers for Qwen, Mistral, Inkling and MiniCPM5 replies (`seventy/api/grammars.py`) | MIT |
| [Looped-Qwen3.8](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) ([loopedqwen](https://github.com/jasontitus/loopedqwen), [loopedqwen-next](https://github.com/jasontitus/loopedqwen-next)) | The format of its loop adapters and the forward pass of their passes: the entry, the mixers, the low-rank terms of each pass and LoopCD-Hidden; for Qwen4-Exp models the norms of each hyper-connection stream and the router's low-rank term (`seventy/model/loop.py`) | MIT |
| [LoopUS](https://huggingface.co/yhfgyyf/loop-Qwen4-35B-A3B-FP8) ([looped-Qwen3.8-Qwen4](https://github.com/yhfgyyf/looped-Qwen3.8-Qwen4)) | The format of its loop adapter for Qwen4 and the forward pass of its passes: the selective gates of the entry and the exit, the step embeddings and the low-rank terms in every pass (`seventy/model/loop.py`) | Apache-2.0 |
| [Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview), Mistral's fork of vLLM | The math of Mistral 5 Nano: the Gated DeltaProduct, the sparse attention and its indexer, the latent MoE, the residual streams and the MTP layer (`seventy/model/nemochonk.py`, `seventy/model/nemochonk_mtp.py`, `seventy/model/latent_moe.py`, `seventy/ops/dsa.py`, `csrc/dsa.cu`); the vision tower of Mistral 5 Nano (`seventy/model/pixtral.py`); the reply parser of Mistral models (`seventy/api/mistral_parsing.py`); the DSpark drafter of Inkling 2 (`seventy/model/inkling2_dspark.py`) | Apache-2.0 |
| [mistral-common](https://github.com/mistralai/mistral-common) | The request encoding of Mistral models (`seventy/api/mistral_chat.py`), the token rules of its Tekken tokenizer (`seventy/api/tekken.py`) and the image rules of Mistral 5 Nano (`seventy/multimodal.py`) | Apache-2.0 |
| [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) | The chat encoding of Qwen4 models, ported from `encoding_qwen4.py` of the model repository: messages, tools and reasoning as protocol and data segments (`seventy/api/qwen4_chat.py`) | Apache-2.0 |
| [Strata](https://github.com/Niko1221/Strata) | The Q2_0 quantization of the MTP layer's experts (`seventy/model/moe.py`); the warp sum of 8 values and the staged first product of hyper-connections (`csrc/hyper.cu`); the fused gate, up and SwiGLU of the int8 expert kernel (`csrc/gguf_mmvq.cu`); Strata's license is in `seventy/data/LICENSE.strata` | MIT |
| [transformers](https://github.com/huggingface/transformers) | The text models of Inkling 2 and MiniCPM5 (`seventy/model/inkling2.py`, `seventy/model/minicpm5.py`, `csrc/inkling_model.cu`); the vision tower of Inkling 2 and its image processor (`seventy/model/inkling_vision.py`, `seventy/multimodal.py`); the BPE conversion of the Tekken tokenizer (`seventy/api/tekken.py`); the cut of continue_final_message in its `apply_chat_template` (`seventy/api/chat.py`) | Apache-2.0 |

## License

seventy is licensed under the Apache License 2.0. See [LICENSE](LICENSE). The libraries that seventy installs
(PyTorch, FastAPI and others) have their own licenses. Model weights are not part of seventy.
