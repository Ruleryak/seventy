# Mixture-of-experts models

| Model | Experts per layer (per token) | Parameters |
|---|---|---|
| Qwen4-35B-A3B | 256 (8) | 35B, 3B active |
| Qwen3.8 Flash-Next | 512 (10) | |
| Mistral 5 Nano | 512 (10) | 95B, 7B active |
| Inkling 2 Mini | 128 (8); layers 6 to 17 run 3 times per token | |
| MiniCPM5-15B-A2.5B | 160 (16) and a shared expert | 15B, 2.5B active |

The start commands are in the [README](../README.md#without-the-panel). The engine options of this page are also in
**Advanced** on the panel's **Start** page.

## Qwen4-35B-A3B

- `RadixArk/Qwen4-35B-A3B-NVFP4` and unsloth's UD-Q4_K_XL GGUF run on one 32 GB GPU or more. They need ~21 GB
  (NVFP4) or ~12 GB (GGUF) of free host memory for the n-gram table.
- `Qwen/Qwen4-35B-A3B` (BF16) needs 3 or 4 GPUs; `Qwen/Qwen4-35B-A3B-FP8` 2 to 4, or 1 with `--expert-offload 0.6`.
  FP8 experts stay FP8 on the GPUs.
- Context of 1,048,576 tokens without YaRN. In a 1,044,837-token prompt on 3 GPUs (NVFP4 + DFlash2, defaults) the
  model found facts at 10, 50 and 90 % of it. The prefill time of a 1,000,000-token prompt on 4 GPUs is in
  [Speed](../README.md#speed).
- `--dense-q8` on one GPU: NVFP4 without a drafter holds ~150K more KV tokens.
- `RadixArk/Qwen4-35B-A3B-Dflash2` is faster for code; the MTP layer is faster for tool calls, prose and other
  languages. The panel selects DFlash2 only for `RadixArk/Qwen4-35B-A3B-NVFP4`.

The BF16 or FP8 checkpoint on 4 GPUs. Do one of these:

```bash
~/seventy-env/bin/seventy engine --model Qwen/Qwen4-35B-A3B-FP8 --gpus 0,1,2,3 --draft-model mtp
```

```bash
~/seventy-env/bin/seventy engine --model Qwen/Qwen4-35B-A3B --gpus 0,1,2,3 --draft-model mtp
```

### The MTP layer of 2026-12-07

Qwen replaced the MTP layer of the Qwen4-35B-A3B checkpoints on 2026-12-07; the main model did not change. The first
layer seldom gets its later drafts accepted, and the engine writes a notice when a checkpoint has it. To download only
the changed files, do one of these:

- Start the engine with the model ID (`--model Qwen/Qwen4-35B-A3B-FP8`).
- Run the same `hf download` command again.
- In the panel: **Installed**, **Check for updates**, **Update**.
- Run `~/seventy-env/bin/seventy update-model MODEL --fetch`.

### The n-gram table

The n-gram table stays in host memory. `--ngram-table` sets how the GPUs read it:

| Mode | Host memory | Effect |
|---|---|---|
| `preload` | the whole table, pinned | The fastest. |
| `mapped` | the rows in use, in the page cache | Each step reads its rows from the model file. |
| `stream` | almost none | Each step reads its rows from the file. The slowest. |
| `auto` (default) | | `preload` when the table fits (below), else `mapped`. |

`auto` preloads the table when it takes at most half of the free host memory and fits next to the experts in host
memory, the engine's buffers and a `--host-cache-gib`, with 4 GiB left free. With `mapped` or `stream`, keep the model
on a local disk.

## Qwen3.8 Flash-Next

- 4 GPUs, or 3 with `--expert-offload 0.25`. On 4 GPUs the KV cache holds ~1.8 times the tokens
  (`SEVENTY_KV_SPLIT=0` turns this off).
- Context of 524,288 tokens (YaRN applies to every request):

  ```bash
  ~/seventy-env/bin/seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --gpus 0,1,2,3 --yarn-factor 2 \
    --max-model-len 524288
  ```

- GGUF: the ISTA files have no MTP layer. With `--draft-model mtp`, the engine downloads the MTP file of
  `ggml-org/Qwen3.8-Flash-Next-GGUF`:

  ```bash
  ~/seventy-env/bin/seventy engine --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS --gpus 0,1,2,3 \
    --draft-model mtp
  ```

- Limits: no DFlash2 drafter, and no GGUF drafter files (`dflash-*.gguf`).

## Mistral 5 Nano

- 3 or 4 GPUs of 32 GB; 2 with `--expert-offload 0.25`; 1 with `--expert-offload 0.75` (Mistral's checkpoint,
  ~290,000 KV tokens with MTP) or 0.25 (UD-IQ2_XXS, which also runs on 2 GPUs without offload).
- The KV cache holds ~1.3M tokens per GPU on 3 GPUs and ~2.3M on 4 (with MTP). Tested contexts: up to ~917K tokens.
- `--dense-q8`: ~0.9 GiB more KV cache per GPU on 3 GPUs.
- `--no-vision`: 3.3 GB more for the KV cache.
- Limits: images, no videos. No Basalt files (`*.basalt`).

GGUF builds (`--model` value; 3 GPUs):

| Build | `--model` |
|---|---|
| ggml-org MXFP4 | `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF:MXFP4` |
| unsloth UD-Q3_K_XL (2 GPUs: `--expert-offload 0.3`) | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-Q3_K_XL` |
| unsloth UD-IQ2_XXS | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-IQ2_XXS` |
| AtomicChat Q3_K_M (ggml-org's MTP file) | `AtomicChat/NemoChonk-Nano-95B-A7B-GGUF:Q3_K_M` |
| grokked-it IQ3_M | `grokked-it/Mistral-5-Nano-95B-A7B-Preview-GGUF:IQ3_M` |
| antirez DwarfStar (no projector) | `antirez/mistral-5-nano-gguf:Q8_0-IQ2_XXS-Q2_K` |
| foobarbif B70 (no projector) | `foobarbif/Mistral-5-Nano-NemoChonk-95B-A7B-B70-GGUF:MXFP4_MOE` |
| detectivevoke Concise, a fine-tune (no projector) | `detectivevoke/Mistral-5-Nano-Concise-GGUF:IQ1_M` |

1. Start the engine with a build of the table:

   ```bash
   ~/seventy-env/bin/seventy engine --model unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-IQ2_XXS --gpus 0,1,2 \
     --draft-model mtp
   ```

2. For images with a build that has no projector, stop the engine, download unsloth's projector into the model folder
   that the engine printed, and start again:

   ```bash
   ~/seventy-env/bin/hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF mmproj-BF16.gguf --local-dir FOLDER
   ```

### One GPU of 12 GB

unsloth's UD-IQ2_XXS runs on one 12 GB GPU of compute capability 7.0 (for example a TITAN V) with 95 % of its
experts in host memory and no drafter. The panel plans this start. Without the panel:

```bash
~/seventy-env/bin/seventy engine --model unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-IQ2_XXS --gpus 0 \
  --expert-offload 0.95 --max-num-seqs 4 --max-model-len 159744
```

- KV cache ~300,000 tokens. One stream decodes ~26 tokens/s, 4 streams ~79 together; prompts run at ~610 to ~840
  tokens/s.
- `--expert-compute cpu` decodes faster here (one stream ~35 tokens/s), but prompts run at less than half the speed.

Limits: the builds with MXFP4 or UD-Q3_K_XL experts do not fit. GPUs of other compute capabilities are refused.

## Inkling 2 Mini

- On one GPU, `incoai/Inkling-2-Mini-DFlash2` makes one stream faster than the DSpark drafter of the checkpoint
  (`--draft-model mtp`, 2 drafts per step). At 4 or more streams, both run at ~the speed of no drafter.
- More DSpark drafts per step (`--mtp-tokens` up to 7) are slower: each verify row reads more experts, and the
  later drafts are seldom accepted (1 GPU, 1 stream: ~94 tok/s with 2 drafts, ~72-82 with 7).
- GGUF builds: unsloth's UD files, `ggml-org/Inkling-2-Mini-GGUF` (NVFP4), `lmstudio-community/Inkling-2-Mini-GGUF`
  (Q4_K_M). unsloth's `mmproj-BF16.gguf` gives images to a build without a projector.
- In a GGUF folder, `--draft-model mtp` reads `mtp.safetensors` or a DSpark GGUF file
  (`dspark-Inkling-2-Mini-Q8_0.gguf`; the panel adds it).

```bash
~/seventy-env/bin/seventy engine --model unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL --gpus 0 \
  --draft-model incoai/Inkling-2-Mini-DFlash2
```

- `--no-vision`: 0.64 GB more for the KV cache. Limits: images, no videos.

## MiniCPM5

- Tested contexts: up to ~128K tokens (GGUF Q4_K_M, 1 GPU) and ~500K (BF16, 4 GPUs). In the ~500K prompt the
  reply gave the fact at 90 % depth, not the one at 10 %.
- One GPU with DSpark and 8 streams: BF16 holds ~35K KV tokens, GGUF Q4_K_M ~1.4M.
- The DSpark drafter also serves the GGUF files. OpenBMB's DSpark GGUF files work as a `--draft-model` folder.

Do one of these:

- MiniCPM5-15B-A2.5B Q8_0:

  ```bash
  ~/seventy-env/bin/seventy engine --model openbmb/MiniCPM5-15B-A2.5B-GGUF:Q8_0 --gpus 0 \
    --draft-model openbmb/MiniCPM5-15B-A2.5B-DSpark
  ```

- MiniCPM5-2B with its DSpark drafter:

  ```bash
  ~/seventy-env/bin/seventy engine --model openbmb/MiniCPM5-2B-GGUF:Q8_0 --gpus 0 \
    --draft-model openbmb/MiniCPM5-2B-DSpark
  ```

- MiniCPM5-1B:

  ```bash
  ~/seventy-env/bin/seventy engine --model openbmb/MiniCPM5-1B-GGUF:Q8_0 --gpus 0
  ```

## Experts in host memory

`--expert-offload F` keeps the share F of each GPU's routed experts in host memory. This frees GPU memory for the KV
cache, or runs a model on fewer GPUs.

- Every expert format. The replies are the same as with all experts on the GPUs.
- Each step copies the experts that it needs over PCIe, so decoding gets slower as F grows. Inkling 2 Mini, 1 GPU,
  1 stream: ~76 tokens/s at 0 (22.2 GiB of weights on the GPU), ~40 at 0.5 (17.1 GiB), ~17 at 0.9 (10.8 GiB). The
  GPU memory that F frees goes to the KV cache.
- Each MoE layer has 16 GPU slots for experts in host memory (`SEVENTY_EXPERT_POOL` sets it).
- The most used experts stay on the GPUs by an expert profile: built in for Flash-Next, its Coder and Inkling 2
  Mini, else the lowest expert numbers. To use a profile of your own work:
  1. Run once without offload; the engine writes the counts when it stops:

     ```bash
     ~/seventy-env/bin/seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --gpus 0,1,2,3 \
       --expert-profile ~/fn-experts.json
     ```

  2. Start with offload and the profile:

     ```bash
     ~/seventy-env/bin/seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --gpus 0,1,2,3 \
       --expert-offload 0.25 --expert-profile ~/fn-experts.json
     ```

### Experts on disk

`--expert-disk S` keeps the share S of the experts in host memory in the model files, for a model larger than the
GPUs and the host memory together. Panel: **Experts on disk** (**Advanced**, **GPUs and memory**).

1. Keep the model files on a local SSD.
2. Start the engine. Do one of these:

   ```bash
   ~/seventy-env/bin/seventy engine --model ./model-gguf --gpus 0 --expert-offload 0.5 --expert-disk 0.5
   ```

   ```bash
   ~/seventy-env/bin/seventy engine --model ./model-gguf --gpus 0 --expert-offload 0.5 --expert-disk 1
   ```

Limits:

- GGUF builds of Qwen, MiniCPM5, Mistral 5 Nano and Inkling 2 with experts in block types (also the i-quants, Nano's
  F16, ggml MXFP4 and NVFP4 blocks); NVFP4 checkpoints of the Qwen models and Inkling 2; Mistral's MXFP4 checkpoint
  of Nano. Also with `--expert-compute cpu`.
- Refused: GGUF float experts that load converted (F32, BF16; Qwen, MiniCPM5 and Inkling 2 also F16), NVFP4 experts
  of Qwen GGUF builds (their gate and up tensors load as one NVFP4 stack), NVFP4 checkpoints with CSF-coded scales.
- One V100, `--expert-offload 0.5`, an SSD mirror that reads 0.6 to 0.75 GB/s, tokens/s with `--expert-disk 0.5` /
  `1`: Inkling 2 Mini NVFP4 2.6 / 1.4; Mistral 5 Nano UD-IQ2_XXS 3.4 / 1.15.
- The replies are the same; decoding is as fast as the disk reads (`seventy:expert_disk_read_bytes_total`).
- A read that fails stops the engine with the reason.

### The CPU computes the experts in host memory

`--expert-compute cpu` makes the CPU compute the experts in host memory in decode steps, while the GPU computes its
own. Panel: **CPU computes the host experts** (**Advanced**, **GPUs and memory**). It works with GGUF builds of
Mistral 5 Nano, Qwen4-35B-A3B, MiniCPM5 and Inkling 2 Mini, NVFP4 checkpoints of Qwen4-35B-A3B and Inkling 2 Mini,
and Mistral's Nano checkpoint, on one or more GPUs.

Do one of these:

- Mistral 5 Nano GGUF, 1 GPU, all experts in host memory (~32 tokens/s instead of ~21 without the option):

  ```bash
  ~/seventy-env/bin/seventy engine --model unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-IQ2_XXS --gpus 0 \
    --expert-offload 1 --expert-compute cpu
  ```

- The same in 30 % of the GPU's memory (9.5 GiB of a 32 GB V100):

  ```bash
  ~/seventy-env/bin/seventy engine --model unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-IQ2_XXS --gpus 0 \
    --expert-offload 1 --expert-compute cpu --gpu-memory-utilization 0.3
  ```

- Mistral's Nano checkpoint, 1 GPU:

  ```bash
  ~/seventy-env/bin/seventy engine --model mistralai/NemoChonk-Nano-95B-A7B-Preview --gpus 0 \
    --expert-offload 0.7 --expert-compute cpu
  ```

- Qwen4-35B-A3B GGUF, 1 GPU:

  ```bash
  ~/seventy-env/bin/seventy engine --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --gpus 0 \
    --expert-offload 0.5 --expert-compute cpu
  ```

- Two GPUs (each GPU's engine uses its own part of the CPU cores):

  ```bash
  ~/seventy-env/bin/seventy engine --model unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-IQ2_XXS --gpus 0,1 \
    --expert-offload 0.5 --expert-compute cpu
  ```

Limits:

- An x86-64 CPU with AVX2, FMA, F16C and BMI2. AVX-512 is faster.
- The speed depends on the CPU's memory bandwidth and free cores.
- A drafter's verify step makes the CPU read ~2.3 times the experts of a plain step: Mistral 5 Nano UD-IQ2_XXS with
  its MTP layer decodes 7 to 35 % slower than without a drafter on one V100.
- The replies repeat from run to run at one setting. Against the GPU path they can differ where two tokens are
  almost tied.
- Layers with expert types that the CPU does not compute (F16, BF16 and F32 experts) stay on the GPU path; the log
  says so.
- Other checkpoints (for example BF16), and builds in which no layer can use the CPU, are refused before the load.

#### The GPU expert cache

Below 100 % in host memory, the GPU's share of the experts can be a cache of the experts that the last tokens used.
The GPU computes them with the CPU's numerics, and host memory keeps a copy of each. `--expert-cache` (panel: **GPU
expert cache**): `auto` (default), `on` or `off`. `auto` turns it on for Mistral 5 Nano and the GGUF builds of
Inkling 2 Mini, and off for the others, where some prompt sizes measured up to 1.1 % slower with it.

`--expert-cache-copy` (panel: **Expert cache copies**): `both` (default) keeps a host copy of the cache's experts
too; `single` keeps each expert in one place, host memory or the cache. With `single`, host memory holds the experts
outside the cache and 6 spare experts per layer, and an expert that leaves the cache moves back to host memory. The
replies are the same bits with both.

One V100, `--expert-compute cpu`, prompt speed with the cache against without at 2K / 32K / 128K / 240K tokens.
Decoding is faster with the cache in each of them:

- Mistral's Nano checkpoint, `--dense-q8 --expert-offload 0.6`: +20.6 / +34.6 / +39.1 / +13.5 %; host memory
  44.6 GiB instead of 26.8 GiB.
- Inkling 2 Mini UD-IQ2_XXS, `--expert-offload 0.5`: -0.1 / -0.3 / 0.0 / 0.0 %.
- Inkling 2 Mini (NVFP4), 0.5: -0.1 / -0.1 / -0.4 / -0.3 % (`auto`: off).
- Qwen4-35B-A3B NVFP4, 0.5: +1.0 / -0.6 / -0.6 / +0.5 % (`auto`: off).
- Qwen4-35B-A3B Q4_K_M, 0.5: +0.6 / -1.0 / -0.8 / -0.1 % (`auto`: off).
- MiniCPM5 Q4_K_M, 0.5: +3.6 / -1.1 / -0.1 / -0.2 % (`auto`: off).

Limits:

- When the free host memory less 4 GiB does not hold the copies, the engine starts without the cache and says so.
  The panel's plan does the same and shows the copies in its host memory figure. With `--expert-cache-copy single`
  the copies are the 6 spare experts per layer.
- With the experts of an NVFP4 or MXFP4 checkpoint (not a GGUF build), the cache keeps a second copy of the experts'
  FP32 row factors on the GPU: 0.26 GiB for Mistral's Nano checkpoint on one GPU. The panel's plan counts it.
- Not with `--expert-disk`.
- The replies repeat at one setting. `on` and `off` can differ where two tokens are almost tied.
