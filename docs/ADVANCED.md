# Advanced installation, startup and tuning

This page covers the requirements, other ways to install, the engine without the panel, the engine options, images,
model downloads, network access, and the panel as a service.

## Requirements

- Linux x86_64 with glibc 2.28 or later, for example Ubuntu 20.04, Debian 11 or RHEL 8, or later. The release notes
  list the systems that each release was tested on.
- 1, 2, 3 or 4 NVIDIA V100 or V100S GPUs (16 GB or 32 GB), or 8 (not tested). Other GPUs are not supported.
  - 8 GPUs: only Inkling 2 Mini splits over 8 GPUs. On more than 4 GPUs every count of heads must divide evenly,
    and the KV heads of the Qwen models (Qwen3.8-27B: 4; Qwen4, Qwen3.6-35B-A3B and Flash-Next: 2), MiniCPM5 (2)
    and Mistral 5 Nano (1) do not. The panel shows these counts as "does not run on this count".
  - On a machine with more GPUs, choose the GPUs with `--gpus`. For 3 GPUs, see [Three GPUs](#three-gpus).
  - With more than one GPU, NVLink is recommended. Without NVLink or PCIe peer-to-peer access, every all-reduce goes
    through NCCL, which is slower. `seventy info` shows the peer access that the driver reports. The engine checks
    the peer writes when it starts, and uses NCCL if they fail.
  - GPUs with different memory sizes can work together. Each GPU then gets the KV cache size of the smallest GPU.
- An NVIDIA driver that lists the GPUs in `nvidia-smi`. Tested with 580.196.07 and 580.178.04 (branch 580, the last
  branch for Volta) and 570.133.20. Drivers before branch 570 are not tested.
- Disk space: about 8 GB for the seventy environment, up to 8 GB for the download cache of uv or pip, 20 GB for the
  NVFP4 27B model, and 4 GB for its DFlash2 drafter.
- Internet access for the installation and the model downloads.
- Bash and curl. systemd only for the service.

You do not need a CUDA toolkit or a compiler. uv installs Python 3.12 if necessary. With pip, you need Python 3.12
with `venv`.

## Install with uv

If uv is not installed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

Create the environment and install the release:

```bash
uv venv --python 3.12 ~/seventy-env &&
uv pip install --python ~/seventy-env --torch-backend=cu129 \
  "seventy @ https://github.com/Ruleryak/seventy/releases/download/v2.0.1/seventy-2.0.1-py3-none-manylinux_2_28_x86_64.whl"
```

All examples use the executables in `~/seventy-env`. You do not need to activate the environment.

## Alternative: install with pip

Use this instead of uv:

```bash
python3.12 -m venv ~/seventy-env &&
~/seventy-env/bin/python -m pip install \
  "seventy @ https://github.com/Ruleryak/seventy/releases/download/v2.0.1/seventy-2.0.1-py3-none-manylinux_2_28_x86_64.whl" \
  --extra-index-url https://download.pytorch.org/whl/cu129
```

## Check the installation

```bash
~/seventy-env/bin/seventy info
```

This shows the GPUs, the driver and the kernel library. Fix any error that it shows before you start the engine.

The commands above install version **2.0.1** with the library versions that were tested with it. To update, run the
install command again with the wheel URL of the new release.

## Start with the control panel

For a browser on the GPU machine:

```bash
~/seventy-env/bin/seventy panel
```

Open [http://127.0.0.1:8270/](http://127.0.0.1:8270/).

For a browser on another computer:

```bash
~/seventy-env/bin/seventy panel --host 0.0.0.0
```

Open the printed URL. Anyone who can reach the port can use the panel. Web pages of other sites cannot use it through
your browser. Open the panel by the computer's IP address or host name (for example `myhost`, `myhost.local` or
`myhost.lan`): it answers other domain names with 403.

For advanced setups, such as a network that other people use, you can turn on a UI token with `--require-token`. Each
API request then needs the token in the printed URL, so keep that URL secret. The panel token and the engine's API key
are separate.

The panel downloads models, makes the memory plan, starts and stops the engine, and shows speed, cache use and GPU
activity. Its **Start** page has two modes: **Guided** sets the main choices in one sentence, and **Advanced** shows
every engine option. If the engine fails, the panel saves an error report and restarts the engine with the last good
settings. After the engine has run once from the panel, the panel starts it with the last good settings each time it
starts.

Settings, logs and history are in `~/.local/state/seventy`. Use `--home` to choose another folder.

To leave GPU memory to other programs, or to plan for a smaller GPU on a larger one, give the panel a GPU memory size
in GiB, as `nvidia-smi` shows it:

```bash
~/seventy-env/bin/seventy panel --gpu-memory 12
```

The panel then takes each GPU as a GPU of at most this size: the GPU tiles, the Models page, the plans and Guided use
it, and each engine start gets it as `--gpu-memory`, less the memory that CUDA does not show (0.28 GiB). Without
`--gpu-memory`, the panel uses each GPU's own memory size, as the GPU reports it.

## Start without the panel

`--model` and `--draft-model` take a Hugging Face model ID or a local model folder. With a model ID, the engine
downloads missing files into the Hugging Face cache. For a GGUF model, `--model` also takes the repository and the
variant, `OWNER/NAME:VARIANT` ([GGUF checkpoints](#gguf-checkpoints)). A model ID of GGUF files with more than one
model and no variant is refused before the download, with the variants that it has.

The commands below start Qwen3.8-27B. For the other model families, see
[Run Mistral 5 Nano](../README.md#run-mistral-5-nano), [Run Inkling 2 Mini](../README.md#run-inkling-2-mini) and
[Run MiniCPM5](../README.md#run-minicpm5).

One 32 GB GPU, no drafter (for a larger KV cache, see [One GPU](#one-gpu)):

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --gpus 0
```

Four GPUs with the DFlash2 drafter:

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --draft-model incoai/Qwen3.8-27B-DFlash2 \
  --gpus 0,1,2,3
```

Three GPUs with the DFlash2 drafter (see [Three GPUs](#three-gpus)):

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --draft-model incoai/Qwen3.8-27B-DFlash2 \
  --gpus 0,1,2
```

The API listens on port **8000** (`--port` changes it). The engine runs in the foreground; press **Ctrl+C** to stop
it. All options:

```bash
~/seventy-env/bin/seventy engine --help
```

### 16 GB GPUs

The 27B model does not fit on one 16 GB GPU. Two 16 GB GPUs run it with the default options:

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --gpus 0,1
```

With the DFlash2 drafter on two 16 GB GPUs, 8 streams leave no memory for the KV cache. Without `--max-num-seqs` the
engine takes fewer streams by itself; `--max-num-seqs 8` stops with a message that names the options to change. With
2 streams:

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --draft-model incoai/Qwen3.8-27B-DFlash2 \
  --gpus 0,1 \
  --max-num-seqs 2
```

Four 16 GB GPUs run the 27B model with DFlash2 and the default options.

One 16 GB GPU runs a smaller model, for example `empero-ai/Qwen3.8-4B-Distill` (BF16). Fewer streams give a larger
KV cache:

```bash
~/seventy-env/bin/seventy engine \
  --model empero-ai/Qwen3.8-4B-Distill \
  --gpus 0 \
  --max-num-seqs 2
```

The GGUF files of `empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` (Q4_K_M, see [docs/MOE.md](MOE.md)) run on two 16 GB GPUs
with their MTP layer as the drafter.

MiniCPM5, Inkling 2 Mini and Mistral 5 Nano are tested on four Tesla V100-PCIE-16GB GPUs (no NVLink). These starts
run (KV tokens on each GPU; DSpark: the drafter of the model; the GGUF model folders as in [docs/MOE.md](MOE.md)):

| Model | Build | GPUs | Options | KV tokens |
|---|---|---|---|---:|
| MiniCPM5-1B | GGUF Q8_0 | 1 | none | 1,147,472 |
| MiniCPM5-2B | GGUF Q8_0 | 1 | DSpark | 497,840 |
| MiniCPM5-15B-A2.5B | GGUF Q4_K_M | 1 | DSpark | 219,616 |
| MiniCPM5-15B-A2.5B | GGUF Q4_K_M | 2 | DSpark | 1,149,456 |
| MiniCPM5-15B-A2.5B | GGUF Q8_0 | 2 | DSpark | 678,224 |
| MiniCPM5-15B-A2.5B | GGUF Q8_0 | 1 | DSpark, `--expert-offload 0.5` (about 20 tokens per second) | 205,056 |
| MiniCPM5-15B-A2.5B | BF16 | 3 or 4 | DSpark | 484,032 or 847,392 |
| Inkling 2 Mini | NVFP4 | 2 | `--max-num-seqs 2` | 56,112 |
| Inkling 2 Mini | NVFP4 | 2 | DFlash2, `--max-num-seqs 2 --prefill-budget 4096` | 63,616 |
| Inkling 2 Mini | NVFP4 | 4 | DFlash2 | 1,057,328 |
| Inkling 2 Mini | unsloth UD-Q4_K_XL, `mmproj-BF16.gguf` | 2 | DFlash2, `--max-num-seqs 2` | 181,376 |
| Inkling 2 Mini | ggml-org NVFP4 GGUF, its own `mmproj-Inkling-2-Mini-BF16.gguf` | 2 | none | 177,712 |
| Mistral 5 Nano | ggml-org MXFP4 GGUF | 4 | `--draft-model mtp --expert-offload 0.25` | 150,016 |
| Mistral 5 Nano | Mistral's checkpoint | 4 | `--draft-model mtp --expert-offload 0.5` | 500,816 |

For example, Inkling 2 Mini on two 16 GB GPUs:

```bash
~/seventy-env/bin/seventy engine \
  --model thinkingmachines/Inkling-2-Mini \
  --gpus 0,1 \
  --max-num-seqs 2
```

Mistral 5 Nano on four 16 GB GPUs:

```bash
~/seventy-env/bin/seventy engine \
  --model mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --gpus 0,1,2,3 \
  --draft-model mtp \
  --expert-offload 0.5
```

- Without `--max-num-seqs`, the engine takes the most streams, up to 8, whose states leave a KV cache that holds one
  request at the full context (`--max-model-len`), when 2 or more streams do; else the most that leave at least
  32,768 tokens on each GPU. It prints the count. With `--max-num-seqs 8`, Inkling 2 Mini on two 16 GB GPUs keeps
  only about 5,200 KV tokens (NVFP4), and the engine prints a warning that names `--max-num-seqs`.
- A start that does not fit stops before it serves, with a message that names the options to change. For example:
  MiniCPM5 Q8_0 with DSpark on one GPU, BF16 with DSpark on two GPUs.
- Without NVLink, each all-reduce crosses PCIe, so more GPUs can decode slower. MiniCPM5 Q4_K_M with DSpark and 4
  streams gives 934 tokens per second on 2 GPUs, 492 on 3 and 435 on 4. Use the fewest GPUs that hold the model and
  the KV cache that you need. When NVLink does not join all the GPUs, the panel (Start, Guided) selects by default
  the fewest GPUs that hold one request at the full context, and for a GPU count it takes GPUs that NVLink joins when
  there are such.

### Three GPUs

The 27B model has 4 KV heads, so on 3 GPUs each GPU keeps 2 of them. The results:

- The KV cache holds more tokens than on 2 GPUs.
- Decoding is faster than on 2 GPUs and slower than on 4 GPUs.
- At long context, the gain over 2 GPUs is small.

Inkling 2 Mini has 8 KV heads. On 3 GPUs, the GPUs keep 3, 3 and 2 of them, each with its 3 query heads. Decoding
is faster than on 2 GPUs and slower than on 4 GPUs ([speeds](MOE.md#dflash2-or-dspark)).

### One GPU

On one GPU, the stream states take a large part of the memory: about 147 MiB for each stream of the 27B model, and
the prefix cache keeps up to 3 more states for each stream (fewer when they would take more than a tenth of the
memory, see `--cache-entries`). Fewer streams give a larger KV cache. The memory plan of the panel gives the size for
your settings.

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --gpus 0 \
  --max-num-seqs 1
```

A GGUF build of Mistral 5 Nano runs on one GPU with all its experts in host memory and the CPU computing them
(`--expert-offload 1 --expert-compute cpu`; 7.4 GB of the GPU in use with `--gpu-memory-utilization 0.3`). The CPU
also computes the experts in host memory of the other mixture-of-experts models that the option lists, on one or
more GPUs. See [docs/MOE.md](MOE.md#the-cpu-computes-the-experts-in-host-memory). For a GPU of 12 GB, see
[docs/MOE.md](MOE.md#one-gpu-of-12-gb).

## Tune the engine

**Advanced** on the panel's **Start** page has a control and a help text for most of these options (not for
`--generation-config` and `--tensor-parallel`). For the engine command, add them to the command line.

| Option | Default | Effect |
|---|---|---|
| `--max-num-seqs` | up to `8` | The requests that run at the same time (streams). Without it, the engine takes the most streams, up to 8, that leave a KV cache for one request at the full context when 2 or more streams do, else the most that leave at least 32,768 tokens on each GPU. Each stream keeps a state in GPU memory, and the prefix cache keeps up to 3 more for each stream. Fewer streams give a larger KV cache. |
| `--max-model-len` | the model's limit (for example 262,144 tokens for Qwen3.8-27B) | The maximum length of one request, prompt and output together. |
| `--yarn-factor` | off | Extends the context with YaRN by this factor, for example `2`: 262,144 to 524,288 tokens. Answers at short contexts can change a little. Not needed if the model's configuration already has YaRN. |
| `--expert-offload` | `0` | Mixture-of-experts models (NVFP4, MXFP4, FP8, BF16, FP16, MXFP8 or GGUF experts, also with `--gguf-int8`): the share (0 to 1) of each GPU's routed experts that stays in host memory. With a dense model, the engine stops before it loads the model. See [docs/MOE.md](MOE.md). |
| `--expert-compute` | `gpu` | With `--expert-offload` above 0: `cpu` makes the CPU compute the experts in host memory in decoding steps; the GPU does not copy them over PCIe. GGUF builds of Mistral 5 Nano, Qwen3.6-35B-A3B, Qwen4-35B-A3B, MiniCPM5 and Inkling 2 Mini, NVFP4 checkpoints of the Qwen models and of Inkling 2 Mini, and Mistral's checkpoint of Mistral 5 Nano, on one or more GPUs, and a CPU with AVX2, FMA, F16C and BMI2. With part of Nano's GGUF experts on the GPU, they are a cache of the experts that the last tokens used (`SEVENTY_CPU_EXPERT_POOL`). Mistral 5 Nano UD-IQ2_XXS with all experts in host memory on one V100: 30.3 to 31.3 tokens per second instead of 15.2 to 15.4. See [docs/MOE.md](MOE.md#the-cpu-computes-the-experts-in-host-memory). |
| `--expert-disk` | `0` | With `--expert-offload` above 0, GGUF builds of Qwen and MiniCPM5 mixture-of-experts models: the share (0 to 1) of the experts in host memory that stays in the model files. Host memory keeps the rest and a buffer of one layer; the engine reads the others from the disk when a step needs them. For models larger than host memory. The replies are the same; decoding is as fast as the disk reads. Not with `--expert-compute cpu` or `--expert-prefetch`. See [docs/MOE.md](MOE.md#experts-on-disk). |
| `--expert-profile` | the model's built-in profile (Inkling 2 Mini, Qwen3.8-Flash-Next and its Coder), else expert number order (the lowest numbers stay on the GPU) | With `--expert-offload`: a file of expert use counts. The most used experts stay on the GPU. The engine adds the counts of each run to the file when it stops. A file of another model or version, or a file that is not a profile, stops the start with the reason. |
| `--gpu-memory-utilization` | `1.0` | The share of each GPU's memory (of `--gpu-memory`, when given) that seventy uses. Lower it only to leave memory for other programs. The engine holds it as `--gpu-memory` does. |
| `--gpu-memory` | the GPU's memory | The most memory in use on each GPU, in GiB, as CUDA counts it (the size that `nvidia-smi` shows, less about 0.27 GiB that the driver keeps on a V100). The engine runs as on GPUs of this size: the weights check, the activation reserve and the KV cache use it, and PyTorch's allocator refuses more (also for the CUDA graphs). The memory outside PyTorch (the CUDA context, NCCL and library buffers, other programs on the GPU) counts against it, measured again at each start stage and every 10 s while the engine serves (between two checks, memory that CUDA adds outside PyTorch can take the memory in use above the cap; a GPU above the cap gives a log line with the numbers). A start that ends above the cap stops with the numbers. The log shows the memory in use (`... GiB of the ... GiB cap in use`). |
| `--activation-reserve` | measured at start | GPU memory (GiB) kept free for activations and CUDA graphs. The log shows the measured value (`keeping ... GiB free on each GPU`). A smaller `--prefill-budget` or `--max-image-pixels`, or `--no-vision`, makes it smaller. |
| `--kv-cache-dtype` | `int8` | `fp16` keeps the KV cache in FP16, at twice the memory per token. For Inkling 2, it sets the format of the global layers; the local layers always keep their 1,024-token windows in FP16. |
| `--cache-entries` | 3 per stream, fewer when memory is tight | Earlier conversations that the prefix cache keeps on the GPUs, besides the running requests. Each keeps a state, as a stream does. A prompt that shares more than 512 tokens of its start with a cached one and then differs, for example the same system prompt or document with another question, also keeps an entry at the point where they differ: the next prompt that starts the same way computes only its own rest. With the host tier (`--host-cache-gib`, on by default), the default goes down to 1 per stream when the states would take more than a tenth of the memory for the KV cache and the states. The other entries wait in host memory. On one GPU this gives longer contexts (Qwen4-35B-A3B GGUF with DFlash2: 365,000 KV tokens instead of 255,000). Without the host tier (`--host-cache-gib 0`), the default stays 3 per stream when those states leave room for a KV cache of 1,024 tokens; else it goes down in the same way, and then to what fits. When no entry fits, the engine starts without a prefix cache and says so in its log. |
| `--mtp-tokens` | `4` (`3` for Qwen4 MoE models and Mistral 5 Nano, `2` for Inkling 2) | With `--draft-model mtp`: the tokens (1 to 7) that the MTP layer drafts for each step. The engine stops with other values. For Inkling 2, the MTP drafter is the DSpark drafter in `mtp.safetensors`. |
| `--mtp-experts` | `model` | GGUF mixture-of-experts models with `--draft-model mtp`: `q2_0` keeps the routed experts of the MTP layer in 2 bits, in about a quarter of the memory. The output does not change; fewer drafts can be accepted. |
| `--ngram-table` | `auto` | Qwen4-Exp models (Qwen4, Flash-Next): how the GPUs read the n-gram table. `preload` keeps a copy in pinned host memory (fastest). `mapped` reads the rows from the model file through the page cache. `stream` reads them from the file for each step and keeps almost nothing in memory (slowest; for machines with little RAM). `auto` preloads when the table takes at most half of the free host memory (see `--host-cache-gib`), else `mapped`. See [MOE.md](MOE.md). |
| `--dense-q8` | off | Keeps the dense BF16 and FP16 weights (and a BF16 output head) in 8-bit blocks (Q8_0). This halves their GPU memory, which goes to the KV cache, and decodes one or a few streams faster. The output can change a little. Example: `RadixArk/Qwen4-35B-A3B-NVFP4` on one 32 GB GPU without a drafter has 455,000 KV tokens without it and 606,000 with it. Mistral 5 Nano: see [docs/MOE.md](MOE.md#mistral-5-nano). |
| `--gguf-int8` | off | GGUF models: multiplies the weights with activations rounded to 8 bits, as llama.cpp does. Faster on some shapes; the output can change a little. |
| `--nano-fp8` | off | Mistral 5 Nano from Mistral's checkpoint: rounds the BF16 master weights of the attention, indexer, shared expert and dense FFN layers to FP8 at load, as Mistral's reference server does. This halves their GPU memory (about 1.3 GB in all) and the bytes that each step reads. The output changes: 94 % of these values move, by about 2.8 % of each weight. On 3 GPUs, over three texts (4,059 positions), the most likely next token differs at 2.04 % of the positions and the mean log-loss changes by at most 0.006 (1.4170, 1.4004 and 1.3954 nats per token against 1.4143, 1.4005 and 1.3897); the greedy replies to four chat prompts differ after 50 to 275 characters. On one GPU (`--expert-offload 0.8`, MTP) the KV cache holds 839,024 tokens instead of 643,792. |
| `--mxfp8-rows` | off | MXFP8 checkpoints (Flash-Next): keeps the MXFP8 weights as FP8 with one scale per row instead of one scale per 32 values. The smallest values round; the output can change a little. |
| `--host-cache-gib` | a quarter of the free RAM | Host memory (GiB, all GPUs together) for prefix-cache entries that leave the GPUs and for requests that wait for memory. A conversation that comes back is copied back to the GPUs instead of read again. `0` turns it off. The engine locks this memory while it runs. Under a memory limit (cgroup v1 or v2, for example a container's), the free RAM is the part of the limit that is not in use. |
| `--no-prefix-cache` | the prefix cache is on | Stops the reuse of earlier prompts. The prefix cache reuses a saved prompt only when a new prompt starts with all of it, for example the next turn of the same chat. A new chat with the same system prompt and a different first message does not reuse it: the engine computes the whole prompt again. This option frees the extra states of the prefix cache. |
| `--prefill-budget` | `8192` | The prompt tokens in one engine step. A smaller value needs less activation memory and reads long prompts more slowly. |
| `--no-cuda-graphs` | CUDA graphs are on | Runs without CUDA graphs. Decoding is slower. Use it only to find a problem. |
| `--no-vision` | the vision tower is on | Does not load the vision tower. The engine reads text only and refuses images and videos. The vision weights' memory goes to the KV cache (divided over the GPUs: about 0.9 GiB for the 27B model, 3.3 GB for Mistral 5 Nano and 0.64 GB for Inkling 2 Mini). |
| `--vision-precision` | `fp16` | Mistral 5 Nano: `fp32` computes the vision tower in FP32. The image embeddings are then 0.02 % off the exact values instead of 1.7 to 3.2 % (Mistral's own BF16 numerics: 7.2 to 8.1 %), and within 0.02 % of each other on 1 to 4 GPUs (FP16: 0.6 to 2.4 % apart). Reading an image takes 4.5 to 5.3 times as long (one V100: 7.2 s instead of 1.4 s for 1540 x 1540 pixels), and the largest image needs up to 0.4 GiB more memory per GPU. A Q8_0 vision projector file (ggml-org's) takes 6.6 GB instead of 3.3 GB. With other models, the engine stops. |
| `--default-chat-template-kwargs` | none | Chat template settings for all requests, for example `'{"enable_thinking": false}'` or `'{"preserve_thinking": true}'`. A request's own `chat_template_kwargs` replace the same keys. `preserve_thinking` keeps the thinking of earlier replies in the prompt, so each agent request reads the earlier text from the prefix cache. The panel sends `{"preserve_thinking": true}` unless **Keep the thinking of earlier turns** is off. |
| `--max-tokens-default` | the remaining context | The maximum output tokens for a request that does not set `max_tokens`. |
| `--generation-config` | `auto` | Where the sampling values come from, as in vLLM: `auto`, the model's `generation_config.json`; `vllm`, none (the values that change nothing); or a folder with a `generation_config.json`. |
| `--temperature` | model, else `1.0` | Sampling (see below). `0`: always the most likely token. |
| `--top-p` | model, else `1.0` (off) | Sampling: pick only from the most likely tokens up to this total probability. |
| `--top-k` | model, else `0` (off) | Sampling: pick only from this many of the most likely tokens. |
| `--min-p` | model, else `0` (off) | Sampling: drop the tokens below this share of the most likely token's probability. |
| `--presence-penalty` | model, else `0` (off) | Sampling, `-2` to `2`: subtracted from the logit of each token that is already in the reply. |
| `--frequency-penalty` | model, else `0` (off) | Sampling, `-2` to `2`: subtracted from the logit of each token once for each time that it is already in the reply. |
| `--repetition-penalty` | model, else `1.0` (off) | Sampling: divides the positive logits (multiplies the negative logits) of the tokens of the prompt and the reply. |
| `--penalty-window` | `0` (the whole reply) | Sampling: the three penalties count only the last this many tokens of the reply. llama.cpp's `--repeat-last-n` (default 64) also counts the prompt: a request's `repeat_last_n` gives that window. |
| `--thinking-budget` | `0` (off) | When the thinking of a chat reply reaches this many tokens, the engine ends it (see below). |
| `--max-image-pixels` | the model's limit | Larger images are made smaller, to this number of pixels. Inkling 2 Mini: an image gets at most this number divided by 1,600 tokens. See [Images](#images). |
| `--max-images-per-request` | `20` | The maximum images in one request. |
| `--max-videos-per-request` | `1` | The maximum videos in one request. |

Sampling: "model" is the value in the model's `generation_config.json`, as vLLM and SGLang read it. Mistral 5 Nano
has no `generation_config.json`: its values are those of its model card (temperature 1.0, top_p 1.0, min_p 0.005).
A request's own `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty` or
`repetition_penalty` replaces the engine's value for that request. The panel shows the model's values and starts the
engine with the values in its fields. The penalties work as in vLLM: over the whole reply (the repetition penalty also
over the prompt). A request can also give `logit_bias` (OpenAI API: token id to a value from -100 to 100); such a
request samples outside the CUDA graphs, which is slower.

Penalty window: with `--penalty-window N` (or a request's `penalty_window`), the penalties count only the last N
tokens of the reply. The repetition penalty still counts the whole prompt. Over a long reply, penalties that count
the whole reply grow until most common words have a penalty, and the model can start to list rare words without end;
a window keeps the penalty on recent repetition. With Qwen4-35B-A3B, a window of 64 worked best in seventy's tests.

Thinking budget: with `--thinking-budget N` (or a request's `thinking_budget`, as in Qwen's API), a chat reply whose
thinking reaches N tokens without its end tag gets the text "Considering the limited time by the user, I have to give
the solution based on the thinking directly now." and the end tag (the stop-thinking text of the Qwen3 technical
report). The model then writes its answer or tool call. Only chat requests with thinking on use it. The budget stops
thinking that repeats one sentence without end; set it above the longest thinking that your work needs (with
Qwen4-35B-A3B in agent work, 16384 is a safe start).

Tool and format fields (OpenAI API): the engine enforces them while it samples (constrained decoding with a grammar
of the reply, as vLLM and llama.cpp do), so the reply has the format.

- `response_format`: `text`, `json_object` (the content is a JSON object or array) or `json_schema` (the content is
  JSON that matches the schema). The reasoning comes first, as usual.
- The same with the fields of llama.cpp and vLLM: llama.cpp's `json_schema` (a schema) and `grammar` (GBNF or Lark
  text: the content follows the grammar), and vLLM's `structured_outputs` with one of `json`, `json_object`,
  `regex`, `choice` (the content is one of the strings), `grammar` or `structural_tag`. A GBNF literal with the text
  of a control token (for example `<tool_call>`) also takes that token, as in llama.cpp.
- `structural_tag` (also as `response_format` type `structural_tag`): `structures` (each with `begin`, `schema`,
  `end`) and `triggers`. The content is free text; at a trigger, a structure starts with its `begin`, then a JSON
  value of its `schema`, then its `end`. Not the form with `format` (XGrammar's).
- llama.cpp's lazy grammars: with `grammar_lazy: true`, the grammar (or JSON format) starts at the first trigger of
  `grammar_triggers` (type 0 token, 1 word, 2 pattern, 3 pattern of the whole text; the text before the trigger is
  free, and the trigger is the start of the grammar's text). A trigger word that is one token must be in
  `preserved_tokens`. In chat replies the triggers count in the content (after the reasoning); a lazy grammar and
  the tool calls of `auto` cannot apply together (HTTP 400).
- More than one format field: `response_format` replaces the format of its kind in `structured_outputs` (as vLLM)
  and the schema of `json_schema` (as llama.cpp; `json_object` without a schema keeps `json_schema`). Fields that
  give different formats get HTTP 400.
- Completion requests take the same format fields: the reply text follows the format. In completion text, the
  special tokens of `preserved_tokens` show as text.
- `tool_choice`: `none`, `auto` (the default), `required`, or `{"type": "function", "function": {"name": ...}}` (the
  prompt then offers only that function). With `required` or a named function the reply is one or more tool calls
  (one with `parallel_tool_calls: false`), with arguments that match the tool's `parameters` schema.
- `auto` with tools: the reply is free until the model starts a tool call (after its reasoning); from there the call
  follows the format of the model and the tool's schema. This applies also without a `response_format`.
- `parallel_tool_calls: false`: the reply has at most one call.
- The server also checks the finished reply (the last guard): a reply that does not match gets an error (HTTP 500,
  or an error event in a stream). A reply cut at `max_tokens` (finish reason `length`), by `repetition_detection`
  (finish reason `repetition`) or by the request's own `stop` strings or `stop_token_ids` is returned as it is,
  without the check.
- A schema keyword that the check or the grammar cannot apply (for example `if`, `patternProperties`, a remote
  `$ref`) gets HTTP 400.

Limits:

- `min_tokens` and `ignore_eos` with `response_format`, `required` or a named function get HTTP 400 (a complete reply
  allows only its end token). With tool_choice `auto`, they turn the grammar of the calls off.
- The XML tool calls of Qwen and MiniCPM5 hold string arguments as plain text: the grammar enforces their `enum` and
  `const`, not other string keywords (`pattern`, `maxLength`). JSON arguments (Mistral, Inkling) follow the whole
  schema.
- The first constrained request after the start builds the tokenizer of the grammars on a worker thread: about 2
  seconds and 200 MB of host memory for a vocabulary of 248,000 tokens. Each request then compiles its grammar on a
  worker thread (a few milliseconds).
- Host time per token of a constrained reply: about 10 µs in the reasoning and 25 to 30 µs in JSON or a call
  (median, one CPU thread, 248,000 tokens); a verify step of 8 rows up to 8 times that. The constrained requests of a
  step compute their masks at the same time. In the free text of an XML string argument of the Qwen format,
  llguidance takes about 3 ms for most rows; the engine keeps the masks of the argument's text states and computes
  each state once per argument (a 10-line code argument: 24 µs per 8-row verify step, median).
  With a drafter, the host computes the masks of a step while the GPUs run its forward pass, so they add step time
  only when they take longer than it (Qwen3.8-27B + DFlash2 on 2 GPUs: a 392-token tool call takes 1.44 s with the
  call grammar and 1.43 to 1.44 s without). Requests without these fields take no grammar work.
- The models of the four families have a reply format (Qwen, Mistral 5 Nano, Inkling 2, MiniCPM5). A tokenizer without
  the tag tokens of its format gets the check of the finished reply only (the server says so at the start), and then
  a stream holds the content back until the reply ends.

### Request fields

The chat (`/v1/chat/completions`) and completion (`/v1/completions`) endpoints take the request fields of vLLM's and
llama.cpp's OpenAI-compatible servers. A field that does not apply to seventy gets HTTP 400 with the reason when its
value changes the reply; its default value passes. The server prints each unknown field once.

| Fields | Effect |
|---|---|
| `n` (llama.cpp: `n_cmpl`) | 1 to 128 choices. With a `seed` s, choice i takes s + i (as vLLM). |
| `stream` | Both endpoints. `stream_options.include_usage` (with `continuous_usage_stats`: the usage in every chunk), `stream_interval` (tokens per piece), `sse_ping_interval` (seconds between SSE comments while the stream is silent). |
| `max_tokens` (llama.cpp: `n_predict`, -1 no limit), `min_tokens`, `ignore_eos`, `stop`, `stop_token_ids`, `include_stop_str_in_output` | As vLLM: the text ends before a stop string or stop token unless `include_stop_str_in_output`. |
| `t_max_predict_ms`, `n_indent` | As llama.cpp: stop at the next line break after this time; stop before a line with less indentation. Finish reason `length`. |
| `repetition_detection` | As vLLM: stop when the reply ends with a repeated token pattern. Finish reason `repetition`. |
| `logprobs`, `top_logprobs` (llama.cpp: `n_probs`), `prompt_logprobs`, `logprob_token_ids`, `return_tokens_as_token_ids` | Log probabilities of the raw model distribution. |
| `return_token_ids` (llama.cpp: `return_tokens`), `return_prompt_text`, `skip_special_tokens`, `request_id` | Token ids, the prompt text, special tokens in the text, the response id. |
| `logit_bias` | OpenAI form, and llama.cpp's forms: `[[token, value]]`, a text for its tokens, `false` (never). |
| `allowed_token_ids`, `bad_words` | As vLLM. |
| `repeat_last_n` (llama.cpp: `repeat_penalty` is `repetition_penalty`) | The penalties count the last N tokens of the prompt and the reply; 0 turns them off. |
| `typical_p`, `top_n_sigma`, `xtc_probability`, `xtc_threshold`, `dynatemp_range`, `dynatemp_exponent`, `min_keep`, `dry_*`, `mirostat*`, `adaptive_target`, `adaptive_decay`, `samplers` | llama.cpp's samplers (below). |
| `thinking_token_budget` (vLLM), `reasoning_budget_tokens` (llama.cpp), `reasoning_budget_message` | The thinking budget of the request; 0 closes the thinking at once. Chat requests only. |
| `include_reasoning`, `reasoning_format` (`none`, `deepseek-legacy`) | Leave the reasoning out; give the reply text as it is in the content (no reasoning or tool calls taken out); stream the reasoning in the content between thinking tags. |
| `truncate_prompt_tokens`, `truncation_side`, `add_special_tokens` | As vLLM. |
| `add_generation_prompt`, `continue_final_message`, `documents`, `echo` | Chat prompt options of the models with a chat template (Qwen4's own encoding: `add_generation_prompt` only; Mistral 5 Nano: `continue_final_message` only). |
| `cache_salt`, `cache_prompt` | Share prefix-cache entries only with the same salt; `false`: do not start from the prefix cache. |

llama.cpp's samplers: a request that gives `typical_p`, `top_n_sigma`, `xtc_probability`, `dynatemp_range`,
`min_keep`, `dry_multiplier`, `mirostat` or `samplers` samples with llama.cpp's sampler chain and its order
(penalties, DRY, top_n_sigma, top_k, typical_p, top_p, min_p, XTC, temperature; or the order of `samplers`). The
other requests sample as vLLM: temperature first, then top_k, top_p and min_p. `adaptive_target` needs `adaptive_p`
in `samplers`, as in llama.cpp.

Limits: requests with llama.cpp's samplers, `repeat_last_n`, `allowed_token_ids`, `bad_words` or
`logprob_token_ids` sample on the host in every step, which is slower. DRY scans its window at each step: about
0.6 ms per 1,000 tokens of `dry_penalty_last_n` (default 64; -1: the whole context). Refused (HTTP 400): beam search,
`best_of`, `suffix`, LoRA, `priority`, prompt embeddings, `chat_template`, slots and context shift fields, vLLM's
disaggregated-serving and render-endpoint fields, `reasoning_format` `none` with a format field, tool_choice
`required` or a named function, or `parallel_tool_calls: false` (the reply is not parsed, so these cannot apply).

The KV cache holds the context of all running requests together. A prompt larger than the KV cache gets an error.
The engine prints the size at startup, for example `cache 188256 KV tokens on each GPU`, and the panel shows it in
its memory plan.

For a mixture-of-experts model, the engine also prints where the routed experts are: `seventy: expert placement:`,
then for each group of layers `gpu` (all experts on the GPU), `host` (the GPU computes the experts in host memory) or
`cpu` (the CPU computes them), the layer numbers, the expert formats (for example `Q4_K+Q5_0`), and for `host` and
`cpu` the experts of the first GPU in host memory, of all (`80/128`), and its slots for copies (`slots 16`).

### Draft with the MTP layer of the model

The engine can use the model's own MTP layer as the drafter instead of a DFlash2 drafter. You then do not download a
drafter. With the 27B model on 4 GPUs, the two drafters give about the same speed.

The 27B model on 4 GPUs with its MTP layer as the drafter:

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --draft-model mtp \
  --gpus 0,1,2,3
```

In the panel: on the **Start** page, open **Advanced**. In **Model and drafter**, set **Drafter** to **MTP layer**.
**Draft tokens per step** is the same as `--mtp-tokens`. If the model has no MTP layer, this choice is not there.

Other model families:

- Mistral 5 Nano drafts with its MTP layer (3 tokens per step by default).
- For Inkling 2 Mini, the MTP drafter is the DSpark drafter in `mtp.safetensors` (2 tokens per step by default). On
  one GPU, its DFlash2 drafter is faster for one stream. At 4 or more streams, both drafters run at about the speed
  of no drafter ([docs/MOE.md](MOE.md#dflash2-or-dspark)).
- MiniCPM5 models have no MTP drafter in seventy. They draft with their DSpark drafters, which are separate
  repositories (see [Adaptive verify rows](#adaptive-verify-rows)).

### Adaptive verify rows

The DSpark drafters of MiniCPM5 (`openbmb/MiniCPM5-15B-A2.5B-DSpark`, `openbmb/MiniCPM5-2B-DSpark`) give each of
their 7 drafts a confidence. The engine then verifies 2, 3, 4, 6 or 8 rows per sequence (the newest token and up to
7 drafts) and takes the count that gives the most expected tokens per second: the expected accepted tokens come from
the confidences, the time of each count from the steps that ran. On prompts that the drafter predicts well (code,
math) it verifies more rows, on chat fewer. For any count, the verify step accepts only the tokens that the model
itself picks.

| Setting | Default | Effect |
|---|---|---|
| `SEVENTY_SPEC_ADAPTIVE=0` | adaptive | Always verifies all 8 rows. |
| `SEVENTY_DSPARK_WINDOW` | `4096` | The tokens of context that the DSpark drafter attends to. |

Drafters without confidences (DFlash2, the MTP layers, the DSpark drafter of Inkling 2) verify a fixed number of
drafts: all of them, or fewer when a step would have more than 32 rows.

### Plain steps

With any drafter, the engine can also take plain decode steps: one token per sequence, no drafts. For each batch
size, it measures the tokens per second of the speculative steps and of the plain steps, and takes the faster one.
Example: on one GPU, Inkling 2 Mini with the DFlash2 drafter and chat prompts at temperature 1 takes plain steps at 4
streams (a verify step of 8 rows costs 2.8 plain steps there, and gives about 2.3 tokens) and speculative steps at one
stream. With text that the drafter predicts well, it takes speculative steps at each stream count. The metric
`seventy:spec_plain_steps_total` of `/metrics` counts the plain steps.

Batches with more sequences than the speculative steps take (64 rows divided by the drafter's block: 8 sequences with
a DFlash2 drafter) always take plain steps, in CUDA graphs, up to `--max-num-seqs`.

With a drafter, these requests run their steps outside the CUDA graphs, which is slower: requests with `logit_bias`,
requests that have not reached their `min_tokens`, requests with more than 32 stop tokens, and the requests of the
[request fields](#request-fields) that sample on the host. Requests with `logprobs` stay in the graphs; their values
can differ from those of a step outside the graphs in the last bits. One such request takes the steps of the whole
batch outside the graphs. The metric `seventy:spec_host_steps_total` of `/metrics` counts these steps by reason
(`logprobs`, `logit_bias`, `host_only`: the request fields that sample on the host, `min_tokens`, `stop_tokens`,
`sampling`: top_k above 64; `drafts`: a sequence with too few drafts; `no_graph`: `--no-cuda-graphs`, or more
sequences than the graphs hold).

| Setting | Default | Effect |
|---|---|---|
| `SEVENTY_SPEC_PLAIN=0` | plain steps on | Every step verifies drafts. |

Plain steps and adaptive verify rows choose from the measured times of the steps. Thus two runs of the same requests
can take different steps: the drafter counters of `/metrics` (drafts, accepted drafts, plain steps) can change by a
few, and a token can change where two candidates are almost equal (a plain step and a verify step can give a row
other bits). For the same tokens from any steps, set `SEVENTY_ROW_INVARIANT=1` (slower). For repeatable counters, for
example to compare two builds, set `SEVENTY_SPEC_PLAIN=0`, and with a drafter with confidences also
`SEVENTY_SPEC_ADAPTIVE=0`. The steps then depend only on the requests.

## Images

Qwen models, Mistral 5 Nano and Inkling 2 Mini read images in chat requests. A user message holds an `image_url` part
with a `data:` URL (base64) or an `http(s):` URL. The engine fetches `http(s):` URLs itself. One file can have up to
64 MiB. [Run Mistral 5 Nano](../README.md#run-mistral-5-nano) has an example request. Only Qwen models read videos
(`video_url` parts). Mistral 5 Nano and Inkling 2 Mini refuse them.

| Model | Image tokens | Largest image |
|---|---|---|
| Qwen | by the checkpoint's `preprocessor_config.json` | the checkpoint's limit |
| Mistral 5 Nano | one for each 28 x 28 pixels, and one at the end of each row of tokens: a 640 x 488 photo takes 432 tokens | 1540 pixels on the longer side (3,080 tokens) |
| Inkling 2 Mini | one for each 40 x 40 pixels: a 640 x 480 photo takes 192 tokens, a 1920 x 1080 screenshot 1,296 | 4096 pixels on the longer side (10,609 tokens) |

- The engine makes larger images smaller and keeps their aspect ratio. Mistral 5 Nano and Inkling 2 Mini do not make
  small images larger.
- `--max-image-pixels N` sets a lower limit. Qwen models and Mistral 5 Nano make larger images smaller, to N pixels.
  Inkling 2 Mini gives an image at most N / 1,600 tokens.
- `--max-images-per-request` (default 20) sets the maximum number of images in one request.
- Transparent pixels become white. Inkling 2 Mini puts them on a grey checkerboard, as its reference processor does.
- The engine turns each image upright by its EXIF orientation tag. Mistral's processor for Mistral 5 Nano
  (`mistral_common`) does not.
- Each image adds time before the first token, compared with a text prompt of the same length. Mistral 5 Nano on
  3 GPUs: about 0.15 s for a 640 x 488 photo and 1.1 s for 1540 x 1540 pixels. Inkling 2 Mini on one GPU: about
  0.1 s for 640 x 640 pixels, 1.4 s for 2560 x 2560 pixels and 6.4 s for 4096 x 4096 pixels.
- With more than one GPU, the vision tower splits over the GPUs as the text model does. Inkling 2 Mini reads
  images on 1, 2, 3 and 4 GPUs, also with the DFlash2 drafter and as a GGUF model.
- A GGUF model needs its vision projector file in the model folder ([GGUF checkpoints](#gguf-checkpoints)).
- `--no-vision` leaves the vision tower out: the model reads text only, and its memory goes to the KV cache.

## Recurrent depth (loop adapters)

A loop adapter runs the middle (core) layers of the model more than once for each token, with small trained layers
between the passes. Tokens are slower, and each extra pass keeps its own KV cache and state, so the KV cache holds
fewer tokens. One pass is the model as it is.

seventy downloads only the adapter files:

| Adapter | License | Model | Core layers | Passes (default) | Files |
|---|---|---|---|---|---|
| [sliderforthewin/Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) | MIT | Qwen3.8-27B | 24 to 39 | 1 to 4 (3) | `v3.1/ckpt_200.safetensors` and its JSON file |
| [sliderforthewin/Looped-Qwen3.8-Flash-Next](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next) | MIT | Qwen3.8 Flash-Next | 16 to 31 | 1 to 9 (2) | `ckpt_final.safetensors` and its JSON file |
| [SV212/Qwen3.6-35B-A3B-Looped](https://huggingface.co/SV212/Qwen3.6-35B-A3B-Looped) | Apache-2.0 | Qwen3.6-35B-A3B | 12 to 27 | 1 to 3 (3) | `adapter_model.safetensors`, `adapter_config.json`, `train_meta.json`, `router_weights.safetensors` |
| [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) | MIT | Qwen4-35B-A3B | 12 to 27 | 1 to 3 (3) | `ckpt_best_alesha_v3.safetensors` and its JSON file |
| [yhfgyyf/loop-Qwen4-35B-A3B-FP8](https://huggingface.co/yhfgyyf/loop-Qwen4-35B-A3B-FP8) (LoopUS) | Apache-2.0 | Qwen4-35B-A3B | 12 to 27 | 1 to 4 (3) | `loopus_adapter.pt`, `adapter_config.json` |

The adapters work with the NVFP4, BF16 and GGUF checkpoints of their model. The Flash-Next adapter does not fit GGUF
Flash-Next files with half of the experts (the Coder files).

| Option | Default | Effect |
|---|---|---|
| `--loop-adapter` | none | A `.safetensors` file (with its JSON file next to it), a folder of the adapter repository, or its Hugging Face model ID. |
| `--loop-passes` | the adapter's default | The passes of the core layers (1: the model as it is). |

The 27B model on four GPUs with 3 passes:

```bash
~/seventy-env/bin/seventy engine \
  --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --loop-adapter sliderforthewin/Looped-Qwen3.8-27B \
  --gpus 0,1,2,3
```

Qwen3.6-35B-A3B on one GPU with 3 passes and its MTP layer as the drafter:

```bash
~/seventy-env/bin/seventy engine \
  --model nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --loop-adapter SV212/Qwen3.6-35B-A3B-Looped \
  --draft-model mtp \
  --gpus 0
```

Flash-Next on four GPUs with 2 passes and its MTP layer as the drafter:

```bash
~/seventy-env/bin/seventy engine \
  --model nvidia/Qwen3.8-Flash-Next-FP4-Local \
  --loop-adapter sliderforthewin/Looped-Qwen3.8-Flash-Next \
  --draft-model mtp \
  --gpus 0,1,2,3
```

In the panel, download the adapter on the **Models** page (**Loop adapter**). Then, on the **Start** page, **Loop
passes** in **Advanced** (**Model and drafter**) offers the passes for the models that an adapter fits, and marks the
adapter's default. The
panel does not offer the Qwen4-35B-A3B adapters (see the results below); load them with `--loop-adapter`.

Each adapter takes 0.2 to 0.35 GB on each GPU. The panel's memory plan shows the KV cache size before the start.

### Speed and KV cache

Output tokens per second of all streams together, with a prompt of 2,000 tokens and 256 output tokens.

Qwen3.8-27B QUASAR NVFP4, one V100 at 300 W:

| Passes | Drafter | 1 stream | 4 streams | KV cache tokens |
|---:|---|---:|---:|---:|
| 1 | MTP | 91 | 259 | 245,584 |
| 2 | MTP | 75 | 223 | 164,720 |
| 3 | MTP | 62 | 168 | 122,160 |
| 4 | MTP | 60 | 152 | 94,368 |
| 1 | DFlash2 | 97 | 226 | 149,856 |
| 3 | DFlash2 | 65 | 146 | 52,016 |

Qwen3.8 Flash-Next FP4-Local, four V100 GPUs at 250 W, MTP drafter:

| Passes | 1 stream | 4 streams | KV cache tokens |
|---:|---:|---:|---:|
| 1 | 183 | 464 | 2,120,336 |
| 2 | 117 | 294 | 1,474,688 |
| 3 | 79 | 228 | 1,159,200 |

Qwen3.6-35B-A3B NVFP4, one V100 at 300 W, MTP drafter:

| Passes | 1 stream | 4 streams | KV cache tokens |
|---:|---:|---:|---:|
| 1 | 214 | 533 | 669,952 |
| 3 | 111 | 260 | 325,408 |

Prompt reading slows down by about as much: the 27B on one GPU reads a prompt of 32,000 tokens at 1,141 tokens/s with
1 pass and 779 with 3 passes.

### Results

The gain is on hard tasks with a reply limit. AIME 2025 (30 problems), thinking on, replies of up to 16,384 tokens,
one reply for each problem, MTP drafter:

| Model | GPUs (streams) | Passes | Solved | Mean reply length (tokens) | Replies cut at the limit |
|---|---|---:|---:|---:|---:|
| Qwen3.8-27B QUASAR NVFP4 | 1 (4) | 1 | 15 | 10,781 | 15 |
| | | 3 | 26 | 7,432 | 4 |
| Qwen3.8 Flash-Next FP4-Local | 4 (8) | 1 | 19 | 10,038 | 11 |
| | | 2 | 24 | 7,825 | 6 |
| Qwen3.6-35B-A3B NVFP4 | 1 (4) | 1 | 4 | 16,210 | 26 |
| | | 3 | 13 | 10,086 | 10 |

- GGUF: Qwen3.6-35B-A3B UD-Q4_K_XL solved 14 with 3 passes (1 pass: 3) with 35 % fewer tokens; Qwen3.8-27B
  UD-Q4_K_M solved 18 (1 pass: 16) with 21 % fewer tokens.
- With the 27B and Flash-Next, the 30 problems took about the same time with and without the loop: shorter replies,
  slower tokens.
- On easy tasks there is no gain. On the first 60 problems of GSM8K, the 27B solved 59 with 1 pass (333 tokens on
  average) and 58 with 3 passes (315 tokens).
- An independent test of the 27B adapter on AIME 2025:
  [NInfer](https://github.com/iamwavecut/ninfer-all/blob/master/docs/looped-qwen.md).
- Qwen4-35B-A3B: no gain. With `sliderforthewin/Looped-Qwen4-35B-A3B` and `RadixArk/Qwen4-35B-A3B-NVFP4`, AIME 2025
  with replies of up to 16,384 tokens and no drafter gave 25 solved with 1 pass, 22 with 2 passes and 21 with 3
  passes. With the adapter author's own test method (8 suites, 681 problems, `Qwen/Qwen4-35B-A3B-FP8`), 3 passes
  solved 576 and 1 pass 584, with 2.5 % more tokens.

## Download models in advance

To download the models that the panel and the engine use:

```bash
~/seventy-env/bin/hf download QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4
```

The drafter:

```bash
~/seventy-env/bin/hf download incoai/Qwen3.8-27B-DFlash2
```

These commands use the Hugging Face cache. The output ends with `path:` and the downloaded folder, which you can also
give to the engine.

To keep a model in a folder of your choice:

```bash
~/seventy-env/bin/hf download QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --local-dir "$HOME/models/seventy/qwen-27b" &&
~/seventy-env/bin/seventy engine \
  --model "$HOME/models/seventy/qwen-27b" \
  --gpus 0
```

## GGUF checkpoints

seventy reads the GGUF files of llama.cpp for these architectures:

- `qwen35`: Qwen3.8-27B and dense Qwen3.5 models.
- `qwen35moe`: Qwen3.6-35B-A3B.
- `qwen4exp`: Qwen3.8 Flash-Next (also with pruned experts, such as
  `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`) and Qwen4-35B-A3B.
- `nemochonk`: Mistral 5 Nano, with experts in any of the block formats below (as in unsloth's UD files).
- `mistral5`: Mistral 5 Nano in the layout of DwarfStar (`antirez/mistral-5-nano-gguf`).
- `inkling2_loop`: Inkling 2 Mini.
- `minicpm5_moe`: MiniCPM5-15B-A2.5B.
- `llama`: dense Llama models with heads of 128 values, such as MiniCPM5-2B and MiniCPM5-1B.

Block formats: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4 (the `MXFP4_MOE` variants), NVFP4 (the experts of Inkling 2 files), F32,
F16 and BF16.

- The weights stay in their GGUF blocks, so they take about the size of the files on the GPUs. A block-quantized
  embedding table stays in host memory. Inkling 2 Mini keeps its embedding table and its output head in FP16 on the
  GPU (about 1.2 GB more than the file). `--expert-offload` works as with NVFP4 experts.
- Routed experts in F32, F16 or BF16 load in FP16 (2 bytes per value). `--expert-offload` moves them as the
  experts of a BF16 checkpoint.
- `--draft-model mtp` uses the MTP layer in the model file if it has one (for example unsloth's 27B files and
  empero-ai's 35B-A3B files), else an MTP file (`mtp-*.gguf`) in the same folder or in its `MTP` subfolder.
- Images (and the videos of Qwen models) need llama.cpp's vision projector file (`mmproj-*.gguf`) in the model
  folder. For Mistral 5 Nano, use a Pixtral projector, for example ggml-org's
  (`mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`) or unsloth's (`mmproj-BF16.gguf`). For Inkling 2 Mini, use the
  projector of unsloth (`mmproj-BF16.gguf`), or ggml-org's (`mmproj-Inkling-2-Mini-BF16.gguf`, tested with its
  NVFP4 build). Without a projector file, the model reads text only.
- A GGUF model folder holds all shards of one variant, plus the `config.json` and the tokenizer files of the Hugging
  Face model. For Qwen4 models, it also holds `encoding_qwen4.py` and the `tokenizer-compat` folder. For Mistral 5
  Nano, it holds `params.json` and `tekken.json` of the Mistral checkpoint instead. The panel's **Download** and
  `--model OWNER/NAME:VARIANT` make this folder.

In the panel, open **Models** and then **Find and import**. Enter the repository under **Check a Hub repository**
and select **Check**. The result lists the variants with their file sizes. A variant that the **Recommended** tab
lists shows on how many of your GPUs it fits, with its default drafter; for another variant this is not known before
the download reads the headers of its files, and the **Installed** tab then shows it. Select **Download** next to a
variant. The panel downloads the variant, the configuration and
tokenizer files of the base model, an MTP file when the variant has no MTP layer, and the vision projector file when
the repository has one. Then it makes the model folder. When the model card names no base model, the check uses the
repository of the same owner and name without the GGUF ending (for example `openbmb/MiniCPM5-15B-A2.5B` for
`openbmb/MiniCPM5-15B-A2.5B-GGUF`). The **Recommended** tab has GGUF builds with a one-click download.

Without the panel, give the repository and the variant to `--model`. For example, `unsloth/Qwen3.8-27B-GGUF`, variant
UD-Q4_K_M (16.6 GB, with its MTP layer), on one GPU with the MTP layer as the drafter:

```bash
~/seventy-env/bin/seventy engine --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M --gpus 0 --draft-model mtp
```

- The engine finds the base model as the panel's **Check** does. It downloads the variant's files, the configuration
  and tokenizer files of the base model and the vision projector file of the repository into the Hugging Face cache.
  Then it makes the model folder in the `models` folder of the panel home (`~/.local/state/seventy/models`, or
  `$SEVENTY_HOME/models`), the same folder that the panel's **Download** makes, and prints its path.
- The variant is one of these names: a name from the panel's **Check** list; the end of the file names after a dash
  (`UD-Q4_K_M` for `Qwen3.8-27B-UD-Q4_K_M.gguf`); a subfolder of the repository (`OWNER/NAME/UD-Q4_K_XL`); or a file
  (`OWNER/NAME/FILE.gguf`). Upper and lower case are the same. For a name that fits no variant, or more than one, the
  engine stops and lists the variants.
- A repository with one GGUF model needs no variant: `--model OWNER/NAME`.
- `--no-vision`: the engine does not download the vision projector file.
- `--draft-model mtp`: when the model file has no MTP layer, the engine downloads the MTP file of the repository, or
  for Flash-Next, Qwen4 and Mistral 5 Nano the MTP file of ggml-org's GGUF repository of the base model.
- You can run the command again: the engine does not download again the files that the Hugging Face cache holds.
  Without network access, it uses the model folder that it made before.

For the GGUF files of Flash-Next, Qwen4-35B-A3B, Mistral 5 Nano, Inkling 2 Mini and MiniCPM5, see
[docs/MOE.md](MOE.md).

## Use a Hugging Face mirror

Set `HF_ENDPOINT` before you start a download, the panel or the engine. Enter your mirror's full URL when prompted:

```bash
read -r -p 'Hugging Face mirror URL: ' HF_ENDPOINT
export HF_ENDPOINT
```

This applies to programs started from that shell. For the systemd service, add an `Environment=` line to the
`[Service]` section.

In the panel, choose the mirror in Settings: Download source, Custom mirror, then enter its address and click Save.
When `HF_ENDPOINT` is set, the panel shows its address there. Hugging Face uses huggingface.co, also when
`HF_ENDPOINT` is set.

## Allow API access from another computer

Set an API key and bind the engine to all network interfaces. This example uses GPUs 2 and 3:

```bash
read -r -s -p 'API key: ' SEVENTY_API_KEY
printf '\n'
if [ -z "$SEVENTY_API_KEY" ]; then
  printf 'Error: the API key cannot be empty. Engine not started.\n' >&2
else
  export SEVENTY_API_KEY
  ~/seventy-env/bin/seventy engine \
    --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
    --draft-model incoai/Qwen3.8-27B-DFlash2 \
    --gpus 2,3 \
    --host 0.0.0.0
fi
```

Configure your client with the GPU machine's address, port **8000**, the `/v1` base path and the same API key
(`Authorization: Bearer` header).

The panel's `--host 0.0.0.0` does not open the engine API to the network.

## Run the panel as a service

First start the engine once through the panel, so that the panel has settings to restore. Stop the foreground panel
with **Ctrl+C**.

Create the user service:

```bash
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/seventy.service <<'EOF'
[Unit]
Description=seventy control panel

[Service]
Type=exec
ExecStart=%h/seventy-env/bin/seventy panel
Environment=PYTHONUNBUFFERED=1
KillMode=mixed
TimeoutStopSec=90
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
```

For access from another computer, change the `ExecStart` line to:

```ini
ExecStart=%h/seventy-env/bin/seventy panel --host 0.0.0.0
```

Start it now, and at boot without a login:

```bash
systemctl --user daemon-reload &&
systemctl --user enable --now seventy.service &&
sudo loginctl enable-linger "$USER"
```

The panel starts the engine with the last good settings. The service log shows the panel's URL (with the token, if
you added `--require-token`):

```bash
journalctl --user -u seventy.service -b -n 50 --no-pager
```

| Action | Command |
| --- | --- |
| Show status | `systemctl --user status seventy.service` |
| Follow logs | `journalctl --user -u seventy.service -f` |
| Stop the panel and its engine | `systemctl --user stop seventy.service` |
| Restart the panel and its engine | `systemctl --user restart seventy.service` |
| Stop and disable automatic startup | `systemctl --user disable --now seventy.service` |

After you edit the service file:

```bash
systemctl --user daemon-reload &&
systemctl --user restart seventy.service
```
