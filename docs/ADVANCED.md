# Options and other setups

## Requirements

- Linux x86_64 with glibc 2.28 or later (for example Ubuntu 20.04, Debian 11, RHEL 8).
- 1 to 4 NVIDIA V100 or V100S GPUs, 16 or 32 GB. Other GPUs are not supported.
  - 8 GPUs: only Inkling 2 Mini splits over 8 GPUs (the KV heads of the other families do not divide by 8). 8 GPUs
    are not tested.
  - More than one GPU: NVLink or PCIe peer-to-peer access. Without it, every all-reduce goes through NCCL.
    `seventy info` shows the peer access.
  - GPUs of different sizes: each GPU gets the KV cache of the smallest.
- An NVIDIA driver of branch 580 (tested: 580.196.07).
- Bash and curl; systemd for the service.

## Install with pip

```bash
python3.12 -m venv ~/seventy-env &&
~/seventy-env/bin/python -m pip install \
  "seventy @ https://github.com/Ruleryak/seventy/releases/download/v2.1.2/seventy-2.1.2-py3-none-manylinux_2_28_x86_64.whl" \
  --extra-index-url https://download.pytorch.org/whl/cu129
```

## Panel options

| Option | Effect |
|---|---|
| `--host 0.0.0.0` | Opens the panel (not the engine API) to other computers, by IP address or a local name such as `myhost.lan`; other names get 403. |
| `--home DIR` | Folder of settings, logs and history (default `~/.local/state/seventy`). |
| `--gpu-memory GIB` | Plans and starts each GPU as a GPU of this size, as `nvidia-smi` shows it. Without it, **GPU size** on the **Settings** page sets the size. |
| `--require-token` | Each request needs the token of the printed URL. |

## GPU counts

- One GPU: fewer streams give a larger KV cache (`--max-num-seqs 1`).
- Three GPUs: decoding is faster than on 2 GPUs and slower than on 4.
- Without NVLink, each all-reduce crosses PCIe, so more GPUs can decode slower (MiniCPM5 Q4_K_M with DSpark, 4
  streams: ~930 tokens/s on 2 GPUs, ~490 on 3, ~435 on 4). Use the fewest GPUs that hold the model and the KV cache.
  The panel selects so by default.
- A start that does not fit stops before it serves, with the options to change.

### 16 GB GPUs

Tested on four Tesla V100-PCIE-16GB GPUs (no NVLink):

| Model | Build | GPUs | Options |
|---|---|---|---|
| Qwen3.8-27B | NVFP4 | 2 (DFlash2: `--max-num-seqs 2`), 4 | DFlash2 |
| Qwen3.8-4B distill | BF16 | 1 | `--max-num-seqs 2` |
| MiniCPM5-1B, MiniCPM5-2B | GGUF Q8_0 | 1 | 2B: DSpark |
| MiniCPM5-15B-A2.5B | GGUF Q4_K_M; Q8_0; BF16 | 1 or 2; 2, or 1 with `--expert-offload 0.5`; 3 or 4 | DSpark |
| Inkling 2 Mini | NVFP4 | 2 (`--max-num-seqs 2`), 4 | DFlash2 (on 2 GPUs also `--prefill-budget 4096`) |
| Inkling 2 Mini | GGUF UD-Q4_K_XL, NVFP4 | 2 | `--max-num-seqs 2` |
| Mistral 5 Nano | checkpoint; ggml-org MXFP4 GGUF | 4 | MTP, `--expert-offload 0.5`; GGUF: 0.25 |

## Engine options

**Advanced** on the panel's **Start** page has these options too; `--gpu-memory` is **GPU size** on the
**Settings** page.

| Option | Default | Effect |
|---|---|---|
| `--max-num-seqs` | up to `8` | Requests that run at the same time (streams). Fewer streams give a larger KV cache. Above 64, each decode step runs 64 streams in turn on the CUDA graphs, without drafts. |
| `--max-model-len` | the model's limit | The longest request, prompt and output together. |
| `--yarn-factor` | off | Extends the context by this factor with YaRN. Short replies can change a little. |
| `--kv-cache-dtype` | `int8g32` for Qwen4 and Flash-Next models, `fp16` for MiniCPM5 and Llama models with LoRA adapters, else `int8` | `int8`: one scale per token and head, about half the memory of `fp16`. `int8g32` (Qwen4 and Flash-Next models): one scale per 32 values, 4 % more memory than `int8`. `int8` moves each attention layer's output by about 1.4 % on Qwen4-35B-A3B and 1.7 % on Flash-Next, `int8g32` by about 0.6 % and 0.9 % (`fp16`: 0.02 %). |
| `--gpu-memory` | the GPU's memory | The most memory in use on each GPU, in GiB as CUDA counts it (~0.27 GiB less than `nvidia-smi`). |
| `--gpu-memory-utilization` | `1.0` | The share of each GPU's memory that seventy uses. |
| `--activation-reserve` | measured | GPU memory (GiB) kept free for activations and CUDA graphs. The measured value counts the memory that the allocator maps for the steps, not only what they allocate. |
| `--prefill-budget` | `8192` | Prompt tokens per step. Smaller values need less activation memory. |
| `--cache-entries` | 3 per stream, fewer when memory is tight | Earlier conversations that the prefix cache keeps on the GPUs. |
| `--host-cache-gib` | a quarter of the free RAM | Host memory for prefix-cache entries and waiting requests. `0`: off. |
| `--no-prefix-cache` | | Turns off the reuse of earlier prompts. |
| `--no-cuda-graphs` | | Runs without CUDA graphs (slower; to find problems). |
| `--draft-model` | none | A DFlash2 or DSpark drafter, or `mtp`: the model's MTP layer (Inkling 2: its DSpark drafter). |
| `--mtp-tokens` | `4` (`3` Qwen4 MoE and Mistral 5 Nano, `2` Inkling 2) | Drafts per step of the MTP drafter, 1 to 7. |
| `--exact-drafts` | off | A request gets the same reply with and without a drafter also on Qwen3.8-27B, MiniCPM5, Llama and Inkling 2, and with several streams on every model ([Drafters](#drafters)). Slower. |
| `--mtp-experts` | `model` | GGUF builds of Qwen4-35B-A3B and Flash-Next: `q2_0` keeps the MTP layer's experts in 2 bits (~a quarter of the memory). |
| `--expert-offload` | `0` | MoE models: the share of routed experts in host memory ([MOE.md](MOE.md#experts-in-host-memory)). |
| `--expert-compute` | `gpu` | `cpu`: the CPU computes the experts in host memory in decode steps. |
| `--expert-cache` | `auto` | With `--expert-compute cpu`: the GPU's share of the experts is a cache of the last used ones (faster decoding, a copy of each in RAM). `auto`: on for Mistral 5 Nano and Inkling 2 GGUF builds, else off ([MOE.md](MOE.md#the-gpu-expert-cache)). |
| `--expert-cache-copy` | `both` | With the GPU expert cache: `single` keeps each expert only in RAM or in the cache (RAM for the experts outside the cache and 6 spare experts per layer); `both` also keeps the cache's experts in RAM ([MOE.md](MOE.md#the-gpu-expert-cache)). |
| `--expert-disk` | `0` | MoE models ([MOE.md](MOE.md#experts-on-disk)): the share of the host-memory experts that stays in the files. |
| `--expert-profile` | built-in, else expert order | A file of expert use counts: the most used experts stay on the GPU. |
| `--expert-prefetch N` | off | With `--expert-offload`: decode steps of up to 16 rows copy N predicted host experts per layer ahead (the same bits). N = 2, MTP, 2K to 240K: Qwen4-35B-A3B NVFP4 (1 V100) 1.7 % slower to 1.9 % faster with 25 or 50 % of the experts in host memory, 5 % slower to 1.3 % faster with 75 %; Qwen4-35B-A3B UD-Q4_K_XL (1 V100) 5 to 11 % slower; Qwen3.8 Flash-Next NVFP4 (4 V100s) 9 to 19 % slower. |
| `--ngram-table` | `auto` | Qwen4 and Flash-Next: how the GPUs read the n-gram table ([MOE.md](MOE.md#the-n-gram-table)). |
| `--dense-q8` | off | Dense BF16 and FP16 weights in Q8_0: half their memory goes to the KV cache. The output can change a little. |
| `--gguf-int8` | off | GGUF models: int8 decode products (activations in 8 bits, as llama.cpp) where they are faster; off with `--repeatable`. The output can change a little. |
| `--nano-fp8` | off | Mistral's Nano checkpoint: BF16 masters in FP8 (~1.3 GB less). The output changes. |
| `--mxfp8-rows` | off | MXFP8 weights with one scale per row. The output can change a little. |
| `--no-vision` | | No vision tower: text only, and its memory goes to the KV cache. |
| `--vision-precision` | `fp16` | Mistral 5 Nano: `fp32` vision tower (~0.02 % error instead of ~3 %; the tower takes about 5 times as long). |
| `--max-image-pixels` | the model's limit | Larger images are made smaller to this many pixels. |
| `--max-images-per-request`, `--max-videos-per-request` | `20`, `1` | Images and videos in one request. |
| `--default-chat-template-kwargs` | none | Chat template settings for all requests, for example `'{"enable_thinking": false}'`. |
| `--max-tokens-default` | the rest of the context | The output limit of a request without `max_tokens`. |
| `--generation-config` | `auto` | Source of the sampling defaults: `auto` (the model's), `vllm` (none) or a folder. |
| `--temperature`, `--top-p`, `--top-k`, `--min-p` | the model's | Sampling defaults. A request's own values replace them. |
| `--presence-penalty`, `--frequency-penalty`, `--repetition-penalty` | the model's | Penalty defaults, as in vLLM. |
| `--penalty-window` | `0` (the whole reply) | The penalties count only the last N tokens of the reply. |
| `--thinking-budget` | `0` (off) | A chat reply's thinking ends at N tokens. |
| `--loop-adapter`, `--loop-passes` | none | [Loop adapters](#loop-adapters). |
| `--lora-modules` | none | [LoRA adapters](#lora-adapters). |
| `--lora-memory` | room for every adapter | GPU memory for the adapters on each GPU, in GiB. [LoRA adapters](#lora-adapters). |
| `--repeatable` | off | Repeatable mode: each row of a decode or verify step gets the same bits in a step of 1 to 64 rows, so a seeded or greedy reply does not change with the batch, the step kind, CUDA graphs or the prefix cache. Its bits can differ from those of the default settings, so the reply can differ from the default reply (`--exact-drafts` keeps the default reply). Slower than the default at some step sizes. The engine refuses models that the mode does not cover. |

- The KV cache holds the context of all running requests. The engine prints its size at start (`cache N KV tokens
  on each GPU`); a prompt larger than it gets an error.
- The prefix cache keeps the state of a long prompt at fixed points (`cache 24 saved prompt states and 12 checkpoints
  of long prompts (one every 90,112 tokens)`): another question after a long document that it holds computes only
  the end of the document again. The checkpoints use only memory past one request at the full context.
- For a MoE model, the engine prints `seventy: expert placement:`: per group of layers `gpu`, `host` or `cpu`, the
  layers, the expert formats (`Q4_K+Q5_0`), and the first GPU's experts in host memory (`80/128`) and slots
  (`slots 16`).

### Drafters

- The engine takes plain decode steps when they are faster than verify steps (`SEVENTY_SPEC_PLAIN=0`: never).
- MiniCPM5's DSpark drafters verify 2 to 8 rows by their confidences (`SEVENTY_SPEC_ADAPTIVE=0`: always 8).
- Both choose by measured step times: to compare drafter counters of two runs, set both to `0`.
- One stream of Qwen4-35B-A3B (NVFP4 or GGUF), Qwen3.8 Flash-Next or Mistral 5 Nano: a verify step gives each row
  the bits of a plain step, so the drafter does not change a greedy or seeded reply. `--gguf-int8` picks its int8
  products by the step size; with `--exact-drafts` every step takes those of a plain step.
- One stream of Qwen3.8-27B, MiniCPM5, Llama and Inkling 2 with `--exact-drafts`: the same; they reply as without
  the drafter at the default settings. The attention of their verify steps takes longer (one V100): Qwen3.8-27B up
  to 3 % at some contexts from 15K to 125K tokens (8-token steps; faster below 10K), MiniCPM5 1.2 to 2.1 times,
  Inkling 2 1.3 to 2.0 times up to 32K tokens and up to 3.1 times at 128K.
- Several streams of any model with `--exact-drafts`: each request gets the reply that it gets alone, with the drafter
  or without it, at the default settings. A prefill step then holds one prompt, and a prompt reuses only cached prefixes
  that hold the rows it would compute itself. Steps of several streams take longer (one V100, per kernel): products of 9
  to 64 rows on 16-bit weights (the 16-bit layers of Qwen4-35B-A3B NVFP4 and of 16-bit builds) up to 1.5 times at 9 to
  16 rows and up to 3.8 times at 64 rows, on NVFP4 weights up to 1.5 times, the output layer up to 1.36 times; the
  hyper-connections of Qwen4-35B-A3B and Flash-Next up to 1.2 times at 9 to 16 rows (GGUF builds 1.9 times) and up to
  2.5 times at 64 rows (GGUF builds 3.8 times); their sparse attention up to 1.46 times; the attention of 2 to 8 streams
  of Qwen3.8-27B up to 2.0 times, MiniCPM5 and Llama up to 3.3 times and Inkling 2 up to 2.6 times up to 32K tokens and
  4.1 times at 128K in verify steps (up to 1.6 times in plain steps). Mistral 5 Nano's attention keeps its time. With
  `--gguf-int8` the routed experts take up to 1.1 times.
- Without `--exact-drafts`, several streams of any model and one stream of the four models above: a plain step and a
  verify step can give a row other bits, so a token can change where two candidates are almost equal. In a MoE
  model, the change can also come from two experts that are almost equal inside the model, so a later token can
  change where its two best candidates are not close.
  `--repeatable` gives the same tokens from any steps.
- Requests with more than 32 `logit_bias` entries, more than 32 stop tokens, `min_tokens` with more than 32 end
  and stop tokens, or host-sampled fields step outside the CUDA graphs, which is slower
  (`seventy:spec_host_steps_total`).

## Request fields

The chat and completion endpoints take the request fields of vLLM's and llama.cpp's OpenAI-compatible servers.

| Fields | Effect |
|---|---|
| `n` (`n_cmpl`) | 1 to 128 choices; with a `seed` s, choice i takes s + i. |
| `stream`, `stream_options`, `max_tokens`, `min_tokens`, `stop`, `stop_token_ids`, `repetition_detection` | As vLLM. |
| `logprobs`, `top_logprobs`, `prompt_logprobs`, `logit_bias`, `allowed_token_ids`, `bad_words` | As vLLM. |
| `typical_p`, `top_n_sigma`, `xtc_*`, `dynatemp_*`, `dry_*`, `mirostat*`, `samplers`, `repeat_last_n` | llama.cpp's sampler chain. |
| `thinking_token_budget`, `reasoning_budget_tokens`, `cache_salt`, `cache_prompt` | Thinking budget; prefix cache. |
| `priority` (vLLM), `service_tier` (OpenAI) | Waiting requests start by tier (`priority`, `auto`, `flex`), then `priority` (lower first). |
| `add_generation_prompt`, `continue_final_message`, `echo` | As vLLM, for every model. A continued assistant message that ends in its reasoning (Qwen4: reasoning and no content; Mistral 5 Nano: an open `thinking` part) continues the reasoning. |

Format fields: the engine enforces the format while it samples.

- `response_format` (`json_object`, `json_schema`, `structural_tag`); llama.cpp's `json_schema` and `grammar` (GBNF or
  Lark); vLLM's `structured_outputs` (`json`, `json_object`, `regex`, `choice`, `grammar`, `structural_tag`). Chat
  and completion requests. A GBNF literal with the text of a control token (for example `<tool_call>`) also takes
  that token, as in llama.cpp.
- `structural_tag`: `structures` (each with `begin`, `schema`, `end`) and `triggers`. The text is free; at a trigger,
  a structure starts with its `begin`, then a JSON value of its `schema`, then its `end`. Also XGrammar's form with
  `format` (every format type of XGrammar's structural tags, as vLLM's xgrammar backend). Free text ends at the first
  string that follows it unless that string ends the output, and takes no control tokens other than those that the
  format names. HTTP 400: free text before a JSON value, a regular expression, a grammar or a repetition; free
  tokens before a string; a string `format` in the XML styles.
- llama.cpp's lazy grammars (`grammar_lazy`, `grammar_triggers`, `preserved_tokens`): the grammar starts at the first
  trigger. In chat replies the triggers count in the content, not in the reasoning; a lazy grammar with the tool calls
  of `auto` gets HTTP 400.
- More than one format field: `response_format` replaces the format of its kind in `structured_outputs` (as vLLM)
  and the schema of `json_schema` (as llama.cpp). Fields that give different formats get HTTP 400.
- `tool_choice` (`none`, `auto`, `required`, a named function) and `parallel_tool_calls: false`: the calls match the
  tool's `parameters` schema.

Limits:

- HTTP 400: beam search, `best_of`, `suffix`, prompt embeddings, `chat_template`, schema keywords that the
  grammar cannot apply.
- JSON strings take no `\/` escape (write `/`). Outside `structural_tag` formats, `\u` escapes are only for
  control characters (write the character).
- Qwen and MiniCPM5 XML tool calls enforce only `enum` and `const` on string arguments.
- A finished reply that does not match its format gets HTTP 500 (a stream: an error event). Replies cut by
  `max_tokens`, `stop` or `repetition_detection` come back as they are.
- Requests with llama.cpp's samplers, `repeat_last_n`, `allowed_token_ids`, `bad_words` or `logprob_token_ids`
  sample on the host in every step, which is slower.
- Mistral 5 Nano: the last message is a user or tool message, or an assistant message that the request continues.

## Images

| Model | Image tokens | Largest image |
|---|---|---|
| Qwen | the checkpoint's `preprocessor_config.json` | the checkpoint's limit |
| Mistral 5 Nano | one per 28 x 28 pixels, plus one per row | 1540 pixels on the longer side |
| Inkling 2 Mini | one per 40 x 40 pixels | 4096 pixels on the longer side |

- Up to 64 MiB per file. The engine makes larger images smaller and keeps the aspect ratio.
- Transparent pixels become white (Inkling 2 Mini: a grey checkerboard). The EXIF orientation applies.
- Only Qwen models read videos.
- A GGUF model needs its vision projector file (a GGUF file with `mmproj` in its name) in the model folder.

## Loop adapters

A loop adapter runs the middle layers more than once per token. Each pass makes tokens slower and the KV cache
smaller.

| Adapter | Model | Passes (default) |
|---|---|---|
| `sliderforthewin/Looped-Qwen3.8-27B` | Qwen3.8-27B | 1 to 4 (3) |
| `sliderforthewin/Looped-Qwen3.8-Flash-Next` | Qwen3.8 Flash-Next (not the Coder) | 1 to 9 (2) |
| `sliderforthewin/Looped-Qwen4-35B-A3B` | Qwen4-35B-A3B | 1 to 3 (3) |
| `yhfgyyf/loop-Qwen4-35B-A3B-FP8` (LoopUS) | Qwen4-35B-A3B | 1 to 4 (3) |

```bash
~/seventy-env/bin/seventy engine --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --loop-adapter sliderforthewin/Looped-Qwen3.8-27B --gpus 0,1,2,3
```

- `--loop-passes N` sets the passes (1: the model as it is).
- The adapters work with the NVFP4 and GGUF checkpoints of their model.
- In the panel: download the adapter on **Models**, then set **Loop passes** in **Advanced**. The panel does not offer
  the Qwen4 adapters.

## LoRA adapters

The engine loads LoRA adapters at start and while it runs. Each request picks its own adapters, and requests with
other adapters or none run in the same steps.

```bash
~/seventy-env/bin/seventy engine --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 --gpus 0 \
  --lora-modules tenon=yanauto/Qwen3.8-27B-Tenon
```

- Each item of `--lora-modules` is `NAME=PATH`, `PATH`, or vLLM's JSON form `{"name": "tenon", "path": "PATH"}`.
  PATH is a PEFT folder (`adapter_config.json` and `adapter_model.safetensors`), a GGUF LoRA file, or a model ID
  (the engine downloads only the two PEFT files). A repository of GGUF LoRA files (`-LoRA.gguf` names): the model ID
  takes its one GGUF LoRA file, `OWNER/NAME:FILE` takes FILE (the engine downloads only that file). Without `NAME=`
  the name is the folder, file or repository name.
- An adapter applies in full: terms on every projection, the MoE routers and shared-expert gates, the routed
  experts, the token embedding, the output head and the vision tower (the images of its requests), of ranks up to
  2048; whole copies of modules (`modules_to_save`: projections, routers, routed experts, the embedding, the head and
  the norms; the embedding copies of `save_embedding_layers`); trainable tokens (`trainable_token_indices`); the bias
  of lora_B (`lora_bias`) and trained biases (`bias`). An activated LoRA (`alora_invocation_tokens`) takes a request's
  tokens from the start of the last invocation sequence in its prompt on (none without it).
- vLLM's form: a request with `"model": "tenon"` applies the adapter. The reply's `model` names it. Another `model`
  value runs the base model.
- llama.cpp's form: `"lora": [{"id": 0, "scale": 0.5}, {"name": "tenon", "scale": 1.0}]` applies up to 8 adapters
  with their scales. A missing `scale` is 0. `"lora": []` runs the base model.
- `GET /v1/models` lists the adapters (`parent`: the served model, `root`: the path). `GET /lora-adapters` lists
  their ids, names and paths.
- `--lora-memory GIB` keeps GIB of GPU memory for the adapters on each GPU (default: room for every adapter). The
  KV cache gets the rest. The adapters that do not fit wait in host memory and move to the GPU when a request uses
  them. A request whose adapters do not fit together gets HTTP 400. In the panel: **Adapter memory** in
  **Advanced** (**Set by hand**, then the size in MiB).
- Load and unload adapters while the engine runs with vLLM's API:

  ```bash
  curl --fail-with-body -sS http://127.0.0.1:8000/v1/load_lora_adapter -H "Content-Type: application/json" \
    -d '{"lora_name": "tenon", "lora_path": "yanauto/Qwen3.8-27B-Tenon"}'
  curl --fail-with-body -sS http://127.0.0.1:8000/v1/unload_lora_adapter -H "Content-Type: application/json" \
    -d '{"lora_name": "tenon"}'
  ```

  `lora_path` takes the same forms as `--lora-modules`; `"load_inplace": true` replaces a loaded adapter of that
  name. A loaded adapter gets the next id of the `lora` field. A load that does not fit the adapter memory, or that
  the start would refuse, gets HTTP 400 with the reason, and the engine stays as it was. The LoRA work of adapters
  loaded this way runs in row ranges that fit the GPU memory that the engine keeps for it, so whole copies
  (`modules_to_save`, embeddings, the output head) take more launches in long steps: on one V100, a whole copy of a
  Qwen3.8-27B `q_proj` took 19.6 ms for a 2,048-token prompt step (9.7 ms on all rows at once) and 1.0 ms for a
  64-row decode step (0.71 ms); LoRA terms keep their time (within 2 %). An unload waits for the
  requests that use the adapter; new requests that name it get HTTP 400 at once. After the unload, a `model` field
  with its name runs the base model, as any name that is not an adapter does; the `lora` field gets HTTP 400.
  Room for loads: the adapter memory less the adapters in it, so start with `--lora-memory GIB` (also without
  `--lora-modules`) to load adapters later. A load or unload that changes which layers take adapters captures the
  adapter CUDA graphs again; the steps wait for it. In the panel: on **Models**, **Load into the engine** and
  **Unload from the engine** on the adapter's row while an engine runs; **Adapter memory** keeps the room (without
  adapters at start: **Set by hand**).
- In the panel: on **Models**, **Check** the adapter's repository (`ORG/ADAPTER`) and click **Download** (only the
  two PEFT files; in a repository of GGUF LoRA files, each file has its own **Download**, which gets only that
  file), then choose the adapter in **LoRA adapters** in **Advanced**. **Models** lists each adapter with the models
  that it fits: PEFT folders and GGUF LoRA files in the Hugging Face cache and in added folders. A GGUF LoRA file has
  the name of its file.
- MiniCPM5 and Llama models keep the KV cache in FP16 while adapters are loaded: with INT8 the adapted replies of
  MiniCPM5-15B-A2.5B and MiniCPM5-1B move further from full-precision results than the adapter checks allow. FP16
  holds about half the tokens of INT8 in the same memory. `--kv-cache-dtype int8` with adapters stops the start with
  the reason. In the panel, **KV cache format** shows FP16 while adapters are chosen. `GET /info` gives the format
  (`kv_dtype`).

Limits:

- Tested with Qwen3.8-27B, Qwen4-35B-A3B NVFP4, Inkling 2 Mini NVFP4, the Mistral 5 Nano checkpoint,
  MiniCPM5-15B-A2.5B Q4_K_M, MiniCPM5-2B Q8_0 and MiniCPM5-1B Q8_0.
- HTTP 400: an unknown adapter id or name, an adapter in both `model` and `lora`, more than 8 adapters, and
  `POST /lora-adapters` (seventy has no global scales).
- With `--lora-memory`, every adapter keeps a copy in host memory, and the size must hold the largest adapter. A
  move between host and GPU memory delays the steps of that moment.
- With `--expert-compute cpu`, the CPU also computes the adapter terms and whole copies of the routed experts that
  it computes. An adapter with terms or copies on the routed experts then takes host memory for them too (FP16, about
  its GPU size of those layers). The start check and the panel's host memory count it.
- A copy keeps only the rows that differ from the base checkpoint's FP16, BF16 or FP32 weights; on quantized base
  weights every row counts, and the copy takes its full size in GPU memory (FP16; FP32 for a router).
- Whole copies of routed experts take the GPU memory of those experts in FP16 (the copy less the model's weight).
- The start refuses, with the reason: DoRA, LoRA variants with other math (BD-LoRA, QALoRA, KaSA, Arrow) and
  other PEFT types than LoRA, initializations that change the base weights (PiSSA, OLoRA, CorDA, LoftQ), adapters
  that add copies of layers (`layer_replication`), adapters for Conv1D layers (`fan_in_fan_out`; these models have
  none), pickle files (`adapter_model.bin`), and an adapter for another model (also a copy of the embedding or the
  output head with another vocabulary size).

## GGUF checkpoints

Architectures: `qwen35` (Qwen3.8-27B, dense Qwen3.5), `qwen4exp` (Flash-Next, Qwen4-35B-A3B), `nemochonk` and
`mistral5` (Mistral 5 Nano), `inkling2_loop` and its early form `inkling2` (Inkling 2 Mini), `minicpm5_moe`
(MiniCPM5-15B-A2.5B), `llama` (dense, heads of 128: MiniCPM5-2B, MiniCPM5-1B).

Block formats: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4, NVFP4, F32, F16, BF16; F8_E4M3 only for the Flash-Next n-gram table.

- `--model OWNER/NAME:VARIANT` (or the panel's **Download**) makes the model folder in `~/.local/state/seventy/models`:
  the variant's files, the base model's configuration and tokenizer, and the vision projector file.
- The variant: a name of the panel's **Check** list, the end of the file name (`UD-Q4_K_M`), a subfolder or a file.
  A repository with one model needs no variant.
- A repository with a safetensors model (`config.json` at its top) and GGUF files: `--model OWNER/NAME` (or
  **Download** of the model) gets the safetensors model without the GGUF files; a variant gets that GGUF build.
- `--draft-model mtp` uses the MTP layer in the model file, else an `mtp-*.gguf` file (downloaded when missing).
- A repository that keeps the n-gram table apart as the last file of every build (`ngram/*.gguf`): the folder links
  the largest table (the exact one) as that file (`NAME-00002-of-00002.gguf`). In the panel, pills on each variant of
  **Check** select a smaller table, with the disk and host memory that it saves.
- The command is safe to run again: files in the Hugging Face cache are not downloaded again.

## Checkpoint formats

- NVFP4 (compressed-tensors, ModelOpt), FP8 (ModelOpt, block-scaled FP8), MXFP8, BF16, FP16, Mistral's format, GGUF.
- compressed-tensors `mixed-precision`: NVFP4 groups beside FP8 groups with one scale per channel (kept in FP8).
- Refused: integer weights (GPTQ, AWQ, AutoRound, compressed-tensors INT `pack-quantized`) and drafters with
  quantized weights. Use the GGUF build of the same model.

## Download models in advance

```bash
~/seventy-env/bin/hf download QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4
```

Check a model folder, or update a downloaded model (only the changed files; safe to run again):

```bash
~/seventy-env/bin/seventy check-model /path/to/checkpoint
~/seventy-env/bin/seventy update-model Qwen/Qwen4-35B-A3B --fetch
```

## Use a Hugging Face mirror

Set `HF_ENDPOINT` before you start a download, the panel or the engine:

```bash
read -r -p 'Hugging Face mirror URL: ' HF_ENDPOINT
export HF_ENDPOINT
```

In the panel: Settings, Download source, Custom mirror.

## Allow API access from another computer

```bash
read -r -s -p 'API key: ' SEVENTY_API_KEY
printf '\n'
if [ -z "$SEVENTY_API_KEY" ]; then
  printf 'Error: the API key cannot be empty. Engine not started.\n' >&2
else
  export SEVENTY_API_KEY
  ~/seventy-env/bin/seventy engine --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 --gpus 0,1 --host 0.0.0.0
fi
```

Clients use port 8000, the `/v1` path and the key as `Authorization: Bearer`.

## Run the panel as a service

1. Start the engine once from the panel, so that the panel has settings to restore. Stop the panel (**Ctrl+C**).
2. Create the service:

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

   For a browser on another computer, write `ExecStart=%h/seventy-env/bin/seventy panel --host 0.0.0.0`.

3. Start it now and at boot:

   ```bash
   systemctl --user daemon-reload &&
   systemctl --user enable --now seventy.service &&
   sudo loginctl enable-linger "$USER"
   ```

Logs: `journalctl --user -u seventy.service -f`.
