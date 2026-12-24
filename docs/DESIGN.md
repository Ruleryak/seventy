# seventy design

seventy is an inference engine for one GPU generation, NVIDIA V100 (sm_70), and several model families: Qwen
(Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen4-35B-A3B, Qwen3.8 Flash-Next and dense Qwen3.5 models), Mistral 5 Nano, Inkling 2
Mini, and MiniCPM5 with the dense Llama models of its family. This document is the reference for the code layout,
the model families, the numerics and the memory model.

## Scope

| Area | What seventy does |
|---|---|
| Architecture | Qwen: `Qwen3_5ForConditionalGeneration` (`model_type: qwen3_5`): Qwen3.8-27B and dense Qwen3.5 models. Gated DeltaNet layers plus gated full-attention layers, and the vision tower. Also the mixture-of-experts architectures `Qwen3_5MoeForConditionalGeneration` (Qwen3.6-35B-A3B), `Qwen4ExpForConditionalGeneration` (Qwen3.8 Flash-Next) and `Qwen4MoeForConditionalGeneration` (Qwen4-35B-A3B, the same architecture), see [MOE.md](MOE.md). Mistral 5 Nano: `NemoChonkForCausalLM` (text and images), see [Mistral 5 Nano](#mistral-5-nano). Inkling 2: `Inkling2LoopForConditionalGeneration` (text and images), see [Inkling 2 models](#inkling-2-models). MiniCPM5: `MiniCPM5MoEForCausalLM` and `LlamaForCausalLM` with heads of 128 (text), see [MiniCPM5 and dense Llama models](#minicpm5-and-dense-llama-models). |
| Weights | NVFP4 (`compressed-tensors` `nvfp4-pack-quantized` and ModelOpt, used weight-only), FP8 and MXFP8 (ModelOpt), Mistral's format (MXFP4 experts; BF16 projections with FP8 block scales, kept in FP16, or in FP8 with `--nano-fp8`), BF16 and FP16 (computed in FP16), and GGUF files in 22 block formats. |
| Speculative decoding | DFlash2 drafters (`DFlash2DraftModel`), DSpark drafters (MiniCPM5's, and Inkling 2's `mtp.safetensors`), or the MTP layer of the model (`--draft-model mtp`). |
| GPUs | V100 16 GB and 32 GB; 1, 2, 3 or 4 GPUs in tensor parallel (8 GPUs are not tested); any set of GPU ids; NVLink or PCIe. Without peer-to-peer access between all GPUs, every all-reduce uses NCCL. The engine also checks at start, before any NCCL transfer, that peer buffers open and peer writes arrive: if they do not on a host that reports peer access, every all-reduce uses NCCL without peer-to-peer transfers (also with `SEVENTY_CUSTOM_ALLREDUCE=0`). The waits of the peer-to-peer all-reduce end after 30 s: the engine then stops with an error instead of a hang. A GPU process that fails writes its reason into a page of host memory that every GPU process maps; each process then aborts its NCCL transfers at once, and the engine stops with that reason. |
| API | OpenAI-compatible HTTP: chat completions (streaming, tools, thinking on or off, reasoning effort, images and videos), completions with logprobs and prompt logprobs, tokenize, models, Prometheus metrics. |
| Control panel | Start page in two modes (Guided and Advanced) with the memory plan, Models page (recommended builds, installed models with removal, Hub check and search, folder import, downloads), live dashboard with history and totals, engine log, crash reports, automatic restart, API key. |

Each model family is one module in `seventy/families/` ([Model families](#model-families)). The engine core does not
assume one architecture.

## Stack

- Python 3.12 and PyTorch 2.10 built for CUDA 12.9 (`https://download.pytorch.org/whl/cu129`). CUDA 12.9 is
  the last toolkit that compiles for sm_70, and driver branch 580 is the last driver branch for Volta.
- Our kernels are CUDA C++ in `csrc/`. They build into one shared library, `libseventy_kernels.so`, with a C ABI.
  Python loads it with `ctypes` and passes device pointers and the current stream. The library does not link
  against PyTorch or Python, so one wheel (`py3-none-manylinux_2_28_x86_64`) works with any Python 3.12 build of
  the pinned PyTorch. It links the shared CUDA runtime (`libcudart.so.12`) that PyTorch installs, and needs
  glibc 2.28 or later, the same as PyTorch.
- The CPU expert kernels (`csrc/cpu/`, C++ with POSIX threads, no CUDA) build into `libseventy_cpu.so` (AVX-512)
  and `libseventy_cpu_avx2.so` (AVX2, FMA, F16C, BMI2), beside `libseventy_kernels.so`; `seventy/ops/cpu_experts.py`
  loads the one that the CPU's flags in `/proc/cpuinfo` allow. Like it, they need glibc 2.28 or later (threads pin with
  `sched_setaffinity`). The last install step of the wheel build, `cmake/glibc_check.cmake`, checks the glibc
  symbols of every shipped library against the wheel tag.
- The wheel pins PyTorch (`torch==2.10.0+cu129`) and each other dependency to the version that the release was
  tested with.
- No Triton, no TileLang, no `torch.compile`. Decode and verify steps run as CUDA graphs. This removes compile
  caches and the minutes they add to a cold start.
- A speculative step has a CUDA graph for each batch size up to 64 rows: 64 / block sequences (8 for a block of 8, 16
  for MTP with 3 drafts), at most `--max-num-seqs`. Each sequence verifies the whole drafter block until the step has 32
  rows. With more sequences, each sequence verifies fewer drafts (32 rows divided by the sequences, at least 4 rows),
  because the verify GEMMs cost about as much as the rows they compute and late drafts are seldom accepted. Each bucket
  also has a plain step (one row per sequence, no drafts) and a one-row step that drafts again. Before each step,
  `SpecGraphs.choose()` takes the option with the most measured tokens per second, with a 5 % margin before it changes
  (`seventy/engine/spec_graphs.py`). `SEVENTY_SPEC_PLAIN=0` turns plain steps off. Batches larger than the speculative
  buckets replay a plain graph of the next decode bucket (`plain_buckets`), up to `--max-num-seqs`. For sampled rows,
  the graph makes the drafter's Gumbel noise from uniform draws (`u_gumbel`); the host draws only the uniforms, so a
  speculative step does little CPU work. Requests that the graphs do not take (`logit_bias`, `min_tokens` not
  reached, more than 32 stop tokens; `logprobs` with `SEVENTY_SPEC_FULL_VOCAB=0`) and `--no-cuda-graphs` verify
  outside the graphs (`seventy:spec_host_steps_total` counts these steps by reason).
- PyTorch provides tensors, the caching allocator, cuBLAS (dense FP16 GEMMs), NCCL (`torch.distributed`), and
  CUDA graphs.

## Code layout

| Path | Contents |
|---|---|
| `csrc/` | CUDA kernels and the C ABI (`seventy.h`). |
| `csrc/cpu/` | The CPU expert kernels (`cpu_experts.cpp`, the GGUF block decoders in `cpu_quants.h`). |
| `seventy/config.py` | Model configuration: parse, check, derive sizes. |
| `seventy/families/` | Model families: one module per family declares how it recognizes and parses a checkpoint, its text model, its cache layout (the KV caches and states of each layer, which the engine cache and the memory model use), its MTP drafter, its chat encoding and parsers, its panel details and its GGUF architectures. |
| `seventy/checkpoint.py` | safetensors index, tensor lookup, slices for tensor parallel. |
| `seventy/split.py` | How tensor parallel divides heads, the MLP and the vocabulary over the GPUs, also when they do not divide evenly. |
| `seventy/nvfp4.py` | The NVFP4 format: unpack, dequantize, and the layout our GEMM kernels read. |
| `seventy/mxfp4.py` | The MXFP4 format of Mistral 5 Nano's routed experts (checkpoint and GGUF). |
| `seventy/gguf.py` | GGUF files: the header, the tensors as memory-mapped blocks, dequantization. The families whose GGUF names or layouts differ have their own readers: `gguf_nemochonk.py`, `gguf_inkling2.py`, `gguf_minicpm5.py`. |
| `seventy/mapped.py` | Parallel reads of the memory-mapped GGUF files: slices of 8 MiB or more come in 4 MiB preads, 8 at once (page faults keep one 128 KiB request in flight on NFS), into the copy that the loader makes or the pinned upload buffers. |
| `seventy/ops/` | One Python function per operation, with a kernel path. Most have a PyTorch reference in `reference.py`; the others are checked against PyTorch definitions in their tests. CPU tensors always use the reference. |
| `seventy/model/` | Model definitions: the text models (`qwen3_5.py`, `qwen4_exp.py`, `nemochonk.py`, `inkling2.py`, `minicpm5.py`), the mixture-of-experts MLPs (`moe.py`, `latent_moe.py`), the vision towers (`vision.py` for Qwen, `pixtral.py` for Mistral 5 Nano, `inkling_vision.py`), the DFlash2 and DSpark drafters (`dflash2.py`, `dspark.py`, `inkling2_dspark.py`), the MTP drafters (`mtp.py`, `mtp_exp.py`, `nemochonk_mtp.py`). |
| `seventy/multimodal.py` | The image and video rules of each family: fetch, decode, resize, token grid, prompt spans and positions. |
| `seventy/engine/` | Scheduler, KV and state cache, model runner, sampler, speculative decoding, workers. |
| `seventy/api/` | HTTP server, request fields (`fields.py`), chat encodings (the checkpoint's chat template, Qwen4's encoder, the Mistral encoding with its Tekken tokenizer, the Inkling 2 and MiniCPM5 templates), tool-call and reasoning parsers. |
| `seventy/hub.py` | Model names on the command line: a folder, a model ID (`snapshot_download`), or a GGUF variant `OWNER/NAME:VARIANT` (also `OWNER/NAME/SUBFOLDER`, `OWNER/NAME/FILE.gguf`). A GGUF variant becomes the same folder of links in `<home>/models` that the panel's Download makes (`panel.models.check_gguf_remote` without header reads, `gguf_fetch`, `gguf_link`, `.seventy-source`). With `--draft-model mtp`, the MTP file is added after the download when the model file has no nextn layer. Without the Hub, the folder made before is used. |
| `seventy/panel/` | Control panel server and web UI ([Control panel](#control-panel)). |
| `tests/` | Unit tests (CPU), kernel tests (GPU, small memory), model tests (slow). |
| `bench/` | Speed sweeps and charts, kernel benchmarks, a logprob comparison against a server. |

## Model families

Each model family is one module in `seventy/families/` with one `Family` subclass and a module-level `FAMILY`
instance; `FAMILY_MODULES` in `seventy/families/__init__.py` lists the modules, and the registry imports them at the
first lookup (no PyTorch at module level: the panel and the memory model import the registry without it). The engine,
the memory model, the API process, the panel and the GGUF reader ask the family instead of assuming Qwen.

| Family | Architectures | GGUF architectures | Text model | Section |
|---|---|---|---|---|
| `qwen` | `Qwen3_5ForConditionalGeneration`, `Qwen3_5MoeForConditionalGeneration`, `Qwen4ExpForConditionalGeneration`, `Qwen4MoeForConditionalGeneration` | `qwen35`, `qwen35moe`, `qwen4exp` | `model/qwen3_5.py`, `model/qwen4_exp.py` | [Mixture-of-experts models](#mixture-of-experts-models) |
| `nemochonk` | `NemoChonkForCausalLM` (Mistral's `params.json`) | `nemochonk` | `model/nemochonk.py` | [Mistral 5 Nano](#mistral-5-nano) |
| `inkling2` | `Inkling2LoopForConditionalGeneration` | `inkling2_loop` | `model/inkling2.py` | [Inkling 2 models](#inkling-2-models) |
| `minicpm5` | `MiniCPM5MoEForCausalLM` | `minicpm5_moe` | `model/minicpm5.py` | [MiniCPM5 and dense Llama models](#minicpm5-and-dense-llama-models) |
| `llama` | `LlamaForCausalLM` with heads of 128 | `llama` | `model/minicpm5.py` | [MiniCPM5 and dense Llama models](#minicpm5-and-dense-llama-models) |

| Member | Purpose |
|---|---|
| `name`, `architectures`, `model_types` | `TextConfig.family` holds the name; `recognizes(raw)` is true when `architectures[0]` or `model_type` (top level or `text_config`) matches. |
| `folder_config(path)` | The raw configuration of a folder without `config.json` (Mistral's `params.json`). |
| `parse(raw, path, generation, yarn_factor)` | `config.ModelConfig`: the shared `TextConfig` fields, and the rest in the family's own frozen `family_config`. Raises `UnsupportedModel` with every problem. |
| `kernel_problems(cfg)`, `split_counts(cfg)` | Why the kernels cannot run a model; the head counts that tensor parallel splits. |
| `text_model(cfg)` | The text model class, with the interface of `Qwen35TextModel` (`forward`, `commit`, `logits`, `head_top`, `embed_tokens`, `vocab_span`, `layers`, `penalty_ctx`). |
| `cache_layout(...)`, `bind_cache(cache)` | The cache of each layer (below) and optional aliases on the engine cache. |
| `names_have_mtp`, `mtp_drafter`, `mtp_tokens` | The MTP layer for `--draft-model mtp`. |
| `chat(model_path, cfg)` | The API process's `ChatSetup`: tokenizer, prompt renderer, reply parser (reasoning, content, tool calls), thinking-budget closing tokens, and `images` for a model whose image tokens depend on the image size (Mistral 5 Nano). |
| `vision_prefixes`, `vision_tower(cfg, ckpt, device, par)`, `vision_probes(cfg, model_path, max_image_pixels)`, `largest_image(cfg, max_image_pixels)`, `vision_peak_bytes(cfg, max_image_pixels, tp)` | The names of the vision tower's tensors (memory model, `--no-vision`); the tower on one rank; the images that measure the tower's peak memory at start; the largest image and the tower's peak on it before a first start (`memory.activation_estimate`). |
| `expert_offload`, `cpu_experts`, `own_drafter_whole`, `kv_dtypes`, `max_gpus` | Whether the routed experts can stay in host memory (`memory.can_offload` also checks their format); whether decoding steps can compute them on the CPU (`--expert-compute cpu`, `memory.can_cpu_experts`); whether every GPU holds the whole own drafter; the KV formats of the attention kernels; the most GPUs of the model code. |
| `panel_details(cfg)`, `tokenizer_file(path)` | The panel's model details and tokenizer check. |
| `gguf_architectures`, `gguf_checkpoint(path)` | The GGUF `general.architecture` values of the family and their reader (`seventy/gguf.py`, or a subclass with its own name map, as `seventy/gguf_minicpm5.py`). |

The cache layout (`families.CacheLayout`) lists for each cache index (a layer, an MTP layer past `num_layers`, or a
pass of a looped layer, `LoopSpec.visit_index`) its KV caches (`KVSpec`: name, heads on the rank, head size, keys
only, dtype, sliding window, pooling, token split, shared owner) and per-sequence states (`StateSpec`: name, shape,
dtype, and what a verify step must do: `recurrent`, `window` or `positional`). Caches of one name stack over the
layers into one tensor. A windowed cache (`window > 0`) is a ring of `window + 64` rows per state slot; it counts in
the per-slot bytes and moves with the slot, not in the KV blocks. The engine cache (`seventy/engine/cache.py`)
allocates, copies and spills every group from the layout, and the memory model (`seventy/memory.py`) sizes blocks and
slots from the same layout.

| Family | Cache of each cache index |
|---|---|
| `qwen` | Gated DeltaNet layers: the states `conv` (`window`) and `ssm` (FP32, `recurrent`). Attention layers: `attn`; Qwen4-Exp models add the indexer keys `pooled` (and `idx` on the CPU only), the states `idx_ring` and `ple_conv`, the per-token `positions` and the per-slot `ple_tokens`. |
| `nemochonk` | `M` blocks: the states `gdp_conv` (`window`) and `gdp` (FP32, `recurrent`). `*` blocks and the MTP layer: `mqa` (the one KV head of 256) and the indexer keys `index` (keys only; on a GPU E4M3 bytes with one FP32 scale per token in `index_scale`). |
| `inkling2` | Every layer visit (cache index: the layer in the first pass, `p * 1000 + layer` in pass p of the loop core): `local` (window 1,024) or `global` KV, and the states `conv_k`, `conv_v`, `conv_attn` and `conv_mlp` (`window`). |
| `minicpm5`, `llama` | `attn` on each layer. |

## Processes

```
panel (no GPU)  ──starts, watches──>  engine: one process per GPU (rank 0 schedules)
                                          ^
API server process ──requests/tokens──────┘
```

- The panel never touches a GPU. It starts the engine, reads its metrics, writes crash reports, and restarts it
  with the last good settings.
- The engine runs one process per GPU. Rank 0 owns the scheduler and sends each step's plan to the other ranks.
  All ranks run the same model step on their weight shards.
- Counts that divide evenly over the GPUs split evenly. On 3 GPUs (`seventy/split.py`), the MLP and the vocabulary
  split into parts of whole 64-column units, and grouped heads split by query head: each GPU keeps the KV heads
  that its query heads use and computes all query heads of those KV heads, but adds only its own query heads to the
  output. For the 27B model, each of the 3 GPUs keeps 2 of the 4 KV heads, and the two middle KV heads are on two
  GPUs. Gated DeltaNet value and key heads split in the same way (each GPU keeps 6 of the 16 key heads and computes
  18 of the 48 value heads). The kernels see the usual uniform groups. Uneven splits are allowed on up to 4 GPUs;
  on 8 GPUs every count must divide evenly.
- The API server is a separate process, so tokenizing, detokenizing and parsing never delay a GPU step.
- Slower paths (`seventy/fallbacks.py`): a path that keeps the output but costs speed or memory, because a shape, a
  type or the host does not fit the fast path, is reported once with its reason and the modules it applies to: NCCL
  without peer-to-peer transfers after a failed peer check, weight copies from pageable memory, PyTorch operations
  instead of a kernel (DSA indexer shape, SwiGLU width, whole-vocabulary sampling, drafter walks), MXFP8 weights in
  FP16, GGUF rows that the exact kernel does not take. The load, the profile run and the graph captures reach these
  paths, and the engine collects the reasons of every rank before it is ready: `/info` gives them as `fallbacks`, and
  the panel's dashboard shows them.

## Control panel

`seventy panel` (default 127.0.0.1:8270) loads PyTorch only to check an expert profile file, so it runs while the
engine is stopped.

- Home folder: `--home`, else `$SEVENTY_HOME`, else `$XDG_STATE_HOME/seventy`, else `~/.local/state/seventy`; mode 700.
  It holds the settings, one run folder per start (`runs/<time>/`, with the settings and the engine log), error reports,
  the measured memory profiles and the dashboard history (`history.sqlite`, 10-second averages, 30 days).
- Web UI (`seventy/panel/webui/`): one stylesheet of the design system (`system.css`), the panel's own rules
  (`app.css`), and three scripts: `app.js` (requests, controls, help popouts, the header and the router, Dashboard,
  Log, Error reports, Settings), `models.js` (Models) and `start.js` (Start). Pages have addresses: `#start/guided`,
  `#start/advanced`, `#models/recommended/<tab>`, `#models/installed`, `#models/find`, `#dashboard`, `#log`,
  `#reports/<name>`, `#settings`. Without one, the panel opens Start, or the Dashboard while an engine runs. Each
  section collapses; the browser keeps the choice. Settings also shows This machine (GPUs, driver, CPU, RAM, disk,
  NVLink).
- Start page, Guided: five choices (model, GPU count, what it is for, speed or exactness, thinking) written as one
  sentence with a fixed frame (`start.js`). `POST /api/guided` (`seventy/panel/guided.py`) gives the settings of each
  choice with its plan. A GPU count that holds the model only with experts in host memory gets the share of the
  Models page's row (`planner.offload_share`). One person chatting: 2 streams. Agents: the most of 8, 4 or 2 streams that leaves each one
  32,768 tokens. Many short jobs: the most of 32, 16, 8 or 4 streams with 8,192 tokens each, a 32,768-token context
  and an 8,192-token reply limit. Long documents: 16,384 prompt tokens per step. Exactness: the FP16 KV cache (when
  the family takes it); a balance: the INT8 KV cache; speed: also `--dense-q8` (`--gguf-int8` for GGUF). Thinking:
  quick (off, or the lowest effort above none), normal (the model's default with a 16,384-token thinking budget) or
  deep (the highest effort, no budget). The context shrinks to what the KV cache holds when one full request does not
  fit. A choice that the plan or the model's checks refuse shows why.
- Start page, Advanced: the Guided profile in one line and the overrides as chips; every engine option in seven
  sections (Model and drafter, GPUs and memory, Conversations, Thinking, Sampling, Images and video, Access; the last
  four closed at first). A setting that Guided sets has a link back to Guided; a value that differs from Guided is an
  override, with its Remove. The start keeps the Guided state (`guided` in the saved settings, without the API key).
  A field that does not apply stays in its place, disabled, with the reason.
- What you get: the room of each conversation at 1, 2, 4, 8, 16 and 32 streams (the plan of each count, `ladder` in
  `POST /api/plan`), the chosen count marked, the memory of one GPU, and Start (disabled while the plan has an error).
  With no model, Start says so, links to Models and offers the catalog's first model (`first` in `RECOMMENDED`).
- Plan: the planner predicts the KV cache size with the engine's own memory model (`seventy/memory.py`); after
  a start it uses what the engine measured with the same model, drafter, GPU count, GPU memory size and KV format.
  Before a first start, a probe (`seventy/probe.py`, about 15 to 60 seconds on one GPU, while no engine runs)
  builds the first layers up to one of each kind, the embeddings, the output head, the vision tower and the MTP
  layer with the engine's loader, as GPU 0 of the selected count, and measures them; the planner scales the result
  to all layers and to the share of experts in host memory (`memory.probe_weights`).
  The probe runs only on a selected GPU that no other process uses. A family's layer kinds (`Family.layer_kind`)
  separate layers of different sizes: MiniCPM5's dense first layer and its MoE layers, Inkling's layers with MXFP8
  experts (FP16 on the GPU). The family adds its own prompt-step memory (`Family.activation_bytes`) and the context
  of an MTP drafter in a file of its own (`Family.mtp_ring_bytes`) to the plan.
  On GPUs with different memory sizes, every GPU gets the KV cache of the smallest GPU (a warning, not an error).
  The engine prints `seventy-stage:` lines; the panel shows them.
  With `--dense-q8`, the probe measures the weights in a run of its own (a measured start's numbers stay apart), so the
  plan shows the smaller weights and the larger KV cache. The switch CPU computes the host experts
  (`expert_compute`, `--expert-compute cpu`) follows Experts in host memory and is always shown. It is enabled only
  when the model check gives `cpu_experts` (`memory.can_cpu_experts`: a GGUF build, NVFP4 or MXFP4 checkpoint of a
  model with `Family.cpu_experts_model`), the inventory gives `cpu_experts` (the CPU has `memory.CPU_EXPERT_FLAGS`)
  and a share of the experts is in host memory, with any number of GPUs; else it is disabled with the reason and the
  page sends `gpu`. The plan refuses the other cases (`planner.cpu_experts_problems`), counts no host copies for GPU
  slots (but all experts of the layers with a GPU expert pool, `CpuExpertLayers.pool`) and keeps a measured profile
  of its own. The
  plan also gives `cache_entries`, the prefix-cache entries that the engine will use (`memory.prefix_entries`), and
  warns when none fit.
- Model scan: the scan reads every folder whose configuration a family reads (`config.json`, or Mistral's
  `params.json`). A target shows its family, experts, MTP drafter (an MTP layer, or Inkling's `mtp.safetensors`),
  context, the GPU counts that its code splits over (`memory.split_problems`, `Family.max_gpus`) and those whose
  memory holds it. A drafter (DFlash2 or DSpark, `memory.DRAFTERS`) lists the targets of the scan that it fits, by
  the engine's rule (`memory.drafter_problems`). The Start page picks the first drafter of the family's order
  (`models.DRAFTER_ORDER`: Nano its own MTP drafter, Inkling the DFlash2 drafter when it is on the machine and else
  its own DSpark drafter, MiniCPM5 its DSpark drafter), sets the reasoning
  effort for families that have levels (Nano from `tekken.json`, Inkling from its template) and thinking on or off
  for the others, and shows the sampling values of `generation_config.json` or of the model card
  (`Family.sampling_defaults`).
  A folder whose files cannot be read (for example a damaged safetensors header) is a model that seventy cannot
  serve, with the reason; the rest of the scan continues.
- Models page: three tabs with one table (model and build, size, one column per GPU count of the machine, action).
  Recommended and Installed add a host-memory column (`planner.host_fit`): what the GPU counts that run a build need
  in host memory (its n-gram tables, its experts in host memory, the smallest prefix cache in host memory,
  `memory.host_tier_minimum`), the least against the free host memory: fits up to half of it, tight above, no above
  the free memory less 4 GiB.
  - Recommended: `models.RECOMMENDED`, `RECOMMENDED_DRAFTERS` and `RECOMMENDED_ADAPTERS`, grouped by family tab
    (`models.CATALOG_TABS`) and model (`GET /api/catalog`). An installed build shows the plan of each GPU count
    (`POST /api/models/plans`: `planner.count_plans` with the default settings and the model's default drafter,
    `models.default_drafter`; states yes, tight, ram, split, no). A build that is not on the machine shows an estimate
    from facts that ship with the panel (`seventy/panel/catalog_facts.json`: the configuration of each base model and
    the bytes on the GPUs, the bytes of the routed experts, of the MTP drafter and of the n-gram tables, and the
    configuration and bytes of each recommended drafter; `models.catalog_rows`) and this machine's GPUs. The estimate
    counts the drafter that Start picks once the build and its recommended drafters are on the machine
    (`models.catalog_drafter`; the row names it). A build without facts offers Check.
  - Find and import: the Hub check, the check of a folder before Add (`POST /api/models/check-folder`:
    `models.check_folder`, states ok, problems, added, empty, missing, file, denied), and the Hub search
    (`GET /api/hub/search`: `models.hub_search`, through the download endpoint, with a hint of the family and format
    of each repository, `models.search_hint`). A download source that does not answer a search (an answer that is
    not JSON, or 400, 404, 405, 501) gives "this download source does not support search" and an offer to search the
    public Hub for metadata only.
  - Installed: Remove (`POST /api/models/remove-plan`, `POST /api/models/remove`, `seventy/panel/removal.py`). A
    Hugging Face cache repository goes whole through huggingface_hub (`scan_cache_dir().delete_revisions()`); a GGUF
    folder of the panel takes its own files and leaves files that other folders or models use; an added folder can
    leave the list, and a model folder that the page lists in it (one level) can be deleted. Never deleted: an added
    folder itself, a folder above one, a folder without a model, a link. Refused while the running engine, the saved
    start settings or a download uses the model or drafter. A GGUF folder that the panel made (`.seventy-source`)
    counts as installed in any added folder. The root, home and system folders cannot be added
    (`models.folder_refusal`).
  - Installed: Check for updates (`POST /api/models/check-updates`, `POST /api/models/update`,
    `seventy/panel/updates.py`; the command `seventy update-model`). The source of a cache snapshot is its
    repository and revision; the source of a panel GGUF folder is the cache blob of each link (the GGUF repository,
    the base model's configuration and tokenizer, an MTP or vision projector file of another repository). The hash
    of each file is the name of its blob (sha256 for Git LFS files, else the Git blob id): the check reads no model
    file. One `model_info(files_metadata=True)` per repository gives the newest revision and its hashes; a second
    call at the snapshot's revision tells whether the snapshot holds every file of it (then files that the new
    revision adds are fetched too; when the source does not give the old file list, the folder's files stand for
    it). The update downloads the changed and added files with `hf_hub_download` at the checked revision into the
    repository's staging folder (`models--OWNER--NAME/.seventy-update`) and checks the size and hash of each file.
    Only then: a snapshot's new folder is made in the staging folder (the other entries link to the blobs that the
    cache has, gone files keep their blobs, files that the new index names are fetched too) and one rename makes it
    `snapshots/REVISION`; `refs/main` moves; the old revision leaves through `delete_revisions` unless a model folder
    of the page links to a blob that it would delete. A GGUF folder points its changed links to the new blobs; an
    old blob that no listed folder links to and no listed snapshot uses goes with its snapshot entries. A failure
    removes the staging folder and changes nothing else. The page lists the newest snapshot that lacks no file
    (`models.cache_snapshot`); a folder that lacks files is "incomplete" and gets no update. The saved start settings,
    `last_good.json` and the last start's settings follow a model to its new snapshot folder
    (`app.move_saved_model`). The in-use guard (`seventy/inuse.py`: flock locks in the cache's `.locks` folder) is
    one for Start, Update, a queued update, `seventy update-model --fetch` and `seventy engine`: an engine holds a
    shared lock on the repositories of its model, drafter and loop adapter for its life; an update holds an
    exclusive one on the repositories that it changes from its start to its end. Update is also refused while a
    download of its repository runs. The update runs as a download (`Downloads.start_update`), so the page shows its
    progress.
- Hub requests: the panel makes no request to the Hub (or to the download endpoint) on its own. Page loads,
  Recommended, Installed, plans and Guided use local data only. Check, Search, Download, Check for updates and Update
  are the only Hub requests; at most 2 run at a time (`HUB_REQUESTS`).
- Stop: SIGINT to the API process; the API process stops the engine process, which stops the tensor-parallel
  workers (they ignore SIGINT, so all ranks tear down together). SIGKILL to the whole session after 60 s.
- Crash: an exit nobody asked for, a dead tensor-parallel worker (the engine ends itself), or 8 failed health
  checks. The panel kills what is left of the session, writes a report and, if allowed, starts the last good
  settings again (3 times in 10 minutes at most).
- Access: the panel answers only requests whose Host header is a name that no web site can point at it: an IP address, a
  name without a dot (`myhost`), a name of a local-network domain (`myhost.local`, `myhost.lan`, `localhost`), the host
  name or the listen address; so a page of another site cannot reach it through DNS rebinding. A POST whose Origin (else
  Referer) header names another origin than the Host it reached gets 403 (cross-site requests). The panel's own page
  sends its own origin, and clients without a browser (curl, scripts) send neither header. The engine's API key goes to
  the engine in its environment, never on the command line; the last good settings keep it in `api_key` in the home
  (mode 0600), not in `last_good.json`.
- Files of the home (`prefs.json`, `profiles.json`, `probes.json`, `last_good.json`, `api_key`): each write goes to a
  temporary file in the home, then replaces the file in one step (`seventy.panel.store`), so a crash or a full disk
  leaves the earlier file. A file that cannot be read or is not valid JSON is kept as `NAME.damaged-TIME`, the panel
  uses the defaults for it, and the dashboard lists it under Panel problem until the user dismisses it. With a damaged
  `prefs.json` the panel makes no automatic start.
- Panel problems (`GET /api/state` "problems", the dashboard): a damaged home file, a failed automatic start, start
  measurements that cannot be read or stored, an engine log that cannot be read, a history that is not stored (with
  the time since when), and a reading (GPUs, memory, `/metrics`) that fails 3 times in a row. A value that cannot be
  read is shown as not read or "–", never as 0 or as "no engine"; NVLink links that NVML cannot read are unknown.
- Download source (Settings): Hugging Face (huggingface.co, also when `HF_ENDPOINT` is set) or a custom mirror at
  an http or https address (`prefs.json`: `download_source`, `hf_endpoint`). Settings of 1.10 and 2.0 have no
  `download_source`: a saved address or `HF_ENDPOINT` means the custom mirror. Checks, searches and downloads use it.
- Check of a repository: the panel reads `config.json` (or `params.json`), the file list and, for the MTP layer, the
  safetensors index, and no weight file (a caching mirror turns a range read of a large file into a full download).
  It applies the checks of a local folder (`seventy.config`, the kernel head sizes, the split over 1, 2, 3, 4 and 8
  GPUs) and gives the GPU columns with the rules of the plan (`models.fit_tokens` on `planner.kv_plan`) and the
  drafter that Start picks once the repository is on the machine (`models.remote_drafter`: its MTP layer or MTP
  file, else a drafter of the machine that fits it); a recommended build gives its catalog rows. A GGUF repository
  lists its variants from the file names and sizes (and the Hub's GGUF facts for the architecture); the GPU columns
  of a variant that is not a recommended build are "unknown" (its GPU bytes need the headers of its files), and
  Download reads the header of the chosen variant only. The check of a folder before Add gives the rows of
  `planner.count_plans` with the folder's default drafter, as the Installed tab shows them after Add. The server
  gives every row (`models.count_rows`); the page only shows them. Its base model comes from the model card,
  else from its catalog entry (`base`), else from the repository of the same owner and name without the GGUF ending
  (`models.gguf_twin`). A download of a checkpoint that fails the checks starts only on request (**Download
  anyway**). Compatible means that the checkpoint passes the checks; the README lists the tested models.

## Numerics

| Quantity | Format |
|---|---|
| Activations, residual stream | FP16. FP32 residual streams: Mistral 5 Nano (3 streams), Qwen4-Exp (the hyper-connection streams), Inkling 2 (the stream and the block states) |
| Norms, softmax, rotary, gates, logits | FP32 math |
| NVFP4 weights | packed E2M1, FP8 E4M3 group scales (16 values per group), one FP32 global scale per tensor; dequantized to FP16 inside the GEMM |
| MXFP4 weights (Mistral 5 Nano experts) | packed E2M1, one E8M0 scale per 32 values; on the tensor cores |
| FP8 block weights (Mistral 5 Nano projections) | E4M3, one E8M0 scale per 32 inputs |
| BF16 weights | converted to FP16 at load |
| Norm weights | FP32, with the `1 + w` offset of zero-centered norms folded in at load |
| Gated DeltaNet and Gated DeltaProduct states | FP32 |
| KV cache (attention layers) | INT8 with one FP32 scale per token and head (default), or FP16. Inkling 2: the local layers keep FP16 rings on CUDA; the global layers use this format |
| Indexer keys (Mistral 5 Nano) | FP8 E4M3 with one FP32 power-of-two scale per token |
| Vision towers | FP16 weights and GEMM inputs, FP32 residual stream (Qwen: an outlier channel reaches about 7600; Mistral 5 Nano: about 3e5; Inkling 2: below 50). Mistral 5 Nano: the SwiGLU product of the last blocks reaches 5.8e4, so rows above 2^14 are divided by a power of two before the FP16 down projection and multiplied back in FP32. Its last two blocks multiply the rounding of their input by 3 to 11: 1.7 to 3.2 % off the FP32 reference after 30 blocks. `--vision-precision fp32` computes the Nano tower in FP32 (within 0.02 %; 4.5 to 5.3 times the tower time on one GPU) |

## Sampling in the graphs

The decode and speculative CUDA graphs sample on the GPU, so the penalties run there too: each rank keeps, for every
state slot, the count of each token of its vocabulary shard in the reply and a flag for each prompt token, and a
kernel applies the repetition, frequency and presence penalties between the LM head and the top-k. The graph adds its
accepted tokens to the counts; the host rebuilds a slot's counts when the slot changes hands. With a penalty window
(`penalty_window`), the counts hold only the last N tokens: the host sends the tokens that leave the window in each
step, and the kernel also takes them out for the draft rows of a verify block. A thinking budget forces its closing
tokens in the same kernel: a row that must take a closing token gets logits that allow only that token, so the
greedy, sampled and draft-acceptance paths all pick it. The host sampler applies the same rules (the reference that the
tests compare against).

Each decode step copies its inputs into the graph's static tensors (`seventy/engine/graphs.py`): the token ids,
positions, context lengths and KV slots are views of one device buffer, filled by one asynchronous copy from one of
two pinned host buffers (an event keeps a host buffer until its copy has run); the state slots, block tables and
penalty settings go through pinned mirrors, only when they change. Greedy rows take the argmax from the top-k kernel.

Outside the speculative graphs, the sampler takes a row on the device (the top 64 logits) when its top_k is 1 to 64,
or when it filters by min_p alone (top_k 0, top_p 1, as Mistral 5 Nano's model card asks) and the 64th logit misses
min_p, so that no other token passes it. It also takes rows with top_p below 1 and top_k 0 (MiniCPM5's
`generation_config.json`: temperature 1.0, top_p 0.95): it measures top_p over the whole vocabulary (log-sum-exp) and
is exact when the top 64 tokens hold the nucleus. Other rows take the host sampler.

The speculative graphs take rows of top_k 1 to 64, and every row of top_k 0 (any top_p) over the whole vocabulary
(`FullVocab` in `seventy/engine/spec.py`, kernels in `csrc/vocab_sample.cu`): the target's probabilities come from
the sum over every kept token, so the step keeps the target's distribution exactly. For top_p below 1,
`FullVocab.measure` raises the row's min_p to the weight of the last token of its nucleus
(`seventy.engine.spec.nucleus_floor`): from the merged top 64 logits when they hold the nucleus, else four radix
passes over order-preserving keys of the logits (`csrc/nucleus.cu`; one kernel launch on one GPU, histograms summed
over the ranks on more). The min_p path then samples the nucleus exactly. On several GPUs each speculative graph can
have a second graph on the same inputs without this work: a step replays it when no row samples from the whole
vocabulary, so batches of greedy and top-k rows do not pay for the sums and their all-gathers (0.10 to 0.20 ms less
per step on 2 and 4 GPUs; on one GPU no gain, so no second graph). Graphs cost GPU memory outside the PyTorch
allocator (the driver's memory for the nodes of an instantiated graph, which the "CUDA graphs" figure of the reserve
does not show; Inkling 2 Mini with DFlash2 on one GPU at 4 streams: 122 MiB for 12 graphs), and CUDA keeps that
memory after the graphs are freed and gives it to later graphs. So the profile run captures one graph per key and
measures that memory, the KV budget counts it, and the start captures the second set only when its memory beyond
the profile's leaves the same streams and KV target (`Engine._narrow_set`; Flash-Next with MTP on three 32 GB GPUs:
the second set took 278 MiB and would have left 2 streams at the full context instead of 8). A step with a
sequence that asks for logprobs
also replays the graph with this work, which keeps the LM head's input, and then the logprob graph of its option
(`graph_logprobs` in `seventy/engine/spec.py`): it computes the raw logits again with the same product and gives the
log probability, rank and top 20 of each row's new token as `sampling.logprobs_of` does on the host (the values can
differ in the last bits: other orders of the sums; on several GPUs two all-gathers). `SEVENTY_SPEC_FULL_VOCAB=0` sends
every row of top_k 0 and every request with logprobs to the host verify path.

Host-path requests (`seventy.engine.sampling.host_only`): llama.cpp's samplers, `repeat_last_n`,
`allowed_token_ids`, `bad_words` and `logprob_token_ids` never use the graph penalties, the device sampler or the
speculative graphs; their rows take the host sampler and the host verify path in every step. llama.cpp's chain is in
`seventy/engine/chain.py`, a port of `src/llama-sampler.cpp` on a whole-vocabulary logits vector with a mask of the
candidates (a candidate can have the logit -inf, as in llama.cpp). Each sampler returns the same candidates as
llama.cpp; the test reference is a list-based version of the C++ code. mirostat's mu and adaptive_p's moving average
live in `Request.sampler_state`; the host verify path updates them with each token it takes (accepted drafts too), so
the rejection sampling keeps the chain's distribution at every position. The API process turns the DRY sequence
breakers into head and tail tokens from the text of each vocabulary token (read once, in a thread).

Request fields: `seventy/api/fields.py` lists the fields that each endpoint takes and those it refuses, with the
neutral value that passes and the reason; `normalize` maps llama.cpp's other names. The prefix cache separates
`cache_salt` groups by the first key element (`scheduler.salt_tag`: a negative number from the salt and the first
token, below every image tag).

On several GPUs with the peer-to-peer all-reduce, the small all-gathers of these steps (the vocabulary shards'
statistics, histograms, picks and top candidates; up to 64 KB per GPU) take one launch over the peer buffers
(`seventy_ar_gather` in `csrc/allreduce.cu`, `Parallel.gather_into`) instead of NCCL: each GPU writes its bytes into
every peer's slot and sets a flag; the bytes are those of NCCL. `SEVENTY_AR_GATHER=0` keeps NCCL.

The peer-to-peer kernels add each value as the sum of the GPUs' values in GPU order in FP32, rounded once. The
all-reduces that they do not take (prompt steps, more than 64 rows, GPUs without peer-to-peer access, vision
towers) go through `all_reduce_sum` in `seventy/parallel.py`. In the default mode that is NCCL's all-reduce: it
adds in an order that depends on the value's place in the message and rounds FP16 sums at each step, so two equal
rows of one step can get different sums, but every GPU gets the same sums and two runs of the same steps get the
same bits. In the row-invariant mode a row's sum must not depend on the other rows of the step, so NCCL only moves
bytes and each GPU adds with the arithmetic of the peer-to-peer kernels (`ordered_all_reduce`): up to 1 MiB, one
all-gather of every GPU's values; above, an exchange of shards (`all_to_all`; shards of whole 64-value multiples,
so 3-GPU shards stay 128-byte aligned), the sum of this GPU's shard and an all-gather of the sums (the bytes of a
ring all-reduce). Only that mode makes the `all_to_all` peer connections at load (48, 96 and 144 MiB on each of 2,
3 and 4 GPUs).

## Constrained decoding

`response_format` and `tool_choice` become a grammar of the whole reply (`seventy/api/grammars.py`), in the Lark
syntax of llguidance (MIT, a pip dependency without GPU code; the grammar engine of vLLM, SGLang and llama.cpp's
`--llguidance`): the reasoning (any tokens up to its end tag, not the end tokens), then JSON of the schema (`%json`,
llguidance's JSON schema compiler) or the tool calls in the family's format, with control tokens by id (`<[id]>`) so
that only the tag token matches a tag. The call grammars follow llama.cpp's chat parsers for the same formats
(`common/parsers/qwen3-coder.cpp`, `ministral3.cpp`, `inkling.cpp`, `minicpm5.cpp`): Qwen's XML calls take the
required parameters in any order (all orders up to 3 of them), then the optional ones; a string parameter is text up to
`\n</parameter>\n` (lazy lexeme). tool_choice `auto` gives a constraint with triggers: the grammar starts at the
call tag (`<tool_call>`, `[TOOL_CALLS]`, `<function`, `<|content_invoke_tool_json|>`) and, for Qwen and MiniCPM5 with
thinking, only after `</think>`. The API process validates the grammar (HTTP 400) and sends it with the sampling
parameters (`SamplingParams.constraint`).

The engine (`seventy/engine/constrain.py`) builds the llguidance tokenizer of the model at the first constrained
request and compiles each request's grammar into a matcher, both on worker threads (llguidance drops the GIL), so steps
go on; a request waits for its matcher at its first mask. Before a step, `constrain.fill` gives the bit masks of the
rows of all constrained requests of the step at the same time: it hands their matchers to an llguidance executor
(`LLExecutor`, its own threads, without the GIL), so the step waits for its slowest request, not for the sum. Row j of
a verify block predicts the token after the drafts before it, so the executor takes a request's drafts in turn, writes
each row's mask, and rolls back (an end token among the drafts ends the rows: llguidance keeps no history entry for
it). The first draft that the grammar refuses ends the masks of the block (the rows after it take none): its row
gives it probability zero, so greedy, keyed and rejection-sampled acceptance all stop there, which cuts the draft at
that token. After the step, the matcher takes the kept tokens. Rows in a free part (before a trigger) take no mask and
do not touch the matcher.

Free-text values of XML calls: in the free text of a Qwen XML string argument, llguidance walks the vocabulary trie
again for most rows (it keeps no mask of a lexer state), about 3 ms each. Inside such a value the grammar is one
lexeme and the parser does not move, so the mask of a row is a function of the lexeme's automaton state: the longest
suffix of the value that is a prefix of `\n</parameter>\n` and of `</parameter>`, and the bytes of an incomplete
UTF-8 character at its end (a lead byte allows only continuation bytes). `TextValues` follows the calls of the kept
reply and of the drafts from the bytes of their tokens (function and parameter heads, the free-text parameters that
the API names in `Constraint.texts`), and each request keeps the masks of its current value by state; `fill` copies
the rows whose state it has and gives the others to the executor. A value that only drafts have reached is not kept:
the value that the reply opens next can be another one.

Where the masks go:

- Steps outside the graphs (prefill, decode graphs, verify steps on the host): rank 0 has the whole logits; the masks
  set the refused tokens to -inf before the sampler. `constrain.MaskStage` holds one pinned host buffer that the
  executor fills, with the mask row of each logits row after the masks; for FP32 rows on the GPU the token-mask
  kernel reads the buffer where it is (mapped host memory; each block reads the words of its 8192 tokens once, side
  by side) and an event follows it, and the next step waits for that event before it writes the buffer again;
  PyTorch for other rows. The forward passes give inference
  tensors, so the write runs in `torch.inference_mode`. The logprobs come from the logits before the masks.
- Speculative graphs: the penalties kernel (`csrc/penalties.cu`) takes a mask row index per logits row (`mask_row` in
  the packed inputs, -1: none) and sets the refused tokens of each rank's vocabulary shard to -inf after the
  penalties, before the top-k and the whole-vocabulary statistics, so every rank's acceptance sees the same masked
  logits. The mask words are on the mask board (`constrain.MaskBoard`): page-locked host memory that every rank's GPU
  reads directly, with tensor-parallel ranks one shared file in /dev/shm that each rank maps and registers (removed
  once all have mapped it). The graph of a step starts before its masks exist: rank 0 packs the step (sequence i's
  rows take board rows from `mask_base`), starts it on every rank, and then computes the masks into the board while
  the GPUs run the forward pass; it writes the step's number last (`mask_step`, a graph input; 0: a step without
  masks). In each rank's graph one thread waits for that number just before the penalties
  (`seventy_wait_host_value`, system-scope acquire loads: the masks that the host wrote before the number are then
  visible to the next kernels), and each block of the penalties kernel reads the mask words of its 8192 tokens once,
  side by side, into shared memory. So
  the masks travel to no rank as a message or a copy, and the host's mask time hides behind the forward pass; a step
  waits only when the masks take longer than its forward pass. The host writes the rows of the next step only after
  the step has ended on rank 0's GPU: every rank's penalties come before the all-gather of the top tokens, so every
  rank has read its masks by then. The host's stores reach memory in program order (x86), so the rows are there
  before the number. A matcher that is still compiling gets its masks before the step starts (the GPUs would wait for
  the compilation). A wait of more than 30 s writes an abort word on the board; the engine stops after that step with
  the reason and returns none of its tokens. A forced closing token of a thinking budget takes no mask (the grammars
  allow the reasoning's end tag).

Cost (Qwen3.8 tokenizer, 248,320 logits, one CPU thread per request; `bench/bench_constrained.py`): requests without
a constraint add two attribute checks per row per step (0.03 µs for 1 row, 2.1 µs for 64 rows); the speculative
graphs read one int per row and wait for step 0 (the penalties kernel of 8 rows on a V100: 12.8 µs with mask_row -1,
11.9 µs without the mask input; the wait 1.1 µs in a graph). Eight masked rows: 21.3 µs with the words in GPU
memory, 33.6 µs on the board (a TP2 shard: +0.8 µs). A constrained row takes about 10 µs in the reasoning, 24 µs in
JSON and 27 µs in an XML call (median).
A free-text XML argument without the value cache: 3.1 ms per row (median; a 10-line code argument: 83 of 110 rows over
1 ms, 259 ms in all); with it: 3.8 µs per row and 23.5 µs per 8-row verify block (median), 7.9 ms in all, the first
row of each text state at about 3 ms. Eight requests in 8-row verify blocks of an XML call (cold matchers): 38.9 ms
per step one after another, 21.9 ms at the same time (median). Host-step masks (`MaskStage`, V100): 21 µs of host time
for 1 row and 23 µs for 8 rows, 47 / 88 µs until the GPU is done (a copy and the kernel: 38 / 44 µs host, 51 / 87 µs
until done). Speculative steps (Qwen3.8-27B + DFlash2 at TP2, the same 392-token write_file call, 62 steps): with
the masks before the step and in the step message, 1.52 s with the call grammar against 1.44 s without (host masks
57 ms, message and copies about 17 ms); with the board, 1.44 s against 1.43 to 1.44 s, and the steps take 2.3 to
2.8 ms more in all (the matcher's advance after each step 1.4 ms).

## Same tokens across steps

Three things make a reply depend on the steps that produced it: random numbers per step, sums whose order depends
on the shape of a step, and rows that other steps computed (the prefix cache).

Keyed sampling (`seventy/engine/noise.py`). A sampled row with a seed takes the token at absolute position P as the
argmax, over its kept tokens, of logit / T + G(seed, P, token), with G a Gumbel number from a counter hash (no
generator state). A plain step, a verify step, the host sampler and the whole-vocabulary kernels compute the same
token from the same logits. A verify step accepts a draft only when it equals that token (drafter-invariant
speculative decoding, Daliri, Musco and Suresh, 2024), so the drafter changes how many tokens a step accepts, not which
ones. Rows without a seed keep rejection sampling, which accepts more drafts.

Row-invariant mode (`SEVENTY_ROW_INVARIANT=1`, `kernels.ROW_INVARIANT`). The kernels give a row the same bits in a
step of 1 to 64 rows and any number of sequences, as a graph step or as a host step:
- Attention splits a row's keys into aligned ranges whose size comes from the row's own key count (a ladder of
  powers of two, at most 40 ranges per row), and merges the ranges in range order. When the rows of a step reach two
  ladder sizes, the blocks of a second class run the first row's layout for the rows that have it. Kernels:
  `csrc/inkling.cu` (kCanon), `csrc/verify_int8.cu` (Qwen3.5 family), `csrc/attention_hd_verify.cu` (heads of 128;
  `canon_plain_i8_hd` for steps of up to 16 rows per KV head). A block takes several ranges in turn; each range
  writes its own partial, so the merge does not depend on the block count. Heads of 128 have a second form
  (`SEVENTY_HD_ROW_INVARIANT=tokens`, `attention_hd.decode_tokens`): each new token of a verify step runs as a plain
  step of one token (the block table of its sequence, the context of the keys before it) with the split count of one
  sequence. A host verify step whose sequences have other numbers of new tokens runs once per number
  (`kernels.by_token_count`).
- GEMMs take a launch shape that does not depend on the rows: the dense GEMM the warps and splits of 16 rows, the
  NVFP4 GEMM 8 k ranges in warp order (`seventy_nvfp4_gemm_rows`, 1, 2 or 4 column tiles per block), the FP8 block
  GEMM the configuration of 8 rows. Products that stay on cuBLAS (the BF16 projections of checkpoints that quantize
  only the experts, a router without FP16 gates) get 64 rows (`kernels.pad_rows`): cuBLAS chooses its kernel from
  the shape.
- Inkling 2: the row RMS norm kernel, the fused message gates up to 64 tokens (token groups of 8 per block).
  Qwen4: hyper-connections in groups of 8 rows, sparse attention in fixed parts. Mistral 5 Nano: a fixed GDP split
  count.
- A prefill step holds the prompt of one request. Its steps start at multiples of the prefill budget (the grid) or
  at the prompt snapshot, because the bits of a prompt row depend on the step that computes it (its first row and
  its number of rows). A request reuses a prefix-cache entry only when the entry holds the rows that the request
  computes itself from token 0: a snapshot at a grid point, or the prompt snapshot of a prompt of the same length
  (`Scheduler.exact_entry`). Branch snapshots go to grid points, and a prompt keeps one more snapshot at its last grid
  point, so that the next turn of a conversation starts there. The last prompt token is a decode row also after a
  cache hit. A request with prompt_logprobs prefills in steps of 512 rows and leaves no entry; its reply can differ
  from the same request without prompt_logprobs.
- A preempted request goes on from its own kept entry, or computes its prompt again on the grid and its output
  positions again as decode rows without a new token (`Plan.replay`), never as prefill rows.
- A step holds at most 64 rows: a host decode step gives the sequences beyond it no drafts in that step
  (`Scheduler.max_step_rows`), and the engine refuses `--max-num-seqs` above 64 and a drafter block beyond the
  rows that the family's attention covers (`Family.row_invariant_tokens`).
- Drafters keep the default shapes (`kernels.row_variant`).
The engine refuses the mode for models it does not cover (`Family.row_invariant_gap`).

## Images and videos

- The API process fetches (`data:` or `http(s):` URLs only, at most 64 MiB), decodes and resizes each image. Qwen: the
  checkpoint's `preprocessor_config.json` limits, antialiased bicubic on the uint8 image (the same operation as the
  reference processor, which the tests check pixel for pixel). `--max-image-pixels` sets a lower limit.
- Qwen: the chat template's one image pad token per image becomes one pad per 2 x 2 patch block. Rotary positions
  follow the multimodal rules (`seventy/multimodal.py`); every token after the last image has position index + delta.
- The engine encodes an image on every rank just before the first prefill chunk that reaches its tokens, and
  drops the embeddings when prefill has passed them. The vision tower is split over the tensor-parallel ranks. Rank 0
  sends the workers only the shape and type of the pixels, then broadcasts the pixels from its GPU over the process
  group (`ModelRunner.encode`).
- The prefix cache matches image tokens by a digest of the resized pixels.
- The vision towers of Mistral 5 Nano and Inkling 2 attend with `seventy.ops.dense_attention`
  (`csrc/dense_attention.cu`): no causal mask, block-diagonal over the images of a call, heads of 64 or 128 values,
  FP16 operands and FP32 sums. One block of 8 warps takes 128 query rows of one head. It reads the keys in tiles of
  64 (heads of 128) or 128 (heads of 64) on `mma.m8n8k4`, with an online softmax. Without the kernel library, the
  towers use the memory-efficient SDPA of PyTorch (`SEVENTY_VISION_ATTN=sdpa` selects it). On one V100, a layer of
  the largest Nano image (12,100 patches, 16 heads of 128) takes 20.9 ms (SDPA: 36.1 ms), and a layer of a 2560 x 2560
  Inkling image (16,385 rows, 16 heads of 64) 21.0 ms (SDPA: 37.1 ms). Against the FP32 references of the towers,
  the relative error is 0.57 % for Nano and 0.16 % for Inkling (SDPA: 0.62 % and 0.17 %). Test:
  `test_dense_attention.py`.
- `Family.vision_probes` gives the image that measures the tower's peak memory when the engine starts, and the engine
  keeps that much free (`Engine._vision_peak`): the largest image that the server takes. Qwen: 4,096 x 4,096 pixels
  (128 x 128 patches of 32 pixels). Mistral 5 Nano: 1540 x 1540 pixels (12,100 patches): 0.48 GiB on one GPU, 0.35 /
  0.30 / 0.27 GiB per GPU on 2 / 3 / 4 GPUs.
- Videos (Qwen; `video_url` parts, one per request by default): OpenCV decodes the frames, which are sampled at 2 per
  second (4 to 768) and resized together (`video_preprocessor_config.json`). Each pair of frames is one group: a
  "<t seconds>" timestamp, then its own vision block in the prompt; the vision tower encodes a group like an image
  whose two temporal frames differ. Mistral 5 Nano and Inkling 2 refuse videos ("this model does not take videos").

Mistral 5 Nano (`seventy/model/pixtral.py`, `PixtralTower`; rules in `seventy/multimodal.py`: `PixtralSettings`,
`prepare_pixtral_image`, `pixtral_spans`):

- Rules of mistral_common 2.0: the image is scaled down (never up) so that its longer side is at most 1540 pixels (and
  its area at most `--max-image-pixels`); each 28 x 28 pixel block is one token, rounded up. The resize is OpenCV's
  area interpolation of the float32 RGB image (no rounding to 8 bits), then the CLIP mean and standard deviation.
  Transparent pixels become white; the EXIF orientation applies.
- The chat encoding (`ChatSetup.images`) writes rows of [IMG] tokens, each row ended by [IMG_BREAK] and the last by
  [IMG_END]: rows x (cols + 1) tokens, 3,080 for the largest image. One prompt span per image goes from its first
  [IMG] to its last; the tower returns the [IMG_BREAK] embedding for the break rows. Positions stay plain (the text
  model has no rotary positions). The MTP drafter sees the [IMG] token embedding at image positions.
- The tower (1.64B parameters, 3.3 GB in FP16): the patch convolution, 30 pre-norm blocks with a 2D rotary
  embedding, a 2 x 2 patch merger and an adapter. The loader orders each query and key head as (even values, odd
  values), so the rotation is one of two halves. The 30 blocks split over the GPUs (heads and MLP columns); the patch
  convolution, the merger and the adapter (about 70 MB) are on every GPU. On one V100, the tower encodes the largest
  image in 1.46 s.
- Accuracy against an FP32 reference (a newspaper photo, 414 image tokens): relative error 3.1 %, 1st percentile row
  cosine 0.989. The BF16 path of Mistral's vLLM server gives 17.6 % and 0.74: the last blocks have attention logits
  up to about 280, so the rounding grows through them. From ggml-org's Q8_0 projector file the error is 12.7 %; on 4
  test questions the GGUF engine gave the answers of the checkpoint.
- GGUF (`seventy/gguf_nemochonk.py`): llama.cpp's Pixtral projector file (`clip.projector_type` pixtral) under the
  checkpoint's names, with its [IMG_BREAK] row; the vision settings come from its metadata. llama.cpp's converter
  writes "bicubic_opencv" for this model, so llama.cpp's pixels differ slightly. Its token grid is the same up to 1540
  pixels a side and can be smaller above (a 2082 x 1481 chart: 2,125 prompt tokens in llama-server, 2,275 in seventy
  and mistral_common).

Inkling 2 (`seventy/model/inkling_vision.py`; rules in `seventy/multimodal.py`: `InklingSettings`,
`prepare_inkling_image`):

- The reference processor's rules: no resize. One token per 40 x 40 pixel tile, rounded up. Images with a side above
  4096 pixels, or with more than `--max-image-pixels` / 1600 tokens, are scaled down (aspect ratio kept, antialiased
  bicubic). Transparent pixels go over a grey 8-pixel checkerboard (204 and 153). The tower pads to whole tiles with
  -1 on the 0 to 255 scale.
- The chat template writes one `<|unused_200054|>` per image inside
  `<|message_user|><|content_image|>...<|end_message|>`; it becomes one token per tile. The image rows replace the
  embedding-normed token rows (they do not go through `embed_norm`), as in transformers. Positions stay plain.
- The tower: 23 ViT blocks (width 1024, 16 heads of 64, MLP 4096, exact GELU, the layer scale folded into the out
  and down projections), a class token (the last row), a learned 32 x 32 position table resampled bilinearly
  (half-pixel centers) to the patch grid, a 2D rotary embedding on interleaved pairs (width angles on the first half
  of the pairs, height on the second; the query and key rows reordered to rotate halves), no final norm, and the
  projector proj_out(gelu(proj_in(x))) without biases from 4 x 1024 to 4096 to 2304. 0.64 GB in FP16.
- Speed on one V100 (tower only): 21 ms for 640 x 640 pixels (256 tokens), 0.11 s for 1280 x 1280 (1,024 tokens),
  0.77 s for 2560 x 2560 (4,096 tokens), 4.0 s for 4096 x 4096 (10,609 tokens).
- GGUF (`seventy/gguf_inkling2.py`): llama.cpp's projector file of type inkling2v; the BF16 file gives the
  checkpoint's tensors exactly. llama.cpp's mtmd limits an image to 1,024 tokens by default; seventy follows the
  reference (a 2082 x 1481 chart: 2,014 tokens in seventy and transformers, about 960 in llama.cpp).

## Memory model

The planner and the engine use one memory model. Per GPU:

`weights (shard) + workspace + CUDA graph pools + per-request state x requests + KV bytes per token x tokens`

- Weights: what the probe measures (above). Without a probe, the checkpoint files divided over the GPUs, with the
  formats that the engine keeps in another size (`memory.fp8_growth`: block-scaled FP8 and stacked MXFP8 in FP16,
  Mistral's BF16 weights with FP8 scales in FP16 (FP8 with `--nano-fp8`), an FP32 factor per row of each NVFP4 or MXFP4 expert), and the
  family's copies (`Family.weight_growth`: parts that every GPU holds in full, such as Qwen's routers, indexers,
  hyper-connections and the query rows of shared KV heads; second copies in another layout, such as the FP16 router
  copy of the decode product; with the MTP drafter, Nano's NVFP4 copy of the head). With tied embeddings
  (`tie_word_embeddings`), the engine also keeps its own FP16 copy of the output head (the rank's vocab rows).
  Qwen4-35B-A3B NVFP4: the estimate is within 0.2 % of the measured weights on 1, 2 and 4 GPUs (24.88, 12.88 and
  6.98 GB on rank 0; the files over the GPUs give 24.68, 12.34 and 6.17 GB).
- Experts in host memory (`--expert-offload`, `memory.offload_split`): the GPUs keep the experts that stay, the
  expert slots, and the two prefill banks of `moe.PrefillStage`. Each bank array is as large as that array of the
  largest layer (`memory.prefill_bank_bytes`), not of the average layer. Host memory keeps the moved experts:
  `round(experts per GPU x share)` of them; the MTP layer's experts and the row factors stay on the GPUs. The
  experts of every format move, in the form that the GPU keeps them: NVFP4 and GGUF blocks as stored or as tiles and
  planes, FP8 experts with their scales per tile and step (`memory.routed_growth`), MXFP8 stacks and GGUF float
  experts as FP16 values (two bytes a value, `memory.gguf_gpu_stack_bytes`).
- Drafter: a DFlash2 or DSpark drafter takes `memory.drafter_gpu_bytes` on each GPU, not its file size: its
  projections in FP8 (the key and value projections twice), its codebooks or Markov head in FP16, its first context
  rings, and an FP8 copy of the target's head rows when the target keeps its head in FP16 (Inkling 2 Mini's DFlash2:
  1.17 GB on one GPU for a 0.99 GB file).
- Per-request state: the states and windowed caches of the family's cache layout (for example the Gated DeltaNet or
  Gated DeltaProduct state and the convolution state of each linear-attention layer, or Inkling's local KV rings),
  plus the drafter state. This is independent of context length.
- KV bytes per token: for each full-attention layer, K and V for the local KV heads, plus scales, and the keys-only
  caches of the layout (indexer keys). When KV heads do not split evenly, the GPU with the most KV heads sets the
  size for all GPUs. The MTP drafter adds one more attention layer (its own keys and values) and has no per-request
  state.
- The engine measures the real peak of each piece at startup and stores it, so the panel can show what fits
  before it starts the engine.
- Overhead: the memory in use at the KV budget besides the weights and the drafter. It is the CUDA context, NCCL and
  the libraries (outside the PyTorch allocator), the allocator's free blocks, and the buffers that a model keeps after
  the profile steps. The kernels and the CUDA graphs of the profile steps add memory outside the allocator that stays:
  a drafter's speculative graphs add more (Mistral 5 Nano on 4 GPUs: 1.00 GB outside the allocator with MTP, 0.81 GB
  without; on 2 GPUs it grows from 0.57 to 0.82 GB in the first graph capture). Mistral 5 Nano keeps its
  sparse-attention selection workspace (0.32 GB at a context of 1,048,576 tokens). Before a first start, the plan
  takes the most overhead that measured starts of the family on as many GPUs with the same drafter class left
  (`seventy/start_overheads.json`, `memory.start_overhead`: the least and the most of each family, GPU count and
  drafter class, less the family's buffers and the memory that other programs held), adds the family's buffers
  (`Family.workspace_bytes`) and shows the KV cache with the least overhead as the other end of its estimate. A key
  with no start takes the family's other GPU counts, else the other families on as many GPUs, else all starts (8
  GPUs). Nothing of it grows with the KV cache. The engine refuses a start before loading when the weights leave less
  than `memory.start_minimum`: the least overhead of all starts and the reserve's least margin (512 MiB).
- GPU memory: the plan takes the memory that CUDA reports, NVML's total less the driver's reserved memory
  (`nvmlMemory_v2`; 274 MiB of a V100-SXM2-32GB and 240 MiB of a V100-PCIE-16GB with driver 580).
- Activations: the profile run at start (`engine.profile_prompts`) fills the largest prompt step that the scheduler
  can make: the prefill budget, or `--max-num-seqs` prompts of `--max-model-len` - 1 tokens when those take less.
  Each profile prompt fits the context. The vision tower runs on the family's probe images. The peak is the
  activation reserve (`--activation-reserve`). Before a first start, `memory.activation_estimate` gives it: shared
  terms, the family's buffers (`Family.activation_bytes`, for example the tiled GGUF expert kernel's pair buffers,
  `memory.moe_gguf_pair_bytes`), or the family's model of its largest layer when that is more
  (`Family.layer_peak_bytes`: Qwen4-Exp on one GPU peaks in a Gated DeltaNet layer, on more GPUs in the n-gram
  embedding layer, which runs all rows of the step in FP32 while the streams are split by rows; Inkling 2 in the
  loop core on 2 to 4 GPUs and in the MoE layer on one, whose gate and up values are FP32 for GGUF experts with
  .scale factors, `Family.gguf_scaled_experts`; MiniCPM5 per expert format and for its dense models; the expert
  buffers hold one row per pair of the GPU, without rows for the slots of 64 pairs), and the family's CUDA graphs
  (`Family.graph_bytes`: a quarter GiB by default; Qwen, Inkling 2 and MiniCPM5 by GPU count and drafter). The image
  term takes the tower's peak on the family's largest image (`Family.vision_peak_bytes`, `Family.largest_image`: the
  engine's probe image): a fit to the Qwen towers by default; for Mistral 5 Nano and Inkling 2 the tensors of the
  tower at its peak (Nano: the down projection of a block's MLP; Inkling 2: the GELU of a block's MLP beside the next
  block's q, k and v), in whole allocation blocks of 512 bytes (the engine measured exactly these counts on 1 to 4
  GPUs). The tests compare
  the estimate with every measured start of Inkling 2 Mini and MiniCPM5 (never below) and with the catalog starts.
  Qwen4-35B-A3B NVFP4 with its DFlash2 drafter: 2.25 / 2.38 / 2.06 GiB estimated, 2.22 to 2.24 / 2.36 / 2.05 GiB
  measured on 1 / 2 / 4 GPUs.
- Prefix-cache entries (`memory.prefix_entries`): by default 3 states per stream. With the host tier, the default
  goes down to 1 per stream when 3 per stream would take more than a tenth of the memory for the KV cache and the
  states. Without it, the default stays 3 per stream when they leave room for the smallest KV cache (1,024 tokens, or
  the whole context when it is shorter); else it goes down in the same way. In both cases it stops at what leaves room
  for one request at the full context when the states of the streams, the scratch slot and one entry leave it
  (`memory.entry_floor`), else for the smallest KV cache; with no room for any entry, the engine starts without a
  prefix cache and says so. The engine and the panel's plan size the entries with the same call (`memory.kv_blocks`).
- Host memory: the host tier of the prefix cache (`--host-cache-gib`, by default a quarter of the free RAM) is
  page-locked when the engine starts. Each rank keeps its own share of the KV blocks and states, in the layout of
  its GPU cache, so moving an entry is one copy per kind of data on each GPU.
- Prefix-cache lookup (`PrefixCache` and `PrefixIndex` in `seventy/engine/scheduler.py`): a call scans the entries
  of the GPU and of the host tier while that compares few tokens. When the scans would read more than 8 times the
  request's tokens, the call takes a radix tree of each list (edges are spans of the entries' own token lists, exact
  comparisons), so the matches of a request cost about its own length, not the sum of the entries' lengths. The
  first such call makes the trees; new entries go in when a call next needs them; a removal compares no tokens.
- Memory cap (`--gpu-memory`, `--gpu-memory-utilization`; `distributed.memory_cap`): the cap is the GPU's memory, at
  most `--gpu-memory`, times the share. The weights check, the KV budget and the shortage messages use the cap in
  place of the GPU's memory, and the engine reports the capped size as `gpu_total`, so the panel's profiles compare
  with plans of that size. The cap holds for every allocation: `distributed.hold_cap` sets PyTorch's allocator limit
  (`set_per_process_memory_fraction`) to the cap less the memory in use outside its pool (cudaMemGetInfo less
  `memory_reserved`: the CUDA context, NCCL and library buffers, the custom all-reduce buffers, other programs). The
  pool holds the weights, the KV cache, the activations and the CUDA graph pools, also with expandable segments. The
  memory outside the pool grows during the start (NCCL makes its communicator and connections at the first
  collectives of the profile run; library workspaces), so every rank sets the limit again before the load, before
  the profile run, before the KV budget and after the CUDA graphs. After the graphs, each rank also bounds the peak of
  its whole start (`distributed.start_peak`: the memory outside the pool then, plus the largest pool of the start),
  and the engine stops a start whose memory in use or start peak is above the cap on any GPU: a real GPU of that size
  would have run out of memory. The memory outside the pool can also grow while the engine serves (CUDA loads the
  code of a kernel when it first runs; buffers made at first use), so a step sets the limit again on every rank
  every `CAP_CHECK_SECONDS` (10 s) and updates the memory in use of `/info`; a GPU above the cap then gives a log
  line with the numbers. Between two checks, the memory in use can be above the cap by what was added outside the
  pool since the last check. The KV budget counts the memory of other programs on the GPU too. The panel's
  `--gpu-memory` is a GPU size as NVML reports it: the inventory takes each GPU as a GPU of that size, and the engine
  gets the size less `planner.CUDA_HIDDEN` (`hardware.CAP_HIDDEN`), which the inventory also takes as the reserved
  memory of each capped GPU, so that the plan and the engine have the same memory.

## Mixture-of-experts models

- MoE MLP (`seventy/model/moe.py`): the router (Qwen: softmax over all experts, top k, the k weights renormalized;
  the sigmoid routers of the other families are in their sections), the routed experts split over the GPUs (expert
  parallel), and the shared expert split like a dense MLP. The partial sums meet in the all-reduce after the MLP.
- Decode and verify (up to 64 rows, in CUDA graphs, no host synchronization): one FP16 product gives the router
  logits and the shared expert's gate logit, a top-k kernel (`csrc/moe.cu`, one warp per token), a plan that sorts
  each GPU's (token, expert) pairs on the GPU, the grouped expert products, and `moe_finish` (the gated shared
  expert plus the token's picks). `seventy_moe_finish_norm` also adds the residual and forms the RMS norm that
  follows, in the same launch. Steps of up to 64 tokens run it on blocks of 128 value pairs per token, and the last
  block of each token forms the norm (`csrc/moe_finish_split.cu`), with the sums of the one-block kernel. Prefill
  runs the same products over a plan built with PyTorch, on this GPU's pairs only.
- Expert weights: NVFP4 experts are repacked at load for the tensor cores (`seventy_moe_mma` in
  `csrc/nvfp4_gemm.cu`). FP16 experts (BF16 checkpoints) use `seventy_moe_gemm`, and cuBLAS per expert in prefill.
  GGUF experts stay in their blocks; GGUF experts of a float type load as FP16 experts (`MoE._load_gguf_float`;
  Nano's `LatentMoE`: FP16 values per projection on the same two paths).
- Prefill plans of NVFP4 and MXFP4 experts (slots of 64 rows) run on `seventy_moe_mma_wide` (`csrc/moe_wide.cu`):
  two 32-column tiles per warp, so each A fragment that a warp reads from shared memory feeds both tiles. The k loop
  is not unrolled, so that the loop body fits the instruction cache. The epilogue stores through shared memory
  (coalesced). The outputs are bitwise equal to those of the `seventy_moe_mma` kernel, which `SEVENTY_MOE_WIDE=0`
  selects (test: `test_moe_wide.py`).
- FP8 routed experts (`moe.Fp8Experts`, `csrc/moe_fp8.cu`; block FP8 with `weight_scale_inv`, as Qwen4-35B-A3B-FP8,
  and FP8 with a scale per row): the experts stay FP8 on the GPUs, one byte per value. Each expert is packed as
  `seventy_dense_gemm_fp8` packs a weight. The scales become one FP32 value per (32-row tile, 64-k step), the block
  scale times 2^8 (rows with their own scale: one FP32 factor per row). `seventy_moe_fp8` (decode and verify slots
  of 8 or 16 pairs) has the structure of `moe_mma_wk_kernel`: it decodes E4M3 to FP16 times 2^-8 without rounding,
  sums each 64-k step on the tensor cores in FP32 and adds it times the step's scale. A row's sums do not depend on
  the other rows. Prompt steps dequantize each picked expert to FP16(FP32(e4m3) x scale), the values of the former
  FP16 copy, and multiply on cuBLAS, so prompt steps keep their bits. `SEVENTY_FP8_EXPERTS=0` keeps FP16 copies.
- Expert offload of every expert format: the GPU bank, the pinned host copies and the pointer tables of
  `moe.bank_split` hold any two arrays per projection (values and scales; a 16-byte placeholder when there is one
  array), so the expert cache and the prefill stage move NVFP4, FP8, FP16 stacks and GGUF blocks alike
  (`moe.cache_banks`). The decode kernels read every expert through its pointer: `seventy_moe_gemm_ptrs` (FP16
  stacks), `seventy_moe_fp8`, the exact GGUF kernels and the int8 GGUF kernels of `--gguf-int8`. Prompt steps of FP16
  and FP8 stacks and of the int8 GGUF path take the experts in host memory from the layer's prefill bank. The
  kernels read the same values in the same order as without offload, so the replies are the same bits.
- Checkpoint formats (`seventy/checkpoint.py`): ModelOpt NVFP4 (CSF-coded block scales), FP8 with one scale per
  tensor or row (kept for the FP8 GEMM), MXFP8 (kept as FP8 with its E8M0 scale per 32 inputs for the FP8 block GEMM,
  `Fp8BlockWeight`: exact; with `--mxfp8-rows` one scale per row, `Checkpoint.mxfp8_rows`),
  block-scaled FP8 (`weight_scale_inv`, 128 x 128 blocks, FP16 on the GPUs; routed experts stay FP8, see below), the
  fused experts of BF16 checkpoints,
  and GGUF.
- With 2 KV heads on 3 or 4 GPUs, the GPUs share each KV head (`seventy/split.py`). KV split (Flash-Next on 4 GPUs):
  the two GPUs of a KV head keep its even and odd cache slots. Each attends over its half of every query's selected
  positions for all 12 query heads, and `seventy_ar_attn_merge` (`csrc/allreduce.cu`; NCCL without peer-to-peer)
  sends the partner's 6 heads and merges the halves. A QSA selection puts the positions of each parity at entries of
  the same parity, so each GPU reads only its own entries. The pooled indexer keys stay on every GPU.
- MTP (`seventy/model/mtp.py`; `seventy/model/mtp_exp.py` for Flash-Next and Qwen4, on hyper-connection streams).
  Qwen4 drafts 3 tokens per step by default: with the model's sampling settings and 4 streams, a fourth draft gives
  code 0.5 % more tokens per second and prose and other languages 5 to 11 % fewer (MTP layer of 2026-12-07, NVFP4,
  1 and 4 GPUs). Qwen's first MTP layer (2026-12-03) is accepted far less often at the later positions: teacher-forced
  on the same target states of a code reply, 0.92 / 0.65 / 0.26 / 0.09 per position in seventy and 0.91 / 0.63 /
  0.28 / 0.09 in an independent FP32 reference of vLLM's MTP (new layer: 0.90 / 0.78 / 0.67 / 0.58 and 0.91 / 0.79 /
  0.67 / 0.58). The drafter recognizes the first layer and the engine writes a notice. The
  norm of the MTP input streams is one over all streams for Qwen4 and one per stream for Flash-Next, the choice whose
  drafts are accepted more often for each model.
- The Qwen4-Exp text model (`seventy/model/qwen4_exp.py`): hyper-connections (`csrc/hyper.cu`), the n-gram
  embeddings (PLE, `csrc/ple.cu`: hashing, the table rows read from pinned host memory in their NVFP4, GGUF, FP8 or
  BF16 format, the convolution and its state), the QSA indexer and sparse attention (`csrc/qsa.cu`), and the sigmoid
  gate of its Gated DeltaNet layers.
  - QSA: the indexer queries and raw keys come from one product and one kernel. A block of 4 tokens gets its pooled
    key when it completes. The raw keys of the step and a ring of the last 32 per sequence and layer give the pooled
    keys (a block completed by rejected drafts is pooled again from the right keys). Decode selects with a score
    kernel and a top-k kernel; prefill scores the blocks with one tensor-core kernel (`seventy_qsa_prefill_scores`).
    The sparse attention kernel reads each query's selected positions in chunks from the paged cache.
  - Speculative verify: the Gated DeltaNet and PLE states wait for the accepted rows (`commit`).
  - Prefill on several GPUs (steps of at least 256 rows, `SEVENTY_SP_ROWS`) splits the hyper-connection streams by
    rows over the GPUs (sequence parallel, `_forward_sp`). A block's input is all-gathered and its partial sums
    reduce-scattered.
  - The DFlash2 drafter of Qwen4 reads the target layers 19, 23, 27, 31 and 35 as the mixed input that the attention
    of the next layer reads (one hidden-size vector per token, not the four streams).
- GGUF files of `qwen4exp`: the loader undoes llama.cpp's converter (norm weights stored as 1 + w, A_log as
  -exp(A_log), the Gated DeltaNet value heads in tile-major order, the indexer projection in two parts). The expert
  count comes from the GGUF file. From an MTP file, the loader uses only the layer; the drafter uses the main file's
  embedding and output head. The PLE table stays in its blocks in pinned host memory (`seventy_gguf_gather`).
- YaRN (`seventy/rope.py`): rope parameters from the config, or `--yarn-factor`.
- Experts in host memory: 8 GPU slots per layer and GPU (16 for Qwen4-35B-A3B, Qwen3.6-35B-A3B, Inkling 2, MiniCPM5
  and Mistral 5 Nano: `Family.model_expert_pool`; Flash-Next keeps 8, not measured; `SEVENTY_EXPERT_POOL` sets it; for
  each run per token in layers that run more than once,
  `Family.expert_visits`) take turns holding the experts in host memory. The plan kernel of
  each decode step gives such an expert the least recently used slot that the step does not use, and copies it in
  the same kernel (one block of 1,024 threads: 9.5 GB/s, 0.47 ms for an expert of Inkling 2 Mini; a copy over all
  SMs reaches 10.0 GB/s). The expert products read every expert through pointer tables; all
  of it runs in the CUDA graphs. In prefill, each layer's experts in host memory are copied into one of two GPU banks
  on a copy stream while the layer before computes (`PrefillStage`). Each rank runs on the CPUs of its GPU's NUMA
  node. The experts are page-locked with `cudaHostRegister` on ordinary memory (`seventy/pinned.py`), because
  PyTorch's pinned allocator rounds each allocation up to a power of two. The built-in profiles (Flash-Next, the
  Flash-Next Coder, Inkling 2 Mini) are in `seventy/profiles/`.
- CPU experts (`--expert-compute cpu`; `seventy/ops/cpu_experts.py`, `csrc/cpu/`): the experts in host
  memory are in one page-locked store, in the form that the exact GPU kernels read: GGUF rows, the GPU's 32-row tiles
  (Q4_K, Q5_K, Q6_K) and planes (Q8_0, IQ4_NL, Q2_0), and NVFP4 GEMM tiles (codes, E4M3 scales, and the row factors
  alpha / 2^7 in the library; `NVFP4G32`: one scale per 32 values, the repacked MXFP4 of Mistral's Nano checkpoint,
  whose scales repeat in pairs). The GPU's pointer tables lead into the store and `PrefillStage` copies from it, so
  prefill steps read the same copy (no GPU slots: `pool` 0). Each expert's rows are split in two halves, one per NUMA
  node (loader threads bind to their node with `MPOL_BIND`, so the kernel frees page cache there; then a both-node
  policy). Decoding steps of up to 64 rows (`MoE._gguf_cpu_step`, `MoE._nvfp4_cpu_step`, `Inkling2MoE._cpu_small`;
  Nano: `LatentMoE._cpu_sums`): `cpu_mask` marks the host experts and their picks become id -1 for the GPU's plan;
  the rows, picks and weights go to pinned buffers (one set per device and shape, shared by the layers, whose steps
  never overlap), and a CUDA host function (`cudaLaunchHostFunc`, captured in the graphs) on side stream 5 runs the
  CPU layer while the GPU computes its own picks. The CPU writes one FP32 row per host pick; `torch.where` puts them
  among the GPU's rows, and `moe_finish` adds all picks in the order of the GPU path (Nano: sums per token, each
  token's picks in the order of its own picks, added before the latent norm). A row's result does not depend on the
  other rows of the call (its dot products are its own, and its picks add up in its own order), so a token gets the
  same bits in a plain step and in a verify step. Activations: the clamped squared ReLU (Nano), SwiGLU (Qwen, MiniCPM5) and SiTU-GLU
  (Inkling 2), the gate and up rows in one tensor (one after the other, or alternating in Inkling 2's NVFP4 tiles) or
  in two. Numerics: each run of 32 values decodes to the FP32 weights of the exact GPU kernel (NVFP4: e2m1 times
  e4m3, exact, and the row factor after the sum), the FP16 activations become FP32 and the sums are FP32; the gate
  and up products (times the expert's `.scale` factor of unsloth's UD files) are rounded to FP16 where the GPU rounds
  them (the GGUF kernels and the NVFP4 products of Qwen; not in the SiTU epilogue of the NVFP4 kernel), then the
  activation (the host's `expf` and `tanhf`) is rounded to FP16 once. Only the order of the FP32 sums and the last bits
  of `expf` and `tanhf` differ from the GPU. The GPU forms and the GGUF types with a short decoding (Q2_K to Q6_K,
  Q8_0, Q5_0, Q2_0, IQ4_NL, IQ4_XS) are read 32 rows at a time, block by block (the block of the 32 rows gathered as
  GGUF bytes in L1), with each row's sums in the order of one row at a time (the same bits): one call of a Qwen4
  UD-Q4_K_XL layer (8 picks, one token) took 0.52 to 0.65 ms on the two 8-core Xeon Gold 6244 (26 to 30 GB/s, the
  memory limit), 0.63 to 0.76 ms one row at a time. The IQ grid types and MXFP4 read one row at a time (32 rows were
  2 to 4 % slower for Nano's IQ2 layers: their decoding is the limit). Work items: 64 hidden rows of one pick, then
  32 (16) output rows of all picks; stealing across nodes; idle workers back off to sleeps of 2 ms. One worker per
  physical core of each of the first two NUMA nodes with CPUs (`cpu_experts.worker_plan`;
  `SEVENTY_CPU_EXPERT_THREADS`, 1 or more), pinned; with one such node its cores make both halves and the memory gets
  no policy. The engine is not bound to the GPU's NUMA node in this mode: there its threads shared the workers' cores
  (6.1 ms per layer call instead of 1.2). Expert use counts include the CPU's picks. The rule of the CPU layers is
  `memory.cpu_expert_types_ok` (`CPU_EXPERT_TYPES`: every type of the exact GPU kernels, and NVFP4; `GPU_FORM_TYPES`
  maps the GPU forms to them); `memory.cpu_expert_layers` applies it to the GGUF headers for the plan, the engine's
  host memory check and the CLI. Models: `Family.cpu_experts_model` (Mistral 5 Nano, Qwen3.6-35B-A3B and the Qwen4
  MoE models, not Flash-Next; MiniCPM5; Inkling 2), as GGUF builds or NVFP4 and MXFP4 checkpoints
  (`memory.cpu_expert_quant`; one host copy: `moe.MoE._nvfp4_to_cpu` moves the stacks' host tiles into the store and
  the stacks' host arrays become views of it). Several GPUs: each rank's process keeps its own experts (`e0 .. e1`)
  in its own store; the hooks give the CPU local ids and leave out the picks of other ranks' experts
  (`MoE._host_picks`); each rank's workers take its part of each node group's cores (`cpu_experts.worker_plan` by
  the process group's rank), and the latent MoE's partial sums for the all-reduce come from the CPU path
  (`LatentMoE.routed_sums`). Tests: `test_cpu_experts.py` (row kernels,
  GPU forms, NVFP4 tiles and layers against FP64), `test_moe_cpu.py`, `test_inkling2_cpu.py` and
  `test_latent_moe_cpu.py` (each layer's CPU path against its GPU path, prefill bitwise, CUDA graphs, a rank of two
  GPUs, Mistral's checkpoint with one host copy).
- Decode prefetch (`--expert-prefetch N`, `SEVENTY_EXPERT_PREFETCH`; off by default; `moe.link_prefetch`): N slots of
  each layer's expert cache are stage slots. In a decode step of up to 16 rows, a MoE layer computes the router
  logits of the MoE layer two MoE layers later from its own input (`SEVENTY_EXPERT_PREFETCH_AHEAD`), writes the
  request of that layer's next plan step (its clock value) into the layer's mailbox, and starts
  `seventy_expert_prefetch` on a side stream (`csrc/moe.cu`): the best-ranked experts in host memory are copied
  into the stage slots, then published in the mailbox under the request. The later layer's plan does not wait. It
  takes a staged copy only when the mailbox holds its own clock value and the step uses that expert: the stage slot
  joins the cache, and the least recently used slot that the step does not use becomes the stage slot. A copy that
  is late is never read, and the next request overwrites it. The forward pass joins the side stream at its end, and
  a layer that runs again in the same forward pass (the core layers of a looped model) waits for its previous
  prefetch before it requests again, so a prefetch never overlaps the next request of its layer or the plan that
  adopts its copies. A CUDA graph joins its branch. The products read the same bytes from a
  slot or from host memory, so the outputs do not depend on when a copy completes. `SEVENTY_EXPERT_PREFETCH_WAIT=1`
  makes the plan wait for the copies. Layers of the expert disk tier are not linked (their host banks are the
  staging bank, which holds only the experts of the current step); the command line refuses `--expert-prefetch` with
  `--expert-disk`.
- Expert rebalancing of prompt steps (`--expert-rebalance N`, `SEVENTY_EXPERT_REBALANCE`; several GPUs; off by
  default; `seventy/model/rebalance.py`): each GPU keeps the gate and up weights of N experts of every other GPU per
  MoE layer (the first of the expert profile), packed as the home GPU packs them. In a prompt step of at least
  2,048 tokens (`SEVENTY_EXPERT_REBALANCE_ROWS`), the GPUs all-gather their pair counts per expert (the step stops
  with an error when they differ) and each computes the same plan: whole slots of 64 pairs of the busiest GPU's
  replicated experts go to the least busy GPU with a copy, until the costs are balanced (gate and up two thirds of a
  pair, down one third). The helper computes the gate_up products and the SwiGLU of an expert's first pairs, which
  are the home GPU's first slots of that expert, and one all_to_all sends the FP16 activations to the home GPU. The
  home GPU skips those slots (the prefill MMA kernels end a slot without pairs at once), puts the activations in
  their rows and runs the down products of all its pairs. The helper's slots hold the same pairs, weight bytes and
  kernel as the home GPU's, so the outputs keep their bits.
- Tests: `test_moe_reference.py` and `test_flash_next_reference.py` (first layers against transformers, FP32 on the
  CPU), `test_flash_next_verify.py` (verify and commit equal one-by-one decoding), `test_moe_kernels.py` (MoE kernels
  and expert slots), `test_qsa_kernels.py`, `test_rope.py`, `test_checkpoint_formats.py`, `test_fp8_linear.py` (kernels,
  formats and YaRN), `test_allreduce.py` (the halves of a split KV head merge to full attention),
  `test_flash_next_sp.py` (sequence-parallel prefill against the replicated path), `test_expert_profile.py` (expert
  profiles), `test_rebalance.py` and `test_rebalance_gpu.py` (the rebalancing plan; rebalanced prompt steps keep their
  bits on 2, 3 and 4 GPUs).

## Mistral 5 Nano

- Family `nemochonk` (`seventy/families/nemochonk.py`, `NemoChonkForCausalLM`): Mistral's format (`params.json`,
  `consolidated-*.safetensors`, `tekken.json`) or llama.cpp's `nemochonk` GGUF files. The 72 sublayers of
  `hybrid_layer_pattern` make 40 blocks: a mixer (`M` Gated DeltaProduct or `*` sparse attention) and, in most blocks,
  an FFN (`E` latent MoE or `-` dense FFN). The text model is `seventy/model/nemochonk.py`, the vision tower
  `seventy/model/pixtral.py` ([Images and videos](#images-and-videos)).
- Residual streams: every token has 3 FP32 streams. A block reads its inputs as weighted sums of the streams with an
  RMS norm, and writes its outputs back with a retention and a write scale per stream. `csrc/nano_streams.cu` does
  the write of one branch and the normed reads of the next in one launch per boundary (73 per step).
- Gated DeltaProduct (`csrc/gdp.cu`, `csrc/gdp_chunk.cu`): 24 heads (keys of 128, values of 64), 3 Householder
  updates per token, a convolution of 4 taps. Decode, verify and commit kernels keep the state FP32
  `[slots, heads, 64, 128]`; prefill runs a chunked scan. The input projection is one FP16 product.
- Sparse attention (`csrc/dsa.cu`, `csrc/dsa_prefill.cu`): one KV head of 256 for 16 query heads, the KV cache in
  the engine's format (INT8 by default, or FP16). The indexer (4 heads of 128, keys in FP8 E4M3 with power-of-two
  scales) scores the cached tokens; each query row attends to its top 2048. Rows with 2048 or fewer visible tokens
  attend to all of them. Decode and verify select with a score, collect and finish kernel in one workspace per GPU
  (sized by the widest block table of the graphs). Prefill rows that see more than 4,096 keys select with a sampled
  threshold (`SEVENTY_DSA_SAMPLED`): the scores of 1/16 of the positions give each row a threshold a little below its
  2048th score, one pass over all keys keeps the keys at or above it, and the top 2048 of those are the selection,
  the same keys as with the scores of all keys (a row with too few or too many candidates selects again that way).
  Shorter prefills select in parts of at most 4,096 rows, with work buffers of at most 512 MiB
  (`PREFILL_SCORE_BYTES` in `seventy/ops/dsa.py`). On several GPUs, when the longest row of a prefill step sees
  more than 4,096 keys (`SEVENTY_NANO_SELECT_SPLIT`), each GPU selects the keys for its share of the rows, and one
  all-gather gives every GPU the selections of all rows. The selection is the same as on one GPU. Prefill attention
  with up to 8 query heads per GPU (every multi-GPU run) takes a narrow kernel (`SEVENTY_DSA_NARROW`): two warps per
  row, K and V loaded straight into the tensor-core fragments, one head tile; the output is bitwise that of the
  general kernel.
- Latent MoE (`seventy/model/latent_moe.py`, `csrc/latent_moe.cu`): the router (sigmoid scores, the top 10 of 512 by
  score plus bias, the picked scores renormalized and times 3.16), the latent down projection (3072 to 768, on every
  GPU), the routed experts (MXFP4 with one E8M0 scale per 32 values, squared ReLU, on the tensor cores), the RMS norm
  of the latent sum, the up projection (768 to 3072, split over the GPUs by latent columns) and the shared expert.
  The routed experts read the block input, so in steps of up to 64 rows they run on a side stream beside the mixer
  (`SEVENTY_NANO_MOE_OVERLAP`). Their FP32 latent sums cross the GPUs in the peer-to-peer all-reduce as rows of the
  hidden width.
- Weights: the attention, indexer, shared expert and dense FFN projections are BF16 masters with power-of-two block
  scales in the checkpoint. seventy keeps the masters in FP16 (`Checkpoint.has_masters`, `latent_moe.DenseFP16`).
  With `--nano-fp8` it rounds them to FP8 E4M3 with one E8M0 scale per 32 inputs (`Fp8BlockWeight`,
  `csrc/fp8_block.cu`), the values that Mistral's FP8 serving uses. The Gated DeltaProduct projections, the router,
  the latent projections and the output head are FP16. With `--dense-q8`, all of them except the router are Q8_0
  blocks on the same kernel. In prefill, the FP16 products (the Gated DeltaProduct input and output, the latent down
  and up projections, the indexer key and weight projection) give FP16 directly (`latent_moe.mm_fp16`: cuBLAS with
  FP32 sums, the FP16 reductions of split k turned off for the call). The bits are the same as those of an FP32
  product rounded to FP16.
- Small steps (up to 64 rows) launch fewer kernels: independent products share one launch (the router logits and the
  latent down projection, the sparse attention's QKV and indexer query; `SEVENTY_NANO_GROUP_GEMM`), the shared
  expert's down projection adds the routed output in its own launch (`SEVENTY_NANO_FUSED_ADD`), the latent up
  projection reads its columns of the normed latent in place, and the Gated DeltaProduct input projection of a verify
  step writes into the stash of the commit pass. Each gives the same bits as the separate launches and copies.
- The MTP layer starts its routed experts on a side stream beside its attention, as the blocks do
  (`SEVENTY_NANO_MTP_OVERLAP`), and the draft argmax of the NVFP4 draft head is one launch on its FP16 logits
  (`csrc/argmax_rows.cu`, all models; `SEVENTY_HEAD_ARGMAX`). The route and plan kernel has only the threads and
  shared memory that a call needs: a block of 1024 threads needed a whole SM and waited for the other streams.
- GGUF files (`seventy/gguf_nemochonk.py`): projections stay in their GGUF blocks (Q8_0 on the FP8 block kernel,
  the other types on the exact GGUF kernel of `csrc/gguf_gemv.cu`), and so does the output head (the MTP drafts
  use an NVFP4 copy of it). Routed experts of other types than MXFP4 (unsloth's UD files mix MXFP4, K-quants and
  i-quants by layer and projection) stay in their blocks and run on the exact GGUF kernel: `gguf_gemv` for steps of
  up to 64 rows (plan slots of 8 pairs), `gguf_moe_gemm` for prefill (slots of 64 pairs), with `relu2_clamp` between
  the two products. The exact kernel turns each run of 32 values into exact FP16 integers for the tensor cores and
  applies the scales in FP32; IQ1_S and IQ1_M go in as 8 grid +- 1 with the scale d (2 sc + 1) / 8. The i-quant
  experts (IQ1_S to IQ4_XS) load as 8-row tiles (`kernels.GGUF_IQ_TILED`, a byte permutation per 8 rows and block,
  `kernels.GGUF_IQ_PLANES`): each plane holds the bytes that the 32 lanes of the decode warp read, in lane order,
  so a warp reads 8 rows with one coalesced load per plane instead of 4-byte loads at 2-byte offsets (the prefill
  GEMM and the other kernels read the same tiles). Their decode products run on `gguf_iq_kernel`: the sums of
  `gguf_gemv_kernel` (the same W per type and k, so the same bits), and each warp loads its next weight step while it
  computes the current one. The fused gate, up and SwiGLU of the Qwen-family experts runs there for IQ1_S, IQ2_XXS,
  IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S when all steps fit in shared memory (`kernels.gguf_iq_swiglu_fused`: 6 or 8
  steps); otherwise the general kernel reads the tiles, but IQ2_XS gate and up stay in GGUF rows (on its tiles the
  general kernel was slower at 2 tokens). A global load completes
  after the loads issued before it, so the products read their activation rows from shared memory (staged per
  slot: all steps of products of 1 to 4 steps, with 8 row groups per block; chunks of 2 steps for longer products)
  or, for IQ4_XS (its value table takes 4 registers per lane), from global memory before the weight prefetch. Layers
  whose experts the CPU computes keep the GGUF rows (the CPU store is the copy that the GPU reads in prefill steps).
  Q2_K and Q3_K dense products of more than 16 rows (verify steps of 5 to 8 sequences) run in launches of 16 rows: the
  kernel variants for 17 to 32 rows of these types spill registers (`kernels.GGUF_SPLIT_ROWS`; the same bits).
- CPU experts (`--expert-compute cpu`; the store, the step and the numerics are in Mixture-of-experts models):
  `LatentMoE._cpu_sums` posts the latent rows; the CPU applies the clamped squared ReLU (the up product rounded to
  FP16 before it where the GGUF kernel rounds it) and returns the sums per token, which add to the GPU's before the
  latent norm. MXFP4 layers of GGUF files use the exact GGUF kernels in this mode (one host copy). One step of
  UD-IQ2_XXS on the CPU above: 0.78 to 0.85 ms per layer for 10 picks (about 70 % of the 28 GB/s; the IQ grid
  decoding is compute-bound) and 0.36 to 0.40 ms of GPU work between calls. `SEVENTY_CPU_EXPERT_GPU_SHARE`
  (experimental) lets the GPU read a share of the host experts at the same time.
- GPU expert pool of the CPU experts ("cache mode", `seventy/ops/expert_pool.py`, `csrc/expert_pool.cu`): in each
  CPU layer the GPU share of the experts is an LRU pool of slots (`SEVENTY_CPU_EXPERT_POOL`: `all` by default, a
  number of slots with the rest of the share resident on the GPU's own kernels, or `off` for the step above), and
  the CPU store holds every expert that is not resident (`memory.cpu_expert_pool`, counted by `offload_split` and
  `probe_weights` for the pool layers, `CpuExpertLayers.pool`). Only Nano's layers whose experts are in a form that
  the pool kernels read have a pool (`expert_pool.POOL_TYPES`: GGUF rows and the Q4_K and Q5_K tiles, which covers
  the published Nano builds; `memory.CPU_POOL_TYPES` for the plan); in the others the CPU computes every host pick
  (with a note); a layer without a GPU share (`--expert-offload 1`) has no slots and keeps the CPU step. With
  several GPUs, `pool_classify` gives the CPU local ids (the rank's experts start at `e0`) and the partial sums
  (`moe_latent_sum` of the rows) go to the all-reduce. Decoding steps (`LatentMoE._pool_normed`): `pool_classify` (one block)
  sorts the picks into resident ones, pool hits (a valid slot) and misses, writes the misses to the pinned pick
  buffer of the CPU step, writes the plan of the pool hits, stamps the hit slots and requests up to
  `SEVENTY_CPU_EXPERT_FILLS` fills per call (`SEVENTY_CPU_EXPERT_FILL_EVERY`: in every n-th call): each takes the
  least recently used slot that the call does not use and that is not filling, marks it filling and writes a
  request (layer, expert, slot) to a ring in mapped host memory. The CPU computes the misses at once in its host
  function (a layer with one row per pick: `out * weight`), the GPU computes the pool
  hits at the same time, `pool_merge` copies the CPU's rows among the GPU's, and `moe_latent_norm` adds all picks of
  a token in pick order. The filler (a host thread in the kernel library) takes the requests and copies the expert's
  rows from the store into the slot with `cudaMemcpyAsync` on its own stream (the copy engine; up to
  `SEVENTY_CPU_EXPERT_INFLIGHT` fills in flight), then sets the slot's valid flag with a 4-byte copy after the data.
  A filling slot is never read and never taken again until it is valid; a valid slot changes only in a decoding
  step's `pool_classify`, so prefill steps read the valid slots (`ExpertPool.prefill_pointers`) and the store for
  the rest with the GPU's GGUF kernels (the same bits either way). The pool kernels (`pool_rows_kernel`) compute an
  expert with the CPU kernels' numerics: the same integers, scales and mins per run of 32 values, the CPU's per-lane
  FMA order (4 threads per row; thread q keeps the CPU's lanes 4 q .. 4 q + 3, values l and l + 16 of each run), its
  horizontal sum (lanes i + 8, i + 4, i + 2, i + 1), the CPU's own table of the clamped squared ReLU for every FP16
  value (`seventy_cpu_experts_hidden_table`) and the product with the pick's weight. So at one pool setting the
  output does not depend on which picks the pool computes (history, fill timing), and with the default pool (no
  resident experts) not on an `--expert-offload` share below 1 in the layers that have a pool. Other settings can
  give other bits: with a number of slots below the GPU share, the rest of the share computes with the GPU's own
  kernels; `off`, a layer without slots (`--expert-offload 1`) and a layer of types without pool kernels add the
  GPU's and the CPU's sums of a token (`LatentMoE._cpu_sums`, another FP32 order). The AVX2 and AVX-512 CPU
  libraries give the same bits. The pool kernels also
  read the GPU's 32-row tiles of Q4_K and Q5_K (a half-warp stages its row's block in GGUF order). Tests:
  `test_expert_pool.py` (16 types and both row lengths bit for bit against the CPU row kernel, tiles, any split of a
  step between pool and CPU, fills in a CUDA graph, prefill pointers, the two CPU libraries).
- Expert disk tier (`--expert-disk`, GGUF experts of `moe.MoE` layers; `seventy/model/expert_disk.py`,
  `csrc/expert_disk.cu`): of each layer's offloaded experts (the share of `--expert-offload` and the `pool` slot
  experts) `round(off x share)` stay in the GGUF files. Each layer keeps the others in a host cache (plain memory,
  least recently used out, filled at load with the most used by the expert profile). All disk layers of a rank share
  ONE pinned staging bank of one layer's offloaded experts per host array: it is their host banks, with the
  host-memory path's `host_index` rows, pointer tables and `ExpertCache` struct. Before the plan of a decode step
  (`MoE._stage_disk`; such a layer routes and plans in two launches, the documented same result as one) and before the
  bank copy of a prompt step (`PrefillStage.acquire` with the step's ids, on the current stream, no prefetch of disk
  layers), the ids (and the cache's `slot_of`) go to pinned memory and a CUDA host function (`cudaLaunchHostFunc`,
  captured in the graphs, one job per argument set as `csrc/ple_stage.cu`) writes the rows of the experts that the
  step needs: decode steps the used experts in no GPU slot, prompt steps every used offloaded expert. A row comes from
  the host cache or from the file: an `O_DIRECT` read of the aligned span into a per-thread buffer (8 reads in flight,
  `SEVENTY_EXPERT_DISK_THREADS`; a disk reads faster with several requests in flight), then the conversion to the
  host-bank layout (as stored, Q4_KT/Q5_KT/Q6_KT tiles, Q6_K/Q8_0/IQ4_NL planes: the bytes of `kernels.gguf_tile_k`
  and `gguf_planar`). The kernels then read the same bytes through the same pointers as with every offloaded expert
  in host memory, so the replies are the same bit for bit. Nothing is written to the disk; the page cache is not used
  (`SEVENTY_EXPERT_DISK_DIRECT=0`: buffered reads that drop their pages). A failed read stops the engine with the
  reason before it uses the step (rank 0: `Engine.step`; worker ranks end their process from the host function).
  `memory.expert_disk_split` (host memory: the cached share, the staging bank, the read buffers) is the rule of the
  start check and the plan; `memory.disk_problem` the rule of the CLI, the engine and the panel. Tests:
  `test_expert_disk.py` (conversions against the load-time repack, the tier's rules, descriptors of a GGUF file),
  `test_expert_disk_plan.py`, `test_expert_disk_gpu.py` (a disk layer against the host-memory layer, bit for bit).
- Tensor parallel: the Gated DeltaProduct heads, the query heads of the KV head (the KV head and the indexer are on
  every GPU), the shared expert, the dense FFN and the vocabulary are split; the routed experts are expert parallel
  (512 / N per GPU). A block costs one all-reduce, two with an FFN. In steps of up to 64 rows on the peer-to-peer
  all-reduce, the latent sums go in the mixer's all-reduce (`SEVENTY_NANO_AR_LATENT`); other steps send them in a
  third all-reduce.
- MTP (`seventy/model/nemochonk_mtp.py`): one layer (sparse attention with its own caches and a latent MoE) drafts 3
  tokens per step. The drafts read an NVFP4 copy of the output head shard (`draft_head`); the target's head verifies
  them.
- GGUF (`seventy/gguf_nemochonk.py`): reads the model files (one file or split files) and the MTP layer (the last
  block of the model file, or `mtp-*.gguf`) under the names of the checkpoint and undoes llama.cpp's converter (the
  sublayer pattern from the head counts and FFN sizes, the Gated DeltaProduct rows and convolution taps in head-major
  order, the gates from their stored sigmoids, A_log from -exp(A_log), MXFP4 nibbles). DwarfStar's `mistral5` files
  keep the checkpoint's layout and are only renamed. MXFP4 experts become the checkpoint's NVFP4 stacks with no
  change of value (`mxfp4.nvfp4_scales`). A sublayer with a row that has no NVFP4 form (a group with values more
  than 17 exponents below the row's largest, `mxfp4.fits_nvfp4`; Mistral 5 Nano has one such expert) keeps its
  experts in MXFP4 blocks on the exact GGUF expert kernels (`latent_moe.mxfp4_block_experts`); experts of
  other types (unsloth's UD builds, K-quants, i-quants: a type per block and projection) stay in their blocks for the
  exact GGUF expert kernels (`latent_moe.gguf_expert_kinds`). The Q8_0 mixer projections and shared experts keep
  their blocks and run on the FP8 block kernel (`latent_moe.gguf_q8_weight`, `csrc/fp8_block.cu`); other GGUF types
  run on the GGUF kernels of `Linear`.
- API: `seventy/api/mistral_chat.py` and `seventy/api/tekken.py` encode chats as `mistral_common` does (Tekken
  tokenizer, `[MODEL_SETTINGS]` with `reasoning_effort`), and parse the replies (thinking, tool calls). The levels
  and the default come from `tekken.json` (`low`, `high`, `max`; default `high`). The default sampling is the
  model card's (temperature 1, top_p 1, min_p 0.005), which the speculative graphs sample exactly.
- Tests: `tests/nemochonk_reference.py` is an FP32 CPU oracle of the whole model and its MTP layer, checked against
  llama.cpp (the same greedy tokens on four prompts). `test_nemochonk_reference.py` (CPU), `test_nemochonk_gpu.py`
  (the first blocks against the oracle, verify and commit, CUDA graphs, long prefill), `test_nemochonk_tp.py`
  (3 and 4 GPUs against one), `test_nemochonk_gguf.py`, `test_nano_streams.py`, `test_gdp.py`,
  `test_dsa_kernels.py`, `test_latent_moe_kernels.py`, `test_latent_moe_layer.py`, `test_mistral_api.py`,
  `test_mistral_server.py`, `test_nano_vision.py` (the grid and the resize against `tests/nano_vision_reference.py`,
  the prompt spans, the tower on the GPU against the FP32 reference).

## Inkling 2 models

- Family `inkling2` (`seventy/families/inkling2.py`, `Inkling2LoopForConditionalGeneration`), text model
  `seventy/model/inkling2.py`. 24 layers; layers 6 to 17 (the core) run 3 times, so a token makes 48 layer visits
  (`Inkling2Config.visits`). The visits share the layer's weights; each visit has its own KV cache and convolution
  states (`Inkling2Config.cache_index`).
- Residual stream: the layers form blocks of 6. The input of each attention and MLP is a softmax mix, one query per
  input, over the normed block states and the current partial sum, with the input RMS norm after it (`mix_kernel`
  in `csrc/inkling_model.cu`: one CUDA block per token and query). Global layers mix 3 inputs (query, key, value),
  local layers 1.
- Loop passes 1 and 2: the block states of the pass before are the messages. A gate per input gives
  y = (1 - tanh(F u)) x + tanh(G u) m with u = D [rms(x); rms(m)] (rank 64): `gate_down_rows_kernel` (one warp per
  row of D) and `gate_up_kernel` (the last block of a row sums the squares of the row in a fixed order and writes the
  normed row).
- Attention (`csrc/inkling.cu`, `seventy/ops/inkling.py`): 20 local layers (window of 1,024 positions: a ring per
  sequence) and 4 global layers (5, 11, 17, 23: the paged cache). No RoPE: a relative position bias (a 16-value relative
  query per head times a [16, 1024] table), attention sinks, L2 clips of q, k and the relative query, an RMS norm of v,
  and log scaling of q and the relative query beyond 8,192 positions on global layers. Short convolutions (4 taps) on k
  and v (per-token taps on global layers) and on the attention and MLP outputs. On CUDA, the 40 local visits keep their
  rings (1,088 rows: the window and 64) in FP16. The 8 global visits keep the engine's KV format (INT8 with a scale per
  token and head by default, or FP16). `SEVENTY_INKLING_LOCAL_KV=kv` gives the rings the engine's format (A/B only). The
  FP16 rings add about 90 MB per sequence on one GPU (178 MB instead of 92 MB, a quarter of it per GPU on 4 GPUs) and
  1.8 to 3.4 % to the decode step at 2K tokens of context. A prep kernel applies the clips and convolutions and stores k
  and v; the attention kernels read 8 lanes per 128-byte key row on `mma.m8n8k4` and merge their splits in the kernel
  (counters). The warps of a KV head each keep their output in a tile of shared memory, and the output pass adds the
  tiles in warp order. The Inkling kernels add their partial sums in a fixed order (no atomic sums), so two runs of
  the same steps give the same bits (`tests/test_inkling2_repeat.py`). Steps of more than 64 rows per KV head
  (prefill) run in groups of 21 tokens. On the global layers, prefill steps of more than 21 new tokens per sequence
  run on the head-128 prefill kernel (`seventy_prefill_hd128`, with the relative bias and the sinks; see [MiniCPM5
  and dense Llama models](#minicpm5-and-dense-llama-models)), 14 to 16 % faster at 128K to 243K tokens on 4 GPUs.
  The q, k and v projections of a visit are one GEMM launch (`seventy_dense_gemm_wk_seg`) over one packed weight.
- MoE (`Inkling2MoE` in `seventy/model/moe.py`): sigmoid router plus bias, top 8 of 128, the picked scores
  renormalized and times 8 (`moe_route_sigmoid_plan`: route and plan in one launch); SiTU-GLU experts on
  `seventy_moe_mma` (NVFP4). The MXFP8 experts of layers 20 to 23 are FP16 on the GPUs (exact).
  `--expert-offload` moves a share of the experts of every layer (`Inkling2MoE.offloadable`: NVFP4 stacks, GGUF
  blocks, FP16 stacks) to host memory, as `moe.MoE` does: the expert cache in decode
  and verify steps, the prefill stage in prefill steps. Each layer of the core gets 16 slots for each of its 3 passes
  (`Family.expert_visits`; the extra slots take at most half of the GPU memory that the layer's offload frees), so
  that the picks of all passes of a token stay in the slots for the next token. The resident experts come from the
  built-in profile (`seventy/profiles/inkling-2-mini.json`). The stage copies the layers in the visit order of the
  loop (`PrefillStage` order), so that the turns from layer 17 back to layer 6 find their experts in a bank.
- Tensor parallel (`tp_problems`): each GPU keeps whole KV heads with their taps and convolutions and computes all
  their query heads (`split.head_split`), and keeps a part of the experts (`split.balanced`): on 3 GPUs 3, 3 and 2 of
  the 8 KV heads (9, 9 and 6 query heads) and 43, 43 and 42 of the 128 experts. The cache layout of each GPU has its
  own KV heads; the memory plan sizes the fullest GPU. All-reduce after the output projection and after the MoE. The
  mixes, gates and hidden-size convolutions run whole on every GPU. The vocabulary is the checkpoint's padded one; the
  padding rows get -inf logits. 1 to 4 GPUs.
- Drafters read the inputs of the visits 5, 23 and 41 and the final normed state (target_layer_ids 5, 23, 41, 48, as
  Mistral's vLLM fork). The DSpark drafter of `mtp.safetensors` (`seventy/model/inkling2_dspark.py`) runs whole on
  every GPU. Each draft takes the top 32 tokens of softcap(U + B) over the whole vocabulary (the fork's draft
  distribution; the restricted softmax is the draft probability of rejection sampling): each GPU gives the top tokens
  of its part of the vocabulary, and an all-gather makes them equal. With the top 32 tokens of U only (the earlier
  rule, `SEVENTY_DSPARK_CANDIDATES=base`), a token that the Markov bias lifts from outside them is never drafted:
  20 GSM8K problems, temperature 1, 7 drafts, every step verifies, 1 GPU: 2.92 tokens per verify step instead of 3.51
  (the DSpark number of the `incoai/Inkling-2-Mini-DFlash2` card: 3.52). The
  memory plan counts it whole on every GPU (`Family.own_drafter_whole`). Its block attention and ring writes run on
  the kernels of the DFlash2 drafter; in its block attention every block row sees the same context positions (the
  window before the block, `seventy_drafter_attention_step` with row step 0), as the fork's block decode attention.
  The Markov head context of each position goes to a ring of 128 rows per slot; of a longer write (after a prompt),
  only the newest 128 positions of each slot write their rows. Its global layer reads the last 4,096 positions
  (`SEVENTY_INKLING_DRAFT_WINDOW`); in the fork it reads the whole context. Teacher-forced on real target features
  (greedy replies to prompts of 18,030 and 45,530 tokens, 7 drafts), the whole context gives 5.43 and 4.53 accepted
  drafts per verify step, the window 5.25 and 4.67, so the ring keeps the window. It gives no confidences, so its verify
  rows do not adapt per step; the 32-row budget and the plain steps apply. tests/test_inkling2_dspark_reference.py
  compares it with an independent reference of the fork's drafter.
- Verify steps keep the new convolution inputs (`stash`) and commit only the accepted rows (`commit`).
- GGUF: `seventy/gguf_inkling2.py` maps llama.cpp's `inkling2_loop` names and undoes the converter's changes. Each
  expert projection keeps its type: NVFP4 blocks become the NVFP4 stack (exact, with the `.scale` factor as alpha),
  other blocks run on the GGUF kernels.
- API: `seventy/api/inkling2_chat.py` renders the checkpoint's template (reasoning effort as a system message) and
  parses the model's messages (thinking, text, JSON tool calls).
- Vision: `seventy/model/inkling_vision.py` ([Images and videos](#images-and-videos)).
- Exactness: against transformers in FP32 (the whole model, teacher-forced, 3 chat prompts, 214 positions), the top
  token agrees at 205 positions on 1 GPU and 207 on 4 GPUs. The largest difference is 0.28 nats (median 0.0025).
  With INT8 rings (`SEVENTY_INKLING_LOCAL_KV=kv`), the top token agrees at 203 positions on 1 GPU and the largest
  difference is 1.10 nats.
- Tests: `test_inkling2_reference.py` (6 and 12 layers against transformers, CPU), `test_inkling_attention.py` and
  `test_inkling_model_kernels.py` (kernels), `test_inkling2_chat.py`, `test_inkling2_gguf.py` (GGUF names and
  values), `test_inkling2_gguf_experts.py` (GGUF experts per projection type, CPU), `test_inkling_vision.py` (the
  grid, the limits and the checkerboard against transformers, the HTTP API, the tower on the GPU against
  `tests/inkling_vision_reference.py`).

## MiniCPM5 and dense Llama models

- Families `minicpm5` (`MiniCPM5MoEForCausalLM`, openbmb/MiniCPM5-15B-A2.5B) and `llama` (`LlamaForCausalLM` with
  heads of 128, such as openbmb/MiniCPM5-2B and -1B) share `seventy/model/minicpm5.py`: Qwen35TextModel's steps with
  attention layers only (`GatedAttention`: the query projection gives a query and a gate per head for MiniCPM5, a
  query only for Llama; RoPE on the whole head; no query or key norm) and RMS norms without an offset. MiniCPM5's
  first layer has a dense MLP; the others are `SigmoidMoE`: the router (sigmoid scores, the top 16 of 160 by score
  plus expert bias, the picked scores renormalized and times 3.66; decode steps run `moe_route_sigmoid_plan`, the
  router and the expert plan in one kernel) and an ungated shared expert (moe_finish with a gate logit whose sigmoid
  is 1.0).
- Attention for heads of 128 (`csrc/attention_hd.cu`): a prep kernel (RoPE, the KV cache writes), decode kernels for
  steps of up to 512 query rows per KV head (`DECODE_ROWS`: 32 new tokens for MiniCPM5-15B), and a prefill kernel
  (`csrc/attention_hd_prefill.cu`, below). The decode kernels split the context; a combine kernel merges the splits and
  applies the gate. The decode kernel of a step depends on the query rows per sequence and KV head (row r: new token
  r / group, query head r % group):
  - INT8 caches with blocks of a power of 2 tokens, 8 or more, up to 16 rows (the decode steps of MiniCPM5: 16 query
    heads per KV head): `decode_i8w_hd` (`csrc/attention_hd_warp.cu`). One block of 8 warps per split; each warp
    takes its own 32-key chunks with its own online softmax, and the block merges its 8 warps at the end.
  - The same caches, more than 16 rows (DSpark verify): the kernel is chosen per sequence on the GPU, so that one CUDA
    graph serves all context lengths. Sequences with fewer context keys than `attention_hd.VERIFY_FROM[new tokens]`
    run on `decode_i8w_hd` blocks per 16 rows (per-token blocks: one MiniCPM5 token, the keys up to that token,
    about one block per SM over the step). The other sequences run on `verify_i8_hd` (`csrc/attention_hd_verify.cu`:
    8 warps per group of 128 rows, 64-key tiles). Token counts without an entry run all sequences on `verify_i8_hd`
    above 32 rows.
  - These kernels take about one block per SM over all sequences, KV heads and row groups
    (`attention_hd.decode_splits`), and their combine kernel (`combine_w_kernel`) loads all used splits of a row at
    once (per-token rows: their own split count).
  - The same caches with 17 to 32 rows, and INT8 caches with blocks of 1, 2 or 4 tokens: `decode_i8_hd_kernel` runs
    the INT8 methods of `csrc/verify_int8.cu` (8 warps, 128-key tiles, K and V converted to exact FP16 integers while
    their fragments load, the scales applied to the scores and to P), in groups of 16, 32 or 64 query rows per block.
    One sequence gets about one block per SM in total, row groups included; more sequences get about two blocks per
    SM. In its combine kernel, each warp adds every 4th split.
  - Other caches: `decode_mma_hd_kernel` (4 warps, 64-key tiles).
  - Prefill (`seventy_prefill_hd128`, `attention_hd.prefill_mma`; INT8 or FP16 caches; optional output gate, sinks
    and relative bias): one block of 8 warps per 128 new tokens of a sequence, query head and key split. Each warp
    owns 16 rows. Q and P stay in registers. 64-key tiles are double-buffered in shared memory. INT8 keys and values
    become exact FP16 integers; the key scale multiplies the score columns and the value scale the P columns.
    Key splits merge in a combine kernel. At 8,192 new tokens on one GPU (8 query heads, 1 KV head, INT8), it takes
    19.8 ms at 32K tokens of context and 150.2 ms at 256K (57.8 and 369.6 ms on the earlier WMMA kernel; about 60
    TFLOPS). Its largest error against FP32 in MiniCPM5's last layer at 128K and 500K is 0.012 (WMMA: 0.45 to 1.37).
    MiniCPM5-15B-A2.5B BF16 on 4 GPUs: time to the first token 24.6 s at 129K tokens (47.7 s before), 98.3 s at 254K
    and 354.4 s at 500K.

  `SEVENTY_HD_DECODE=block` sends all steps on INT8 caches with blocks of a power of 2 tokens to
  `decode_i8_hd_kernel`. Against it, one stream of MiniCPM5-15B Q4_K_M on one GPU decodes 18 % faster at 32K tokens
  of context (180.5 instead of 153.1 tokens per second) and 7 % faster at 128K, with the same greedy tokens. With the
  DSpark drafter at 2K tokens, 4 streams give 650.8 instead of 613.3 tokens per second.
- Tensor parallel: the 32 query heads split over the GPUs; on 3 or 4 GPUs each GPU keeps a copy of the KV head that
  its query heads use (`seventy/split.py`). The experts split as for Qwen.
- DSpark drafters (`seventy/model/dspark.py`, `openbmb/MiniCPM5-15B-A2.5B-DSpark` and `-2B-DSpark`): one block of
  the anchor token and 6 mask tokens reads the target's hidden states of its tap layers from per-sequence rings (the
  last 4096 positions, `SEVENTY_DSPARK_WINDOW`) and gives 7 drafts with a Markov head over the top 32 target logits
  and a confidence per draft (`seventy_dspark_walk` in `csrc/dspark.cu`). With confidences, each speculative bucket
  has graphs for 2, 3, 4, 6 and 8 verify rows, and `SpecGraphs.choose()` takes the count with the most expected
  tokens per second of measured graph time.
- GGUF: `seventy/gguf_minicpm5.py` reads llama.cpp's `minicpm5_moe` files (attn_q and attn_gate interleaved back
  per head) and `llama` files (q and k rows unpermuted); `Checkpoint` picks the reader by the family of the file's
  architecture.
- API: `seventy/api/minicpm5_chat.py` renders the checkpoint's template with its bos_token; thinking is on when the
  prompt ends with "<think>\n"; tool calls are `<function name="..."><param name="...">value</param></function>`
  with CDATA values; the tool tags, special tokens in MiniCPM5's tokenizer, decode as text.
- Tests: `test_minicpm5_reference.py` (a small random model against transformers: CPU, GPU kernels, engine),
  `test_minicpm5_model.py` (the first layers of the real checkpoint), `test_attention_hd.py`, `test_llama_family.py`,
  `test_minicpm5_chat.py`.

## Correctness

- Most kernels have a PyTorch reference in `seventy/ops/reference.py`; the MoE, QSA, hyper-connection, PLE, GGUF,
  top-k and penalty kernels are checked against PyTorch definitions in their tests or modules. Kernel tests compare
  against them on small shapes that use little GPU memory.
- Model tests compare the full model against the `transformers` implementation (test dependency only) on the
  CPU, and against the output of a known-good server.
- Exactness proofs use one stream, where the engine is deterministic. With more streams, compare against a rerun
  of the same settings.
- Prefix cache: an entry keeps the state after a number of prompt tokens: one token before the end of a prompt (the
  prompt snapshot), at the end of a request, or where a prompt leaves a cached one (a branch entry). A request that
  starts from an entry has the state of a cold request whose prefill steps end at that token, bit for bit
  (`tests/test_prefix_branch_gpu.py`). Other step sizes (for example
  `--no-prefix-cache`, or another `--prefill-budget`) change the order of sums, and in a MoE model the experts of a
  token near a tie. Greedy outputs then go apart at the first near tie.
- GPU count: another number of GPUs splits each sum over other GPUs (another order of sums, and in a MoE model
  other experts for a token near a router tie), so greedy outputs go apart at the first near tie. Mistral 5 Nano,
  14 greedy requests (4 text, 10 with images) on 3 GPUs against 2 GPUs (`--expert-offload 0.25`) and 4 GPUs:
  5 and 3 replies the same. At each split the top two tokens of the 3-GPU run are at most 0.21 nats apart; on
  the common prefixes the gap between the top two tokens moves by 0.03 to 0.04 nats on average where it is below
  0.5 (at most 0.50). Experts in host memory do not change the output: 3 GPUs give the same replies to 3 text
  requests (128 tokens each) with and without `--expert-offload 0.25`. The FP16 vision tower of Mistral 5 Nano
  gives outputs 0.6 to 2.4 % apart on 1 to 4 GPUs, so replies to images move more than text (mean gap move 0.074
  to 0.075 against 0.048 to 0.066). With `--vision-precision fp32` (outputs within 1.3e-4 on 1 to 4 GPUs) images
  move as text does (0.050 to 0.052), and 4 GPUs give the same reply as 3 GPUs for 6 of the 14 requests.
- Speed claims come from step timings in the real server, never from microbenchmarks alone.
