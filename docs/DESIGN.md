# seventy design

seventy is an inference engine for one GPU generation, NVIDIA V100 (sm_70), and several model families. This page
is the reference for the code layout, the model families, the numerics and the memory model.

## Scope

| Area | What seventy does |
|---|---|
| Architectures | Qwen: `Qwen3_5ForConditionalGeneration` (Qwen3.8-27B, dense Qwen3.5), `Qwen4ExpForConditionalGeneration` (Flash-Next), `Qwen4MoeForConditionalGeneration` (Qwen4-35B-A3B). `NemoChonkForCausalLM` (Mistral 5 Nano). `Inkling2LoopForConditionalGeneration` (Inkling 2). `MiniCPM5MoEForCausalLM` and `LlamaForCausalLM` with heads of 128. |
| Weights | NVFP4 (compressed-tensors, ModelOpt; weight-only), FP8 and MXFP8 (also per-channel FP8 beside NVFP4 in compressed-tensors `mixed-precision`), Mistral's format (MXFP4 experts, BF16 masters with FP8 block scales), BF16 and FP16 (computed in FP16), GGUF. |
| Speculative decoding | DFlash2 drafters, DSpark drafters, or the model's MTP layer. |
| GPUs | V100 16 GB and 32 GB; 1 to 4 GPUs in tensor parallel (8 not tested); NVLink or PCIe. |
| API | OpenAI-compatible HTTP: chat and text completions, tokenize, models, Prometheus metrics. |
| Control panel | Start (Guided and Advanced) with the memory plan, Models, dashboard, engine log, crash reports, automatic restart. |

## Stack

- Python 3.12 and PyTorch 2.10 for CUDA 12.9: the last toolkit for sm_70. Driver branch 580 is the last for Volta.
- The kernels are CUDA C++ in `csrc/`, built into one library, `libseventy_kernels.so`, with a C ABI. Python loads it
  with `ctypes` and passes device pointers and the current stream. The library does not link PyTorch or Python, so
  one wheel (`py3-none-manylinux_2_28_x86_64`) serves any Python 3.12 build of the pinned PyTorch. It links the
  shared CUDA runtime of PyTorch.
- The CPU expert kernels (`csrc/cpu/`, C++ with POSIX threads) build into `libseventy_cpu.so` (AVX-512) and
  `libseventy_cpu_avx2.so`; `seventy/ops/cpu_experts.py` loads the one that the CPU flags allow.
- `cmake/glibc_check.cmake` checks the glibc symbols of every shipped library against the wheel tag.
- No Triton, no `torch.compile`: no compile caches. Decode and verify steps run as CUDA graphs.
- A speculative step has a CUDA graph per batch size up to 64 rows. Each sequence verifies the whole drafter block
  until the step has 32 rows; beyond, each verifies fewer drafts (at least 4 rows). Each bucket also has a plain step
  (one row per sequence) and a one-row step that drafts again. `SpecGraphs.choose()` takes the option with the most
  measured tokens per second, with a margin before it changes. The tokens per sequence leave out sequences that a
  token limit or a stop token cuts in the step, and the step after a prefill step gives no time (it runs slower
  whatever its option). Every 32 steps a recheck measures another option again: in speculative steps the plain step
  only while it can change the choice (`PLAIN_LEAD`, `PLAIN_DRIFT`). When a bucket goes into plain steps, the average
  of tokens per sequence starts a plain mean again in which the old average counts as one step, so the k-th recheck
  weighs at least 1 / (k + 1); the mean goes on after the switch back until it holds 100 sequences. Larger batches
  replay plain decode graphs. Requests that the graphs do not take verify on the host
  (`seventy:spec_host_steps_total` counts them by reason).
- PyTorch gives tensors, the caching allocator, cuBLAS, NCCL and CUDA graphs.

## Code layout

| Path | Contents |
|---|---|
| `csrc/` | CUDA kernels and the C ABI (`seventy.h`); `csrc/cpu/` the CPU expert kernels. |
| `seventy/config.py` | Model configuration: parse, check, derive sizes. |
| `seventy/families/` | One module per model family ([Model families](#model-families)). |
| `seventy/checkpoint.py` | safetensors index, tensor lookup, slices for tensor parallel. |
| `seventy/split.py` | How tensor parallel divides heads, MLP and vocabulary, also unevenly. |
| `seventy/nvfp4.py`, `seventy/mxfp4.py` | The NVFP4 and MXFP4 formats and the layouts of the GEMM kernels. |
| `seventy/gguf.py` | GGUF files: header, memory-mapped blocks, dequantization; family readers `gguf_nemochonk.py`, `gguf_inkling2.py`, `gguf_minicpm5.py`. |
| `seventy/mapped.py` | Parallel reads of the memory-mapped GGUF files. |
| `seventy/ops/` | One Python function per operation with a kernel path; PyTorch references in `reference.py`. |
| `seventy/model/` | Text models, MoE MLPs, vision towers, DFlash2, DSpark and MTP drafters. |
| `seventy/multimodal.py` | Image and video rules of each family. |
| `seventy/engine/` | Scheduler, KV and state cache, model runner, sampler, speculative decoding, workers. |
| `seventy/api/` | HTTP server, request fields (`fields.py`), chat encodings, tool-call and reasoning parsers. |
| `seventy/hub.py` | Model names: a folder, a model ID, or a GGUF variant `OWNER/NAME:VARIANT`, which becomes the same folder of links that the panel's Download makes. |
| `seventy/panel/` | Control panel server and web UI. |
| `tests/`, `bench/` | CPU, kernel and model tests; speed sweeps and charts. |

## Model families

Each family is one module in `seventy/families/` with a `Family` subclass and a `FAMILY` instance;
`FAMILY_MODULES` lists the modules. The registry imports no PyTorch, so the panel and the memory model use it too. The
engine, the memory model, the API process, the panel and the GGUF reader ask the family instead of assuming Qwen.

| Family | Architectures | GGUF architectures | Text model |
|---|---|---|---|
| `qwen` | `Qwen3_5ForConditionalGeneration`, `Qwen4ExpForConditionalGeneration`, `Qwen4MoeForConditionalGeneration` | `qwen35`, `qwen4exp` | `model/qwen3_5.py`, `model/qwen4_exp.py` |
| `nemochonk` | `NemoChonkForCausalLM` (`params.json`) | `nemochonk`, `mistral5` | `model/nemochonk.py` |
| `inkling2` | `Inkling2LoopForConditionalGeneration` | `inkling2_loop`, `inkling2` | `model/inkling2.py` |
| `minicpm5` | `MiniCPM5MoEForCausalLM` | `minicpm5_moe` | `model/minicpm5.py` |
| `llama` | `LlamaForCausalLM` with heads of 128 | `llama` | `model/minicpm5.py` |

A family declares how it recognizes and parses a checkpoint (`recognizes`, `parse`), its kernel and split limits
(`kernel_problems`, `split_counts`, `max_gpus`), its text model, its cache layout, its MTP drafter, its chat setup
(tokenizer, renderer, reply parser), its vision tower and probes, its expert options (`expert_offload`,
`cpu_experts`), its panel details and its GGUF readers.

The cache layout (`families.CacheLayout`) lists for each cache index (a layer, an MTP layer, or a pass of a looped
layer) its KV caches (`KVSpec`) and per-sequence states (`StateSpec`: `recurrent`, `window` or `positional`). A
windowed cache is a ring of `window + 64` rows per state slot. The engine cache (`seventy/engine/cache.py`) and the
memory model (`seventy/memory.py`) use the same layout.

| Family | Cache of each cache index |
|---|---|
| `qwen` | Gated DeltaNet: `conv`, `ssm` (FP32). Attention: `attn`; Qwen4-Exp adds the indexer keys `pooled`, `idx_ring`, `ple_conv`, `positions`, `ple_tokens`. |
| `nemochonk` | `M` blocks: `gdp_conv`, `gdp` (FP32). `*` blocks and MTP: `mqa` and the indexer keys `index`. |
| `inkling2` | Every layer visit: `local` (window 1,024) or `global` KV, and the states `conv_k`, `conv_v`, `conv_attn`, `conv_mlp`. |
| `minicpm5`, `llama` | `attn`. |

## Processes

```
panel (no GPU)  ──starts, watches──>  engine: one process per GPU (rank 0 schedules)
                                          ^
API server process ──requests/tokens──────┘
```

- The panel never touches a GPU. It starts the engine, reads its metrics, writes crash reports, and restarts it with
  the last good settings.
- Rank 0 owns the scheduler and sends each step's plan to the other ranks; all ranks run the same step on their
  shards.
- Uneven splits (3 GPUs, `seventy/split.py`): the MLP and vocabulary split in 64-column units; grouped heads split by
  query head, and each GPU keeps the KV heads that its query heads use.
- The API server is a separate process, so tokenizing and parsing never delay a GPU step.
- Without peer-to-peer access every all-reduce uses NCCL; a failed peer check at start does the same. The waits of
  the peer-to-peer all-reduce end after a timeout with an error. A failing GPU process writes its reason to a shared
  host page, and every process aborts its NCCL transfers.
- Slower paths (`seventy/fallbacks.py`) are reported once with their reason; `/info` gives them as `fallbacks`.

## Control panel

`seventy panel` (default 127.0.0.1:8270) runs while the engine is stopped.

- Home: `--home`, `$SEVENTY_HOME`, `$XDG_STATE_HOME/seventy` or `~/.local/state/seventy` (mode 700): settings, a run
  folder per start, error reports, measured memory profiles, the dashboard history (`history.sqlite`).
- Web UI (`seventy/panel/webui/`): `system.css`, `app.css`, `app.js`, `models.js`, `start.js`; pages have addresses
  (`#start/guided`, `#models/installed`, `#dashboard`, ...).
- Guided (`seventy/panel/guided.py`): five choices in one sentence (model, GPU count, use, speed or exactness,
  thinking). `POST /api/guided` gives the settings of each choice with its plan.
- Advanced: every engine option in seven sections; a value that differs from Guided is an override with Remove. A
  field that does not apply stays in place, disabled, with the reason.
- Plan: the planner predicts the KV cache with the engine's memory model. Before a first start, a probe
  (`seventy/probe.py`) loads the first layers of each kind, the embeddings, the head, the vision tower and the MTP
  layer on GPU 0 and measures them; the planner scales the result. After a start it uses the engine's measurement.
- Plan speed: the byte counts that the planner takes from a checkpoint's file headers (`seventy/folder_cache.py`)
  stay cached per state of the folder's files (name, size, time of change and inode of each file); a changed file
  makes them read again. The panel plans nothing in the background: a page plans what it shows when the user opens
  it, and the results stay on disk (`seventy/panel/fitcache.py`, in `fit-cache/` of the panel's home): the GPU columns
  of an installed model until its files or its default drafter change, a Hub check for 7 days. The Start page draws
  before the rows arrive and fills them in their places.
- Models page: Recommended (`models.RECOMMENDED`; the rows of `catalog_rows.json`, computed before the release from
  `catalog_facts.json` for 32 GB and 16 GB V100s; Refresh on the Settings page reads the headers of a build whose Hub
  revision changed), Find and import (Hub check, folder check, search), Installed (Remove, Check for updates). Every
  tab has the same columns; a host-memory column compares what a build needs in host memory with the free memory.
- Remove (`seventy/panel/removal.py`) deletes only model folders and cache repositories, never an added folder, a
  folder above one or a link, and not while the engine, the saved settings or a download uses the model.
- GGUF build parts (`models.part_of`): a GGUF download puts the base model's configuration and tokenizer (and an
  MTP file of another repository) into the cache. Such a cache repository is a part of the builds that link to it,
  not a model: the Installed tab shows it as a line of each build. Remove of the last build that links to it takes
  it, Remove of the repository alone is refused, and Remove of a base model that is installed with its weights
  keeps the files that builds link to.
- Updates (`seventy/panel/updates.py`, `seventy update-model`): the hash of each cached file is its blob name, so the
  check reads no model file. The update downloads the changed files into a staging folder, checks each hash, then
  moves the snapshot in one rename; a failure changes nothing. `seventy/inuse.py` locks keep updates and engines
  apart.
- Hub requests: only Check, Search, Download, Check for updates and Update reach the Hub.
- Stop: SIGINT to the API process, which stops the engine and its workers; SIGKILL after a timeout.
- Crash: an unexpected exit, a dead worker or repeated failed health checks. The panel writes a report and starts
  the last good settings again (at most 3 times in 10 minutes).
- Access: the panel answers only Host headers that no web site can point at it (an IP address, a name without a
  dot, a local-network name), and refuses cross-site POSTs (Origin or Referer). The engine's API key goes to the
  engine in its environment and is kept in `api_key` (mode 0600).
- Home files are written to a temporary file and renamed. A damaged file is kept as `NAME.damaged-TIME`, and the
  dashboard lists it as a panel problem.
- Check of a repository: reads `config.json` (or `params.json`), the file list and the safetensors index, never a
  weight file. A GGUF repository lists its variants from the file names; Download reads the headers of the chosen
  variant only.

## Numerics

| Quantity | Format |
|---|---|
| Activations, residual stream | FP16. FP32 streams: Mistral 5 Nano, Qwen4-Exp hyper-connections, Inkling 2 |
| Norms, softmax, rotary, gates, logits | FP32 math |
| NVFP4 weights | E2M1 with E4M3 scales per 16 values and an FP32 scale per tensor; dequantized to FP16 in the GEMM |
| MXFP4 weights | E2M1 with an E8M0 scale per 32 values; on the tensor cores |
| GGUF block weights | in their blocks on the exact GGUF kernels; NVFP4 blocks as NVFP4 weights of the same values (the scale bytes as ggml reads them), also where one projection fuses them with other types |
| FP8 block weights | E4M3 with an E8M0 scale per 32 inputs |
| BF16 weights | converted to FP16 at load |
| Norm weights | FP32, the `1 + w` offset folded in at load |
| Gated DeltaNet and Gated DeltaProduct states | FP32 |
| KV cache | INT8 (`int8`, `int8g32`, below) or FP16; Inkling 2 local rings FP16 |
| Indexer keys (Mistral 5 Nano) | FP8 E4M3 with a power-of-two scale per token |
| Vision towers | FP16 weights and GEMM inputs, FP32 residual stream; `--vision-precision fp32` for Mistral 5 Nano |

KV cache formats (`--kv-cache-dtype`, `Family.kv_formats`, `Family.kv_dtype_default`; with LoRA adapters
`Family.lora_kv` when the family sets it, through `Family.start_kv_default` and `Family.start_kv_problem`):

- `int8` (the default of most models): one FP32 scale per token and KV head, `max |x| / 127`. A few large channels of a
  head set the step for all of its values.
- `int8g32` (Qwen4-Exp models, Qwen4 MoE and Flash-Next, and their default): one BF16 scale per 32 values of each head.
  `scale = max |x| / 127` of the group, rounded to BF16 (nearest even); `value = round(x / scale)` with the rounded
  scale, clamped to +-127 (`seventy_attn_prep_grouped`: one warp per group). The rounded scale is the one that the
  values use, so its precision costs nothing; BF16 has no subnormal scales. Scales `[.., hkv, 256 / 32]` beside the
  values: 544 instead of 520 bytes per token and KV head (keys and values, head 256). The sparse attention
  (`csrc/qsa.cu`) keeps the keys and values INT8 in shared memory: the tensor-core kernel sums each warp's two
  32-value key groups apart and scales them before the warps' sum, and gives the values of each 32-value output tile
  their group's scale with the probabilities (one FP16 rounding). Measured on Qwen4-35B-A3B NVFP4 (attention output
  against FP16 keys and values, 48 multiple-choice prompts, median layer; bytes per token and KV head): one scale per
  head 1.35 % (520), per 64 values 0.76 % (528), per 32 values 0.58 % (544), per 16 values 0.44 % (576); one FP16
  rounding of the output 0.02 %. Flash-Next (a GGUF IQ4_XS build, median of its 12 attention layers, one GPU): one
  scale per head 1.65 %, per 32 values 0.94 %, per 16 values 0.76 %; the values carry most of the error.
- `fp16`.

## Sampling in the graphs

- The decode and speculative graphs sample on the GPU. Each rank keeps, per state slot, the count of each token of
  its vocabulary shard and a flag per prompt token; one kernel applies the repetition, frequency and presence
  penalties between the LM head and the top-k. With a penalty window, the host sends the tokens that leave it. A
  thinking budget forces its closing tokens in the same kernel.
- Each decode step fills its inputs with one asynchronous copy from one of two pinned host buffers.
- Outside the speculative graphs, the device sampler takes rows of top_k 1 to 64, and rows of min_p alone or top_p
  alone when the top 64 tokens hold the result. Other rows take the host sampler.
- The speculative graphs take rows of top_k 1 to 64 and rows of top_k 0 over the whole vocabulary (`FullVocab`,
  `csrc/vocab_sample.cu`): the step keeps the target distribution exactly. top_p becomes a min_p floor at the last token
  of the nucleus (`nucleus_floor`; radix passes in `csrc/nucleus.cu` when the top 64 do not hold it). On tensor-parallel
  ranks, a second graph without this work runs when no row needs it (0.10 to 0.20 ms less per step on 2 and 4 GPUs);
  one GPU keeps one graph. CUDA keeps the memory of a graph's nodes after the graph is freed and gives it to later
  graphs, so the profile run captures one graph per key and measures it, and the start captures the second set only
  when its memory leaves the same streams and KV target (`Engine._narrow_set`; Flash-Next with MTP and an `int8` KV
  cache on three 32 GB GPUs: 278 MiB, 2 streams at the full context instead of 8). Logprobs come from a logprob
  graph that computes the raw logits again.
- Host-path requests (`sampling.host_only`: llama.cpp's samplers, `repeat_last_n`, `allowed_token_ids`, `bad_words`,
  `logprob_token_ids`) take the host sampler and the host verify path. `seventy/engine/chain.py` ports llama.cpp's
  sampler chain; mirostat and adaptive_p state lives in `Request.sampler_state`.
- `seventy/api/fields.py` lists the fields each endpoint takes or refuses, with the neutral value and the reason.
- Small all-gathers on several GPUs use the peer buffers (`seventy_ar_gather`) instead of NCCL.
- The peer-to-peer all-reduce sums the GPUs' values in GPU order in FP32 and rounds once. Other all-reduces
  (`all_reduce_sum` in `seventy/parallel.py`) take NCCL's: the same sums on every GPU and for the same steps, about
  half the time of an ordered form on prompt steps. In the row-invariant mode's decode and verify steps NCCL only
  moves bytes and each GPU adds as the peer-to-peer kernels do (`ordered_all_reduce`), so a row's sum does not
  depend on the other rows. Its prompt steps hold one request's chunk, cut by the prompt's length and the prefill
  budget only, and take NCCL's sums (`parallel.prompt_step`): the same request on the same settings gets the same
  bits.

## Constrained decoding

- `response_format`, the grammar fields and `tool_choice` become a grammar of the whole reply
  (`seventy/api/grammars.py`) in llguidance's Lark syntax: the reasoning, then JSON of the schema or the tool calls in
  the family's format, with control tokens by id. The call grammars follow llama.cpp's chat parsers. tool_choice
  `auto` starts the grammar at the call tag (after `</think>` when thinking).
- The engine (`seventy/engine/constrain.py`) builds the llguidance tokenizer and each matcher on worker threads.
  `constrain.fill` computes the masks of all constrained rows of a step at the same time on llguidance's executor.
  For a verify block it walks the drafts, writes each row's mask and rolls back; the first refused draft ends the
  block.
- Qwen XML string arguments: the mask depends only on the lexeme state, so `TextValues` keeps the masks of the
  current value by state.
- Host steps: the masks set refused logits to -inf before the sampler (`constrain.MaskStage`, a pinned buffer that
  the token-mask kernel reads).
- Speculative graphs: the penalties kernel reads a mask row per logits row from the mask board
  (`constrain.MaskBoard`, page-locked memory that every rank maps). The graph starts before the masks exist; rank 0
  writes them during the forward pass and then the step number, and each graph waits for that number just before
  the penalties (`seventy_wait_host_value`). A wait that times out writes an abort word and the engine stops.
- The API server checks the finished reply against the format.

## Same tokens across steps

Three things make a reply depend on its steps: random numbers per step, sums whose order depends on the step's
shape, and rows that other steps computed (the prefix cache).

- Keyed sampling (`seventy/engine/noise.py`): a seeded row takes the argmax of logit / T + G(seed, position, token),
  with G a Gumbel number from a counter hash. Plain, verify, host and whole-vocabulary paths give the same token. A
  verify step accepts a draft only when it equals that token (drafter-invariant speculative decoding, Daliri, Musco
  and Suresh, 2024). Seeded rows without top_k, top_p or min_p get their tokens from one launch for all rows
  (`csrc/vocab_sample.cu`: one block per row and chunk of 4,096 tokens; a 64-bit atomicMax of the value order and
  the token keeps the largest value and the smallest token of equal values).
- Default mode, one stream: a verify step (at most 8 rows) gives each row the bits of a plain step where every
  kernel of the step keeps a row's sums for 1 to 8 rows: 16-bit row-major weights (`kernels.dense_rows`: k in
  chunks of 256 per warp in turn, lanes in k order, a fixed lane and warp reduction; 0.39 to 0.95 of the cuBLAS time
  at 1 to 8 rows on Qwen4 and 27B shapes), packed 16-bit weights (`dense_gemm`, one launch shape up to 16
  rows), NVFP4 (one configuration up to 8 rows), FP8 (up to 16 rows) and FP8 block weights (up to 8 rows), the
  exact GGUF kernels, QSA attention (fixed parts of 64 entries up to 8 rows), DSA attention (up to 64 rows), the
  peer-to-peer all-reduce (one block per row). The decode attention of heads of 256 (Qwen3.5-family full attention),
  of heads of 128 and of Inkling 2 splits the keys by the step, so on those models a verify row can differ from its
  plain row. `--exact-drafts` (`kernels.EXACT_ATTENTION`, steps of one sequence) takes their row-invariant kernels
  below in the default mode; they are slower in some steps (`docs/ADVANCED.md`, Drafters). Plain steps of one
  sequence of the Qwen3.5 family take `canon_attention` also by default (`qwen3_5.canon_step`: 0.77 to 0.89 of the
  time of `verify_attention` on one V100 at the 27B layout on 4 GPUs), so with `--exact-drafts` a drafter keeps
  the reply of the default settings; heads of 128 do the same (`decode_tokens` of one token gives the bits of the
  default decode launch of one sequence, in CUDA graphs and outside them: the kernel takes a sequence's split count
  from its own key count, and a merge of empty splits adds nothing), and Inkling 2 too (its verify rows run as
  sequences of one token with the split count and block shape of a plain step: `inkling.token_attention`). FP32 MoE
  routers take `kernels.router_rows` (the kernel of `dense_rows` on FP32 weights).
- Row-invariant mode (`--repeatable`, `kernels.ROW_INVARIANT`) gives a row the same bits in any step of 1 to 64
  rows, as a graph or a host step. `--exact-drafts` with several streams takes the mode with `kernels.PROMPT_DEFAULT`,
  where these are the bits of the row in a decode step of one sequence at the default settings (the launches of 1 to
  8 rows above, which keep a row's sums). `--repeatable` alone takes, per product, the launches with the least time
  over 1 to 64 rows that keep a row's bits; they can give other bits than the default settings:
  - Heads of 256 split a row's keys into aligned ranges sized by the row's own key count and merge them in order
    (`csrc/verify_int8.cu`): the SMs per KV head as the most ranges (`kernels.canon_ranges`) and the fewest whole
    64-key tiles per range that give at most that many (`verify_canon_level`), so one sequence fills the GPU.
  - Inkling 2 with `--exact-drafts` runs each row of a step as a sequence of one token with the split count and block
    shape of a plain step of one sequence (`inkling.token_attention`, its layout made once per step:
    `step_token_rows`); the kernel takes the ranges from those and the row's own key count, so a row gets the bits of
    the default plain step. With `--repeatable` it takes the canon form (`canon` = `inkling.CANON_RANGES`: key ranges
    from the row's own position, read once for the rows of a KV head). One V100, 8-token verify steps of one sequence
    against the default attention: token form 1.59 / 1.84 / 1.89 / 3.07 times at 2K / 8K / 32K / 128K tokens, canon
    form 2.02 / 1.61 / 1.41 / 1.14 times; plain steps: token form 1.0 times, canon form up to 1.6 times.
  - Heads of 128 run each new token of a verify step as a decode step of one token by default
    (`attention_hd.decode_tokens`; `SEVENTY_HD_ROW_INVARIANT=ranges` selects the key ranges): MiniCPM5 with its
    DSpark drafter on one V100 decodes 0 to 8 % faster at 1.5K to 24K tokens of context and 32 % faster at 100K.
  - GEMMs take one launch form for every step. Both modes: NVFP4 with k of at least 512 the 8 k ranges of the launch of
    1 to 8 rows for any rows (`nvfp4_gemm_rows`; above 40 rows two launches at once on side streams, 0.82 to 0.998 of
    the time of one launch; one V100: up to 1.5 times the default at 9 to 64 rows), packed 16-bit weights the launch
    shape of 16 rows, Qwen4's FP16 hyper-connections the fused kernels in launches of 16 rows (9 to 16 rows reduce in
    two groups of 8; up to 4 launches at once on their own side streams and split workspaces,
    `HyperConnection._parts`: 0.69 to 0.92 of the time of the launches one after another at 17 to 64 rows; one V100:
    0.95 to 1.2 times the default path at 9 to 16 rows, 2.5 times at 64), the FP8 block GEMM the configuration of 8
    rows.
    `--exact-drafts`: row-major 16-bit weights and FP32 routers `dense_rows` in launches of 16 rows
    (`kernels.dense_rows_parts`; one V100: up to 1.5 times the cuBLAS time at 9 to 16 rows, up to 3.8 times at 64
    rows), NVFP4 with k below 512 launches of 8 rows, the Q8_0 hyper-connections the fused kernels in launches of 16
    rows, also at once (1.3 to 1.9 times the default path at 9 to 16 rows, 3.8 times at 64), the GDP decode kernel
    the split count of one sequence. `--repeatable`: row-major 16-bit weights and FP32 routers cuBLAS on 64 rows
    (`kernels.pad_rows`), NVFP4 with k below 512 `nvfp4_gemm_rows` (one V100: 1.1 to 5.3 times faster than launches
    of 8 rows at 1 to 64 rows), the Q8_0 hyper-connections `hc_down_q8_mma` and `hc_up_q8_mma` (1.0 to 3.7 times
    faster than the fused launches from 4 rows on, 0.6 to 0.9 times at 1 to 2 rows), the GDP decode kernel 2 blocks
    per head. Other cuBLAS products get 64 rows (`kernels.pad_rows`), and Qwen4's hyper-connection products in prompt
    steps run in launches of 256 rows (`mm_rows`).
  - A prefill step holds one prompt and starts at multiples of the prefill budget; a request reuses a prefix entry
    only when the entry holds the rows that it would compute itself (`Scheduler.exact_entry`).
  - A preempted request computes its output positions again as decode rows (`Plan.replay`).
  - A forward pass holds at most 64 rows: a decode step of more rows runs as parts of 64 rows each
    (`engine.step_parts`, also without CUDA graphs). The sequences of a decode step do not depend on each other, so
    a sequence gets its bits at any number of streams. Drafts are verified only in steps of at most 64 rows
    (`Scheduler.max_step_rows`). The engine refuses models that the mode does not cover
    (`Family.row_invariant_gap`).
- `--exact-drafts` with several streams (`engine.exact_drafts_mode`): on a model that the row-invariant mode covers
  (every family today) the engine sets the mode with `kernels.PROMPT_DEFAULT`. Decode and verify steps take the
  row-invariant launches (the bits of a decode step of one sequence at the default settings); prompt steps and the
  vision tower take the default launches (`kernels.prompt_launches`, the prefill message tells the workers), and a
  prefill step holds the chunk of one request, cut as alone (`Scheduler.single_prefill`, `exact_reuse`). So each
  request gets the tokens that it gets alone at the default settings. With `--gguf-int8` every decode and verify step
  takes the int8 configs of a 1-token step (`kernels.int8_tokens`; dense products in launches of up to 8 rows): a
  config, the exact kernel and llama.cpp's int8 products give a pair the same bits in any plan (`--repeatable` keeps
  the exact products). One V100, the table's shapes at 2 to 64 tokens: 0.92 to 1.10 times the step's own config.
- More than 64 streams (both modes, with CUDA graphs): the largest decode graph holds 64 rows, so a decode step of
  more rows runs as whole parts of 64 rows on the graphs, the streams beyond the last whole part wait, and the ones
  that ran longest ago go first in the next step (`engine.step_parts`, `Request.ran`). Each part reads every weight,
  so a part of fewer rows would give fewer tokens for much of a part's time. Drafts are not verified in such steps
  (`Scheduler.max_step_rows`). The parts are pipelined (`Engine._decode_parts`): the step queues the graph of each
  part before it reads the tokens of the part before it, so the host work of one part runs while the GPU computes
  the next. The sampler's device work of a part runs before the next part (`sampling.sample_start`), and the rows
  that the host sampler reads later are copied out of the graph's output buffer first; the speculative graphs copy
  each part's outputs to host tensors of that part (`SpecGraphs.to_host_start`).

## Images and videos

- The API process fetches (`data:` or `http(s):`), decodes and resizes each image. The prefix cache matches image
  tokens by a digest of the pixels.
- The engine encodes an image on every rank before the first prefill chunk that reaches its tokens; the vision tower
  splits over the ranks. Rank 0 broadcasts the pixels.
- At most one sequence keeps an image's embeddings from one step to the next: a chunk that would end inside an image
  while another sequence keeps one stops before that image (`Scheduler._image_cut`), and a preempted request gives
  its embeddings back. No prefix-cache entry ends inside an image (an abort, a preemption or a snapshot there keeps
  none: `Scheduler._ends_in_image`), so no request starts a step inside an image that it does not hold. A prompt step
  then holds the images inside its chunks and two more, as the activation reserve counts them
  (`memory.pending_image_bytes`).
- The towers of Mistral 5 Nano and Inkling 2 attend with `csrc/dense_attention.cu` (block-diagonal, FP16 operands,
  FP32 sums); `SEVENTY_VISION_ATTN=sdpa` selects PyTorch's SDPA.
- `Family.vision_probes` gives the largest image; the engine keeps its peak memory free.
- Videos (Qwen): OpenCV decodes frames at 2 per second; each pair of frames is one group with a timestamp.
- Qwen: the checkpoint's `preprocessor_config.json` limits, antialiased bicubic resize, multimodal rotary positions.
- Mistral 5 Nano (`seventy/model/pixtral.py`): the rules of mistral_common (longer side at most 1540 pixels, one
  token per 28 x 28 block, OpenCV area resize), rows of [IMG] tokens ended by [IMG_BREAK]. The 30 tower blocks split
  over the GPUs. The SwiGLU rows of the last blocks are scaled down before the FP16 down projection.
- Inkling 2 (`seventy/model/inkling_vision.py`): one token per 40 x 40 tile, at most 4096 pixels a side; 23 ViT
  blocks, a class token, a resampled position table and a 2D rotary embedding.
- GGUF projector files (`clip.projector_type` pixtral, inkling2v) map to the checkpoint names.

## Memory model

The planner and the engine use one memory model. Per GPU:

`weights (shard) + workspace + CUDA graph pools + per-request state x requests + KV bytes per token x tokens`

- Weights: what the probe measures, else the files over the GPUs with the formats that the engine keeps in another
  size (`memory.fp8_growth`) and the family's extra copies (`Family.weight_growth`). `--dense-q8`: the dense BF16
  and F16 weights in Q8_0 blocks (`memory.dense_q8_change`: Qwen and Mistral 5 Nano; `Family.dense_q8_keep` names
  what keeps its form; the other families count the weights without the option until a probe measures them).
- Experts in host memory (`memory.offload_split`): the GPUs keep the resident experts, the expert slots and two
  prefill banks; host memory keeps `round(experts per GPU x share)` experts in the form that the GPU uses.
- Drafter: `memory.drafter_gpu_bytes` on each GPU (FP8 projections, FP16 heads, rings).
- Per-request state: the states and windowed caches of the cache layout, independent of context length.
- KV bytes per token: K and V of the local KV heads with scales, and the keys-only caches. The GPU with the most KV
  heads sets the size.
- Overhead (CUDA context, NCCL, allocator, graphs): measured at each start and stored; before a first start the plan
  takes the most that measured starts of the family left (`seventy/start_overheads.json`).
- GPU memory: NVML's total less the driver's reserved memory.
- Activations: the profile run fills the largest prompt step; its peak, plus the block tables of a step at the
  longest context (`memory.table_bytes`), is the activation reserve. Before a first start,
  `memory.activation_estimate` gives it from shared terms and the family's model of its largest layer.
- Mapped memory (`distributed.PoolProfile`): PyTorch's allocator maps more than the steps allocate (freed blocks in
  pieces too small for a later allocation, buffers that stay between free blocks, cached blocks that serve one
  stream only, whole pages). The profile run gives the allocator's cached blocks back, then measures on each rank
  the most memory mapped over the whole run (vision tower, both prompt steps, their decode steps) less the most
  allocated; the reserve adds the largest of the ranks (`fragmentation` in `/info`). Without it, a step that needs
  more mapped memory than the reserve holds makes the allocator give back its cached blocks with a device
  synchronization and retry: Inkling 2 Mini on one GPU mapped 0.21 to 0.54 GiB beyond an 8,192-token prompt step's
  allocations and retried up to 23 allocations a prompt. Before a first start the plan adds the most of the
  measured starts of the family, GPU count and drafter (`seventy/start_fragmentation.json`,
  `memory.fragmentation_estimate`). An engine with a LoRA runtime adds `memory.lora_later_bytes` for adapters that
  load while it runs. Retries stay visible: `start_alloc_retries`, `profile_alloc_retries` and `alloc_retries`
  (every rank, since ready) in `/info` memory, `seventy:gpu_alloc_retries_total` (every rank), a log line when the
  count grows, and an entry in the panel's problems.
- Prefix-cache entries (`memory.prefix_entries`): 3 states per stream, fewer when memory is tight, never so many
  that one request at the full context does not fit (`memory.entry_floor`).
- Checkpoints (`Scheduler` `checkpoint_tokens`, `checkpoint_tail`; `memory.checkpoint_slots`): the prefill of a long
  prompt keeps its state every N tokens and at the start of its last prefill step. The checkpoints have state slots of
  their own: as many as a prompt of the full context keeps at the spacing T (the smallest multiple of the prefill
  budget whose KV bytes are 8 times a state slot, `memory.checkpoint_tokens`), at most half the entries, only from
  memory past one request at the full context, and at most 2 % of the KV cache's memory (at least one slot when one
  fits). N is the context over the slots (at least T); the last checkpoint needs a prompt of T tokens. Qwen4-35B-A3B
  on 4 GPUs: 12 slots every 90,112 tokens, 1.2 % of the KV cache; Inkling 2 Mini: 7 every 155,648, 2 %. A checkpoint
  replaces only another checkpoint, so a cache full of other entries still gives a new document its checkpoints.
  Another question after a cached document computes at most the prefill budget and 512 tokens of it again, a prompt
  that leaves it earlier at most N. The host tier keeps one copy of the blocks that its entries have in common
  (`HostTier.shared`).
- Host tier: `--host-cache-gib` of page-locked memory; each rank keeps its share in its GPU layout.
- KV pressure (`Scheduler`): a step with no work while requests run (every prompt inside its chunk, the KV cache full
  of partial prompts) preempts the newest request; a request stops with `length` before it outgrows the whole KV
  cache (a cache shorter than the context limit); a new prefix-cache entry is skipped when the cache is full of
  entries that the current step made.
- Prefix lookup (`PrefixCache`, `PrefixIndex`): a scan, or a radix tree of the entries when scans would read much
  more than the request. The trees grow a part at a time in each indexed call, so no admission pays the whole build.
- Memory cap (`--gpu-memory`, `--gpu-memory-utilization`): `distributed.hold_cap` sets PyTorch's allocator limit to
  the cap less the memory in use outside its pool, at each start stage and again while the engine serves. A start
  above the cap stops. With expandable segments the limit is 18 MiB lower: PyTorch maps 20 MiB pages but checks
  its fraction against the requested size. While the engine serves, the limit (also at a cap of the whole GPU) keeps
  `memory.SERVE_KEEP` free for allocations outside the pool (kernel code that CUDA loads at a first run, library
  buffers): the pool gives its cached blocks back only to its own allocations. The activation reserve counts it.

## Mixture-of-experts models

- MoE MLP (`seventy/model/moe.py`): the router, the routed experts split over the GPUs (expert parallel), the shared
  expert split like a dense MLP; the partial sums meet in the all-reduce.
- Decode and verify (up to 64 rows, in CUDA graphs): one product for the router and the shared gate, a top-k kernel,
  a plan that sorts the (token, expert) pairs on the GPU, the grouped expert products, and `moe_finish` (with the
  residual and the next RMS norm in the same launch). Prefill uses a plan built with PyTorch.
- Expert formats: NVFP4 repacked for the tensor cores (`seventy_moe_mma`, `seventy_moe_mma_wide` for prefill), FP16
  (`seventy_moe_gemm`), FP8 kept as FP8 (`csrc/moe_fp8.cu`; prompt steps on slots of 16 pairs, the bits of a decode
  step; `SEVENTY_FP8_PREFILL=dequant`: FP16 on cuBLAS), GGUF blocks on the exact GGUF kernels.
- Experts in host memory: GPU slots per layer (`Family.model_expert_pool`, `SEVENTY_EXPERT_POOL`) hold experts in
  host memory by least recent use; the plan kernel copies a missing expert in the same kernel, in the CUDA graph.
  Prefill copies each layer's host experts into one of two GPU banks while the layer before computes
  (`PrefillStage`). The experts are page-locked with `cudaHostRegister` (`seventy/pinned.py`). The kernels read the
  same values in the same order, so each step keeps its bits. Built-in profiles are in `seventy/profiles/`.
- CPU experts (`--expert-compute cpu`; `seventy/ops/cpu_experts.py`): the host experts are in one page-locked store
  in the forms of the exact GPU kernels, split over two NUMA nodes. In decode steps a CUDA host function (captured in
  the graphs) runs the CPU layer on a side stream while the GPU computes its own picks; `moe_finish` adds all picks in
  the GPU's order. The CPU decodes each run of 32 values to the GPU's FP32 weights and rounds to FP16 where the GPU
  does; only the order of FP32 sums and the exp of the activations (`csrc/cpu/act_math.h`, which the GPU expert cache
  compiles too) differ. Each row kernel is one function per type with its decoding inlined; in mode 0 the hidden
  values come from a table of the FP16 up products. The libraries keep jumps inside 32-byte blocks (the JCC erratum
  of Skylake to Cascade Lake). One worker per physical core of the first two NUMA nodes. On several GPUs, each rank
  keeps its own experts and cores.
- GPU expert cache of the CPU experts (`--expert-cache`; `seventy/ops/expert_pool.py`): the GPU share of a CPU layer
  is an LRU pool. A host thread fills slots on a copy stream, and the pool kernels compute with the CPU's numerics,
  so the output does not depend on which experts the pool holds. The store keeps a copy of each expert of the pool
  (the CPU computes an expert at once when it leaves the pool). `auto` takes `Family.cpu_expert_pool_default` (GGUF)
  and `Family.cpu_expert_pool_nvfp4_default` (NVFP4, MXFP4). With the disk tier a layer has no pool.
- One host copy (`--expert-cache-copy single`, `ExpertPool(single=True)`): the store holds the experts outside
  the slots plus `memory.CACHE_COPY_SPARES` spare store slots, and its slot table moves. A fill request marks the
  leaving expert LEAVING (still a GPU hit) and the incoming one PENDING (the CPU computes it). The filler queues the
  leaving expert's copy from its slot into a spare store slot and takes the next request; when the copy is done it
  publishes the store slot and marks the slot RETIRING (no hit; `swap_publish`, also in `seventy_expert_pool_sync`,
  so a snapshot sees every eviction it waited for). The next classify of the layer, which runs after every kernel
  that read the slot, publishes the second phase, and the filler copies the incoming expert in (synthetic pool of
  6.7 MB experts, one V100: the filler takes a burst of 4 evictions in 0.12 ms, before 2.4 ms, the time of their
  copies). Its old store slot is freed when the layer's classify clock is 2 past its
  value after the fill (the CPU call of a classify ends before the next classify starts); a free leaves the entry
  of an expert that left the GPU again (compare-and-swap). Classify takes an evicting fill only with a free spare.
  The prefill stage reads store positions and base tables from the slot table at each snapshot; Nano's prompt steps
  (no stage) build their tables from it after one wait for the filler per prompt step (`moe.stageless_sync`). Host
  copies of an expert that only a slot holds (LoRA whole copies) come from the slot.
- Prefill with the pool (`PrefillStage`): the pointer tables come from the host plan and go to the GPU with the copy
  through page-locked staging; one `cuMemcpyBatchAsync` per plan (driver entry point, CUDA 12.8 or later; a loop
  elsewhere, `SEVENTY_BATCH_COPY=0`). Only the arrays that the products read are copied. The first layer's copy for
  the next prompt step starts at the end of the step. At the end of the step the stage gives the plan of each bank
  to the filler (`PrefillStage.end`, `seventy_expert_pool_plan`), which keeps it current while decode steps move
  experts: a request carries the expert that leaves the slot, which takes a free bank position (copied from the slot,
  device to device, before the fill writes it), and the tables go to the GPU after each change, all on the filler's
  stream. With one host copy the leaving expert gets its store slot only after that request, so the plan cannot
  point at it: without a free position it takes the position of the incoming expert (read from its store slot until
  its fill), else the filler marks the tables stale and the next prompt step writes them again from the slot table.
  The next step checks the plan with the new slots (`moe.restage_plan`) before its layers are queued
  (`moe.prefill_pass`, `PrefillStage.begin`) and copies only what the filler did not. The filler also keeps the slot
  of each expert per layer (`seventy_expert_pool_held`): the snapshot waits for the current stream and the filler's
  fills (`seventy_expert_pool_sync`; a ring of 16), not for the copy stream, reads that record (the GPU arrays only
  when the filler has not taken every request) and stays when no fill was published since (synthetic stage of 20
  layers of 128 experts after 2 fills per layer: `begin` 0.48 to 0.60 ms of host time before, 0.13 to 0.16 ms). A copy
  writes the pointer tables of its layer and bank only when the snapshot or the plan changed
  (`PrefillStage._tables_current`). The latent MoE (no prefill stage) reads an expert of a valid slot from the slot, the
  others from the store (`LatentMoE._pool_tables`).
- Expert disk tier (`--expert-disk`, `seventy/model/expert_disk.py`): a share of the offloaded experts stays in the
  GGUF files; a host cache holds the rest. Before each step a host function writes the needed experts into a shared
  pinned staging bank, from the cache or by `O_DIRECT` reads, so the kernels read the same bytes as with the experts
  in host memory. Each rank keeps 16 reads in flight (`SEVENTY_EXPERT_DISK_THREADS`; MiniCPM5-15B-A2.5B Q4_K_M, one
  V100: 1.5 to 3.7 % faster decoding than with 8).
- Decode prefetch (`--expert-prefetch`, off by default) keeps the bits of each step.
- KV split (Flash-Next on 4 GPUs): the two GPUs of a KV head keep its even and odd slots and merge the halves
  (`seventy_ar_attn_merge`).
- MTP (`seventy/model/mtp.py`, `mtp_exp.py`): Qwen4 drafts 3 tokens by default. The drafter recognizes Qwen's first
  MTP layer and the engine writes a notice.
- Qwen4-Exp (`seventy/model/qwen4_exp.py`): hyper-connections (`csrc/hyper.cu`), n-gram embeddings read from pinned
  host memory (`csrc/ple.cu`), the QSA indexer and sparse attention (`csrc/qsa.cu`). Multi-GPU prefill splits the
  hyper-connection streams by rows (`_forward_sp`, `splits`: the step's rows and the settings decide) and
  reduce-scatters with NCCL (`parallel.reduce_scatter_sum`); its streams differ from the replicated path's by sum
  order. The DFlash2 drafter reads layers 19, 23, 27, 31 and 35.
  The block selection (`qsa_select_kernel`) is an exact top-k of the FP32 block scores in one pass over each
  row: a lower bound from 4096 sampled scores keeps the candidates in shared memory; histogram passes take over
  when the bound misses or many scores are equal.
- GGUF `qwen4exp`: the loader undoes llama.cpp's converter; the n-gram table stays in its blocks in host memory. An
  F8_E4M3 table (GGML type 43) keeps its FP8 bytes; its one F32 scale multiplies the gathered rows. NVFP4 routed
  experts become NVFP4 stacks (as stored, the factor per expert as alpha); their input scales are not read.
  Q8_0 hyper-connection weights stay Q8_0 on the GPU (half the bytes of FP16 copies; `SEVENTY_HC_Q8=0` keeps FP16
  copies): fused kernels up to 8 rows, tensor-core kernels up to 32 rows, GEMM-shaped kernels or cuBLAS above.

## Mistral 5 Nano

- Family `nemochonk`: Mistral's format (`params.json`, `consolidated-*.safetensors`, `tekken.json`) or GGUF. 40
  blocks of a mixer (`M` Gated DeltaProduct or `*` sparse attention) and mostly an FFN (`E` latent MoE or `-` dense).
- Residual streams: 3 FP32 streams per token; `csrc/nano_streams.cu` writes one branch and reads the next in one launch.
  A row gets the same bits in a step of any number of rows: the launch for up to 16 rows (one block per 256 columns)
  adds a row's squares in the order of the launch for more rows (one block per row).
- Gated DeltaProduct (`csrc/gdp.cu`, `csrc/gdp_chunk.cu`): 24 heads, 3 Householder updates per token, FP32 state;
  prefill runs a chunked scan.
- Sparse attention (`csrc/dsa.cu`, `csrc/dsa_prefill.cu`): one KV head of 256; the indexer scores the cached tokens
  and each query attends to its top 2048. Long prefill rows select with a sampled threshold that gives the same keys.
  On several GPUs each GPU selects for its share of rows and an all-gather shares the selections.
- Latent MoE (`seventy/model/latent_moe.py`): sigmoid router (top 10 of 512), latent down projection, MXFP4 experts
  with squared ReLU, latent norm, up projection and shared expert. The routed experts run on a side stream beside the
  mixer.
- Weights: BF16 masters with block scales kept in FP16, or FP8 with `--nano-fp8`; `--dense-q8` puts the FP16
  products in Q8_0.
- GGUF (`seventy/gguf_nemochonk.py`): undoes llama.cpp's converter; MXFP4 experts become NVFP4 stacks without a value
  change; other expert types stay in their blocks on the exact GGUF kernels; i-quant experts load as 8-row tiles for
  coalesced reads (`gguf_iq_kernel`). DwarfStar's `mistral5` files are only renamed.
- MTP (`seventy/model/nemochonk_mtp.py`): one layer drafts 3 tokens with an NVFP4 copy of the head.
- API: `seventy/api/mistral_chat.py` and `tekken.py` encode chats as mistral_common does; levels and the default
  effort come from `tekken.json`.
- Tests: `tests/nemochonk_reference.py` is an FP32 CPU oracle of the model and its MTP layer.

## Inkling 2 models

- Family `inkling2` (`seventy/model/inkling2.py`): 24 layers; layers 6 to 17 run 3 times, so a token makes 48 layer
  visits, each with its own caches.
- Residual: blocks of 6 layers; each input is a softmax mix over the block states (`csrc/inkling_model.cu`). Loop
  passes gate the messages of the pass before.
- Attention (`csrc/inkling.cu`): 20 local layers (window 1,024, FP16 rings) and 4 global layers (paged cache); a
  relative position bias, attention sinks, L2 clips and short convolutions. Partial sums add in a fixed order.
  Decode and verify steps of up to 16 rows per KV head at 1 to 3 sequences run on `inkling_window_kernel` (the bits
  of `inkling_mma_kernel`, 3 to 27 % less time per call on V100; `SEVENTY_INKLING_WINDOW=0` keeps the old kernel).
  Windowed layers take one KV head per block from 12 rows per KV head or 7 sequences.
- MoE (`Inkling2MoE`): sigmoid router, top 8 of 128, SiTU-GLU experts; the MXFP8 experts of layers 20 to 23 are FP16
  on the GPUs. With offload each core layer gets slots for each pass.
- Tensor parallel: whole KV heads per GPU (on 3 GPUs 3, 3 and 2 of 8), experts balanced.
- Drafters read visits 5, 23 and 41 and the final state. The DSpark drafter (`seventy/model/inkling2_dspark.py`) runs
  whole on every GPU, drafts from the top 32 tokens of its full distribution, and its global layer reads the last
  4,096 positions.
- GGUF (`seventy/gguf_inkling2.py`): NVFP4 blocks become NVFP4 stacks exactly; other types use the GGUF kernels.
- API: `seventy/api/inkling2_chat.py` renders the template (reasoning effort as a system message) and parses JSON
  tool calls.

## MiniCPM5 and dense Llama models

- Families `minicpm5` and `llama` share `seventy/model/minicpm5.py`: attention layers only, gated queries
  (MiniCPM5), RoPE on the whole head. MiniCPM5's first layer is dense; the others are `SigmoidMoE` (top 16 of 160,
  an ungated shared expert).
- Attention for heads of 128 (`csrc/attention_hd*.cu`): decode kernels by query rows per KV head (warp-split for up to
  16 rows, an INT8 block kernel otherwise) and a prefill kernel (`seventy_prefill_hd128`) with 64-key tiles and exact
  FP16 integers for INT8 keys and values. DSpark verify steps (2 to 8 new tokens per sequence) on INT8 caches run
  per-token decode blocks below a context threshold per token and sequence count (`attention_hd.VERIFY_TABLE`,
  measured on V100), else `verify_i8_hd` up to 64 rows per KV head and the tile kernel
  (`csrc/attention_hd_tile.cu`) above. Split counts round down to at most one block per SM.
- DSpark drafters (`seventy/model/dspark.py`): an anchor token and 6 mask tokens read the target's tap layers from
  per-sequence rings and give 7 drafts with confidences (`csrc/dspark.cu`). Graphs exist for 2, 3, 4, 6 and 8 verify
  rows; `SpecGraphs.choose()` takes the count with the most expected tokens per second.
- GGUF (`seventy/gguf_minicpm5.py`): `minicpm5_moe` and `llama` files.
- API: `seventy/api/minicpm5_chat.py`: thinking when the prompt ends with `<think>\n`; XML tool calls.

## LoRA adapters

- Reader (`seventy/lora.py`): a PEFT folder or a GGUF LoRA file becomes Terms (FP32 A and B) in the layout of the
  base checkpoint: its module names (`Family.lora_names`) and its row orders (the converters' GGUF orders undone).
  `plan` reads the headers only: the start, the panel and the planner check and size an adapter with it. A key with
  no target refuses the whole adapter. PEFT copies (`Saved`: `modules_to_save` weights and biases, `base_layer`
  copies, trainable token rows, trained biases) take their places from the same name maps.
- Panel: a Hub repository of GGUF LoRA files (`hub.lora_gguf_files`: `lora` in the name, no model variant) is checked
  from the header of each file (`models.check_gguf_lora_remote`); its Download fetches one file
  (`Downloads.start(lora_file=)`), and `--lora-modules OWNER/NAME[:FILE]` does the same (`hub.resolve_lora`).
- Runtime (`seventy/lora_runtime.py`, `seventy/lora_mix.py`): each adapter's parts in GPU memory (FP16 A, FP16 B rows
  with the rank rounded up to 4); 64 slots of mixes (a request's stack with its scales); the step tables (each
  entry's slot and rows) are inputs of the CUDA graphs. A request whose adapters do not fit beside the running ones
  waits. At load the B rows of each term must equal the module's rows (`Linear.module_rows`).
- Products: `Linear.__call__` takes the input before any rotation. The shrink makes u = x A (FP32), the expand adds
  c u B to y. In NVFP4 GEMM launches the shrink runs in front blocks of the same launch (the same bits as its own
  launch); decode-size steps expand with `seventy_lora_expand_rows`. Routed experts: `seventy_lora_moe_shrink` and
  `seventy_lora_moe_expand` on the plan's pairs (gate_up before the activation, down with the pair weights).
- Sites outside the Linears (`layers.LoraSite` of kind router, embedding or head): MoE routers and shared-expert gates
  take their terms on the FP32 logits before the top k (`MoE._router_term`); a layer with router terms runs its
  shared expert on the main stream (the terms share the step's workspace). The embedding adds A's column of each
  token (`seventy_lora_gather`) times B to the looked-up rows, before an embedding norm. The head adds the terms to
  this rank's span of the FP32 logits of the step's logit rows (`Qwen35TextModel.head_rows` marks the target's own
  head calls; the drafters' heads stay plain); eager steps whose logit rows are not all their rows take tables of
  those rows (`StepTables.head`), host logits in parts take tables of each part.
- Vision towers (Qwen, Mistral 5 Nano, Inkling 2): each lists its projections (`lora_modules`: `vision.LoraShard`,
  this rank's rows in the order of its fused product, its input columns, the product, the first column there, a layer
  scale folded into the weight). The runtime keeps each adapter's A and B of the rank (B times the layer scale) in GPU
  memory (`Resident.vision`); the engine sends the request's stack with each image (`ModelRunner.encode`), and the
  tower adds s w (x A^T) B^T in FP32 after each product of that image (`vision.lora_terms`). A start without the
  tower leaves the vision terms out.
- A term of more than 256 ranks (`lora_mix.PART_RANK`, the u values that a kernel keeps per row) runs as parts of 256
  ranks and one part of the rest; the slot layout grows so that a region holds 8 adapters of that many parts
  (`SlotLayout.fit`). The limit is 2048 u columns of one mix on one projection.
- Whole copies (`modules_to_save`, `save_embedding_layers`, trainable tokens) and added values (lora_B's bias, trained
  biases) are `SiteCopy` entries of an adapter per site, with only the rows that differ from the base checkpoint
  (`base_reader`: FP16, BF16 or FP32 weights; a quantized base counts every row). A step with rows of such adapters
  has a `CopyStep` (`StepTables.copy`: the rows of such adapters and each adapter's weight per row). `finish` applies
  them before the LoRA expand: the copy's columns become (1 - w) base + w (x copy^T)
  in FP32 (FP16 products with FP32 sums, FP32 for a router; one row per product in the row-invariant mode), so a row
  of one adapter at weight 1 gets the copy's product as it is; the embedding takes the copy's token rows; added
  values add w times their values. A copy of the embedding or the head with another vocabulary size is refused: a
  start has one vocabulary for the tokenizer, the sampler, the grammar tables and the drafters.
- Copy graphs: when a loaded adapter holds copies (`LoraRuntime.has_copies`), the decode and speculative graph sets
  capture a third set of every graph (`copy_graphs`) beside the plain and the LoRA sets, with the mix slot of each
  row as a packed input (`PackedInputs.slot_view`, the spec field `lora_slot`). Its run context makes the step's
  `CopyStep` in device operations (`LoraRuntime.graph_copy`): every row, each copy adapter's weight per row from the
  per-slot table `slot_coef` (written with the slot), the mask of rows whose mixes hold copies and whether each
  adapter has a row. The copy paths then change only the positions that an eager step changes (`CopyStep.keep`:
  those rows, and the columns of the adapters that have a row), and `torch.unique` of the copy columns is kept per
  site and adapters (`_union`), so the capture holds no wait for the device. A step whose rows' slots hold such
  adapters replays the copy set (`LoraRuntime.copy_slots`); the plain and the LoRA sets do not change. The copy
  graphs take the adapters loaded at their capture (`mark_copy_graphs`), norm copies included (norm lanes, below);
  `LoraRuntime.copies_in` sends only the steps of adapters that the copy graphs do not take to eager steps
  (host-step reason `lora_copies`). In the row-invariant mode a row gets the bits of an eager step; otherwise the
  copy products of the bucket's rows take the cuBLAS kernels of that row count.
- Norm lanes: copies of norms that a layer applies per mix (`norm_groups`: a launch again on the rows of each mix with
  the mix's weights) run in the copy graphs too. The weights come from per-norm tables (`norm_tables`, FP32
  [SLOTS + 1, *shape]: row s holds `_mix_norm` of slot s's mix, the model's weight where the mix has no copy of it
  and in row SLOTS), written with each slot and made at the norm's first step outside a capture (the warm-up before
  each capture makes them); eager steps and graphs read the same rows, so both launch with the same weights. A copy
  graph with lanes takes per lane a static mix slot (`PackedInputs.lane_view`, the spec fields `lora_lane_count`
  and `lora_lanes`); `LoraRuntime.graph_copy` makes each lane's rows in device operations (the rows of its slot,
  then its first row again up to the step's rows, a static shape), and `norm_groups` gives the sites those rows
  with the table rows of the lane's slot. A site's launch on a lane's rows gives those rows the bits of its eager
  launch on the mix's rows: every site's launch is row-wise (the norm, rope and KV write of attn_prep, the
  sequences of a no-commit gdn_recurrent / gdp_mixer launch over all rows, the hyper-connection, PLE gates, indexer
  prep, Nano's reads, DSA indexer norms and latent norm, Inkling 2's norms and gates), and a repeated row writes
  its own values again (keys, values and indexer keys at its slots). A lane of a slot whose mix holds no copy of a
  site's norms takes the model's weights and writes the step's values again. The capture of the copy graph without
  lanes records the norms of the `norm_groups` calls (`lane_norms`); when loaded adapters hold copies of them, each
  bucket of b sequences also gets copy graphs of 1, 2, 4 .. and min(b, SLOTS) lanes (`lane_counts`), and a step
  replays the one with the fewest lanes that hold its slots with such copies (`lanes_for`; the lanes left repeat
  the first). Decode lane graphs write their logits into the logits of the bucket's copy graph. The indexer's
  pooled keys and rings take a norm weight per token instead (`row_norms`: the table and the table row of each row;
  `seventy_qsa_pool_rows`), one launch, because the pool reads and writes each sequence's ring once. The tables
  count against the adapter memory from the load (`norm_table_bytes`, `room`; 4 (SLOTS + 1) bytes per value of each
  copied norm that applies per mix, none for the norms that apply to the norm's output, `lora_output_norms`; the
  start check counts them from the adapter's header, `lora.saved_bytes` with `Family.lora_output_norm`). Loads
  that add norm copies capture the adapter graphs again (`graph_key` holds the norms with copies).
- Copies of routed experts in steps of up to 64 rows (`COPY_PAIR_ROWS`) and in every graph step are per pick
  (`_expert_copy_pairs`): `seventy_lora_pool_dense` with the per-slot tables of the copies (`expert_tables`: per
  slot the address of each adapter's table of D addresses and its weight), so a row gets the same bits in a graph
  and in an eager step, and does not depend on the other rows. Larger eager steps run one product per copied
  expert.
- Copies of norms: each text model lists the norms that take them (`lora_norms`: weight, offset, the rank's span, a
  layer norm's bias). In such a step `ops.NORM_HOOK` is the runtime, and the fused launches keep their bits for the
  other rows: the adapter rows get the norm with the mix's weights, (1 - w) W + w copy (every norm here is linear in
  its weight; `norm_groups`), from the same launch on those rows: `ops.rms_norm`, the custom all-reduce norm of
  `Parallel.reduce_norm`, the fused norm of `MoE.__call__` and the loop's mixers (`ops.norm_copies`); attn_prep for
  the q/k norms (it writes the rows' keys and values again); a no-commit gdn_recurrent / gdp_mixer launch per mix
  before the step's (the same state) for the Gated DeltaNet and GDP norms; the Qwen4 hyper-connections (`hc_call`),
  PLE gates (`PLE.gates`), indexer prep and qsa_pool (a weight per token: `row_norms`); Nano's stream reads, DSA indexer
  layer norms and latent norm; Inkling 2's embedding, input, MLP and final norms and message gates. Steps with norm
  copies skip the Qwen4 row split of the streams (`_forward_sp`).
- Activated LoRA: the engine gives each request the first token of each adapter (`lora.invocation_start`: the start
  of the last invocation sequence in the prompt, -1 without one; `SamplingParams.lora_starts`), and each token takes
  the adapters that start at or before it (`lora_runtime.mix_at`): prompt steps choose a slot per token, decode and
  verify steps per sequence (their tokens come after the prompt).
- Copies of routed experts: the runtime keeps, per local expert, the copy less the weight that the layer computes
  with (`lora_dense`, dequantized), FP16, and `moe_terms` adds w (x D^T) to the picks of the adapter's rows of that
  expert (gate/up before the activation, down with the routing weight; `expert_addend` for the epilogue launches).
  Layers whose CPU computes experts keep a host copy of D too (below).
- Routed experts of every format (NVFP4, MXFP4, FP8, FP16/BF16, GGUF; resident, offloaded or staged on the GPU) take
  the same parts: each MoE class gives its experts' geometry (`lora_experts`: the parts of the gate/up product in
  [gate | up] order, or `w1` alone for Nano, and of the down product), and every GPU path calls
  `LoraRuntime.moe_terms` after its gate/up product and after its down product. A path takes terms only when a loaded
  adapter has terms on that layer (`LoraRuntime.expert_terms`); the plain graphs run the plain kernels.
- Launches that apply the activation in their epilogue take the gate/up terms there (`LoraRuntime.expert_addend`:
  FP32, zero where a row has no term): `seventy_moe_mma_situ_lora` (Inkling 2, SiTU-GLU) and act 3 of
  `seventy_moe_mma_act` (Nano, clamped squared ReLU) add them to the FP32 products; the GGUF SwiGLU launches
  (`seventy_gguf_gemv_swiglu_lora`, and `seventy_gguf_gate_up_lora` for `--gguf-int8`) to the FP16 products with
  one rounding. Each is a template variant of its kernel, so the plain kernels keep their code, and a row without
  terms keeps the bits of the plain launch.
- GGUF experts with a `.scale` factor per expert (Inkling 2) take the gate/up terms after the factor and the down
  terms with the routing weight alone: the adapter changes the true weights.
- The cuBLAS paths of prompt steps (one expert at a time) gather the gate/up rows of all local pairs in plan order
  for the terms (`moe.loop_terms`) and add each expert's rows in expert order, as the plain loop does.
- A row's terms do not depend on the other rows of the step, so a request gets the same bits beside other adapters.
- Memory: the planner counts each adapter as the start places it (`lora.gpu_bytes`: the header gives most terms;
  joined and split parts take the tensor values, read with numpy) and `memory.LORA_TABLE_BYTES` (22 MiB of tables).
  The start's profile run applies the largest stack of adapters on the GPU (`LoraRuntime.profile_stack`), so the
  measured activation reserve holds the LoRA workspaces.
- Loads and unloads while the engine runs (`POST /v1/load_lora_adapter`, `/v1/unload_lora_adapter`): the API
  process resolves and checks the adapter from its header (as `--lora-modules`), then sends the engine process a
  `lora_load` message; `Engine.load_lora` refuses a name that is loaded, an engine without a LoRA runtime and the
  family's KV rule, then `ModelRunner.lora_load` places it on every rank (`lora_runtime.load`: pinned host memory
  first, then the GPU when the budget has room; refused when it is larger than the budget; a refusal on one rank
  unloads it on all). The start's profile run measured the steps without the adapters that load later, and the
  reserve keeps `memory.lora_later_bytes` for their work (the shrink's u at its widest for the most rows of a step:
  the prefill budget or the largest graph step). `Engine._lora_room` gives every rank the names of those adapters
  with that room (`lora_room` message, `LoraRuntime.plan_room`) after each load and unload: the CUDA graph captures
  get half of it (their memory pool keeps what a capture takes), eager steps the rest, each less the work that cannot
  run in parts (`fixed_bytes`: the FP32 addend that a fused expert launch takes whole, at the rows of its launch:
  decode-size steps, or all rows of a graph step for the latent MoE's prompt launch, `lora_prompt_addend`; the
  pool's FP32 products of expert copies; the FP32 form of one expert copy). In eager steps the latent MoE runs its
  prompt launches in token ranges whose addend takes at most half of the eager room (`prompt_spans`,
  `LatentMoE._prompt_ranges`): each range plans its picks and takes the step tables and copy rows of its tokens
  (`LoraRuntime.rows`, with the eager room less the range's addend for the work inside it); a pick's products do not
  depend on the other picks of its slot. Each launch group then runs in row ranges that fit its room
  (`LoraRuntime.spans`, `graph_room` in graph steps, `eager_room` in eager steps): the whole copies and added values
  of a site (`CopyStep.part`; `_copy_row_bytes` counts the temporaries from their operations: 42 bytes per column of
  an FP16 product against 32 to 34 measured), embedding and norm copies, the groups and lanes of `norm_groups`
  (except the sites whose launch covers the whole step for each group: `whole`), the per-pick expert copies (token
  ranges) and the per-expert products (pick ranges), the terms of eager steps without the split shrink
  (`StepTables.ranged`: the shrink moves to `finish`, each range with its own step tables, `_range_tables`, and a u of
  its rows; the ranges are powers of two, so sites share their tables) and the terms of routed experts and of the
  GPU expert pool (ranges of out rows: the picks outside the range become -1, and the kernels take u from the range's
  first row, `row0`), and the vision tower's terms (`vision.lora_terms`, with the room in `vision_terms`). The
  launches are row-wise, so in the row-invariant mode every row gets the bits of the whole step; otherwise the cuBLAS
  products of whole copies (and of vision terms) can sum a range in another order, as they do for steps of other row
  counts. Without adapters loaded later both rooms are None and every launch group runs on all rows. The cost
  is one read of a copy's values per range: a Qwen3.8-27B `q_proj` copy (12,288 columns) in a 2,048-row step on one
  V100 took 19.6 ms in 33 ranges against 9.7 ms. The adapter graphs are captured again on every rank
  (`capture_lora`, in the start's memory pool; the plain graphs stay) when `LoraRuntime.graph_key` is not covered
  by the key of the capture (`graphs_cover`: the same slot tables, no new site with terms, the same adapters with
  copies, no new expert site with copies, no norm copies that the capture left out): the LoRA graphs launch only on
  the sites that had terms at their capture, and the copy graphs read the copies' tensors. `unload_lora` takes the
  adapter out of the names that requests may use at once; `lora_unloads` (each pass of the engine loop) unloads it
  on every rank (`LoraRuntime.remove`) once no request holds it. The API keeps the ids of the `lora` field: an
  unloaded adapter's id stays free, a load takes the next one. The engine starts a LoRA runtime also with
  `--lora-memory` alone, and the KV cache leaves out the whole budget less the adapters in GPU memory
  (`LoraRuntime.spare`), so loads find room.
- `--lora-memory`: the adapters go to pinned host memory first, then the largest to the GPU while they fit (so the
  profile run gets the largest stack that fits). Each step moves idle adapters out, least recently used first, and
  its own adapters in. The pinned copies stay (the parts do not change): a move out copies and allocates nothing.
  The KV cache leaves out the budget's spare (`LoraRuntime.spare`: the budget less the adapters on the GPU), and
  `memory.HostMemory.lora` counts the copies in the host-memory rule of the engine and the panel.
- Families: the engine applies adapters to every family (`lora.RUNTIME_FAMILIES`), where end-to-end runs match an
  FP32 reference of the terms.
- MiniCPM5 and the Llama family (MiniCPM5-2B, MiniCPM5-1B) keep the KV cache in FP16 while adapters are loaded
  (`Family.lora_kv`): the engine's default, the planner's `with_kv` and the start checks (`Family.start_kv_problem`)
  take it, and the Start page gets it in the model details (`lora_kv`). Guided plans every choice with the picked
  adapters (the profile's `lora`), so its numbers hold the adapters and this format. Their kernels match the FP32
  reference of each term, but with the INT8 KV cache (one scale per token and KV head) the log-probabilities move
  from the reference by 0.080 on MiniCPM5-15B (limit 0.05), and by 0.045 on MiniCPM5-1B, whose adapter moves them by
  only 0.152 (the check asks for 10 times that). Differences of one unit in the last place change the INT8 rounding
  of keys and values: with an FP16 KV cache the same runs move by 0.007 and 0.0008. One scale per 32 values
  (`int8g32`, emulated on MiniCPM5-15B) gives 0.055, still above the limit. MiniCPM5-2B passes with INT8 (0.027;
  adapter 0.725) at half the margin; the rule covers both families, which share one text model and one cache.
- MiniCPM5's query projection is `self_attn.q_gate_proj` in transformers (the name in PEFT adapters made there) and
  `self_attn.q_proj` in the checkpoints. The reader maps both PEFT names to `q_proj`, and `GatedAttention` names its
  query rows `q_proj` for the adapters (`layers.Source.name`) whatever the checkpoint calls them.
- Experts in host memory that the GPU reads (`--expert-offload`, `--expert-disk`, the prefill banks, the GPU expert
  pool's prefill tables) take the GPU terms: the adapter parts of every local expert stay in GPU memory.
- Experts that the CPU computes (`--expert-compute cpu`, `seventy/lora_host.py`): the CPU expert kernels
  (`csrc/cpu/cpu_experts.cpp`) compute the terms of their picks from FP16 host copies of the adapter parts. A call
  with adapter rows gets the step table (pinned memory, copied once per step) and has two more phases: u = x A of
  the W1 parts before the up items, u = h A of the down parts after them. The sums are FP32 in one order: 16 lanes,
  lane l adds x_i a_i for i = l mod 16 with fused multiply-adds, then v[l] + v[l + s] for s = 8, 4, 2, 1; each output
  adds dot = fma(u_j, b_j, dot) over j in order and the parts in table order, d = fma(scale, dot, d). The W1 terms
  join the products before the activation (FP16 products: the product plus d, rounded to FP16 again; FP32 products:
  the sum), the down terms join each pick's weighted product with its routing weight: fma(w, d, product). The GPU
  expert pool computes the terms of its picks in the same order (`csrc/lora_pool.cu`; the pool's activation kernels
  take the W1 terms), so a step gives the same bits whatever the pool holds. The layer's GPU picks and prefill steps
  take the GPU terms. The slot tables of the CPU layers are written while the device is idle (a new mix is rare).
  The host-memory rule counts the copies (`lora.cpu_expert_bytes`).
- Whole copies of routed experts on those layers: `HostExperts` keeps a host copy of each local expert's D (FP16) and
  a table of their addresses, and a slot gets one part of rank 0 per adapter with a copy, after the LoRA parts, with
  the adapter's weight in the mix. The CPU kernel adds d = fma(w, x D_c, d) for each output c of a pick of a copied
  expert (the dot product in the order of the shrink: x is the pick's input row on the W1 outputs, its hidden values
  on the down outputs). The pool's picks take the same sums from the GPU D (`seventy_lora_pool_dense`, per-slot
  tables of the copies, after `seventy_lora_pool_expand`; a down product takes the routing weight after the copies),
  so the pool and the CPU give the same bits. The weights of experts that the pool takes first are read from the
  whole host store (`moe.host_copy`; the prefill stage holds the others).
- Inkling 2: steps of up to 64 rows compute q, k and v in one launch over the fused weight
  (`kernels.dense_gemm_seg`), so `Inkling2Attention.project` adds the terms of each side after that launch through
  `LORA_HOOK`, as `Linear.__call__` does for one product.
- Mistral 5 Nano: `nemochonk.Projection` and the latent MoE's products (latent down and up projections, shared
  expert) are `layers.LoraSite`s: products outside `Linear` with its row map. The terms go in before the clamped
  squared ReLU (FP32); rows without terms keep the bits of the fused FP8 epilogue. The fused FP8 launch of q, k, v
  and the indexer query adds the terms of each product after it. The latent MoE's products on its side streams
  (latent down projection, shared expert) take the side workspaces (`LoraSite.side`, `LoraRuntime.side`: the shrink
  and the expand of one product share one u, so a second stream needs its own). CUDA graph steps and eager steps of
  up to 64 rows keep the side streams with terms there; larger eager steps run them on the current stream. Terms on
  the shared expert's second projection end its addend form (the bits of the one-stream sum). Routed experts take
  terms on `w1` (before the clamped squared ReLU) and on `w2`.

## Correctness

- Kernel tests compare each kernel with a PyTorch reference on small shapes.
- Model tests compare the model with `transformers` on the CPU, or with an FP32 oracle.
- Exactness checks use one stream, or the row-invariant mode.
- A request that starts from a prefix-cache entry has the state of a cold request whose prefill steps end at that
  token, bit for bit. Other step sizes or GPU counts change the order of sums, so greedy outputs can part at a near
  tie.
- Experts in host memory, on disk or prefetched keep the bits of each step. With `--repeatable` the replies are
  also the same. In the default mode the choice of plain or verify steps by measured time can change, and then a
  reply can change.
- Speed claims come from step timings in the real server.
