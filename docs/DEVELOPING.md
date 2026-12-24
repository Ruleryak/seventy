# Developing seventy

## What you need

- Linux on x86-64 (glibc 2.28 or later) with one or more NVIDIA V100 GPUs and a driver of branch 580 (the last
  branch for Volta; the tests ran with 580.196.07).
- The CUDA 12.9 toolkit, for `nvcc`. CUDA 13 cannot compile for sm_70.
- [uv](https://docs.astral.sh/uv/), or Python 3.12 with pip.

## Build and install for development

1. Make a virtual environment:

   ```
   uv venv --python 3.12 .venv
   ```

   With pip instead of uv:

   ```
   python3.12 -m venv .venv
   ```

2. Install seventy in editable mode with the test tools. This compiles the kernels. Set `CUDACXX` to your
   `nvcc` if it is not on `PATH`:

   ```
   CUDACXX=/usr/local/cuda-12.9/bin/nvcc uv pip install -e ".[test]"
   ```

   With pip instead of uv, add the PyTorch index for CUDA 12.9:

   ```
   CUDACXX=/usr/local/cuda-12.9/bin/nvcc .venv/bin/pip install -e ".[test]" \
     --extra-index-url https://download.pytorch.org/whl/cu129
   ```

   The tests that compare seventy with Hugging Face Transformers or mistral_common also need the `reference` extra.
   Without it, they skip:

   ```
   CUDACXX=/usr/local/cuda-12.9/bin/nvcc uv pip install -e ".[test,reference]"
   ```

   After a change in `csrc/`, run the same install command again to rebuild the kernels.

3. Check the result:

   ```
   .venv/bin/seventy info
   ```

## Run the tests

- All tests that do not need a GPU or the model:

  ```
  .venv/bin/pytest -m "not gpu and not model"
  ```

- Kernel tests on one GPU (they use less than 1 GiB of GPU memory):

  ```
  CUDA_VISIBLE_DEVICES=0 .venv/bin/pytest -m "gpu and not model"
  ```

- Tests that read a model checkpoint. Each test finds its checkpoint in the Hugging Face cache, or in the folder of
  its variable. A test skips when its checkpoint is not there:

  ```
  SEVENTY_TEST_MODEL=/path/to/checkpoint .venv/bin/pytest -m model
  ```

  | Variable | Default (in the Hugging Face cache) |
  |---|---|
  | `SEVENTY_TEST_MODEL` | `QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4` |
  | `SEVENTY_TEST_DRAFTER` | `incoai/Qwen3.8-27B-DFlash2` |
  | `SEVENTY_TEST_MOE_MODEL` | `empero-ai/Qwen3.8-35B-A3B-Distill` |
  | `SEVENTY_TEST_FLASH_NEXT` | `nvidia/Qwen3.8-Flash-Next-FP4-Local` |
  | `SEVENTY_TEST_NANO_MODEL` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` |
  | `SEVENTY_TEST_TEKKEN` | `tekken.json` of `mistralai/NemoChonk-Nano-95B-A7B-Preview` |
  | `SEVENTY_TEST_NANO_GGUF_DIR` | `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` (a folder with its files) |
  | `SEVENTY_TEST_NANO_GGUF` | the MTP file in the folder of `SEVENTY_TEST_NANO_GGUF_DIR` (or set a Nano GGUF folder) |
  | `SEVENTY_TEST_INKLING_MODEL` | `thinkingmachines/Inkling-2-Mini` |
  | `SEVENTY_TEST_INKLING_GGUF` | none: set it to a GGUF folder of Inkling 2 Mini (with `mmproj-BF16.gguf` for the image test) |
  | `SEVENTY_TEST_IMAGE` | none: the image tests of Mistral 5 Nano and Inkling 2 use a synthetic image; set an image file |
  | `SEVENTY_TEST_MINICPM5_MODEL` | `openbmb/MiniCPM5-15B-A2.5B` |
  | `SEVENTY_TEST_DSPARK` | `openbmb/MiniCPM5-15B-A2.5B-DSpark` |
  | `SEVENTY_TEST_DSPARK_GGUF` | none: set a folder with `MiniCPM5-15B-A2.5B-DSpark.gguf` of `openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF` |
  | `SEVENTY_TEST_INKLING_DSPARK_GGUF` | none: set the folder that holds `dspark-Inkling-2-Mini-BF16.gguf` (the `dspark` folder of `unsloth/Inkling-2-Mini-GGUF`); the test fails when the file is not there |
  | `SEVENTY_TEST_NANO_M5_DIR` | none: set a folder with a GGUF file of `antirez/mistral-5-nano-gguf` |

- The tests of the Qwen4 chat encoding read the tokenizer of a Qwen4 checkpoint (`Qwen/Qwen4-35B-A3B` or
  `Qwen/Qwen4-35B-A3B-FP8` in the Hugging Face cache, or the folder in `SEVENTY_TEST_QWEN4_MODEL`):

  ```
  SEVENTY_TEST_QWEN4_MODEL=/path/to/Qwen4-35B-A3B .venv/bin/pytest tests/test_qwen4_chat.py
  ```

## Test an installed wheel

These steps test a release wheel on a machine. The wheel and the tests must come from the same release.

1. Install the wheel with the test tools and the reference libraries (Hugging Face Transformers and others).
   The tests compare seventy with these libraries. From the release:

   ```
   uv venv --python 3.12 ~/seventy-test-env &&
   uv pip install --python ~/seventy-test-env --torch-backend=cu129 \
     "seventy[test,reference] @ https://github.com/Ruleryak/seventy/releases/download/v2.0.1/seventy-2.0.1-py3-none-manylinux_2_28_x86_64.whl"
   ```

   From a wheel file:

   ```
   uv venv --python 3.12 ~/seventy-test-env &&
   uv pip install --python ~/seventy-test-env --torch-backend=cu129 \
     "seventy[test,reference] @ file:///path/to/seventy-2.0.1-py3-none-manylinux_2_28_x86_64.whl"
   ```

2. Get the tests of the same release:

   ```
   git clone --depth 1 --branch v2.0.1 https://github.com/Ruleryak/seventy.git seventy-src
   ```

3. Install `objdump` for the tests of the kernel library. It is in the binutils package. On Ubuntu or Debian:

   ```
   sudo apt-get install -y binutils
   ```

   On RHEL, Rocky Linux or AlmaLinux:

   ```
   sudo dnf install -y binutils
   ```

4. Download the model for the tests that read the checkpoint:

   ```
   ~/seventy-test-env/bin/hf download QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4
   ```

5. Run all tests with the `pytest` program of the environment, in the source folder:

   ```
   cd seventy-src && ~/seventy-test-env/bin/pytest
   ```

   Do not use `python -m pytest` here. It puts the current folder first on the module path. Then the tests import
   the Python code of the source folder, not the code of the wheel.

On 4 V100 GPUs with peer-to-peer access, no test fails. A test skips when its checkpoint is not in the Hugging Face
cache (step 4 downloads only the 27B model). The MiniCPM5 reference tests need transformers 5.25.0 (the
`reference` extra), the first release with the MiniCPM5 model. Without peer-to-peer access between the GPUs,
`tests/test_allreduce.py` and `tests/test_ar_nano_streams.py` skip: the engine does not use the custom all-reduce
on these GPUs, and `tests/test_tensor_parallel_gpu.py` tests the NCCL all-reduce that it uses. With fewer than 2
GPUs, the tests for 2 or more GPUs skip.

Some tests need much free host memory, and skip with less: `tests/test_flash_next_reference.py` 70 GiB,
`tests/test_model_reference.py` 50 GiB, `tests/test_moe_reference.py` 40 GiB, `tests/test_inkling2_reference.py`
24 GiB, `tests/test_minicpm5_model.py` 20 GiB.

The reference tests read the first layers of a checkpoint. These variables set how many: `SEVENTY_TEST_LAYERS`
(default 4), `SEVENTY_TEST_MOE_LAYERS` (4), `SEVENTY_TEST_FLASH_NEXT_LAYERS` (4), `SEVENTY_TEST_NANO_BLOCKS` (4),
`SEVENTY_TEST_INKLING_LAYERS` (`6,12`) and `SEVENTY_TEST_MINICPM5_LAYERS` (3).

A test that runs longer than 1800 seconds fails with a `TimeoutError` and writes the stacks of all threads
(`SEVENTY_TEST_TIMEOUT` sets the seconds, `0` turns the limit off). A test that stalls inside C code does not end this
way: after 900 seconds of one test, pytest writes the stacks (`faulthandler_timeout` in `pyproject.toml`).

## Run from the source tree

- The control panel, for this machine only (open http://127.0.0.1:8270/):

  ```
  .venv/bin/seventy panel
  ```

- The control panel, open to the network:

  ```
  .venv/bin/seventy panel --host 0.0.0.0
  ```

- The control panel with a separate home folder, so a test does not change your settings or history:

  ```
  .venv/bin/seventy panel --port 8271 --home /path/to/test-home
  ```

- The engine alone, without the panel (4 GPUs, with the DFlash2 drafter):

  ```
  .venv/bin/seventy engine --model /path/to/model --draft-model /path/to/drafter --gpus 0,1,2,3
  ```

You can run each command again; the panel keeps its settings and history in its home folder.

## Build the wheel

```
CUDACXX=/usr/local/cuda-12.9/bin/nvcc uv build --wheel
```

The wheel is `dist/seventy-<version>-py3-none-manylinux_2_28_x86_64.whl`. It contains
`seventy/_lib/libseventy_kernels.so` compiled for sm_70 and the CPU expert libraries `libseventy_cpu.so` (AVX-512)
and `libseventy_cpu_avx2.so`.

- The tag `manylinux_2_28` comes from `pyproject.toml`. The last install step of the build
  (`cmake/glibc_check.cmake`) stops the build when a shared library of the wheel needs a newer glibc than the tag
  (the glibc symbols that `objdump -T` lists; it needs binutils). `tests/test_kernel_library.py` makes sure that the
  kernel library needs glibc 2.28 at most and links the shared CUDA runtime. Run it on each new build:

  ```
  SEVENTY_KERNELS_LIB=/path/to/libseventy_kernels.so pytest tests/test_kernel_library.py
  ```

- The dependencies in `pyproject.toml` are exact pins (the `test` extra: `pytest>=8.3`). Before a release, update them
  to the versions that the release tests ran with.

## The kernel library

- The CUDA sources are in `csrc/`. `csrc/seventy.h` declares the C functions. Most return 0 or an error code. The
  `*_workspace` and `*_bytes` functions return a size in bytes.
- Python loads the library with `ctypes` (`seventy/ops/_lib.py`). To test another build of the library, set
  `SEVENTY_KERNELS_LIB` to its path.
- The loader refuses a library of another kernel ABI version. When the parameters of a C function change, raise
  `SEVENTY_ABI_VERSION` (`csrc/seventy.h`) and `ABI_VERSION` (`seventy/ops/_lib.py`), then write the record of
  `tests/test_kernel_abi.py` again: `python tests/test_kernel_abi.py`. The test fails on a changed function while
  the version stays. New functions need no new version.
- Each kernel has a test in `tests/` that compares it with a PyTorch reference: most references are in
  `seventy/ops/reference.py`, the others in the tests or in the modules (for example `seventy/engine/penalties.py`).
- For profiling, build with line information: add `--config-settings=cmake.define.SEVENTY_LINEINFO=ON` to the
  install command.

## Compare kernel paths

Some parts have an earlier implementation that you can select for an A/B comparison. Set the variable for the
engine or for the tests. Without the variable, the default path runs.

To compare the drafter counters of two builds (`seventy:spec_*` in `/metrics`), set `SEVENTY_SPEC_PLAIN=0` (and
`SEVENTY_SPEC_ADAPTIVE=0` for a drafter with confidences) for both runs. Plain steps and adaptive rows choose from
measured step times, so without these settings the counters of two identical runs can differ by a few drafts.

| Variable | Value | Effect |
|---|---|---|
| `SEVENTY_PREFILL_ATTN` | `grouped` | Prefill attention on the verify kernel |
| `SEVENTY_PREFILL_ATTN` | `tiles` | Prefill attention on the per-head prefill kernel |
| `SEVENTY_VERIFY_ATTN` | `int8` | Verify attention always on the verify kernel (not on the split-D kernel when a KV head has more than 32 query rows) |
| `SEVENTY_VERIFY_SPLITD_CONTEXT` | a number of tokens | Verify attention on the split-D kernel from this many cached keys, whatever the rows per KV head |
| `SEVENTY_VERIFY_ATTN` | `wmma` | Verify attention on the WMMA kernel |
| `SEVENTY_HD_DECODE` | `block` | Attention for heads of 128 (MiniCPM5, dense Llama models) on INT8 caches: decode and verify steps on `decode_i8_hd_kernel` (not on the warp kernel up to 16 rows per KV head, or on the verify kernel above 32 rows) |
| `SEVENTY_HD_VERIFY_FROM` | `T:keys,...` | Verify steps of T new tokens on heads of 128 (MiniCPM5) on INT8 caches: sequences with fewer cached keys than `keys` on per-token decode blocks, the others on the verify kernel (`inf`: per-token blocks at every context); replaces `attention_hd.VERIFY_FROM` |
| `SEVENTY_HD_PREFILL` | `wmma` | Prefill attention for heads of 128 (MiniCPM5, dense Llama models) on the earlier WMMA kernel (64-token tiles, one block per tile and head) |
| `SEVENTY_INKLING_PREFILL` | `group` | Inkling 2 global layers in prefill steps attend in groups of 21 tokens (not on the head-128 prefill kernel) |
| `SEVENTY_VISION_ATTN` | `sdpa` | The vision towers of Mistral 5 Nano and Inkling 2 attend with PyTorch's SDPA (not the kernel of `csrc/dense_attention.cu`) |
| `SEVENTY_VISION_FUSED` | `0` | The Inkling 2 vision tower runs its residual adds, LayerNorms and rotary embeddings as separate PyTorch operations (not on the kernels of `csrc/vit_fused.cu`) |
| `SEVENTY_AR` | `home` | All-reduce and norm where the home rank of a row also takes the norm |
| `SEVENTY_AR` | `flags` | All-reduce on the flag protocol |
| `SEVENTY_CUSTOM_ALLREDUCE` | `0` | NCCL for all all-reduces (the engine does this itself when the GPUs have no peer-to-peer access, or when its start check finds that peer writes do not arrive). The start check still runs: when it fails, NCCL also runs without peer-to-peer transfers |
| `SEVENTY_GEMM_WK` | `0` | NVFP4 GEMM without the warp split over k |
| `SEVENTY_MOE_WIDE` | `0` | NVFP4 and MXFP4 expert products of prefill plans (slots of 64 rows) on the kernel with one 32-column tile per warp (not two) |
| `SEVENTY_GDN_SCAN` | `single` | Gated DeltaNet prefill state scan in one kernel |
| `SEVENTY_GDN_PREPARE` | `torch` | Gated DeltaNet prefill preparation in PyTorch |
| `SEVENTY_GDN_COMMIT` | `loop` | Gated DeltaNet state commit after speculative verify in one launch per layer |
| `SEVENTY_GDP_SPLITS` | `1`, `2`, `4` or `-1` | Mistral 5 Nano: Gated DeltaProduct decode, verify and commit with this many blocks per head, or (`-1`) decode and verify as two kernels (convolution and gates, then the state) (default: by the number of sequences and heads) |
| `SEVENTY_DRAFTER_FUSED` | `0` | Drafter without the fused kernels |
| `SEVENTY_DRAFTER_FP8` | `0` | Drafter layers in FP16 |
| `SEVENTY_DRAFTER_FP8_WK` | `0` | Drafter FP8 GEMMs on the kernel with a k split over blocks and a reduce kernel |
| `SEVENTY_DRAFTER_FP8_EXTRA` | `none` | The drafter's fc, kv_all, selector and convolution projections in FP16 (or list the ones to keep in FP8, from `fc,kv_all,sel_hidden,conv`) |
| `SEVENTY_DRAFTER_FC_SPLIT` | `0` | The drafter's fc weight whole on every GPU (not split over the input columns) |
| `SEVENTY_DRAFTER_WALK` | `torch` | Drafter selector walk in PyTorch |
| `SEVENTY_SPEC_ACCEPT` | `torch` | Speculative acceptance in PyTorch |
| `SEVENTY_STEP_ROWS` | `0` | The device inputs of speculative verify steps and MTP draft passes (KV slots, positions, row indices) in PyTorch steps (not one launch of `csrc/step_rows.cu`) |
| `SEVENTY_TOP_MERGE` | `0` | On several GPUs, the shards' top candidates of the output head merge in PyTorch steps and a second top-k (not one launch of `csrc/top_merge.cu`) |
| `SEVENTY_AR_GATHER` | `0` | Small all-gathers on several GPUs (sampling statistics, top candidates) on NCCL (not the peer-to-peer all-gather of `csrc/allreduce.cu`) |
| `SEVENTY_HEAD_ARGMAX` | `0` | The draft argmax of an NVFP4 draft head by an FP32 copy of its logits and top-k (not one launch of `csrc/argmax_rows.cu` on the FP16 logits) |
| `SEVENTY_EXPERT_DISK_AHEAD` | `1` | With `--expert-disk`: decode steps also read the next layer's predicted experts (its router on this layer's input) into its host cache, in the same batch of reads (the same replies) |
| `SEVENTY_EXPERT_DISK_DIRECT` | `0` | With `--expert-disk`: buffered reads that drop their pages after each read (not `O_DIRECT`) |
| `SEVENTY_EXPERT_DISK_THREADS` | a number | With `--expert-disk`: reads in flight per GPU (default 8) |
| `SEVENTY_EMBED_KERNEL` | `0` | Embedding rows of token ids by PyTorch indexing and mask steps (not one launch of `csrc/embed_rows.cu`) |
| `SEVENTY_SPEC_BUCKETS` | `pow2` | Graphs of speculative steps only for the powers of two (1, 2, 4, 8, ...) and the largest batch (a batch of 5 to 7 sequences replays the graph of 8) |
| `SEVENTY_DECODE_BUCKETS` | `pow2` | Graphs of decode steps without a drafter only for the powers of two (1, 2, 4, 8, ...) and the largest batch (a batch of 3 replays the graph of 4) |
| `SEVENTY_MOE_ROWS` | `4` or `8` | Pairs per slot of the grouped MoE GEMM (default 2) |
| `SEVENTY_MOE_COLS` | `4` or `8` | Output columns per warp of the grouped MoE GEMM (default 2) |
| `SEVENTY_FP8_LINEAR` | `0` | FP8 and MXFP8 modules load as FP16 (not kept for the FP8 GEMM) |
| `SEVENTY_MXFP8_ROWS` | `1` | MXFP8 modules load as FP8 with one scale per row (lossy), not with their scale per 32 values (the engine option `--mxfp8-rows`) |
| `SEVENTY_FP8_EXPERTS` | `0` | FP8 routed experts (block FP8, FP8 with a scale per row) load as FP16 copies, not as FP8 for the FP8 expert kernel |
| `SEVENTY_FP8_PREFILL` | `dequant` | Prompt steps of FP8 routed experts dequantize each picked expert to FP16 and multiply on cuBLAS (the bits of the FP16 copies), not on the FP8 expert kernel |
| `SEVENTY_FP8_PREFILL_ROWS` | `32` | Prompt steps of FP8 routed experts on the FP8 expert kernel in slots of 32 pairs (default 16) |
| `SEVENTY_SPEC_ROW_BUDGET` | a number of rows | Rows of a speculative step before each sequence verifies fewer drafts (default 32; `0`: every sequence verifies the whole drafter block) |
| `SEVENTY_HC_SPLIT` | `0` | Hyper-connections without the sliced first product |
| `SEVENTY_DENSE_WK_SPLIT` | `0` | Narrow FP16 GEMMs (fewer than 3200 columns, at most 64 rows) without the k split over blocks |
| `SEVENTY_INDEXER_SIDE` | `0` | The indexer of each attention layer on the main stream (not beside the QKV product) |
| `SEVENTY_SIDE_STREAM` | `0` | The shared expert of each MoE layer on the main stream (not beside the routed experts) |
| `SEVENTY_PARALLEL_PARTS` | `0` | The parts of a GGUF projection one after the other (not side by side) |
| `SEVENTY_GGUF_SPLIT_ROWS` | `0` | Q2_K and Q3_K dense products of 17 to 32 activation rows in one launch (not in launches of 16 rows) |
| `SEVENTY_EMBED_HOST` | `0` | A GGUF model's block-quantized embedding table in GPU memory (not in host memory) |
| `SEVENTY_SP_ROWS` | a number of rows | Prefill steps of Qwen4-Exp models (Flash-Next, Qwen4-35B-A3B) on several GPUs split the streams by rows from this many rows (default 256; more than 64 rows on each GPU; `0`: off) |
| `SEVENTY_NANO_GDP` | `0` | Mistral 5 Nano: the Gated DeltaProduct layers in PyTorch (not the kernels of `csrc/gdp.cu`) |
| `SEVENTY_NANO_DSA` | `0` | Mistral 5 Nano: the sparse attention in PyTorch (not the kernels of `csrc/dsa.cu`) |
| `SEVENTY_NANO_FP8` | `1` | Mistral 5 Nano: the BF16 masters of the FP8 projections and shared experts rounded to FP8 with block-32 scales, as Mistral's reference serves them (lossy, half the memory of these layers; the engine option `--nano-fp8`) |
| `SEVENTY_NANO_SELECT_SPLIT` | `0` or a number of keys | Mistral 5 Nano on several GPUs: every GPU selects the sparse-attention keys of all prefill rows (default: from 4096 keys, each GPU selects for its share of the rows and an all-gather joins them) |
| `SEVENTY_NANO_MOE_OVERLAP` | `0` | Mistral 5 Nano: the routed experts after the mixer (not on a side stream beside it) |
| `SEVENTY_NANO_MOE_OVERLAP_PREFILL` | `0` | Mistral 5 Nano: in prefill steps, the routed experts after the mixer (not on a side stream beside it) |
| `SEVENTY_NANO_FUSED_ROUTE` | `0` | Mistral 5 Nano: the routing and the expert plan in two launches |
| `SEVENTY_NANO_GROUP_GEMM` | `0` | Mistral 5 Nano: the router logits and the latent down projection, and the sparse attention's QKV and indexer query, in separate launches |
| `SEVENTY_NANO_FUSED_ADD` | `0` | Mistral 5 Nano: the shared expert's down projection and the sum with the routed output in two launches |
| `SEVENTY_NANO_LATENT_CUSTOM_AR` | `0` | Mistral 5 Nano: the latent sums of the experts through NCCL (not the peer-to-peer all-reduce) |
| `SEVENTY_NANO_AR_STREAMS` | `0` | Mistral 5 Nano: the all-reduce of a branch output and the residual streams in two launches |
| `SEVENTY_NANO_AR_LATENT` | `0` | Mistral 5 Nano: the experts' latent sums in an all-reduce and a norm of their own (not in the mixer's all-reduce) |
| `SEVENTY_NANO_MTP_FUSED` | `0` | Mistral 5 Nano: the MTP layer's norms and residual sums in FP32 PyTorch steps (not the RMS norm kernel with FP16 sums) |
| `SEVENTY_NANO_MTP_OVERLAP` | `0` | Mistral 5 Nano: the MTP layer's routed experts after its attention (not on a side stream beside it) |
| `SEVENTY_MTP_HEAD` | `fp16` | MTP drafters: the drafts read the FP16 output head (not its NVFP4 copy) |
| `SEVENTY_MXFP4_SCALES` | `0` | Mistral 5 Nano: the MXFP4 experts keep one scale per 16 values (3.54 MB instead of 3.34 MB per expert) |
| `SEVENTY_DSA_SCORE_BLOCKS` | a number | Mistral 5 Nano: score blocks per SM of the sparse-attention select step (default `0`: as many as fit) |
| `SEVENTY_DSA_SAMPLED` | `0` | Mistral 5 Nano: prefill selects the sparse-attention keys from the scores of all keys (not with the sampled threshold of `csrc/dsa_prefill.cu`; the same keys) |
| `SEVENTY_DSA_NARROW` | `0` | Mistral 5 Nano: prefill sparse attention with up to 8 heads per GPU on the general kernel (not the narrow kernel of `csrc/dsa_prefill.cu`; the same output) |
| `SEVENTY_INKLING_LOCAL_KV` | `kv` | Inkling 2: the rings of the local layers in the engine's KV format (not FP16) |
| `SEVENTY_INKLING_DRAFT_WINDOW` | a number of tokens | Inkling 2: the positions that the global layer of the DSpark drafter reads (default 4096) |
| `SEVENTY_MINICPM5_PACK_DENSE` | `0` | MiniCPM5: the dense FP16 weights of BF16 checkpoints on cuBLAS (not on the dense GEMM kernel) |
| `SEVENTY_DSPARK_HEAD` | `fp16`, `fp8` or `nvfp4` | DSpark drafters: the copy of the output head that picks the candidates (default `fp8` with an FP8 drafter, else `fp16`) |
| `SEVENTY_DSPARK_TOP_K` | a number | DSpark drafters: the candidates of each draft (default 32): MiniCPM5, the target logits that feed the Markov head; Inkling 2, the top tokens of its draft distribution |
| `SEVENTY_DSPARK_CANDIDATES` | `base` | Inkling 2: the DSpark drafter picks its candidates from the top tokens of the target logits before the Markov bias (not from the whole vocabulary after it, as Mistral's vLLM fork) |
| `SEVENTY_SPEC_ADAPTIVE` | `0` | Drafters with confidences: every step verifies all rows |
| `SEVENTY_SPEC_PLAIN` | `0` | Speculative decoding without plain steps: every step verifies drafts |
| `SEVENTY_ROW_INVARIANT` | `1` | Plain steps, verify steps and other batches give the same tokens (`ROW_INVARIANT` in `seventy/ops/kernels.py`); slower |
| `SEVENTY_SPEC_FULL_VOCAB` | `0` | Sampled rows of top_k 0 and requests with logprobs take the host verify path (not the whole-vocabulary graphs) |
| `SEVENTY_SPEC_FULL_VOCAB_KERNELS` | `0` | Whole-vocabulary sampling in PyTorch steps (not the kernels of `csrc/vocab_sample.cu`) |

For example, to run the engine with the earlier prefill attention:

```
SEVENTY_PREFILL_ATTN=grouped .venv/bin/seventy engine --model /path/to/model --draft-model /path/to/drafter \
  --gpus 0,1,2,3
```

## Speed charts

`bench/results/` has one results file for each release and model (`--key`: `qwen4-35b-a3b`, `flash-next`,
`flash-next-offload`, `27b`, `mistral-5-nano`, `inkling-2-mini`, `minicpm5-15b-a2.5b` or `35b-a3b`). `MODELS` in
`bench/report.py` lists the keys with the name of each model, in the order of the README. Add a new model there before
its first sweep. The docstring of `bench/report.py` gives the format.

To measure a running server and write a results file (2K, 32K and 100K tokens of context with 1, 4 and 8 streams;
four runs of each cell, with the four tasks and the fixed sampling seeds of the sweep, 1,024 tokens per request and the
model's own sampling settings; about an hour on 4 GPUs). The sweep counts the tokens of each stream from the usage
counts that the server sends in every stream chunk, and stops when a reply cannot be counted:

```
.venv/bin/python bench/sweep.py --url http://127.0.0.1:8000 --release 2.0.1 --key 27b \
  --out bench/results/2.0.1-27b.json
```

To measure longer contexts too, give the context lengths. The sweep does not measure a cell whose streams do not fit
in the KV cache or exceed the server's `--max-num-seqs`, or a context length that does not fit in the server's context
length. The results file lists them under `omitted` with the reason, together with runs that have no total (streams
that did not all run at the same time); the charts name them under the axis and the README tables show "not
measured". The sweep then exits with code 3. The charts extend the context axis past 256K when a context is longer:

```
.venv/bin/python bench/sweep.py --url http://127.0.0.1:8000 --contexts 2000,32000,100000,128000,192000,256000 \
  --release 2.0.1 --key 27b --out bench/results/2.0.1-27b.json
```

To make the README charts again (light and dark) from the newest results file of each model:

```
python bench/report.py --images docs/images
```

To print the README speed block of each model (the setup, the cells that were not measured, the chart links and the
tables, in the order of `MODELS`):

```
python bench/report.py --markdown
```

To make a page that shows each release over the release before it:

```
python bench/report.py --html speed-sheet.html
```

To compare two sweeps of the same cells run by run (the speed ratio of each run, and whether the run made the same
text; a run with other text also had other drafts accepted):

```
python bench/report.py --repeat bench/results/A.json bench/results/B.json
```
