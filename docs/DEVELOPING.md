# Developing seventy

## What you need

- Linux x86-64 (glibc 2.28 or later), V100 GPUs and a driver of branch 580.
- The CUDA 12.9 toolkit (`nvcc`). CUDA 13 cannot compile for sm_70.
- [uv](https://docs.astral.sh/uv/), or Python 3.12 with pip.

## Build and install

1. Make a virtual environment:

   ```
   uv venv --python 3.12 .venv
   ```

2. Install seventy in editable mode with the test tools (this compiles the kernels). Do one of these:

   ```
   CUDACXX=/usr/local/cuda-12.9/bin/nvcc uv pip install -e ".[test]"
   ```

   With the reference libraries (Transformers, mistral_common) for the reference tests:

   ```
   CUDACXX=/usr/local/cuda-12.9/bin/nvcc uv pip install -e ".[test,reference]"
   ```

   After a change in `csrc/`, run the install command again.

3. Check: `.venv/bin/seventy info`.

## Run the tests

Do one of these:

- Tests without a GPU or a model:

  ```
  .venv/bin/pytest -m "not gpu and not model"
  ```

- Kernel tests on one GPU:

  ```
  CUDA_VISIBLE_DEVICES=0 .venv/bin/pytest -m "gpu and not model"
  ```

- Tests that read a checkpoint (from the Hugging Face cache or a `SEVENTY_TEST_*` variable; a test skips without it
  and its message names the variable):

  ```
  SEVENTY_TEST_MODEL=/path/to/checkpoint .venv/bin/pytest -m model
  ```

A test that runs longer than 1800 seconds fails (`SEVENTY_TEST_TIMEOUT` sets the seconds, `0`: no limit).

## Test an installed wheel

1. Install the wheel with the test tools and the reference libraries:

   ```
   uv venv --python 3.12 ~/seventy-test-env &&
   uv pip install --python ~/seventy-test-env --torch-backend=cu129 \
     "seventy[test,reference] @ https://github.com/Ruleryak/seventy/releases/download/v2.1.2/seventy-2.1.2-py3-none-manylinux_2_28_x86_64.whl"
   ```

2. Get the tests of the same release:

   ```
   git clone --depth 1 --branch v2.1.2 https://github.com/Ruleryak/seventy.git seventy-src
   ```

3. Install `objdump` (binutils: `sudo apt-get install -y binutils` or `sudo dnf install -y binutils`).
4. Run the tests with the environment's `pytest` (not `python -m pytest`, which imports the source folder):

   ```
   cd seventy-src && ~/seventy-test-env/bin/pytest
   ```

Tests skip when their checkpoint, their GPU count, peer-to-peer access or enough host memory is missing.

## Build the wheel

```
CUDACXX=/usr/local/cuda-12.9/bin/nvcc uv build --wheel
```

- The wheel holds `libseventy_kernels.so` (sm_70) and the CPU expert libraries `libseventy_cpu.so` (AVX-512) and
  `libseventy_cpu_avx2.so`.
- The build stops when a library needs a newer glibc than `manylinux_2_28` (`cmake/glibc_check.cmake`; needs
  binutils). Check each new build with
  `SEVENTY_KERNELS_LIB=/path/to/libseventy_kernels.so pytest tests/test_kernel_library.py`.
- The dependencies in `pyproject.toml` are exact pins. Before a release, set them to the tested versions.

## The kernel library

- `csrc/seventy.h` declares the C functions; Python loads them with `ctypes` (`seventy/ops/_lib.py`).
  `SEVENTY_KERNELS_LIB` selects another build.
- When the parameters of a C function change, raise `SEVENTY_ABI_VERSION` (`csrc/seventy.h`) and `ABI_VERSION`
  (`seventy/ops/_lib.py`), then run `python tests/test_kernel_abi.py`.
- Each kernel has a test against a PyTorch reference (most in `seventy/ops/reference.py`).
- Line information for profiling: add `--config-settings=cmake.define.SEVENTY_LINEINFO=ON` to the install command.
- Some parts keep an earlier path for A/B comparisons, selected by a `SEVENTY_*` environment variable for the engine
  or the tests. `git grep -n 'environ.get("SEVENTY_' seventy` lists them.
- `SEVENTY_ROW_INVARIANT=1` is the engine option `--repeatable` ([ADVANCED.md](ADVANCED.md#engine-options)).

## Speed charts

`bench/results/` has one results file per release and model. `MODELS` in `bench/report.py` lists the model keys;
the README block and its pictures leave out the keys in `RETIRED`.

1. Start the engine, then measure it (2K, 32K and 100K tokens of context with 1, 4 and 8 streams; `--contexts` sets
   other lengths; cells that do not fit are listed under `omitted`, and the sweep exits with code 3):

   ```
   .venv/bin/python bench/sweep.py --url http://127.0.0.1:8000 --release 2.1.2 --key 27b \
     --out bench/results/2.1.2-27b.json
   ```

   A timed run counts only when the server's prefix-cache counters show that every prompt came from the prefix cache
   on the GPUs. The sweep runs such a run again one time, then stops with an error. `bench/report.py` refuses a
   results file with such a run.

2. Make the charts and the README speed block. Do one or more of these:

   ```
   python bench/report.py --images docs/images
   ```

   ```
   python bench/report.py --markdown
   ```

   ```
   python bench/report.py --repeat bench/results/A.json bench/results/B.json
   ```
