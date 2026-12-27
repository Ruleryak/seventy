# seventy

seventy is an inference engine for NVIDIA V100 (sm_70) GPUs. It has an OpenAI-compatible API and a control panel in
the browser.

**Status:** version 2.1.0, tested on 4 Tesla V100-SXM2-32GB GPUs with NVLink.

More: [options and other setups](docs/ADVANCED.md), [mixture-of-experts models](docs/MOE.md),
[design](docs/DESIGN.md), [build and test](docs/DEVELOPING.md).

## Models

| Model | Checkpoints | GPUs of 32 GB |
|---|---|---|
| Qwen3.8-27B | `QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4`, `unsloth/Qwen3.8-27B-GGUF` | 1 to 4 |
| Qwen3.8 distills (2B, 4B, 9B) | `empero-ai/Qwen3.8-4B-Distill` and the others of `empero-ai` | 1 |
| Qwen4-35B-A3B | `RadixArk/Qwen4-35B-A3B-NVFP4`, `unsloth/Qwen4-35B-A3B-GGUF` | 1 to 4 |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B` (BF16) | 3 or 4 |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B-FP8` | 2 to 4; 1 with experts in host memory |
| Qwen3.8 Flash-Next | `nvidia/Qwen3.8-Flash-Next-FP4-Local`, `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` | 3 or 4 |
| Qwen3.8 Flash-Next Coder | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` | 1 to 4 |
| Mistral 5 Nano | `mistralai/NemoChonk-Nano-95B-A7B-Preview` and [its GGUF builds](docs/MOE.md#mistral-5-nano) | 3 or 4; 1 or 2 with experts in host memory; 1 of 12 GB (UD-IQ2_XXS) |
| Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini` and its GGUF builds | 1 to 4 |
| MiniCPM5-15B-A2.5B | `openbmb/MiniCPM5-15B-A2.5B` (BF16) | 2 to 4 |
| MiniCPM5-15B-A2.5B | `openbmb/MiniCPM5-15B-A2.5B-GGUF` | 1 |
| MiniCPM5-2B, MiniCPM5-1B | `openbmb/MiniCPM5-2B-GGUF`, `openbmb/MiniCPM5-1B-GGUF` | 1 |

- Qwen models read text, images and videos; Mistral 5 Nano and Inkling 2 Mini text and images; MiniCPM5 text.
- A drafter makes decoding faster: DFlash2, DSpark or the MTP layer of the model. The panel selects one.
- The panel's **Models** page lists recommended builds with the GPU counts of your machine that each fits; **Find and
  import** checks other builds.
- Mistral 5 Nano has the
  [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md):
  a Model as a Service business and large companies need a commercial license from Mistral.

## Install

You need Linux x86_64 (glibc 2.28 or later) and V100 GPUs with a working driver. You do not need a CUDA toolkit.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) (skip if you have it):

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   export PATH="$HOME/.local/bin:$PATH"
   ```

2. Install seventy and check the GPUs, the driver and the kernel library in the output:

   ```bash
   uv venv --python 3.12 ~/seventy-env &&
   uv pip install --python ~/seventy-env --torch-backend=cu129 \
     "seventy @ https://github.com/Ruleryak/seventy/releases/download/v2.1.0/seventy-2.1.0-py3-none-manylinux_2_28_x86_64.whl" &&
   ~/seventy-env/bin/seventy info
   ```

To update, run step 2 with the URL of the new release.

## Start

### With the panel

1. Start the panel. Do one of these:

   - Browser on the GPU machine (then open http://127.0.0.1:8270/):

     ```bash
     ~/seventy-env/bin/seventy panel
     ```

   - Browser on another computer (then open the printed URL):

     ```bash
     ~/seventy-env/bin/seventy panel --host 0.0.0.0
     ```

   - Docker, browser on the GPU machine (then open http://127.0.0.1:8270/). Docker needs no Install steps, but the
     [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html):

     ```bash
     docker run -d --name seventy --gpus all --ipc host -p 127.0.0.1:8270:8270 -p 127.0.0.1:8000:8000 \
       -v ~/.cache/huggingface:/root/.cache/huggingface -v seventy-state:/state cr.hf.co/ruleryak/seventy:2.1.0
     ```

   - Docker, browser on another computer (then open port 8270 of the GPU machine):

     ```bash
     docker run -d --name seventy --gpus all --ipc host -p 8270:8270 -p 127.0.0.1:8000:8000 \
       -v ~/.cache/huggingface:/root/.cache/huggingface -v seventy-state:/state cr.hf.co/ruleryak/seventy:2.1.0
     ```

2. On **Models**, select **Download** next to a build, and next to its drafter.
3. On **Start**, set the sentence of **Guided** (model, GPUs, use, speed or exactness, thinking), look at **What you
   get**, and select **Start engine**. **Advanced** has every engine option.
4. The **Dashboard** shows speed, requests, KV cache and GPUs.

![The Dashboard of the control panel](docs/images/panel-dashboard-dark.png)

To run the panel at boot, see [Run the panel as a service](docs/ADVANCED.md#run-the-panel-as-a-service).

### Without the panel

`--model` and `--draft-model` take a Hugging Face model ID or a folder; the engine downloads missing files. A GGUF
build is `OWNER/NAME:VARIANT`. Change `--gpus` for another GPU count. The API listens on port 8000; **Ctrl+C** stops
the engine. All options: `~/seventy-env/bin/seventy engine --help` and [docs/ADVANCED.md](docs/ADVANCED.md).

Do one of these:

- Qwen3.8-27B, 4 GPUs, DFlash2:

  ```bash
  ~/seventy-env/bin/seventy engine --model QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
    --draft-model incoai/Qwen3.8-27B-DFlash2 --gpus 0,1,2,3
  ```

- Qwen4-35B-A3B NVFP4, 1 GPU, DFlash2:

  ```bash
  ~/seventy-env/bin/seventy engine --model RadixArk/Qwen4-35B-A3B-NVFP4 \
    --draft-model RadixArk/Qwen4-35B-A3B-Dflash2 --gpus 0
  ```

- Qwen4-35B-A3B GGUF, 1 GPU, MTP:

  ```bash
  ~/seventy-env/bin/seventy engine --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --gpus 0 --draft-model mtp
  ```

- Qwen3.8 Flash-Next, 4 GPUs, MTP:

  ```bash
  ~/seventy-env/bin/seventy engine --model nvidia/Qwen3.8-Flash-Next-FP4-Local --gpus 0,1,2,3 --draft-model mtp
  ```

- Mistral 5 Nano, 3 GPUs, MTP:

  ```bash
  ~/seventy-env/bin/seventy engine --model mistralai/NemoChonk-Nano-95B-A7B-Preview --gpus 0,1,2 --draft-model mtp
  ```

- Inkling 2 Mini, 1 GPU, DFlash2:

  ```bash
  ~/seventy-env/bin/seventy engine --model thinkingmachines/Inkling-2-Mini \
    --draft-model incoai/Inkling-2-Mini-DFlash2 --gpus 0
  ```

- MiniCPM5-15B-A2.5B, 2 GPUs, DSpark:

  ```bash
  ~/seventy-env/bin/seventy engine --model openbmb/MiniCPM5-15B-A2.5B \
    --draft-model openbmb/MiniCPM5-15B-A2.5B-DSpark --gpus 0,1
  ```

- MiniCPM5-15B-A2.5B GGUF, 1 GPU, DSpark:

  ```bash
  ~/seventy-env/bin/seventy engine --model openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M \
    --draft-model openbmb/MiniCPM5-15B-A2.5B-DSpark --gpus 0
  ```

## Send a request

```bash
curl --fail-with-body -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.8-27B-QUASAR-NVFP4",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

- `/v1/models` gives the model name. The thinking is in `reasoning_content`.
- `reasoning_effort`: Mistral 5 Nano `low`, `high` (default) or `max`; Inkling 2 Mini `none` to `max` (default
  `high`); Qwen4-35B-A3B `off`, `low`, `high` (default) or `xhigh`. Other OpenAI values select the nearest level.
- Images: an `image_url` part with a `data:` or `http(s):` URL. Videos (Qwen): a `video_url` part.
  [Limits](docs/ADVANCED.md#images).
- Streaming: `"stream": true`.
- Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/health`,
  `/metrics`, `/info` (settings, memory, and slower paths with their reasons).

## Speed

4 Tesla V100-SXM2-32GB GPUs, NVLink, 250 W, the model's default KV cache (`int8g32` for Qwen4 and Flash-Next, `int8`
for the others). Each request makes 1,024 tokens with thinking on and the model's sampling settings. Each point is the
mean of 4 runs (an explanation, prose, code and a calculation); the bar shows their range. Decode tests read the prompt
from the prefix cache. To measure your own GPUs, see "Speed charts" in [docs/DEVELOPING.md](docs/DEVELOPING.md).

<details>
<summary><b>Qwen4-35B-A3B</b> (NVFP4, DFlash2)</summary>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-qwen4-35b-a3b-total-dark.svg">
<img alt="Qwen4-35B-A3B: total decode speed" src="docs/images/speed-qwen4-35b-a3b-total-light.svg"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-qwen4-35b-a3b-stream-dark.svg">
<img alt="Qwen4-35B-A3B: decode speed per stream" src="docs/images/speed-qwen4-35b-a3b-stream-light.svg"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-qwen4-35b-a3b-prefill-dark.svg">
<img alt="Qwen4-35B-A3B: prefill speed" src="docs/images/speed-qwen4-35b-a3b-prefill-light.svg"></picture>

<details>
<summary>Measured values</summary>

| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |
|---:|---:|---:|---:|
| 2,000 | 1 | 195 | 195 |
| 2,000 | 4 | 125 | 495 |
| 2,000 | 8 | 101 | 800 |
| 32,000 | 1 | 163 | 163 |
| 32,000 | 4 | 119 | 469 |
| 32,000 | 8 | 99 | 785 |
| 100,000 | 1 | 161 | 161 |
| 100,000 | 4 | 108 | 425 |
| 100,000 | 8 | 90 | 710 |
| 128,000 | 1 | 162 | 162 |
| 128,000 | 4 | 107 | 421 |
| 128,000 | 8 | 86 | 685 |
| 256,000 | 1 | 148 | 148 |
| 256,000 | 4 | 90 | 356 |
| 256,000 | 8 | 75 | 597 |
| 512,000 | 1 | 110 | 110 |
| 512,000 | 4 | 70 | 276 |
| 512,000 | 8 | 60 | 477 |
| 1,000,000 | 1 | 90 | 90 |
| 1,000,000 | 4 | 47 | 209 |

| Prompt (tokens) | Prefill tokens/s | Prefill time |
|---:|---:|---:|
| 2,000 | 9,588 | 0.2 s |
| 32,000 | 13,809 | 2.3 s |
| 100,000 | 12,930 | 7.7 s |
| 128,000 | 12,022 | 10.6 s |
| 256,000 | 9,307 | 27.5 s |
| 512,000 | 6,258 | 81.8 s |
| 1,000,000 | 4,299 | 232.6 s |

</details>
</details>

<details>
<summary><b>Qwen3.8 Flash-Next</b> (NVFP4, MTP)</summary>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-total-dark.svg">
<img alt="Qwen3.8 Flash-Next: total decode speed" src="docs/images/speed-flash-next-total-light.svg"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-stream-dark.svg">
<img alt="Qwen3.8 Flash-Next: decode speed per stream" src="docs/images/speed-flash-next-stream-light.svg"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-prefill-dark.svg">
<img alt="Qwen3.8 Flash-Next: prefill speed" src="docs/images/speed-flash-next-prefill-light.svg"></picture>

<details>
<summary>Measured values</summary>

| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |
|---:|---:|---:|---:|
| 2,000 | 1 | 121 | 121 |
| 2,000 | 4 | 81 | 320 |
| 2,000 | 8 | 63 | 498 |
| 32,000 | 1 | 123 | 123 |
| 32,000 | 4 | 76 | 304 |
| 32,000 | 8 | 61 | 490 |
| 100,000 | 1 | 119 | 119 |
| 100,000 | 4 | 74 | 289 |
| 100,000 | 8 | 57 | 454 |
| 256,000 | 1 | 108 | 108 |
| 256,000 | 4 | 67 | 265 |

| Prompt (tokens) | Prefill tokens/s | Prefill time |
|---:|---:|---:|
| 2,000 | 5,651 | 0.4 s |
| 32,000 | 7,260 | 4.4 s |
| 100,000 | 6,931 | 14.4 s |
| 256,000 | 5,408 | 47.3 s |

</details>
</details>

<details>
<summary><b>Qwen3.8 Flash-Next, 25 % of the experts in host memory</b></summary>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-offload-total-dark.svg">
<img alt="Flash-Next with offload: total decode speed" src="docs/images/speed-flash-next-offload-total-light.svg">
</picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-offload-stream-dark.svg">
<img alt="Flash-Next with offload: decode speed per stream" src="docs/images/speed-flash-next-offload-stream-light.svg">
</picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-flash-next-offload-prefill-dark.svg">
<img alt="Flash-Next with offload: prefill speed" src="docs/images/speed-flash-next-offload-prefill-light.svg">
</picture>

<details>
<summary>Measured values</summary>

| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |
|---:|---:|---:|---:|
| 2,000 | 1 | 111 | 111 |
| 2,000 | 4 | 63 | 247 |
| 2,000 | 8 | 44 | 345 |
| 32,000 | 1 | 111 | 111 |
| 32,000 | 4 | 64 | 252 |
| 32,000 | 8 | 47 | 374 |
| 100,000 | 1 | 107 | 107 |
| 100,000 | 4 | 61 | 243 |
| 100,000 | 8 | 46 | 368 |
| 256,000 | 1 | 99 | 99 |
| 256,000 | 4 | 59 | 233 |
| 256,000 | 8 | 42 | 334 |

| Prompt (tokens) | Prefill tokens/s | Prefill time |
|---:|---:|---:|
| 2,000 | 2,112 | 0.9 s |
| 32,000 | 6,305 | 5.1 s |
| 100,000 | 5,924 | 16.9 s |
| 256,000 | 4,898 | 52.3 s |

</details>
</details>

<details>
<summary><b>Qwen3.8-27B</b> (NVFP4, DFlash2)</summary>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-27b-total-dark.svg">
<img alt="Qwen3.8-27B: total decode speed" src="docs/images/speed-27b-total-light.svg"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-27b-stream-dark.svg">
<img alt="Qwen3.8-27B: decode speed per stream" src="docs/images/speed-27b-stream-light.svg"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-27b-prefill-dark.svg">
<img alt="Qwen3.8-27B: prefill speed" src="docs/images/speed-27b-prefill-light.svg"></picture>

<details>
<summary>Measured values</summary>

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

| Prompt (tokens) | Prefill tokens/s | Prefill time |
|---:|---:|---:|
| 2,000 | 3,974 | 0.5 s |
| 32,000 | 4,112 | 7.8 s |
| 100,000 | 3,284 | 30.4 s |
| 256,000 | 2,220 | 115.3 s |

</details>
</details>

<details>
<summary><b>Mistral 5 Nano</b> (MXFP4 experts, MTP)</summary>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-mistral-5-nano-total-dark.svg">
<img alt="Mistral 5 Nano: total decode speed" src="docs/images/speed-mistral-5-nano-total-light.svg"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-mistral-5-nano-stream-dark.svg">
<img alt="Mistral 5 Nano: decode speed per stream" src="docs/images/speed-mistral-5-nano-stream-light.svg"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-mistral-5-nano-prefill-dark.svg">
<img alt="Mistral 5 Nano: prefill speed" src="docs/images/speed-mistral-5-nano-prefill-light.svg"></picture>

<details>
<summary>Measured values</summary>

| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |
|---:|---:|---:|---:|
| 2,000 | 1 | 193 | 193 |
| 2,000 | 4 | 140 | 563 |
| 2,000 | 8 | 113 | 889 |
| 32,000 | 1 | 198 | 198 |
| 32,000 | 4 | 138 | 542 |
| 32,000 | 8 | 108 | 854 |
| 100,000 | 1 | 188 | 188 |
| 100,000 | 4 | 139 | 552 |
| 100,000 | 8 | 107 | 849 |
| 128,000 | 1 | 202 | 202 |
| 128,000 | 4 | 137 | 544 |
| 128,000 | 8 | 104 | 821 |
| 256,000 | 1 | 195 | 195 |
| 256,000 | 4 | 120 | 475 |
| 256,000 | 8 | 90 | 711 |
| 512,000 | 1 | 162 | 162 |
| 512,000 | 4 | 97 | 409 |
| 1,000,000 | 1 | 157 | 157 |

| Prompt (tokens) | Prefill tokens/s | Prefill time |
|---:|---:|---:|
| 2,000 | 8,606 | 0.2 s |
| 32,000 | 11,450 | 2.8 s |
| 100,000 | 11,355 | 8.8 s |
| 128,000 | 11,209 | 11.4 s |
| 256,000 | 10,809 | 23.7 s |
| 512,000 | 9,876 | 51.8 s |
| 1,000,000 | 8,448 | 118.4 s |

</details>
</details>

<details>
<summary><b>Inkling 2 Mini</b> (NVFP4, DFlash2)</summary>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-inkling-2-mini-total-dark.svg">
<img alt="Inkling 2 Mini: total decode speed" src="docs/images/speed-inkling-2-mini-total-light.svg"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-inkling-2-mini-stream-dark.svg">
<img alt="Inkling 2 Mini: decode speed per stream" src="docs/images/speed-inkling-2-mini-stream-light.svg"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-inkling-2-mini-prefill-dark.svg">
<img alt="Inkling 2 Mini: prefill speed" src="docs/images/speed-inkling-2-mini-prefill-light.svg"></picture>

<details>
<summary>Measured values</summary>

| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |
|---:|---:|---:|---:|
| 2,000 | 1 | 178 | 178 |
| 2,000 | 4 | 86 | 332 |
| 2,000 | 8 | 71 | 564 |
| 32,000 | 1 | 140 | 140 |
| 32,000 | 4 | 72 | 286 |
| 32,000 | 8 | 63 | 496 |
| 100,000 | 1 | 125 | 125 |
| 100,000 | 4 | 67 | 261 |
| 100,000 | 8 | 55 | 439 |
| 128,000 | 1 | 132 | 132 |
| 128,000 | 4 | 64 | 251 |
| 128,000 | 8 | 56 | 445 |
| 256,000 | 1 | 125 | 125 |
| 256,000 | 4 | 57 | 223 |
| 256,000 | 8 | 47 | 374 |
| 512,000 | 1 | 110 | 110 |
| 512,000 | 4 | 46 | 180 |
| 512,000 | 8 | 37 | 298 |
| 1,000,000 | 1 | 88 | 88 |
| 1,000,000 | 4 | 30 | 125 |

| Prompt (tokens) | Prefill tokens/s | Prefill time |
|---:|---:|---:|
| 2,000 | 5,678 | 0.4 s |
| 32,000 | 7,958 | 4.0 s |
| 100,000 | 7,084 | 14.1 s |
| 128,000 | 6,775 | 18.9 s |
| 256,000 | 5,692 | 45.0 s |
| 512,000 | 4,291 | 119.3 s |
| 1,000,000 | 2,911 | 343.5 s |

</details>
</details>

<details>
<summary><b>MiniCPM5-15B-A2.5B</b> (BF16, DSpark)</summary>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-minicpm5-15b-a2.5b-total-dark.svg">
<img alt="MiniCPM5-15B-A2.5B: total decode speed" src="docs/images/speed-minicpm5-15b-a2.5b-total-light.svg">
</picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-minicpm5-15b-a2.5b-stream-dark.svg">
<img alt="MiniCPM5-15B-A2.5B: decode speed per stream" src="docs/images/speed-minicpm5-15b-a2.5b-stream-light.svg">
</picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-minicpm5-15b-a2.5b-prefill-dark.svg">
<img alt="MiniCPM5-15B-A2.5B: prefill speed" src="docs/images/speed-minicpm5-15b-a2.5b-prefill-light.svg">
</picture>

<details>
<summary>Measured values</summary>

| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |
|---:|---:|---:|---:|
| 2,000 | 1 | 373 | 373 |
| 2,000 | 4 | 182 | 720 |
| 2,000 | 8 | 123 | 957 |
| 32,000 | 1 | 278 | 278 |
| 32,000 | 4 | 146 | 576 |
| 32,000 | 8 | 96 | 766 |
| 100,000 | 1 | 250 | 250 |
| 100,000 | 4 | 117 | 465 |
| 100,000 | 8 | 76 | 601 |
| 128,000 | 1 | 235 | 235 |
| 128,000 | 4 | 114 | 450 |
| 128,000 | 8 | 69 | 545 |
| 256,000 | 1 | 224 | 224 |
| 256,000 | 4 | 87 | 346 |
| 256,000 | 8 | 51 | 404 |
| 512,000 | 1 | 181 | 181 |
| 512,000 | 4 | 70 | 266 |

| Prompt (tokens) | Prefill tokens/s | Prefill time |
|---:|---:|---:|
| 2,000 | 8,086 | 0.2 s |
| 32,000 | 12,466 | 2.6 s |
| 100,000 | 6,612 | 15.1 s |
| 128,000 | 5,591 | 22.9 s |
| 256,000 | 3,253 | 78.7 s |
| 512,000 | 1,768 | 289.6 s |

</details>
</details>

## Credits

seventy uses methods from these projects. Each source file names the project at the code that uses it.

| Project | Used for | License |
|---|---|---|
| [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM), a fork of [vLLM](https://github.com/vllm-project/vllm) | all-reduce push protocol, split-D prefill attention, `bad_words` and `repetition_detection` | Apache-2.0 |
| [DeepSpec](https://github.com/deepseek-ai/DeepSpec) | DSpark drafter and its Markov head | MIT |
| [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | chunked gated delta rule | MIT |
| [ggml](https://github.com/ggml-org/llama.cpp) (llama.cpp) | GGUF format and block formats, int8 dot products (`csrc/ggml/`), GGUF converter names, parts of the Mistral 5 Nano and Inkling 2 models, sampler chain (DRY: Koboldcpp, original author pi6am), tool-call grammars | MIT |
| [Looped-Qwen3.8](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) ([loopedqwen](https://github.com/jasontitus/loopedqwen), [loopedqwen-next](https://github.com/jasontitus/loopedqwen-next)) | loop adapter format and passes | MIT |
| [LoopUS](https://huggingface.co/yhfgyyf/loop-Qwen4-35B-A3B-FP8) ([looped-Qwen3.8-Qwen4](https://github.com/yhfgyyf/looped-Qwen3.8-Qwen4)) | Qwen4 loop adapter | Apache-2.0 |
| [Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) (Mistral's fork of vLLM) | Mistral 5 Nano model, vision tower and reply parser; Inkling 2 DSpark drafter | Apache-2.0 |
| [mistral-common](https://github.com/mistralai/mistral-common) | Mistral request encoding, Tekken tokenizer, Mistral 5 Nano image rules | Apache-2.0 |
| [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Qwen4 chat encoding (`encoding_qwen4.py`) | Apache-2.0 |
| [Strata](https://github.com/Niko1221/Strata) | Q2_0 MTP experts, hyper-connection sums, fused int8 expert kernel (license: `seventy/data/LICENSE.strata`) | MIT |
| [transformers](https://github.com/huggingface/transformers) | Inkling 2 and MiniCPM5 text models, Inkling 2 vision tower and image processor (`seventy/multimodal.py`), Tekken BPE conversion, `continue_final_message` | Apache-2.0 |

## License

seventy is licensed under the Apache License 2.0 ([LICENSE](LICENSE)). The libraries that it installs and the model
weights have their own licenses.
