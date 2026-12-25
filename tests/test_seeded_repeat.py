"""Gate: under strict seeded conditions a reply repeats. The same chat request with an image, greedy or with the same
seed, on the same number of GPUs (1 to 4), gives the same tokens in two requests of one engine start and in a second
engine start, with the FP16 vision tower and, for Mistral 5 Nano, the FP32 one (vision_precision fp32). No drafter;
the engine's defaults otherwise (prefix cache on). Models: SEVENTY_TEST_INKLING_MODEL, SEVENTY_TEST_NANO_MODEL,
SEVENTY_TEST_QWEN4_MODEL (no defaults: a missing variable skips its cases). A model that does not fit on a number of
GPUs skips that number with the engine's reason. SEVENTY_TEST_REPEAT_OUT (a folder) keeps the tokens of each case
as JSON. Identity across GPU counts is a separate property and not part of this gate."""

import io
import os
import re
import signal
from queue import Empty

import pytest
import torch

from seventy.ops import kernels_available

pytestmark = [pytest.mark.gpu, pytest.mark.model, pytest.mark.slow,
              pytest.mark.skipif(not (torch.cuda.is_available() and kernels_available()),
                                 reason="needs a CUDA GPU and the kernel library")]

MODELS = {"inkling": "SEVENTY_TEST_INKLING_MODEL", "nano": "SEVENTY_TEST_NANO_MODEL",
          "qwen4": "SEVENTY_TEST_QWEN4_MODEL"}
FP32_VISION = {"nano"}
"""Models whose vision tower has an FP32 path (--vision-precision fp32: the family's vision_precisions)."""
NO_FIT = re.compile(r"^(the model and the drafter do|the model does) not fit on \d+ GPUs?: |"
                    r"^not enough GPU memory for the activations: ")
"""The engine's refusals of a start that needs more GPU memory than the GPUs have (RuntimeError of
seventy.memory.weights_shortage, load_shortage and activation_shortage)."""
TOKENS = 128
TEXT = "Describe this picture: the shapes, their colors and where they are. Then count the bars."
CASES = {"greedy": dict(temperature=0.0), "seeded": dict(temperature=1.0, top_k=0, seed=1234)}


def _image_url() -> str:
    """A PNG data URL of a fixed synthetic picture (bars, a circle, a text label), 448 x 336 pixels."""
    import base64

    from PIL import Image, ImageDraw

    img = Image.new("RGB", (448, 336), (250, 248, 240))
    draw = ImageDraw.Draw(img)
    for i, (h, color) in enumerate(((120, (200, 40, 40)), (200, (40, 120, 200)), (80, (40, 170, 80)),
                                    (160, (230, 160, 30)))):
        draw.rectangle((40 + 70 * i, 300 - h, 90 + 70 * i, 300), fill=color)
    draw.ellipse((330, 40, 420, 130), fill=(120, 60, 160))
    draw.text((320, 150), "Q3 sales", fill=(20, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def image_prompt(path: str):
    """(token ids, seventy.multimodal.PromptImages) of a one-turn chat request with the picture, as the server builds
    it (seventy.api.server.create_app's chat_prompt)."""
    from pathlib import Path

    from seventy import families, multimodal
    from seventy.api.prefix_tokens import encode_text
    from seventy.config import load_config

    path = Path(path)
    cfg = load_config(path)
    chat = families.of(cfg).chat(path, cfg)
    url = _image_url()
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                             {"type": "text", "text": TEXT}]}]
    if chat.images is not None:
        ids, _, info = chat.images(messages, None, {}, [url], None)
        return ids, info
    ids, _ = chat.prompt(messages, None, {}, True)
    images_cfg = multimodal.ImageSettings.from_model(path)
    media = [multimodal.Media("image", [multimodal.load_image(url, images_cfg)])]
    tokens = multimodal.MediaTokens(cfg.image_token_id, cfg.video_token_id, cfg.vision_start_token_id,
                                    cfg.vision_end_token_id)
    return multimodal.expand(ids, media, tokens, images_cfg.merge_size, lambda t: encode_text(chat.tokenizer, t))


def engine_start(path: str, gpus: int, fp32: bool, queue) -> None:
    """One engine start in this process: each case twice, one request after the other. Puts {case: [tokens, tokens]}
    on the queue, or ("skip", reason) when the model does not fit on the GPUs."""
    os.environ.pop("SEVENTY_SPEC_PLAIN", None)
    from seventy.engine.engine import Engine, EngineConfig
    from seventy.engine.sampling import SamplingParams

    try:
        try:
            eng = Engine(EngineConfig(model=str(path), max_num_seqs=2, max_model_len=8192, tensor_parallel=gpus,
                                      vision_precision="fp32" if fp32 else "fp16"))
        except (ValueError, RuntimeError) as e:
            if NO_FIT.match(str(e)):
                queue.put(("skip", f"does not fit on {gpus} GPUs: {e}"))
                return
            raise
        try:
            ids, images = image_prompt(path)
            out = {}
            for case, kw in CASES.items():
                runs = []
                for _ in range(2):
                    rid = eng.add_request(list(ids), SamplingParams(max_tokens=TOKENS, ignore_eos=True, **kw),
                                          images=images)
                    toks = []
                    while eng.has_work():
                        for o in eng.step():
                            if o.id == rid:
                                toks += o.new_tokens
                    runs.append(toks)
                out[case] = runs
            queue.put(out)
        finally:
            eng.close()
    except Exception as e:
        queue.put(("error", f"{type(e).__name__}: {e}"))


def _stop_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_start(path: str, gpus: int, fp32: bool, timeout: float = 3600.0):
    """engine_start in a process group of its own (its tensor-parallel workers die with it)."""
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_group_start, args=(path, gpus, fp32, queue))
    proc.start()
    try:
        result = queue.get(timeout=timeout)
    except Empty:
        result = ("error", f"no result within {timeout:.0f} s")
    proc.join(60)
    if proc.is_alive():
        _stop_group(proc.pid)
        proc.join(10)
    return result


def _group_start(path, gpus, fp32, queue):
    os.setpgrp()
    engine_start(path, gpus, fp32, queue)


@pytest.mark.parametrize("fp32", [False, True], ids=["fp16-vision", "fp32-vision"])
@pytest.mark.parametrize("gpus", [1, 2, 3, 4])
@pytest.mark.parametrize("model", sorted(MODELS))
def test_seeded_replies_repeat_on_the_same_gpus(model, gpus, fp32):
    """Two requests in one engine start and the requests of a second start give the same tokens (greedy and
    seeded)."""
    path = os.environ.get(MODELS[model])
    if not path:
        pytest.skip(f"set {MODELS[model]} to the {model} checkpoint")
    if fp32 and model not in FP32_VISION:
        pytest.skip(f"the {model} vision tower has no FP32 path")
    if torch.cuda.device_count() < gpus:
        pytest.skip(f"needs {gpus} GPUs")
    starts = [run_start(path, gpus, fp32) for _ in range(2)]
    for r in starts:
        if isinstance(r, tuple) and r[0] == "skip":
            pytest.skip(r[1])
        assert not (isinstance(r, tuple) and r[0] == "error"), r[1]
    out = os.environ.get("SEVENTY_TEST_REPEAT_OUT")
    if out:
        import json

        with open(os.path.join(out, f"{model}-{gpus}gpu-{'fp32' if fp32 else 'fp16'}.json"), "w") as f:
            json.dump(starts, f)
    for case in CASES:
        ref = starts[0][case][0]
        assert len(ref) == TOKENS, (case, len(ref))
        for s, r in enumerate(starts):
            for i, toks in enumerate(r[case]):
                first = next((j for j, (a, b) in enumerate(zip(ref, toks)) if a != b), None)
                assert toks == ref, f"{case}: start {s + 1} request {i + 1} differs from token {first} on"
