"""Images for the vision tower reach the tensor-parallel workers through the process group, not the pipes: rank 0
sends a message with the shape and type only (ModelRunner.encode), every rank encodes the same pixels. CPU, 3
processes over gloo, a stand-in tower that keeps its input."""

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
from conftest import from_ranks

from seventy.engine import distributed

WAIT = 600
IMAGES = (("uint8", (37, 52, 3)), ("float32", (56, 84, 3)), ("uint8", (2, 28, 56, 3)))


def pixels_of(dtype: str, shape: tuple) -> np.ndarray:
    rng = np.random.default_rng(len(shape) + shape[0])
    return (rng.integers(0, 256, shape).astype(dtype) if dtype == "uint8"
            else (rng.random(shape) * 255).astype(dtype))


class Tower:
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        return image.clone()


class Model:
    vision = Tower()


class Pipe:
    def __init__(self):
        self.sent = []

    def send_bytes(self, data: bytes) -> None:
        self.sent.append(data)


def _rank(rank, size, port, queue):
    import pickle

    from seventy.engine.runner import ModelRunner

    distributed.init(rank, size, port, "gloo")
    pipe = Pipe()
    runner = ModelRunner(Model(), None, torch.device("cpu"), peers=[pipe] if rank == 0 else ())
    for i, (dtype, shape) in enumerate(IMAGES):
        key = f"r/{i}"
        if rank == 0:
            runner.encode(key, pixels_of(dtype, shape))
        else:
            runner.encode_broadcast(key, shape, dtype)
    same = all(np.array_equal(runner.images[f"r/{i}"].numpy(), pixels_of(*image)) for i, image in enumerate(IMAGES))
    messages = [pickle.loads(m) for m in pipe.sent]
    queue.put((rank, same, messages, max((len(m) for m in pipe.sent), default=0)))
    distributed.shutdown()


def test_workers_get_the_pixels_by_broadcast():
    size = 3
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = distributed.free_port()
    procs = [ctx.Process(target=_rank, args=(r, size, port, queue)) for r in range(size)]
    for p in procs:
        p.start()
    try:
        results = sorted(from_ranks(queue, procs, WAIT) for _ in range(size))
    finally:
        for p in procs:
            p.join(timeout=120)
    assert all(same for _, same, _, _ in results)
    _, _, messages, largest = results[0]
    assert [m[0] for m in messages] == ["encode_bcast"] * len(IMAGES)
    assert [(m[2], m[3]) for m in messages] == [(shape, dtype) for dtype, shape in IMAGES]
    assert largest < 200


def test_one_rank_encodes_without_messages():
    from seventy.engine.runner import ModelRunner

    runner = ModelRunner(Model(), None, torch.device("cpu"))
    pixels = pixels_of("uint8", (10, 20, 3))
    runner.encode("k", pixels)
    assert np.array_equal(runner.images["k"].numpy(), pixels)


@pytest.fixture(autouse=True)
def _threads():
    torch.set_num_threads(2)
