"""Stream order of the decode expert prefetch (MoE._prefetch, join_prefetch), checked on the CPU with a model of CUDA
streams and events: the operations of each stream run in order, and wait_stream / wait_event order a stream after the
operations that the other stream or the event had at that time. In a looped model a core layer runs once per pass,
so the layer it is linked to is requested once per pass: each prefetch must end before the next router product and
request of its layer (it reads those logits and publishes under that request), and the next prefetch must start
after the plan that adopted the copies of the previous one."""

from types import SimpleNamespace

import torch


class _Order:
    """The operations of all streams and the order between them."""

    def __init__(self):
        self.ops = []
        self.after = {}

    def add(self, stream, what):
        n = len(self.ops)
        self.ops.append(what)
        self.after[n] = set(stream.waits)
        if stream.last is not None:
            self.after[n].add(stream.last)
        stream.waits = set()
        stream.last = n
        return n

    def before(self, a: int, b: int) -> bool:
        """Whether operation a ends before operation b starts."""
        todo, seen = [b], set()
        while todo:
            n = todo.pop()
            for p in self.after[n]:
                if p == a:
                    return True
                if p not in seen:
                    seen.add(p)
                    todo.append(p)
        return False


class _Stream:
    def __init__(self, order, name):
        self.order, self.name, self.last, self.waits = order, name, None, set()

    def wait_stream(self, other):
        if other.last is not None:
            self.waits.add(other.last)

    def wait_event(self, event):
        if event.op is not None:
            self.waits.add(event.op)


class _Event:
    def __init__(self):
        self.op = None

    def record(self, stream):
        self.op = stream.last


def _model(monkeypatch):
    """(order, main stream, side stream) with torch.cuda streams and events and the prefetch kernels replaced by the
    model."""
    from seventy.model import moe
    from seventy.ops import kernels

    order = _Order()
    main, side = _Stream(order, "main"), _Stream(order, "side")
    current = [main]

    class _Use:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            self.prev = current[0]
            current[0] = self.stream

        def __exit__(self, *exc):
            current[0] = self.prev

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: current[0])
    monkeypatch.setattr(torch.cuda, "stream", _Use)
    monkeypatch.setattr(moe, "side_stream", lambda device, n: side)
    monkeypatch.setattr(moe, "_PREFETCHING", type(moe._PREFETCHING)())
    monkeypatch.setattr(kernels, "dense_gemm", lambda x, w, out: order.add(current[0], ("logits", out.layer)))
    monkeypatch.setattr(kernels, "expert_prefetch_request", lambda c: order.add(current[0], ("request", c.layer)))
    monkeypatch.setattr(kernels, "expert_prefetch",
                        lambda logits, n, e0, e1, top, count, c: order.add(current[0], ("prefetch", c.layer)))
    return order, main, side


def _layers(count: int):
    """count MoE layers, each linked to the next one for the prefetch (as link_prefetch with PREFETCH_AHEAD 1)."""
    from seventy.model.moe import MoE

    layers = []
    for i in range(count):
        m = MoE.__new__(MoE)
        m.cfg = SimpleNamespace(num_experts=32)
        m.e0, m.e1, m.gates = 0, 32, object()
        m.cache = SimpleNamespace(layer=i)
        m.pf_logits = _Logits(i)
        m.pf_event = _Event()
        layers.append(m)
    for a, b in zip(layers, layers[1:]):
        a.prefetch_next = b
    return layers


class _Logits:
    def __init__(self, layer):
        self.layer = layer

    def __getitem__(self, rows):
        return self


def _forward(order, main, layers, passes, x):
    """One decode forward pass of a looped model whose core is all of layers: in each pass each layer consumes its
    request (MoE._prefetched), plans on the main stream and starts the prefetch of the next layer; then
    join_prefetch."""
    from seventy.model import moe

    for p in range(passes):
        for i, m in enumerate(layers):
            m._prefetched()
            order.add(main, ("plan", i))
            m._prefetch(x)
    moe.join_prefetch(torch.device("cuda", 0))


def test_a_prefetch_ends_before_its_layer_requests_again(monkeypatch):
    """Three passes over four linked layers, two forward passes: every prefetch of a layer ends before that layer's
    next router product and request, and starts after the plan of the step it was requested for."""
    order, main, side = _model(monkeypatch)
    layers = _layers(4)
    x = SimpleNamespace(shape=(4, 256), device=torch.device("cuda", 0))
    for _ in range(2):
        _forward(order, main, layers, 3, x)
    for layer in range(1, 4):
        mine = [(n, what[0]) for n, what in enumerate(order.ops) if what[1] == layer]
        prefetches = [n for n, kind in mine if kind == "prefetch"]
        assert len(prefetches) == 6
        for n in prefetches:
            later = [m for m, kind in mine if m > n and kind in ("logits", "request")]
            assert not later or order.before(n, later[0]), (layer, order.ops[n], order.ops[later[0]])
            plans = [m for m, kind in mine if m < n and kind == "plan"]
            if plans:
                assert order.before(plans[-1], n)
    assert not any(m.pf_open for m in layers)


def test_one_pass_adds_no_wait(monkeypatch):
    """A model without loops (one pass) keeps its order: the main stream never waits for a prefetch before the join
    at the end of the forward pass."""
    order, main, side = _model(monkeypatch)
    layers = _layers(4)
    x = SimpleNamespace(shape=(4, 256), device=torch.device("cuda", 0))
    _forward(order, main, layers, 1, x)
    prefetches = [n for n, what in enumerate(order.ops) if what[0] == "prefetch"]
    mains = [n for n, what in enumerate(order.ops) if what[0] != "prefetch"]
    assert not any(order.before(p, n) for p in prefetches for n in mains)
