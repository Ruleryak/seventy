"""The drafter features of a forward step (seventy.engine.runner.ModelRunner) are released before the next forward
step, with the outputs of the prompt step's MTP pass (mtp_prefill): they are used only in the step that made them,
and the activation reserve's profile measures a prompt step without the features of an earlier one."""

import types

import torch

from seventy.engine import runner as runner_module


class Model:
    """Records, at each forward call, whether the runner still held the features of the last step."""

    def __init__(self):
        self.runner = None
        self.held = []

    def forward(self, step, cache, capture=(), stash=None):
        self.held.append(self.runner._feats is not None or self.runner._run_step is not None
                         or self.runner._mtp_out is not None)
        return torch.zeros(1), {i: torch.ones(4, 2) for i in capture}


def make_runner(monkeypatch):
    monkeypatch.setattr(runner_module, "build_step",
                        lambda payload, block_size, device, images=None: types.SimpleNamespace(num_tokens=0))
    model = Model()
    drafter = types.SimpleNamespace(cfg=types.SimpleNamespace(target_layers=(1, 3)))
    runner = runner_module.ModelRunner(model, types.SimpleNamespace(block_size=16), torch.device("cpu"),
                                       drafter=drafter)
    model.runner = runner
    monkeypatch.setattr(runner, "payload", lambda work: [])
    return runner, model


def test_a_prompt_step_runs_without_the_features_of_the_last_step(monkeypatch):
    runner, model = make_runner(monkeypatch)
    runner.run([], capture=True)
    assert runner._feats.shape == (4, 4)
    runner._mtp_out = torch.ones(4, 2)
    runner.run([], capture=True)
    runner.run_payload([], capture=True)
    runner.verify([])
    runner.verify_payload([])
    assert model.held == [False] * 5
    assert runner._feats is not None
