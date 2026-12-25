"""The start of `seventy engine` gives a last stage line when the engine is ready: without it, the console showed
"graphs capturing CUDA graphs" as the last line of a ready engine (a long wait for a ready engine then looked like a
stop at the graph capture), and the control panel never reached its "server" stage (seventy.panel.supervisor read
uvicorn's start line, which uvicorn does not print at the "warning" log level)."""

import asyncio


def test_a_ready_engine_gives_the_server_stage_line_with_the_address(tmp_path, monkeypatch, capsys):
    """The API process prints "seventy-stage: server ..." with the HTTP address once the engine process is ready
    (the start of the app's lifespan, before uvicorn listens), and not before that; the panel's parser reads it as
    its "server" stage."""
    import uvicorn

    import seventy.__main__ as cli
    from seventy.panel.supervisor import STAGES
    from test_sampling_settings import _model_folder

    _model_folder(tmp_path)
    monkeypatch.setattr(cli, "_gpu_problems", lambda tp: [])
    got = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: got.setdefault("app", app))
    args = ["engine", "--model", str(tmp_path), "--generation-config", "vllm", "--host", "127.0.0.1", "--port", "8123"]
    assert cli.main(args) == 0
    app = got["app"]
    client = app.state.client
    started = []

    async def start():
        print("engine started", flush=True)
        started.append(True)

    async def shutdown():
        return None

    monkeypatch.setattr(client, "start", start)
    monkeypatch.setattr(client, "shutdown", shutdown)
    assert "seventy-stage: server" not in capsys.readouterr().out

    async def run_lifespan() -> str:
        async with app.router.lifespan_context(app):
            return capsys.readouterr().out

    out = asyncio.run(run_lifespan())
    assert started == [True]
    lines = out.splitlines()
    stage = [line for line in lines if line.startswith("seventy-stage: server ")]
    assert len(stage) == 1, out
    assert lines.index("engine started") < lines.index(stage[0])
    assert "http://127.0.0.1:8123" in stage[0]
    name = stage[0].split("seventy-stage:", 1)[1].strip().partition(" ")[0]
    assert name == "server" and name in STAGES
