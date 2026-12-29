"""seventy.folder_cache: a count from the files of a model folder runs once per state of the folder's files and
arguments, gives the same result as without the cache, and runs again when a file changes."""

import os
import threading
import time

import pytest

from seventy import folder_cache
from seventy.folder_cache import clear_folder_caches, folder_state, per_folder_state


@pytest.fixture
def folder(tmp_path):
    """A model folder with a weight file, a configuration, a subfolder and a hidden folder."""
    f = tmp_path / "model"
    (f / "sub").mkdir(parents=True)
    (f / ".cache").mkdir()
    (f / "model.safetensors").write_bytes(b"x" * 64)
    (f / "config.json").write_text("{}")
    (f / "sub" / "part.safetensors").write_bytes(b"y" * 8)
    (f / ".cache" / "lock").write_text("1")
    return f


def counting():
    """A cached count and the list of its runs."""
    runs = []

    @per_folder_state
    def size(path, extra: int = 0) -> int:
        runs.append((str(path), extra))
        return sum(p.stat().st_size for p in path.rglob("*.safetensors")) + extra

    return size, runs


def test_a_count_runs_once_per_folder_state_and_arguments(folder):
    """The same folder and arguments give the kept result; another argument, a default given by name or by
    position, and another folder are their own results."""
    size, runs = counting()
    assert size(folder) == 72 and size(folder) == 72 and size(folder, 0) == 72 and size(folder, extra=0) == 72
    assert size(folder, 5) == 77
    assert runs == [(str(folder), 0), (str(folder), 5)]


def test_a_change_of_a_file_runs_the_count_again(folder):
    """A file that changes size or time, a new file and a removed file give another folder state; the hidden
    folders (.cache, .git) do not count. A folder back in an earlier state gets the result of that state."""
    size, runs = counting()
    assert size(folder) == 72
    (folder / ".cache" / "lock").write_text("22")
    assert size(folder) == 72 and len(runs) == 1
    (folder / "sub" / "part.safetensors").write_bytes(b"y" * 9)
    assert size(folder) == 73 and len(runs) == 2
    (folder / "extra.safetensors").write_bytes(b"z")
    assert size(folder) == 74 and len(runs) == 3
    (folder / "extra.safetensors").unlink()
    assert size(folder) == 73 and len(runs) == 3
    t = (folder / "model.safetensors").stat().st_mtime_ns + 10**9
    os.utime(folder / "model.safetensors", ns=(t, t))
    assert size(folder) == 73 and len(runs) == 4


def test_a_change_of_a_seventy_setting_runs_the_count_again(folder, monkeypatch):
    """A count can read a setting of the environment (memory.fp8_experts_stay reads SEVENTY_FP8_EXPERTS): a new value of
    a variable that starts with SEVENTY_ gives another key, and the earlier value gets its kept result again. Other
    variables do not count."""
    size, runs = counting()
    monkeypatch.delenv("SEVENTY_FP8_EXPERTS", raising=False)
    assert size(folder) == 72 and len(runs) == 1
    monkeypatch.setenv("SEVENTY_FP8_EXPERTS", "0")
    assert size(folder) == 72 and len(runs) == 2
    monkeypatch.setenv("OTHER_SETTING", "1")
    assert size(folder) == 72 and len(runs) == 2
    monkeypatch.delenv("SEVENTY_FP8_EXPERTS")
    assert size(folder) == 72 and len(runs) == 2


def test_the_state_reads_links_and_a_file_path(folder, tmp_path):
    """A link to a weight file counts with the size and time of its target (a Hugging Face snapshot links to its
    blobs); a file path has the state of the file; no path, None."""
    blob = tmp_path / "blob"
    blob.write_bytes(b"b" * 10)
    (folder / "linked.safetensors").symlink_to(blob)
    before = folder_state(folder)
    blob.write_bytes(b"b" * 11)
    assert folder_state(folder) != before
    assert folder_state(blob)[1] == 11 and folder_state(None) is None
    assert folder_state(tmp_path / "missing") == (str(tmp_path / "missing"), None)


def test_a_dict_result_is_a_copy_and_unhashable_arguments_skip_the_cache(folder):
    """A caller that changes a dict result does not change the kept one; an argument that cannot be hashed (a
    list) runs the count each time."""
    runs = []

    @per_folder_state
    def parts(path, keys=("a",)) -> dict:
        runs.append(keys)
        return dict.fromkeys(keys, 1)

    first = parts(folder)
    first["a"] = 99
    assert parts(folder) == {"a": 1} and len(runs) == 1
    assert parts(folder, ["b"]) == {"b": 1} and parts(folder, ["b"]) == {"b": 1} and len(runs) == 3


def test_an_error_is_not_kept(folder):
    """A count that fails runs again at the next call (a file that a download is still writing, for example)."""
    calls = []

    @per_folder_state
    def flaky(path) -> int:
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("not readable yet")
        return 7

    with pytest.raises(ValueError):
        flaky(folder)
    assert flaky(folder) == 7 and flaky(folder) == 7 and len(calls) == 2


def test_threads_that_ask_for_the_same_count_at_once_wait_for_one_run(folder):
    """Two requests that need the same count at the same time (the Start page asks for the rows of each GPU count
    and for the Guided choices at once) run it once; the second waits for the first's result."""
    started, release, runs = threading.Event(), threading.Event(), []

    @per_folder_state
    def slow(path) -> int:
        runs.append(1)
        started.set()
        release.wait(5)
        return 3

    out = []
    first = threading.Thread(target=lambda: out.append(slow(folder)))
    first.start()
    started.wait(5)
    second = threading.Thread(target=lambda: out.append(slow(folder)))
    second.start()
    time.sleep(0.2)
    release.set()
    first.join(5)
    second.join(5)
    assert out == [3, 3] and len(runs) == 1


def test_clear_folder_caches_runs_every_count_again(folder):
    """clear_folder_caches empties the caches of all counts (the tests compare cached plans with plans that read
    every count again)."""
    size, runs = counting()
    size(folder)
    clear_folder_caches()
    size(folder)
    assert len(runs) == 2


def test_the_cache_keeps_at_most_its_size(folder, monkeypatch):
    """Each count keeps at most FOLDER_CACHE_SIZE results; the least recently used go first."""
    monkeypatch.setattr(folder_cache, "FOLDER_CACHE_SIZE", 2)
    size, runs = counting()
    for extra in (1, 2, 1, 3, 1, 2):
        size(folder, extra)
    assert [e for _, e in runs] == [1, 2, 3, 2]
