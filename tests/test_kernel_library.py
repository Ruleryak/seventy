"""The kernel library loads on the Linux systems of its wheel tag (manylinux_2_28): glibc 2.28 or later. The launch
bounds of its kernels hold the blocks that the library launches."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from seventy.ops import _lib


@pytest.fixture(scope="module")
def library():
    path = _lib.path()
    if path is None or not path.is_file():
        pytest.skip("the kernel library is not built")
    if shutil.which("objdump") is None:
        pytest.skip("needs objdump (binutils)")
    return path


def test_needs_glibc_2_28_at_most(library):
    out = subprocess.run(["objdump", "-T", str(library)], capture_output=True, text=True, check=True).stdout
    versions = {tuple(int(x) for x in v.split(".")) for v in re.findall(r"GLIBC_(\d+(?:\.\d+)+)", out)}
    assert versions and max(versions) <= (2, 28), f"needs glibc {'.'.join(map(str, max(versions)))}"


def test_uses_the_shared_cuda_runtime(library):
    out = subprocess.run(["objdump", "-p", str(library)], capture_output=True, text=True, check=True).stdout
    needed = re.findall(r"NEEDED\s+(\S+)", out)
    assert "libcudart.so.12" in needed
    assert not any(n.startswith("libcuda.so") for n in needed)


def cuobjdump() -> str | None:
    """cuobjdump of the CUDA toolkit: on PATH, next to CUDACXX, or in CUDA_HOME/bin."""
    found = shutil.which("cuobjdump")
    if found:
        return found
    for folder in (Path(os.environ["CUDACXX"]).parent if os.environ.get("CUDACXX") else None,
                   Path(os.environ["CUDA_HOME"]) / "bin" if os.environ.get("CUDA_HOME") else None):
        if folder is not None and (folder / "cuobjdump").is_file():
            return str(folder / "cuobjdump")
    return None


@pytest.fixture(scope="module")
def launch_bounds():
    """Mangled kernel name -> the most threads per block of its launch bound (EIATTR_MAX_THREADS of the sm_70 code),
    for every kernel of the library that has a launch bound."""
    path = _lib.path()
    if path is None or not path.is_file():
        pytest.skip("the kernel library is not built")
    tool = cuobjdump()
    if tool is None:
        pytest.skip("needs cuobjdump of the CUDA toolkit (PATH, CUDACXX or CUDA_HOME)")
    bounds: dict[str, int] = {}
    name, want = None, False
    with subprocess.Popen([tool, "-elf", str(path)], stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            if line.startswith(".nv.info."):
                name, want = line.strip()[len(".nv.info."):], False
            elif name and "EIATTR_MAX_THREADS" in line:
                want = True
            elif want and line.strip().startswith("Value:"):
                bounds[name] = min(bounds.get(name, 1 << 30), int(line.split()[1], 16))
                want = False
    assert proc.returncode == 0
    return bounds


def test_q8_0_tile_rows_kernel_holds_the_most_rows_of_a_launch(launch_bounds):
    """The model layers send up to GGUF_Q8_ROWS activation rows of a Q8_0-tile weight in one launch, and
    gguf_q8t_rows_kernel<RG, ...> takes one warp per RG groups of 8 rows (its first template argument, the mangled
    ILi...E): the launch bound of each instance holds its block of GGUF_Q8_ROWS rows (a block of more threads than the
    bound does not launch)."""
    import re

    from seventy.model.layers import GGUF_Q8_ROWS

    bounds = {name: v for name, v in launch_bounds.items() if "gguf_q8t_rows_kernel" in name}
    assert bounds, "gguf_q8t_rows_kernel not found in the library"
    groups = (GGUF_Q8_ROWS + 7) // 8
    for name, bound in bounds.items():
        per_warp = int(re.search(r"gguf_q8t_rows_kernelILi(\d+)E", name).group(1))
        assert bound >= 32 * (-(-groups // per_warp)), (name, bound)
