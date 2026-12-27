"""Writes tests/data/gguf_reference.json, the reference of tests/test_gguf_reference.py, from a llama.cpp source tree:

    python tests/make_gguf_reference.py /path/to/llama.cpp

It compiles ggml/src/ggml-quants.c (MIT License) with the C compiler (cc -O2 -ffp-contract=off: no fused products)
and runs its dequantize_row_* functions on the test's blocks. When the tree's gguf-py imports, its
quants.dequantize must give the same bits, else the script stops. Not a test: pytest does not collect this file."""

import ctypes
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import test_gguf_reference as ref  # noqa: E402

from seventy import gguf  # noqa: E402

STUB = """
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
void ggml_abort(const char *file, int line, const char *fmt, ...) { (void)file; (void)line; (void)fmt; abort(); }
size_t ggml_row_size(int type, int64_t ne) { (void)type; (void)ne; abort(); }
const char *ggml_type_name(int type) { (void)type; return "?"; }
size_t ggml_type_size(int type) { (void)type; abort(); }
"""


def c_name(kind: str) -> str:
    """The suffix of ggml's dequantize_row function of a block type (q4_K, iq2_xxs, mxfp4, q8_0)."""
    return kind[0].lower() + kind[1:] if kind.endswith("_K") else kind.lower()


def build(tree: Path, folder: Path) -> ctypes.CDLL:
    """ggml-quants.c of the tree as a shared library in folder."""
    stub, lib = folder / "stub.c", folder / "libggml_quants.so"
    stub.write_text(STUB)
    src = tree / "ggml" / "src"
    subprocess.run(["cc", "-O2", "-ffp-contract=off", "-fPIC", "-shared", "-o", str(lib), str(src / "ggml-quants.c"),
                    str(stub), f"-I{tree / 'ggml' / 'include'}", f"-I{src}", f"-I{src / 'ggml-cpu'}", "-lm"],
                   check=True)
    return ctypes.CDLL(str(lib))


def ggml_values(lib: ctypes.CDLL, kind: str, blocks: np.ndarray) -> np.ndarray:
    """FP32 [blocks, block values] of ggml's dequantize_row function of kind."""
    values = gguf.BLOCKS[kind][0]
    out = np.empty((blocks.shape[0], values), dtype=np.float32)
    fn = getattr(lib, f"dequantize_row_{c_name(kind)}")
    fn.argtypes, fn.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64], None
    data = np.ascontiguousarray(blocks)
    fn(data.ctypes.data, out.ctypes.data, out.size)
    return out


def main() -> None:
    tree = Path(sys.argv[1])
    commit = subprocess.run(["git", "-C", str(tree), "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    sys.path.insert(0, str(tree / "gguf-py"))
    try:
        import gguf as gguf_py
        from gguf import quants
    except ImportError:
        gguf_py = None
    types = {}
    with tempfile.TemporaryDirectory() as folder:
        lib = build(tree, Path(folder))
        for kind in ref.QUANT_TYPES:
            blocks = ref.reference_blocks(kind)
            values = ggml_values(lib, kind, blocks)
            if gguf_py is not None:
                py = quants.dequantize(blocks.reshape(-1), getattr(gguf_py.GGMLQuantizationType, kind))
                if ref.part_sums(py.reshape(values.shape)) != ref.part_sums(values):
                    raise SystemExit(f"{kind}: gguf-py and ggml-quants.c disagree")
            types[kind] = {"blocks": int(blocks.shape[0]), "input_sha256": hashlib.sha256(blocks.tobytes()).hexdigest(),
                           "sha256": ref.part_sums(values)}
            print(kind, "ok", "(gguf-py agrees)" if gguf_py is not None else "")
    out = {"source": f"llama.cpp {commit}, ggml/src/ggml-quants.c dequantize_row_*, cc -O2 -ffp-contract=off"
                     + ("; gguf-py quants.dequantize gives the same bits" if gguf_py is not None else ""),
           "types": types}
    ref.REFERENCE.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
