"""The C functions of the kernel library (SEVENTY_API in csrc/) against seventy.ops._lib.SIGNATURES and the record of
the kernel ABI (tests/data/kernel_abi.json). The library loader refuses a library of another ABI version; it cannot
see changed parameters. A function whose parameter types change therefore needs a new ABI version, else a library
of the old version takes the new arguments in the wrong places.

Write the record again after an ABI version change: python tests/test_kernel_abi.py
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = Path(__file__).with_name("data") / "kernel_abi.json"
SOURCES = (".h", ".cuh", ".cu", ".cpp", ".cc")


def prototypes(root: Path = ROOT) -> dict[str, list[str]]:
    """The parameter types of every SEVENTY_API function in csrc/ (declarations and definitions), without the
    parameter names."""
    text = "\n".join(p.read_text() for p in sorted((root / "csrc").rglob("*")) if p.suffix in SOURCES)
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    found: dict[str, list[str]] = {}
    for m in re.finditer(r"SEVENTY_API\s+[^;{()]*?\b(seventy_\w+)\s*\(([^)]*)\)\s*[;{]", text, flags=re.S):
        params = [" ".join(p.split()) for p in m.group(2).split(",")]
        if params in ([""], ["void"]):
            params = []
        types = []
        for p in params:
            named = re.match(r"^(.*?[\s*&])(\w+)$", p)
            types.append(" ".join((named.group(1) if named else p).replace("*", " * ").split()))
        if found.setdefault(m.group(1), types) != types:
            raise AssertionError(f"{m.group(1)}: the declaration and the definition have other parameters")
    return found


def abi_version(root: Path = ROOT) -> int:
    """SEVENTY_ABI_VERSION of csrc/seventy.h."""
    return int(re.search(r"#define SEVENTY_ABI_VERSION (\d+)", (root / "csrc" / "seventy.h").read_text()).group(1))


def test_the_loader_and_the_header_have_the_same_abi_version():
    from seventy.ops import _lib

    assert abi_version() == _lib.ABI_VERSION


def test_every_signature_has_the_parameters_of_its_c_function():
    """Each entry of SIGNATURES names a SEVENTY_API function and gives as many argument types as it has
    parameters."""
    from seventy.ops import _lib

    found = prototypes()
    for name, (_, args) in _lib.SIGNATURES.items():
        assert name in found, f"{name} is in SIGNATURES but no SEVENTY_API function in csrc/"
        assert len(found[name]) == len(args), (f"{name}: {len(found[name])} parameters in csrc/, "
                                               f"{len(args)} argument types in SIGNATURES")



def test_every_c_function_has_a_signature_of_its_types():
    """Each SEVENTY_API function of csrc/ has an entry in SIGNATURES, and each pointer parameter (and the stream) is
    a pointer there, each 64-bit integer a 64-bit integer: without argtypes, ctypes passes a Python int as a 32-bit C
    int, which cuts an address above 4 GiB (seventy_expert_disk_sources got the disk tier's address that way and
    crashed once the process heap had grown past 4 GiB)."""
    import ctypes

    from seventy.ops import _lib

    found = prototypes()
    missing = sorted(set(found) - set(_lib.SIGNATURES))
    assert not missing, f"SEVENTY_API functions without a signature in seventy/ops/_lib.py: {', '.join(missing)}"
    pointers = (ctypes.c_void_p, ctypes.c_char_p)
    wrong = []
    for name, (_, args) in _lib.SIGNATURES.items():
        for i, (ctype, arg) in enumerate(zip(found[name], args)):
            pointer = arg in pointers or (isinstance(arg, type) and issubclass(arg, ctypes._Pointer))
            if ("*" in ctype or ctype == "cudaStream_t") and not pointer:
                wrong.append(f"{name} parameter {i} ({ctype})")
            elif ctype in ("int64_t", "size_t", "const int64_t", "const size_t") and arg is not ctypes.c_int64:
                wrong.append(f"{name} parameter {i} ({ctype})")
    assert not wrong, f"signatures whose types do not fit the C parameters: {', '.join(wrong)}"

def test_changed_parameters_change_the_kernel_abi():
    """The functions of the record keep their parameter types while the ABI version stays."""
    record = json.loads(RECORD.read_text())
    version = abi_version()
    assert record["abi"] == version, (f"kernel ABI {version}, record of ABI {record['abi']}: write the record again "
                                      "(python tests/test_kernel_abi.py)")
    found = prototypes()
    changed = sorted(n for n, types in record["functions"].items() if n in found and ", ".join(found[n]) != types)
    assert not changed, (f"parameters changed with kernel ABI {version} kept: {', '.join(changed)}; raise "
                         "SEVENTY_ABI_VERSION (csrc/seventy.h) and ABI_VERSION (seventy/ops/_lib.py), then write the "
                         "record again (python tests/test_kernel_abi.py)")


def test_a_changed_parameter_list_is_found(tmp_path):
    """The check finds a changed parameter type and an added parameter, and ignores changed parameter names."""
    (tmp_path / "csrc").mkdir()
    src = tmp_path / "csrc" / "k.cu"
    src.write_text("SEVENTY_API int seventy_k(float *x, int64_t ld, cudaStream_t s) { return 0; }\n")
    before = prototypes(tmp_path)["seventy_k"]
    assert before == ["float *", "int64_t", "cudaStream_t"]
    src.write_text("SEVENTY_API int seventy_k(float *logits, int64_t stride, cudaStream_t stream) { return 0; }\n")
    assert prototypes(tmp_path)["seventy_k"] == before
    src.write_text("SEVENTY_API int seventy_k(float *x, int64_t ld, const int *m, cudaStream_t s) { return 0; }\n")
    assert prototypes(tmp_path)["seventy_k"] != before


if __name__ == "__main__":
    functions = {name: ", ".join(types) for name, types in sorted(prototypes().items())}
    RECORD.write_text(json.dumps({"abi": abi_version(), "functions": functions}, indent=0) + "\n")
    print(f"{RECORD}: kernel ABI {abi_version()}, {len(prototypes())} functions", file=sys.stderr)
