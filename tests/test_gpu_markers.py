"""Every test module that needs CUDA GPUs carries the gpu marker: the GPU suite selects tests with -m gpu, and the
CPU suite hides the GPUs, so a module without the marker runs in neither suite."""
import ast
from pathlib import Path

CUDA_CALLS = {"is_available", "device_count"}


def _uses_cuda(tree: ast.AST) -> bool:
    """True when the module calls torch.cuda.is_available() or torch.cuda.device_count()."""
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in CUDA_CALLS
                and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "cuda"):
            return True
    return False


def _has_gpu_marker(tree: ast.AST) -> bool:
    """True when the module uses pytest.mark.gpu (for the module or for tests)."""
    return any(isinstance(node, ast.Attribute) and node.attr == "gpu" and isinstance(node.value, ast.Attribute)
               and node.value.attr == "mark" for node in ast.walk(tree))


def test_modules_that_need_gpus_have_the_gpu_marker():
    missing = []
    for path in sorted(Path(__file__).parent.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if _uses_cuda(tree) and not _has_gpu_marker(tree):
            missing.append(path.name)
    assert not missing, f"test modules that need CUDA GPUs without the gpu marker: {missing}"
