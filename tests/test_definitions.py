"""No function of the seventy package is defined twice in one module or class body: Python keeps the last definition,
so an earlier one (for example a fix of a method) would have no effect and no error would show it."""
import ast
from pathlib import Path

import seventy

KEEP = {"setter", "getter", "deleter", "overload", "register"}
"""Decorators of a definition that adds to the earlier one of the same name (property parts, typing.overload,
functools.singledispatch registrations)."""


def _adds(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """True when a decorator of node makes it add to an earlier definition of the same name."""
    for d in node.decorator_list:
        d = d.func if isinstance(d, ast.Call) else d
        if (isinstance(d, ast.Attribute) and d.attr in KEEP) or (isinstance(d, ast.Name) and d.id in KEEP):
            return True
    return False


def test_no_function_is_defined_twice_in_one_body():
    root = Path(seventy.__file__).parent
    twice = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for body in ast.walk(tree):
            if not isinstance(body, (ast.Module, ast.ClassDef)):
                continue
            seen: dict[str, int] = {}
            for node in body.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name in seen and not _adds(node):
                        twice.append(f"{path.relative_to(root)}:{node.lineno} {node.name} (first at line "
                                     f"{seen[node.name]})")
                    seen.setdefault(node.name, node.lineno)
    assert not twice, f"functions defined twice in one body (the first definition has no effect): {twice}"
