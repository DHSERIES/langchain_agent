"""Tools the agent can call. Add your own with the @tool decorator and list them in TOOLS."""

import ast
import operator
from datetime import datetime
from pathlib import Path

from langchain.tools import tool

WORKSPACE = Path(__file__).parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. '(3 + 4) * 2 ** 3'. Supports + - * / // % **."""
    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"Error: {e}"


@tool
def current_datetime() -> str:
    """Return the current local date and time in ISO format."""
    return datetime.now().isoformat(timespec="seconds")


def _safe_path(name: str) -> Path:
    path = (WORKSPACE / name).resolve()
    if not path.is_relative_to(WORKSPACE.resolve()):
        raise ValueError("path escapes the workspace folder")
    return path


@tool
def list_files() -> str:
    """List files in the agent's workspace folder."""
    files = [str(p.relative_to(WORKSPACE)) for p in WORKSPACE.rglob("*") if p.is_file()]
    return "\n".join(sorted(files)) or "(workspace is empty)"


@tool
def read_file(name: str) -> str:
    """Read a text file from the agent's workspace folder."""
    try:
        return _safe_path(name).read_text(encoding="utf-8")[:20_000]
    except Exception as e:
        return f"Error: {e}"


@tool
def write_file(name: str, content: str) -> str:
    """Write (overwrite) a text file in the agent's workspace folder."""
    try:
        path = _safe_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {name}"
    except Exception as e:
        return f"Error: {e}"


TOOLS = [calculator, current_datetime, list_files, read_file, write_file]
