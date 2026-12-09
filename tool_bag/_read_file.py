"""read_file tool. Internal: import from tool_bag."""

from langchain.tools import tool

from tool_middleware.error_report import report

from ._workspace import _safe_path


@tool
def read_file(name: str) -> str:
    """Read a text file from the agent's workspace folder."""
    try:
        return _safe_path(name).read_text(encoding="utf-8")[:20_000]
    except Exception as e:
        return report(e, tool="read_file", layer="tool")
