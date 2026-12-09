"""write_file tool. Internal: import from tool_bag."""

from langchain.tools import tool

from tool_middleware.error_report import report

from ._workspace import _safe_path


@tool
def write_file(name: str, content: str) -> str:
    """Write (overwrite) a text file in the agent's workspace folder."""
    try:
        path = _safe_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {name}"
    except Exception as e:
        return report(e, tool="write_file", layer="tool")
