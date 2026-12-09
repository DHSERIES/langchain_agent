"""list_files tool. Internal: import from tool_bag."""

from langchain.tools import tool

from ._workspace import WORKSPACE


@tool
def list_files() -> str:
    """List files in the agent's workspace folder."""
    files = [str(p.relative_to(WORKSPACE)) for p in WORKSPACE.rglob("*") if p.is_file()]
    return "\n".join(sorted(files)) or "(workspace is empty)"
