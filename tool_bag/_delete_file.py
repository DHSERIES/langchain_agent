"""delete_file tool: delete a workspace file, after the user says yes. Internal: import from tool_bag.

Main agents only (sub-agents run in parallel, so they can't ask the user).
"""

from langchain.tools import tool

from tool_middleware.error_report import report

from ._user import ask
from ._workspace import _safe_path


@tool
def delete_file(name: str) -> str:
    """Delete a file from the workspace folder. The user is asked to confirm first; if they say no,
    don't try again, and tell them the file was kept."""
    try:
        path = _safe_path(name)
        if not path.is_file():
            raise FileNotFoundError(f"no file named {name!r} in the workspace; use list_files")
        reply = ask(f"\n  [agent wants to delete] workspace/{name}  Delete it? [y/N] ")
        if reply is None:
            return f"Not deleted: no user is available to confirm deleting {name}."
        if reply.lower() not in {"y", "yes"}:
            return f"Not deleted: the user did not allow deleting {name}."
        path.unlink()
        return f"Deleted {name}"
    except Exception as e:
        return report(e, tool="delete_file", layer="tool")
