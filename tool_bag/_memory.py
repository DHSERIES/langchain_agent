"""memory tool: the agent's long-term notes (storage: memory/long_term). Internal: import from tool_bag.

Router agents get it (it is in TOOLS); sub-agents don't, so parallel helpers can't overwrite notes.
Its results are never cleared from the context (NEVER_CLEAR in memory/short_term).
"""

from typing import Literal

from langchain.tools import tool

from memory import long_term
from tool_middleware.error_report import report


@tool
def memory(
    command: Literal["view", "create", "str_replace", "delete"],
    path: str = "",
    content: str = "",
    old_text: str = "",
    new_text: str = "",
) -> str:
    """Your long-term notes, kept across conversations as Markdown files.
    - view: path="" lists your notes; path="user.md" shows that note.
    - create: write `content` to the note at `path` (overwrites it).
    - str_replace: in the note at `path`, replace `old_text` (must appear exactly once) with `new_text`.
    - delete: remove the note at `path`."""
    try:
        if command == "view" and not path:
            return long_term.index()
        note = long_term.safe_path(path)
        if command == "create":
            note.parent.mkdir(parents=True, exist_ok=True)
            note.write_text(content, encoding="utf-8")
            return f"Saved note {path}"
        if not note.is_file():
            raise FileNotFoundError(f"no note named {path!r}; use view with path=\"\" to list notes")
        if command == "view":
            return note.read_text(encoding="utf-8")
        if command == "str_replace":
            text = note.read_text(encoding="utf-8")
            found = text.count(old_text) if old_text else 0
            if found != 1:
                raise ValueError(f"old_text must appear exactly once in {path}, found {found} times")
            note.write_text(text.replace(old_text, new_text), encoding="utf-8")
            return f"Updated note {path}"
        if command == "delete":
            note.unlink()
            return f"Deleted note {path}"
        raise ValueError(f"unknown command {command!r}")
    except Exception as e:
        return report(e, tool="memory", layer="tool")
