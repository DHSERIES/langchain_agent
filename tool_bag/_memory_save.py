"""memory_save tool: write a long-term note (storage: memory/long_term). Internal: import from tool_bag.

Main agents only; sub-agents don't get it, so parallel helpers can't overwrite notes.
"""

from langchain.tools import tool

from memory import long_term
from tool_middleware.error_report import report


@tool
def memory_save(path: str, content: str) -> str:
    """Save a long-term note (kept across conversations) as a Markdown file, e.g. path="user.md".
    Overwrites the whole note: to change one, memory_search for it first and save the full new text.
    The first line should say what the note holds. Empty `content` deletes the note."""
    try:
        note = long_term.safe_path(path)
        if not content.strip():
            if not note.is_file():
                raise FileNotFoundError(f"no note named {path!r} to delete")
            note.unlink()
            return f"Deleted note {path}"
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text(content, encoding="utf-8")
        return f"Saved note {path}"
    except Exception as e:
        return report(e, tool="memory_save", layer="tool")
