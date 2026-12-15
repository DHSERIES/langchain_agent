"""edit_file tool: replace text in a workspace file. Internal: import from tool_bag."""

from langchain.tools import tool

from tool_middleware.error_report import report

from ._workspace import _safe_path


@tool
def edit_file(name: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
    """Edit a text file in the workspace folder: replace `old_text` with `new_text`.
    `old_text` must appear exactly once (include nearby text to make it unique), unless
    replace_all=True, which replaces every occurrence. Read the file first to copy old_text exactly."""
    try:
        path = _safe_path(name)
        if not path.is_file():
            raise FileNotFoundError(f"no file named {name!r} in the workspace; use list_files")
        if not old_text:
            raise ValueError("old_text is empty; use write_file to create or overwrite a whole file")
        text = path.read_text(encoding="utf-8")
        found = text.count(old_text)
        if found == 0:
            raise ValueError(f"old_text was not found in {name}; read the file and copy it exactly")
        if found > 1 and not replace_all:
            raise ValueError(f"old_text appears {found} times in {name}; add nearby text to make it "
                             "unique, or set replace_all=True")
        path.write_text(text.replace(old_text, new_text), encoding="utf-8")
        return f"Edited {name}: replaced {found if replace_all else 1} occurrence(s)"
    except Exception as e:
        return report(e, tool="edit_file", layer="tool")
