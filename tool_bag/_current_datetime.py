"""current_datetime tool. Internal: import from tool_bag."""

from datetime import datetime

from langchain.tools import tool


@tool
def current_datetime() -> str:
    """Return the current local date and time in ISO format."""
    return datetime.now().isoformat(timespec="seconds")
