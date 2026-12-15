"""memory_search tool: find long-term notes by keywords (BM25 ranking in memory/long_term).
Internal: import from tool_bag.

Its results are never cleared from the context (NEVER_CLEAR in memory/short_term).
"""

from langchain.tools import tool

from memory import long_term
from tool_middleware.error_report import report

MAX_RESULTS = 3


@tool
def memory_search(query: str, max_results: int = MAX_RESULTS) -> str:
    """Search your long-term notes by keywords and return the best matching notes in full.
    An empty query lists all notes (file name + first line)."""
    try:
        if not query.strip():
            return long_term.index()
        hits = long_term.search(query, max(1, min(max_results, 10)))
        if not hits:
            return f"No notes match {query!r}. Saved notes:\n{long_term.index()}"
        return "\n\n".join(f"=== {name} ===\n{text}" for name, text in hits)
    except Exception as e:
        return report(e, tool="memory_search", layer="tool")
