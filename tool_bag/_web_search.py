"""web_search tool: search the web and return a short list of results. Internal: import from tool_bag.

Thin wrapper: the search itself (SearXNG) is in tool_bag/_web/search.py; every search is saved to
web_store/searches/ for evals.
"""

from langchain.tools import tool

from . import _web
from error_handler.error_report import report

MAX_RESULTS = 5  # default number of results; keeps the context small


@tool
def web_search(query: str, max_results: int = MAX_RESULTS) -> str:
    """Search the web. Returns up to `max_results` results (at most 10): a numbered list with
    title, URL and a short snippet. Use it for recent events or facts you are not sure about;
    snippets can be wrong or out of date, so call web_extract on a URL to read the page itself."""
    try:
        results = _web.search(query, max_results)
        if not results:
            return f"No results for {query!r}."
        return "\n\n".join(
            f"{i}. {r.title or '(no title)'}\n   {r.url}\n   {r.snippet}".rstrip()
            for i, r in enumerate(results, 1)
        )
    except Exception as e:
        return report(e, tool="web_search", layer="tool")
