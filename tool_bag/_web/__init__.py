"""Web access for the agent: search with SearXNG, read pages with Crawl4AI. Internal to tool_bag.

    from ._web import search, extract      (inside tool_bag)

- search.py   search(query) -> list[SearchResult]   (SearXNG JSON API, SEARXNG_URL in .env)
- extract.py  extract(url)  -> Page                 (Crawl4AI headless browser -> Markdown)
- _store.py   every search and every page read is saved under web_store/ for later evals
- _urls.py    URL checks shared by both: http(s) only, no private or local addresses

The agent's tools (tool_bag/_web_search.py, tool_bag/_web_extract.py) are thin wrappers around
these functions: they only format the results for the model and report errors.
"""

from .extract import Page, extract
from .search import SearchResult, search

__all__ = ["Page", "SearchResult", "extract", "search"]
