"""Web search through a SearXNG instance (its JSON API).

SearXNG runs locally in Docker (see tool_bag/_web/README.md); set SEARXNG_URL in .env if it is not on the
default http://127.0.0.1:8888. Its settings must allow the json format (tool_bag/_web/searxng/settings.yml).
"""

import os
from dataclasses import asdict, dataclass

import httpx
from dotenv import load_dotenv

from . import _store
from ._urls import is_web_url

load_dotenv(override=True)

SEARXNG_URL = os.getenv("SEARXNG_URL", "http://127.0.0.1:8888").rstrip("/")
TIMEOUT = 20          # seconds; SearXNG waits for its slowest engine
MAX_RESULTS = 10      # hard upper bound, whatever the caller asks for
SNIPPET_CHARS = 300


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    engine: str  # which search engine SearXNG got it from (useful when judging result quality)


def search(query: str, max_results: int = 5, save: bool = True) -> list[SearchResult]:
    """Search the web. Returns up to `max_results` results, deduplicated by URL, broken links
    dropped. Raises ValueError for an empty query, httpx errors if SearXNG can't be reached."""
    query = query.strip()
    if not query:
        raise ValueError("empty search query")
    max_results = max(1, min(int(max_results), MAX_RESULTS))

    response = httpx.get(
        f"{SEARXNG_URL}/search",
        params={"q": query, "format": "json"},
        timeout=TIMEOUT,
    )
    if response.status_code == 403:
        raise RuntimeError("SearXNG refused format=json: enable it in settings.yml (search.formats)")
    response.raise_for_status()

    results, seen = [], set()
    for item in response.json().get("results", []):
        url = item.get("url") or ""
        if not is_web_url(url) or url in seen:
            continue
        seen.add(url)
        results.append(SearchResult(
            title=(item.get("title") or "").strip(),
            url=url,
            snippet=" ".join((item.get("content") or "").split())[:SNIPPET_CHARS],
            engine=item.get("engine") or "",
        ))
        if len(results) == max_results:
            break

    if save:
        _store.save_search({
            "query": query,
            "searched_at": _store.now(),
            "searxng_url": SEARXNG_URL,
            "results": [asdict(r) for r in results],
        })
    return results
