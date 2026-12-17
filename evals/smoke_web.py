"""Smoke test for the web tools: do they work at all? Not an eval: answers are not graded.

Needs SearXNG running (tool_bag/_web/README.md) and internet access; no OpenAI key, no model calls.
Saved searches/pages go to a temporary folder, so your web_store/ is not touched.

Usage:
    python evals/smoke_web.py
Prints `check: PASS` / `check: FAIL (why)` per check; exit code 1 if any check failed.
"""

import json
import sys
import tempfile
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root, so `import tool_bag` works

# A test of the internals, so it imports the private web package (tools still come from tool_bag.tools).
from tool_bag import _web as web
from tool_bag._web import _store
from tool_bag._web.search import SEARXNG_URL
from tool_bag.tools import TOOLS, web_extract, web_search

PAGE = "https://example.com"  # small, stable page
CHECKS = []


def check(fn):
    CHECKS.append(fn)
    return fn


@check
def searxng_up():
    r = httpx.get(f"{SEARXNG_URL}/search", params={"q": "test", "format": "json"}, timeout=20)
    assert r.status_code == 200, f"HTTP {r.status_code} from {SEARXNG_URL} (json format enabled?)"


@check
def search_returns_results():
    results = web.search("python programming language", max_results=3)
    assert 1 <= len(results) <= 3, f"{len(results)} results"
    assert all(r.url.startswith(("http://", "https://")) for r in results), "bad URL in results"
    assert len({r.url for r in results}) == len(results), "duplicate URLs"


@check
def search_saved_for_eval():
    files = sorted((_store.STORE_DIR / "searches").glob("*.json"))
    assert files, "no file in searches/"
    record = json.loads(files[-1].read_text())
    assert record["query"] and record["results"], "saved search is empty"


@check
def search_rejects_empty_query():
    try:
        web.search("   ")
    except ValueError:
        return
    raise AssertionError("empty query was accepted")


@check
def extract_reads_page():
    page = web.extract(PAGE)
    assert page.title == "Example Domain", f"title {page.title!r}"
    assert "documentation" in page.markdown.lower(), f"unexpected text {page.markdown[:80]!r}"


@check
def extract_saved_for_eval():
    files = sorted((_store.STORE_DIR / "pages").glob("*.json"))
    assert files, "no file in pages/"
    record = json.loads(files[-1].read_text())
    assert record["url"] == PAGE and record["markdown"], "saved page is empty"


@check
def extract_blocks_local_and_bad_urls():
    for url in ("http://127.0.0.1:8888", "http://localhost/", "http://169.254.169.254/", "file:///etc/passwd", "ftp://example.com"):
        try:
            web.extract(url, save=False)
        except ValueError:
            continue
        raise AssertionError(f"{url} was not blocked")


@check
def tools_registered():
    names = {t.name for t in TOOLS}
    assert {"web_search", "web_extract"} <= names, f"TOOLS has {sorted(names)}"


@check
def web_search_tool_output():
    out = web_search.invoke({"query": "langchain agents", "max_results": 2})
    assert not out.startswith("Error"), out
    assert out.startswith("1. ") and "http" in out, out[:200]


@check
def web_extract_tool_output():
    out = web_extract.invoke({"url": PAGE})
    assert out.startswith("Title: Example Domain"), out[:200]


@check
def tools_return_errors_not_raise():
    out = web_extract.invoke({"url": "http://127.0.0.1:8888"})
    assert out.startswith("Error: ValueError") and "tool=web_extract" in out, out
    out = web_search.invoke({"query": ""})
    assert out.startswith("Error: ValueError") and "tool=web_search" in out, out


def main():
    _store.use_store_dir(Path(tempfile.mkdtemp(prefix="smoke_web_")))
    failed = 0
    for fn in CHECKS:
        start = time.perf_counter()
        try:
            fn()
            status = "PASS"
        except Exception as e:
            failed += 1
            status = f"FAIL ({type(e).__name__}: {e})"
        print(f"  {fn.__name__}: {status}  [{time.perf_counter() - start:.1f}s]")
    print(f"\n{len(CHECKS) - failed}/{len(CHECKS)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
