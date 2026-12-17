"""Read one web page with Crawl4AI (headless Chromium) and return its main text as Markdown.

Setup once:  pip install crawl4ai  &&  python -m playwright install chromium

Crawl4AI's PruningContentFilter drops menus, footers and other boilerplate (fit_markdown). If
it removes everything (short pages), the full page Markdown is used instead.
Each call starts and stops its own browser (~1-3 s). Simple and safe across threads; keep one
browser open instead if that becomes the bottleneck.
"""

import asyncio
import concurrent.futures
import os
from dataclasses import asdict, dataclass

os.environ.setdefault("CRAWL4AI_NO_CLOUD_NOTICE", "1")  # its banner would land in the chat output

from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig  # noqa: E402
from crawl4ai.content_filter_strategy import PruningContentFilter  # noqa: E402
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator  # noqa: E402

from . import _store  # noqa: E402
from ._urls import check_public_url  # noqa: E402

PAGE_TIMEOUT_MS = 30_000


@dataclass
class Page:
    url: str          # as asked
    final_url: str    # after redirects
    title: str
    status_code: int | None
    markdown: str


def _run_config() -> CrawlerRunConfig:
    return CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,  # always the live page; web_store/ keeps the copies
        page_timeout=PAGE_TIMEOUT_MS,
        excluded_tags=["nav", "header", "footer", "aside", "form", "script", "style"],
        remove_overlay_elements=True,
        markdown_generator=DefaultMarkdownGenerator(
            content_filter=PruningContentFilter(threshold=0.45, threshold_type="dynamic"),
            options={"ignore_images": True, "ignore_links": True},  # link URLs bloat the text ~2x
        ),
        verbose=False,
    )


async def _crawl(url: str):
    async with AsyncWebCrawler(config=BrowserConfig(headless=True, verbose=False)) as crawler:
        return await crawler.arun(url, config=_run_config())


def _run(coro):
    """Run a coroutine from sync code, even if this thread already has an event loop running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def extract(url: str, save: bool = True) -> Page:
    """Fetch `url` and return its main content. Raises ValueError for a URL that is not public
    http(s), RuntimeError if the page could not be loaded."""
    url = check_public_url(url.strip())
    result = _run(_crawl(url))
    if not result.success:
        raise RuntimeError(f"could not load {url}: {result.error_message}")

    md = result.markdown
    text = (getattr(md, "fit_markdown", "") or getattr(md, "raw_markdown", "") or str(md or "")).strip()
    page = Page(
        url=url,
        final_url=getattr(result, "redirected_url", None) or result.url or url,
        title=((result.metadata or {}).get("title") or "").strip(),
        status_code=result.status_code,
        markdown=text,
    )
    if save:
        _store.save_page({**asdict(page), "fetched_at": _store.now()})
    return page
