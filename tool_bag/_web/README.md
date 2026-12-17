# tool_bag/_web/: search and page reading for the agent

| File | What it does |
| --- | --- |
| `search.py` | `search(query, max_results=5)` → `list[SearchResult]` via the SearXNG JSON API |
| `extract.py` | `extract(url)` → `Page` (title, final URL, status, main text as Markdown) via Crawl4AI |
| `_urls.py` | URL checks: http(s) only; `extract` refuses localhost, LAN and cloud-metadata addresses |
| `_store.py` | Saves every search and page read under `web_store/` for evals |
| `searxng/settings.yml` | SearXNG config (turns on the `json` format, which is off by default) |

The agent's tools `web_search` and `web_extract` (in `tool_bag/`) are thin wrappers around these functions.
This package is private to `tool_bag`: the agent gets the tools from `tool_bag.tools`.

## Setup

**1. SearXNG** (local, in Docker, on `127.0.0.1:8888`):

```bash
docker run -d --name searxng-agent -p 127.0.0.1:8888:8080 \
  -e SEARXNG_SECRET="$(openssl rand -hex 32)" \
  -v "$PWD/tool_bag/_web/searxng/settings.yml:/etc/searxng/settings.yml:ro" \
  --restart unless-stopped searxng/searxng
```

Run it from the project root. If you use another address, set `SEARXNG_URL` in `.env`.
Stop it with `docker stop searxng-agent`, and start it again with `docker start searxng-agent`.

**2. Crawl4AI** (in the project venv):

```bash
pip install -r requirements.txt
python -m playwright install chromium
```

**3. Check that it works:** `python evals/smoke_web.py` (no OpenAI key needed).

## Saved data for evals: `web_store/`

```
web_store/
  searches/<time>_<query>.json   query, time, results (title, url, snippet, engine)
  pages/<time>_<host>.json       url, final_url, title, status_code, fetched_at, markdown (full, not cut)
```

`web_store/` is git-ignored: pages are other people's content and can be large. Copy the files
you want as fixed eval inputs into a tracked folder. Pass `save=False` to `search` or `extract`
to skip saving.

## Notes and limits

- `extract` starts a fresh headless browser for each page (about 2 s). That's simple and
  thread-safe; keep one browser open if it becomes too slow.
- Page Markdown keeps text, but drops link URLs and images, so pages come out about half the size.
  The tool gives the model at most 20,000 characters, while `web_store/` keeps the whole page.
- The private-address check resolves the host before the browser loads the page. That's enough
  for a local agent, but it isn't a hard sandbox.
- Sub-agents don't have the web tools yet (`tool_bag/_subagent.py`).
