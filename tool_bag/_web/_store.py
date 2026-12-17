"""Saves every search and every page read under web_store/, so evals can reuse real data.

    web_store/
      searches/<time>_<query>.json   {"query", "searched_at", "searxng_url", "results": [...]}
      pages/<time>_<host>.json       {"url", "final_url", "title", "fetched_at", "status_code", "markdown"}

web_store/ is git-ignored (pages are other people's content and can be large). Copy the files
you want to keep as eval fixtures into a tracked folder. Internal: use tool_bag._web.search / extract.
"""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # project root (this file is tool_bag/_web/_store.py)
STORE_DIR = ROOT / "web_store"


def use_store_dir(path) -> None:
    """Save into another folder (the smoke test uses a temporary one)."""
    global STORE_DIR
    STORE_DIR = Path(path)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _slug(text: str, limit: int = 50) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:limit] or "x"


def _save(kind: str, name: str, record: dict) -> Path:
    folder = STORE_DIR / kind
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = folder / f"{stamp}_{_slug(name)}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def save_search(record: dict) -> Path:
    return _save("searches", record["query"], record)


def save_page(record: dict) -> Path:
    from urllib.parse import urlsplit

    return _save("pages", urlsplit(record["url"]).hostname or "page", record)
