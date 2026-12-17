"""The agent's memories: Markdown files in memories/ that the agent manages itself with the
memory_* tools (tool_bag/_memory.py). Nothing is saved unless the agent saves it.

- Each memory is one file. Its KEY is its path inside memories/, e.g. "user.md" or
  "projects/agent.md". ".md" may be left out ("user" = "user.md"). memory_write makes an ID like
  "mem-1a2b3c4d.md" when the agent gives no key.
- Core memory is the special key "core.md": always shown in full in the system prompt
  (prompts.py), so it has a hard size limit (CORE_LIMIT) that the agent can see.
- Keys can't point outside memories/ (git-ignored).
"""

import re
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project root (this file is memory/store.py)
MEMORY_DIR = ROOT / "memories"

CORE_KEY = "core.md"
CORE_LIMIT = 2_000       # characters; core memory is in every prompt, so keep it small
SNIPPET_CHARS = 1_500    # memory_search shows at most this much of each hit (key= shows all)


def use_memory_dir(path) -> None:
    """Keep memories in another folder (evals/eval.py uses a temporary one so it never touches yours)."""
    global MEMORY_DIR
    MEMORY_DIR = Path(path)


# ---------- keys ----------
def path_of(key: str) -> Path:
    """The file of memory `key` inside MEMORY_DIR. Raises ValueError if it would point outside."""
    key = key.strip()
    if not key:
        raise ValueError("key is empty")
    if not Path(key).suffix:
        key += ".md"
    root = MEMORY_DIR.resolve()
    path = (root / key).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"key {key!r} points outside the memories folder")
    return path


def key_of(path: Path) -> str:
    return path.resolve().relative_to(MEMORY_DIR.resolve()).as_posix()


def is_core(key: str) -> bool:
    return key_of(path_of(key)) == CORE_KEY


def _check_core_size(text: str) -> None:
    if len(text) > CORE_LIMIT:
        raise ValueError(
            f"core memory would be {len(text):,} characters, over its {CORE_LIMIT:,} limit: shorten it, "
            "or move details into another memory with memory_write and keep a short pointer in core"
        )


# ---------- read ----------
def read(key: str) -> str:
    path = path_of(key)
    if not path.is_file():
        if is_core(key):
            return ""  # core memory always exists, empty at first
        raise FileNotFoundError(f"no memory with key {key!r}; use memory_search to find keys")
    return path.read_text(encoding="utf-8")


def core() -> str:
    return read(CORE_KEY)


def entries() -> list[Path]:
    """Every memory file except core, newest first."""
    if not MEMORY_DIR.is_dir():
        return []
    files = [p for p in MEMORY_DIR.rglob("*") if p.is_file() and key_of(p) != CORE_KEY]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def updated(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")


def first_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip().lstrip("#").strip()[:100]
    return "(empty)"


# ---------- write ----------
def write(content: str, key: str = "") -> str:
    """Create a new memory. Returns its key. Refuses to overwrite: use update() for that."""
    path = path_of(key) if key.strip() else path_of(f"mem-{uuid.uuid4().hex[:8]}")
    k = key_of(path)
    if k == CORE_KEY:
        _check_core_size(content)
        if core():
            raise FileExistsError("core memory already has content: change it with memory_update")
    elif path.exists():
        raise FileExistsError(f"memory {k!r} already exists: change it with memory_update")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return k


def update(key: str, old_text: str, new_text: str) -> str:
    """Replace `old_text` (must appear exactly once) with `new_text`. With old_text="", new_text
    replaces the whole memory. Returns the new text."""
    text = read(key)
    if old_text:
        found = text.count(old_text)
        if found != 1:
            raise ValueError(f"old_text must appear exactly once in {key!r}, found {found} times")
        text = text.replace(old_text, new_text)
    else:
        text = new_text
    if is_core(key):
        _check_core_size(text)
    path = path_of(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def delete(key: str) -> str:
    if is_core(key):
        raise ValueError('core memory can\'t be deleted: empty it with memory_update(key="core", old_text="", new_text="")')
    path = path_of(key)
    if not path.is_file():
        raise FileNotFoundError(f"no memory with key {key!r}; use memory_search to find keys")
    path.unlink()
    return key_of(path)


# ---------- search ----------
def _terms(query: str) -> list[str]:
    return [t for t in re.findall(r"\w+", query.lower()) if len(t) > 1]


def search(query: str, limit: int = 5) -> list[tuple[str, str, str]]:
    """Memories (except core) matching the words of `query`, best first: (key, updated, text).
    Ranked by how many different query words appear, then by how often. Empty query = newest."""
    terms = _terms(query)
    scored = []
    for path in entries():
        text = path.read_text(encoding="utf-8", errors="replace")
        haystack = (key_of(path) + "\n" + text).lower()
        hits = [haystack.count(t) for t in terms]
        matched = sum(1 for h in hits if h)
        if terms and not matched:
            continue
        scored.append((matched, sum(hits), path, text))
    scored.sort(key=lambda s: (s[0], s[1]), reverse=True)  # stable: equal scores stay newest first
    return [(key_of(p), updated(p), text) for _, _, p, text in scored[:limit]]
