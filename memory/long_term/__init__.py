"""Long-term memory: notes the agent keeps across conversations, as Markdown files in memories/.

Chats are NOT kept after the program exits (see memory/short_term). Only what the agent chooses
to save with the `memory_save` tool survives a restart; `memory_search` finds notes with search().

- Notes live in MEMORY_DIR (project root /memories, git-ignored). Paths can't escape it.
- index() lists the saved notes (file name + first line). prompts.py puts that list in the system
  prompt when an agent is built, i.e. once per session, so the start of the prompt doesn't change
  while you chat (good for prompt caching). The model reads full notes with `memory_search`.
- search() ranks notes by keyword match (BM25, rank_bm25): offline and free, no embeddings.
"""

import re
from pathlib import Path

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent.parent.parent  # project root (this file is memory/long_term/)
MEMORY_DIR = ROOT / "memories"

INDEX_MAX_CHARS = 2_000  # the list in the prompt is cut here so many notes can't flood it
NOTE_MAX_CHARS = 2_000   # each note a search returns is cut here


def use_memory_dir(path) -> None:
    """Keep notes in another folder (eval.py uses a temporary one so it never touches yours)."""
    global MEMORY_DIR
    MEMORY_DIR = Path(path)


def safe_path(name: str) -> Path:
    """The path of note `name` inside MEMORY_DIR. Raises ValueError if it would point outside."""
    root = MEMORY_DIR.resolve()
    path = (root / name).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError("path must be a note file inside the memories folder")
    return path


def notes() -> list[Path]:
    if not MEMORY_DIR.is_dir():
        return []
    return sorted(p for p in MEMORY_DIR.rglob("*") if p.is_file())


def first_line(path: Path) -> str:
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            return line.strip().lstrip("#").strip()[:100]
    return "(empty)"


def index() -> str:
    """One line per saved note: '- file: first line'. Shown in the system prompt."""
    lines = [f"- {p.relative_to(MEMORY_DIR)}: {first_line(p)}" for p in notes()]
    text = "\n".join(lines) or "(no notes yet)"
    if len(text) > INDEX_MAX_CHARS:
        text = text[:INDEX_MAX_CHARS].rsplit("\n", 1)[0] + "\n- ... (more notes: use memory_search)"
    return text


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def search(query: str, k: int = 3) -> list[tuple[str, str]]:
    """The k notes that best match `query`, best first, as (file name, text). Only notes that
    share at least one word with the query are returned. The file name counts as note text."""
    paths = notes()
    words = set(_words(query))
    if not paths or not words:
        return []
    texts = [p.read_text(encoding="utf-8", errors="replace") for p in paths]
    names = [str(p.relative_to(MEMORY_DIR)) for p in paths]
    docs = [_words(f"{name} {text}") for name, text in zip(names, texts)]
    scores = BM25Okapi(docs).get_scores(list(words))
    # BM25 can score a match at 0 or below when a word is in most notes: rank by score, but keep
    # every note that contains a query word
    ranked = sorted((i for i, d in enumerate(docs) if words & set(d)), key=lambda i: -scores[i])
    return [(names[i], _cut(texts[i])) for i in ranked[:k]]


def _cut(text: str) -> str:
    if len(text) <= NOTE_MAX_CHARS:
        return text
    return text[:NOTE_MAX_CHARS] + f"\n[note cut: {len(text):,} characters]"
