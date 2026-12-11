"""Long-term memory: notes the agent keeps across conversations, as Markdown files in memories/.

Chats are NOT kept after the program exits (see memory/short_term). Only what the agent chooses
to save with the `memory` tool (tool_bag/_memory.py) survives a restart.

- Notes live in MEMORY_DIR (project root /memories, git-ignored). Paths can't escape it.
- index() lists the saved notes (file name + first line). prompts.py puts that list in the system
  prompt when an agent is built, i.e. once per session, so the start of the prompt doesn't change
  while you chat (good for prompt caching). The model reads a full note with `memory view`.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent  # project root (this file is memory/long_term/)
MEMORY_DIR = ROOT / "memories"

INDEX_MAX_CHARS = 2_000  # the list in the prompt is cut here so many notes can't flood it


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
        text = text[:INDEX_MAX_CHARS].rsplit("\n", 1)[0] + "\n- ... (more notes: use memory view)"
    return text
