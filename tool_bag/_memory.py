"""memory_write / memory_update / memory_delete / memory_search: the agent manages its own memory.
Internal: import from tool_bag. Storage and rules (keys, core memory limit, search): memory/store.py.

A memory is keyed by its file path inside memories/ ("user.md", "projects/agent.md") or by the ID
memory_write gives it ("mem-1a2b3c4d.md"). Key "core" is core memory, pinned in the system prompt.
The main agents get these tools (they are in TOOLS); sub-agents don't, so parallel helpers can't
overwrite memories.
"""

from langchain.tools import tool

from error_handler.error_report import report
from memory import store


def _size(key: str, text: str) -> str:
    if store.is_core(key):
        return f" (core memory: {len(text):,} / {store.CORE_LIMIT:,} characters)"
    return ""


@tool
def memory_write(content: str, key: str = "") -> str:
    """Save a NEW memory that lasts across conversations. One topic per memory; its first line
    says what it holds. `key` is an optional file path such as "user.md" or "projects/agent.md";
    leave it empty to get an ID. Fails if the key exists: use memory_update to change a memory."""
    try:
        k = store.write(content, key)
        return f"Saved memory {k}{_size(k, content)}"
    except Exception as e:
        return report(e, tool="memory_write", layer="tool")


@tool
def memory_update(key: str, old_text: str, new_text: str) -> str:
    """Change the memory with this key (file path or ID; "core" = core memory). Replaces `old_text`,
    which must appear exactly once, with `new_text`. With old_text="", `new_text` replaces the whole
    memory. Core memory has a size limit: shorten it or move details out when it is full."""
    try:
        text = store.update(key, old_text, new_text)
        return f"Updated memory {store.key_of(store.path_of(key))}{_size(key, text)}"
    except Exception as e:
        return report(e, tool="memory_update", layer="tool")


@tool
def memory_delete(key: str) -> str:
    """Delete the memory with this key (file path or ID), e.g. when it is wrong or out of date.
    Core memory can't be deleted; empty it with memory_update instead."""
    try:
        return f"Deleted memory {store.delete(key)}"
    except Exception as e:
        return report(e, tool="memory_delete", layer="tool")


@tool
def memory_search(query: str = "", key: str = "", limit: int = 5) -> str:
    """Search your saved memories (all but core memory, which is already in your prompt).
    - query: words to look for; results are ranked by how many words match. Empty = newest memories.
    - key: read one memory in full instead (file path or ID), e.g. a long one shown cut in results.
    Returns each memory's key, last update date and text. Search before writing to avoid duplicates."""
    try:
        if key:
            k = store.key_of(store.path_of(key))
            return f"[{k}]\n{store.read(key)}"
        hits = store.search(query, max(1, min(int(limit), 20)))
        if not hits:
            return f"No memories match {query!r}." if query.strip() else "No memories saved yet (besides core memory)."
        blocks = []
        for k, day, text in hits:
            if len(text) > store.SNIPPET_CHARS:
                text = text[:store.SNIPPET_CHARS] + f"\n[cut: {len(text):,} characters; memory_search(key=\"{k}\") shows all]"
            blocks.append(f"[{k}] (updated {day})\n{text}")
        return "\n\n".join(blocks)
    except Exception as e:
        return report(e, tool="memory_search", layer="tool")
