"""Agent memory, managed by the agent itself through tools.

- store.py   memories in memories/*.md, one file per memory, keyed by file path or ID. The agent
             writes, updates, deletes and searches them with memory_write / memory_update /
             memory_delete / memory_search (tool_bag/_memory.py).
             "core.md" is core memory: pinned in every system prompt, with a size limit it can see.
- window.py  the chat history: the model sees only its latest part; older messages drop out with
             no summary, so the agent saves what matters before then.
"""
