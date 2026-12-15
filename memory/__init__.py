"""Agent memory.

- short_term/: the current conversation. Old tool results are cleared, then summarized as a last resort.
  Kept in RAM only: chats are gone when the program exits.
- long_term/: notes the agent saves with memory_save (and finds with memory_search), kept across conversations in memories/.
"""
