"""Talking to the person at the terminal, for ask_user and delete_file. Internal: import from tool_bag.

Tools in one model turn run in parallel threads, so a lock keeps two questions from mixing on screen.
With no person at the terminal (stdin is not a terminal: eval.py, piped input) ask() returns None
instead of waiting forever. eval.py swaps in scripted replies with set_user_input().
"""

import sys
import threading

_lock = threading.Lock()
_reply_fn = None  # None = read from the terminal


def set_user_input(fn):
    """Use `fn(prompt) -> str | None` instead of the terminal (None = back to the terminal)."""
    global _reply_fn
    _reply_fn = fn


def ask(prompt: str) -> str | None:
    """Show `prompt` and return the person's reply, or None if nobody can answer."""
    with _lock:
        if _reply_fn is not None:
            return _reply_fn(prompt)
        if not sys.stdin.isatty():
            return None
        try:
            return input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
