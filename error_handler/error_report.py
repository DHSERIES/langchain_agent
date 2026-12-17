"""Error messages that say WHERE an error came from, so bugs are quick to find.

Every tool error looks like this (one line, sent to the model and printed in the terminal):

    Error: ValueError: path escapes the workspace folder [layer=tool | tool=read_file | raised at tool_bag/_workspace.py:13 in _safe_path]

- layer=tool        The tool expected this error and returned it itself (tool_bag/_*.py).
                    Usually bad input from the model, not a bug.
- layer=middleware  The tool did NOT expect it; error_handler/tool_middleware.py caught it. Likely a bug in the
                    tool: go to the "raised at" line.
- raised at         The last line of OUR code in the traceback. If the error came from inside a
                    library, that library's file:line is added after "->".

The full traceback of every reported error is appended to logs/errors.log.
"""

import logging
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project root (this file is in error_handler/)
LOG_FILE = ROOT / "logs" / "errors.log"

_log = logging.getLogger("agent.errors")


def _logger() -> logging.Logger:
    if not _log.handlers:  # set up the log file on first use
        LOG_FILE.parent.mkdir(exist_ok=True)
        handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        _log.addHandler(handler)
        _log.setLevel(logging.INFO)
        _log.propagate = False  # keep tracebacks out of the chat terminal
    return _log


def _is_ours(filename: str) -> bool:
    path = Path(filename).resolve()
    return path.is_relative_to(ROOT) and ".venv" not in path.parts


def where(exc: BaseException) -> str:
    """'file:line in function' where `exc` was raised, relative to the project root."""
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return "unknown location"
    ours = [f for f in frames if _is_ours(f.filename)]
    last = frames[-1]
    spot = ours[-1] if ours else last
    name = Path(spot.filename).resolve()
    text = f"{name.relative_to(ROOT) if _is_ours(spot.filename) else name.name}:{spot.lineno} in {spot.name}"
    if spot is not last:
        text += f" -> {Path(last.filename).name}:{last.lineno} in {last.name}"
    return text


def report(exc: BaseException, tool: str, layer: str) -> str:
    """Build the one-line error message for the model, and log the full traceback."""
    message = f"Error: {type(exc).__name__}: {exc} [layer={layer} | tool={tool} | raised at {where(exc)}]"
    details = "".join(traceback.format_exception(exc)).rstrip()
    _logger().error("%s\n%s", message, details)
    return message
