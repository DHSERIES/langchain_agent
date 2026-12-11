"""The ONE import route for the agent's tools. Outside scripts import from here:

    from tool_bag.tools import TOOLS, WORKSPACE, calculator, ...

Each tool lives in its own private module (_calculator.py, _read_file.py, ...) together with
its helper functions. Don't import those modules directly; they may change.

To add a tool: create tool_bag/_my_tool.py with an @tool function (its docstring is what the
model reads), import it below, and add it to TOOLS and __all__.

memory is in TOOLS but not in the sub-agents' tools (tool_bag/_subagent.py).
run_subagent is NOT in TOOLS: router.py gives it only to the main agent of HARD tasks
(TOOLS + [run_subagent]).
"""

from ._calculator import calculator
from ._current_datetime import current_datetime
from ._list_files import list_files
from ._memory import memory
from ._read_file import read_file
from ._subagent import run_subagent, set_subagent_model
from ._workspace import WORKSPACE
from ._write_file import write_file

TOOLS = [calculator, current_datetime, list_files, read_file, write_file, memory]

__all__ = [
    "TOOLS",
    "WORKSPACE",
    "calculator",
    "current_datetime",
    "list_files",
    "memory",
    "read_file",
    "run_subagent",
    "set_subagent_model",
    "write_file",
]
