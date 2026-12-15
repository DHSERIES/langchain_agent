"""The ONE import route for the agent's tools. Outside scripts import from here:

    from tool_bag.tools import TOOLS, WORKSPACE, calculator, ...

Each tool lives in its own private module (_calculator.py, _read_file.py, ...) together with
its helper functions. Don't import those modules directly; they may change.

To add a tool: create tool_bag/_my_tool.py with an @tool function (its docstring is what the
model reads), import it below, and add it to TOOLS and __all__.

Sub-agents (tool_bag/_subagent.py) get only calculator and the file tools without delete_file:
no plan, memory, user or web tools. The web logic itself lives in web/ (search: SearXNG, pages: Crawl4AI).
run_subagent is NOT in TOOLS: router.py gives it only to the main agent of HARD tasks
(TOOLS + [run_subagent]).
"""

from ._ask_user import ask_user
from ._calculator import calculator
from ._delete_file import delete_file
from ._edit_file import edit_file
from ._list_files import list_files
from ._memory_save import memory_save
from ._memory_search import memory_search
from ._read_file import read_file
from ._subagent import run_subagent, set_subagent_model
from ._update_plan import update_plan
from ._user import set_user_input
from ._web_extract import web_extract
from ._web_search import web_search
from ._workspace import WORKSPACE
from ._write_file import write_file

TOOLS = [
    calculator, update_plan,                                    # basic
    list_files, read_file, write_file, edit_file, delete_file,  # files (workspace/)
    memory_save, memory_search,                                 # long-term memory (memories/)
    ask_user,                                                   # user
    web_search, web_extract,                                    # web
]

__all__ = [
    "TOOLS",
    "WORKSPACE",
    "ask_user",
    "calculator",
    "delete_file",
    "edit_file",
    "list_files",
    "memory_save",
    "memory_search",
    "read_file",
    "run_subagent",
    "set_subagent_model",
    "set_user_input",
    "update_plan",
    "web_extract",
    "web_search",
    "write_file",
]
