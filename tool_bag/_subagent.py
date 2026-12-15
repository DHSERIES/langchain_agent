"""run_subagent tool: lets the main agent hand a subtask of a HARD task to a fresh helper agent.
Internal: import from tool_bag.

router.py gives this tool only to the main agent of HARD tasks (rules: SUBAGENT_RULES in prompts.py).
Each sub-agent:
- starts with an empty conversation, so it only sees the `task` text it is given;
- gets today's date at the end of its system prompt (prompts.DATE_MIDDLEWARE);
- gets calculator and the file tools, but NOT delete_file or ask_user (it runs in parallel with
  other helpers, so it can't talk to the user), no memory, and NOT run_subagent, so it cannot
  spawn more sub-agents.
"""

import os

from langchain.agents import create_agent
from langchain.tools import tool

from tool_middleware.error_report import report
from tool_middleware.middleware import MIDDLEWARE
from ._calculator import calculator
from ._edit_file import edit_file
from ._list_files import list_files
from ._read_file import read_file
from ._write_file import write_file

SUB_TOOLS = [calculator, list_files, read_file, write_file, edit_file]

SUB_SYSTEM_PROMPT = """You are a helper agent working on one part of a bigger task.
- Files you can read and write live in the workspace/ folder.
- Use a tool whenever it is more reliable than guessing: math, files.
- Today's date is at the end of this prompt: use it, don't guess the date.
- If a tool returns an error, say so in your result; don't make up a result.
- Reply with only the result of your task, concisely."""

_model_factory = None  # eval.py swaps in a fake model with set_subagent_model()


def set_subagent_model(factory):
    """Use `factory()` to make each sub-agent's model (None = the real OpenAI model)."""
    global _model_factory
    _model_factory = factory


def _make_model():
    if _model_factory is not None:
        return _model_factory()
    from langchain_openai import ChatOpenAI  # imported here so offline use needs no API setup

    return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-6-luna"), timeout=60, max_retries=3)


@tool
def run_subagent(task: str) -> str:
    """Give one self-contained subtask to a fresh helper agent and get its result back.
    The helper cannot see this conversation: put every file name, number and goal it needs in `task`."""
    from prompts import DATE_MIDDLEWARE  # imported here: prompts imports tool_bag (circular at load)

    try:
        sub = create_agent(
            model=_make_model(),
            tools=SUB_TOOLS,
            system_prompt=SUB_SYSTEM_PROMPT,
            middleware=[DATE_MIDDLEWARE, *MIDDLEWARE],
        )
        result = sub.invoke({"messages": [{"role": "user", "content": task}]})
        return result["messages"][-1].text or "Error: the helper agent returned an empty result."
    except Exception as e:
        return report(e, tool="run_subagent", layer="tool")
