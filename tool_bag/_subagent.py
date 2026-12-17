"""run_subagent tool: lets the main agent hand a subtask of a HARD task to a fresh helper agent.
Internal: import from tool_bag.

prompt_preprocessing.py gives this tool only to the main agent of HARD tasks (rules: SUBAGENT_RULES in prompts.py).
Each sub-agent:
- starts with an empty conversation, so it only sees the `task` text it is given;
- gets the basic tools but NOT run_subagent, so it cannot spawn more sub-agents.
"""

import os

from langchain.agents import create_agent
from langchain.tools import tool

from error_handler.error_report import report
from error_handler.tool_middleware import MIDDLEWARE
from ._calculator import calculator
from ._current_datetime import current_datetime
from ._list_files import list_files
from ._read_file import read_file
from ._write_file import write_file

SUB_TOOLS = [calculator, current_datetime, list_files, read_file, write_file]

SUB_SYSTEM_PROMPT = """You are a helper agent working on one part of a bigger task.
- Files you can read and write live in the workspace/ folder.
- Use a tool whenever it is more reliable than guessing: math, dates, files.
- If a tool returns an error, say so in your result; don't make up a result.
- Reply with only the result of your task, concisely."""

_model_factory = None  # evals/eval.py swaps in a fake model with set_subagent_model()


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
    try:
        sub = create_agent(
            model=_make_model(),
            tools=SUB_TOOLS,
            system_prompt=SUB_SYSTEM_PROMPT,
            middleware=MIDDLEWARE,
        )
        result = sub.invoke({"messages": [{"role": "user", "content": task}]})
        return result["messages"][-1].text or "Error: the helper agent returned an empty result."
    except Exception as e:
        return report(e, tool="run_subagent", layer="tool")
