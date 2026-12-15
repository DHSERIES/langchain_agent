"""update_plan tool: the agent's step-by-step plan for the current task. Internal: import from tool_bag.

The model sends the WHOLE plan each time (every step with its status). The plan lives in the
conversation history as this tool's result; update_plan results are never cleared from the context
(NEVER_CLEAR in memory/short_term), and agent.py prints them in full so you can follow along.
"""

from typing import Literal

from langchain.tools import tool
from pydantic import BaseModel, Field

from tool_middleware.error_report import report

MARKS = {"pending": "[ ]", "in_progress": "[>]", "done": "[x]"}


class PlanStep(BaseModel):
    step: str = Field(description="what to do, in a few words")
    status: Literal["pending", "in_progress", "done"]


@tool
def update_plan(steps: list[PlanStep]) -> str:
    """Write or update your plan for a task with 3 or more steps. Send the whole plan every time:
    every step with its status (pending, in_progress or done), at most one in_progress. Call it
    before starting, and again whenever a step starts or finishes."""
    try:
        steps = [s if isinstance(s, PlanStep) else PlanStep(**s) for s in steps]
        if not steps:
            raise ValueError("the plan has no steps")
        working = sum(s.status == "in_progress" for s in steps)
        if working > 1:
            raise ValueError(f"{working} steps are in_progress; only one step can be in_progress at a time")
        done = sum(s.status == "done" for s in steps)
        lines = [f"{MARKS[s.status]} {s.step}" for s in steps]
        return f"Plan ({done}/{len(steps)} done):\n" + "\n".join(lines)
    except Exception as e:
        return report(e, tool="update_plan", layer="tool")
