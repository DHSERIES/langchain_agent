"""Prompt template. What the model sees on every call, in order:

    1. System prompt  - who the agent is
    2. Context        - facts about where it runs
    3. Tools          - what it can call (generated from TOOLS)
    4. Tool rules     - how to use the tools
    4a. Extra rules   - one line per tool that needs one (TOOL_RULES_BY_TOOL), only if the agent has it
    4b. Memory        - only for an agent that has the memory tools: how to keep notes, plus the list
                        of saved notes (memory/long_term), read once when the agent is built
    4c. Sub-agent rules - only for an agent that has run_subagent (router.py gives it to HARD tasks)
    4d. Date         - added on every model call by DATE_MIDDLEWARE (below), at the very end so
                        the cacheable start of the prompt doesn't change when the day does
    5. Message history - the conversation so far; added after this by the agent's short-term memory
                        (InMemorySaver + memory/short_term)

Edit the strings below; run `python prompts.py` to see the final prompt.
"""

from datetime import datetime

from langchain.agents.middleware import ModelRequest, dynamic_prompt

from memory import long_term
from tool_bag.tools import TOOLS

SYSTEM = "You are a helpful assistant. Be concise."

CONTEXT = """- The user is chatting with you in a terminal.
- Files you can read and write live in the workspace/ folder."""

TOOL_RULES = """- Use a tool whenever it is more reliable than guessing: math, files, recent facts.
- Today's date is at the end of this prompt: use it, don't guess the date.
- If a tool returns an error, tell the user what went wrong; don't make up a result.
- An old tool result may read "[result cleared ...]": call the tool again if you need that data."""

TOOL_RULES_BY_TOOL = {
    "update_plan": "- For a task with 3 or more steps, write a plan with update_plan first, and update "
                   "it as each step starts and finishes (not when you hand the parts to helper agents).",
    "edit_file": "- To change part of a file, use edit_file; use write_file only for new files or full rewrites.",
    "delete_file": "- delete_file asks the user to confirm. If they say no, keep the file and don't ask again.",
    "ask_user": "- Ask the user (ask_user) only when you can't go on without their answer. Don't ask "
                "for things your tools can find out.",
}

MEMORY_RULES = """Chats are forgotten when the program exits. Your notes (memory_save) are not.
- Save lasting facts: who the user is, their preferences, decisions, anything they ask you to
  remember. Don't save one-off details of a task.
- One topic per note (e.g. user.md, preferences.md); its first line says what it holds.
- To update a note, memory_search for it, then memory_save the full new text to the same path
  (not a new note). Save empty content to delete a note that turned out wrong.
- Your saved notes are listed below. Use memory_search to read them before relying on them."""

SUBAGENT_RULES = """This task was rated HARD: it has several independent parts. You lead helper agents.
- Your FIRST action: split the task into its parts and call run_subagent once per part, all in the
  same turn, so they run in parallel. Don't read the files or do the parts' work yourself.
- A helper can't see this conversation: put every file name, number and goal it needs in its task.
- When the results come back, combine them into one answer. If a helper failed, say which part."""

TEMPLATE = """{system}

# Context
{context}

# Tools
{tools}

# Tool rules
{tool_rules}"""


def build_system_prompt(tools=TOOLS) -> str:
    tool_list = "\n".join(f"- {t.name}: {t.description.splitlines()[0]}" for t in tools)
    prompt = TEMPLATE.format(system=SYSTEM, context=CONTEXT, tools=tool_list, tool_rules=TOOL_RULES)
    names = {t.name for t in tools}
    extra = [rule for name, rule in TOOL_RULES_BY_TOOL.items() if name in names]
    if extra:
        prompt += "\n" + "\n".join(extra)
    if names & {"memory_save", "memory_search"}:
        prompt += f"\n\n# Memory\n{MEMORY_RULES}\n\nSaved notes (at session start):\n{long_term.index()}"
    if "run_subagent" in names:
        prompt += f"\n\n# Sub-agent rules\n{SUBAGENT_RULES}"
    return prompt


def date_line(now: datetime | None = None) -> str:
    """'# Date' section with today's local date, weekday and timezone. Date only, no clock time:
    the line then changes once a day, so the system prompt stays cacheable between calls."""
    now = (now or datetime.now()).astimezone()
    return f"# Date\nToday is {now:%A, %Y-%m-%d} (local timezone UTC{now:%z})."


@dynamic_prompt
def DATE_MIDDLEWARE(request: ModelRequest) -> str:
    """Append today's date to the agent's system prompt on every model call, so it stays right in
    long sessions and after midnight. Used by every agent, sub-agents included."""
    base = request.system_message.text if request.system_message else ""
    return f"{base}\n\n{date_line()}".lstrip()


if __name__ == "__main__":
    print(build_system_prompt())
    print()
    print(date_line())
