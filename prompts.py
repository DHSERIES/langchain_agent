"""Prompt template. What the model sees on every call, in order:

    1. System prompt  - who the agent is
    2. Context        - facts about where it runs
    3. Tools          - what it can call (generated from TOOLS)
    4. Tool rules     - how to use the tools
    4b. Memory        - only for an agent that has the memory tool: how to keep notes, plus the list
                        of saved notes (memory/long_term), read once when the agent is built
    4c. Sub-agent rules - only for an agent that has run_subagent (router.py gives it to HARD tasks)
    5. Message history - the conversation so far; added after this by the agent's short-term memory
                        (InMemorySaver + memory/short_term)

Edit the strings below; run `python prompts.py` to see the final prompt.
"""

from memory import long_term
from tool_bag.tools import TOOLS

SYSTEM = "You are a helpful assistant. Be concise."

CONTEXT = """- The user is chatting with you in a terminal.
- Files you can read and write live in the workspace/ folder."""

TOOL_RULES = """- Use a tool whenever it is more reliable than guessing: math, dates, files.
- If a tool returns an error, tell the user what went wrong; don't make up a result.
- An old tool result may read "[result cleared ...]": call the tool again if you need that data."""

MEMORY_RULES = """Chats are forgotten when the program exits. Your notes (the memory tool) are not.
- Save lasting facts: who the user is, their preferences, decisions, anything they ask you to
  remember. Don't save one-off details of a task.
- One topic per note (e.g. user.md, preferences.md); its first line says what it holds.
- Update a note with str_replace instead of adding a duplicate. Delete notes that turn out wrong.
- Your saved notes are listed below. Read one with memory view before relying on it."""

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
    if "memory" in names:
        prompt += f"\n\n# Memory\n{MEMORY_RULES}\n\nSaved notes (at session start):\n{long_term.index()}"
    if "run_subagent" in names:
        prompt += f"\n\n# Sub-agent rules\n{SUBAGENT_RULES}"
    return prompt


if __name__ == "__main__":
    print(build_system_prompt())
