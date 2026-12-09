"""Prompt template. What the model sees on every call, in order:

    1. System prompt  - who the agent is
    2. Context        - facts about where it runs
    3. Tools          - what it can call (generated from TOOLS)
    4. Tool rules     - how to use the tools
    5. Message history - the conversation so far; added after this by the agent's memory (InMemorySaver)

Edit the strings below; run `python prompts.py` to see the final prompt.
"""

from tool_bag.tools import TOOLS

SYSTEM = "You are a helpful assistant. Be concise."

CONTEXT = """- The user is chatting with you in a terminal.
- Files you can read and write live in the workspace/ folder."""

TOOL_RULES = """- Use a tool whenever it is more reliable than guessing: math, dates, files.
- If a tool returns an error, tell the user what went wrong; don't make up a result."""

TEMPLATE = """{system}

# Context
{context}

# Tools
{tools}

# Tool rules
{tool_rules}"""


def build_system_prompt(tools=TOOLS) -> str:
    tool_list = "\n".join(f"- {t.name}: {t.description.splitlines()[0]}" for t in tools)
    return TEMPLATE.format(system=SYSTEM, context=CONTEXT, tools=tool_list, tool_rules=TOOL_RULES)


if __name__ == "__main__":
    print(build_system_prompt())
