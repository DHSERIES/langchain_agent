"""ask_user tool: pause and ask the person at the terminal a question. Internal: import from tool_bag.

Main agents only: sub-agents run in parallel and can't see the conversation, so they don't get it.
"""

from langchain.tools import tool

from ._user import ask

NO_USER = "The user is not available to answer. Continue with your best judgment and say what you assumed."


@tool
def ask_user(question: str) -> str:
    """Ask the user a question and wait for their reply. Use it only when you can't go on without
    their answer (a missing detail or a real choice), not for things your tools can find out."""
    reply = ask(f"\n  [agent asks] {question}\n  Your answer: ")
    if reply is None:
        return NO_USER
    return reply or "(the user gave an empty answer)"
