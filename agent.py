"""LangChain agent backed by the OpenAI API, with tools and a memory it manages itself (see memory/).

Every question first goes through the router (prompt_preprocessing.py), which rates it EASY / MEDIUM / HARD
and picks the agent: HARD tasks get a main agent that runs helper sub-agents.

Usage:
    python agent.py                  # interactive chat
    python agent.py "what is 17**3?" # one-shot question
"""

import os
import sys
import uuid

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from memory.window import history_window
from error_handler.tool_middleware import MIDDLEWARE
from prompts import build_system_prompt
from tool_bag.tools import TOOLS

load_dotenv(override=True)  # .env wins over an old key left in the terminal

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")


def live_system_prompt(tools):
    """Middleware that rebuilds the system prompt before every model call, so the pinned core
    memory block (prompts.py) is always current, even right after the agent edits it."""

    @dynamic_prompt
    def system_prompt(request):
        return build_system_prompt(tools)

    return system_prompt


def build_agent(model=None, tools=None, checkpointer=None):
    """Build the agent. Pass `model` to swap in another chat model (e.g. a fake one in evals/eval.py),
    `tools` to use another tool list (default: TOOLS from tool_bag), and `checkpointer` to share
    conversation memory between agents (prompt_preprocessing.py does this so every agent sees the same history)."""
    tools = TOOLS if tools is None else tools
    if model is None:
        if not os.getenv("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
        model = ChatOpenAI(model=MODEL, timeout=60, max_retries=3)
    return create_agent(
        model=model,
        tools=tools,
        middleware=[
            live_system_prompt(tools),  # system prompt + current core memory, rebuilt every call
            history_window,  # the model sees only the latest part of the chat (memory/window.py)
            *MIDDLEWARE,  # turns unexpected tool exceptions into located error messages
        ],
        checkpointer=checkpointer or InMemorySaver(),  # the full conversation per thread_id, RAM only
    )


def answer(agent, question: str, thread_id: str) -> str:
    """Run one turn, printing tool calls as they happen, and return the final answer."""
    config = {"configurable": {"thread_id": thread_id}}
    final = ""
    for update in agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        config=config,
        stream_mode="updates",
    ):
        for node, data in update.items():
            for msg in (data or {}).get("messages", []):
                if node == "model" and getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        print(f"  -> {tc['name']}({tc['args']})")
                elif node == "tools":
                    text = str(msg.content)
                    # errors are printed in full so the "[layer=... | raised at ...]" part is visible
                    print(f"  <- {msg.name}: {text if text.startswith('Error') else text[:200]}")
                elif node == "model":
                    final = msg.text
    return final


def main():
    from prompt_preprocessing import PromptPreprocessing  # imported here: prompt_preprocessing.py imports this module for build_agent/answer

    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    preprocessing = PromptPreprocessing()
    thread_id = str(uuid.uuid4())

    if len(sys.argv) > 1:
        print(preprocessing.answer(" ".join(sys.argv[1:]), thread_id)[1])
        return

    print(f"LangChain agent ({MODEL}). Type 'exit' to quit, '/new' for a fresh conversation.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        if question == "/new":
            thread_id = str(uuid.uuid4())
            print("(started a new conversation)")
            continue
        try:
            print(f"\nAgent: {preprocessing.answer(question, thread_id)[1]}")
        except Exception as e:
            print(f"\n[error] {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
    