"""LangChain agent backed by the OpenAI API, with tools and per-session memory.

Usage:
    python agent.py                  # interactive chat
    python agent.py "what is 17**3?" # one-shot question
"""

import os
import sys
import uuid

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from tool_middleware.middleware import MIDDLEWARE
from prompts import build_system_prompt
from tool_bag.tools import TOOLS

load_dotenv(override=True)  # .env wins over an old key left in the terminal

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")


def build_agent(model=None, tools=None):
    """Build the agent. Pass `model` to swap in another chat model (e.g. a fake one in eval.py),
    and `tools` to use another tool list (default: TOOLS from tool_bag)."""
    tools = TOOLS if tools is None else tools
    if model is None:
        if not os.getenv("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
        model = ChatOpenAI(model=MODEL, timeout=60, max_retries=3)
    return create_agent(
        model=model,
        tools=tools,
        system_prompt=build_system_prompt(tools),
        middleware=MIDDLEWARE,  # turns unexpected tool exceptions into located error messages
        checkpointer=InMemorySaver(),  # remembers the conversation per thread_id
    )


def ask(agent, question: str, thread_id: str) -> str:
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
    agent = build_agent()
    thread_id = str(uuid.uuid4())

    if len(sys.argv) > 1:
        print(ask(agent, " ".join(sys.argv[1:]), thread_id))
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
            print(f"\nAgent: {ask(agent, question, thread_id)}")
        except Exception as e:
            print(f"\n[error] {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
    