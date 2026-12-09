"""Simple evaluation for the agent. Prints one line per task: `task: Success` / `task: Fail`.

Offline tasks use a scripted fake model (free, deterministic) to test the agent's plumbing.
Live tasks call the real OpenAI model and run only when OPENAI_API_KEY is set.

Usage:
    python eval.py            # offline + live (if key is set)
    python eval.py --offline  # offline only
"""

import io
import os
import shutil
import sys
import uuid
from contextlib import redirect_stdout

from dotenv import load_dotenv
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain.tools import tool

import agent as agent_mod
from tool_bag.tools import WORKSPACE, calculator, read_file, write_file

load_dotenv(override=True)  # .env wins over an old key left in the terminal


# ---------- helpers ----------
class ScriptedModel(GenericFakeChatModel):
    """Fake chat model that replies with a fixed list of messages and accepts tools."""

    def bind_tools(self, tools, **kwargs):
        return self


def scripted(*replies):
    return ScriptedModel(messages=iter(replies))


def tool_call(name, args, call_id=None):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id or uuid.uuid4().hex}])


def run(agent, question, thread_id):
    """Ask quietly. Returns (answer, all messages in the thread)."""
    with redirect_stdout(io.StringIO()):
        answer = agent_mod.ask(agent, question, thread_id)
    messages = agent.get_state({"configurable": {"thread_id": thread_id}}).values["messages"]
    return answer, messages


def tool_results(messages):
    return [m for m in messages if isinstance(m, ToolMessage)]


def new_thread():
    return uuid.uuid4().hex


# ---------- offline tasks (fake model) ----------
def offline_runnable():
    a = agent_mod.build_agent(scripted(AIMessage(content="hello")))
    answer, _ = run(a, "hi", new_thread())
    return answer == "hello"


def offline_tool_call_loop():
    a = agent_mod.build_agent(scripted(tool_call("calculator", {"expression": "6*7"}), AIMessage(content="42")))
    answer, msgs = run(a, "6*7?", new_thread())
    results = tool_results(msgs)
    return answer == "42" and len(results) == 1 and results[0].content == "42"


def offline_tool_errors_returned():
    """Tools report errors as text instead of raising."""
    return (
        calculator.invoke({"expression": "1/0"}).startswith("Error")
        and calculator.invoke({"expression": "__import__('os')"}).startswith("Error")
        and read_file.invoke({"name": "does_not_exist.txt"}).startswith("Error")
        and read_file.invoke({"name": "../agent.py"}).startswith("Error")
        and write_file.invoke({"name": "../escape.txt", "content": "x"}).startswith("Error")
    )


def offline_tool_error_recovery():
    """A failing tool call doesn't crash the agent; the error goes back to the model."""
    a = agent_mod.build_agent(scripted(
        tool_call("read_file", {"name": "missing.txt"}),
        AIMessage(content="That file does not exist."),
    ))
    answer, msgs = run(a, "read missing.txt", new_thread())
    results = tool_results(msgs)
    return bool(answer) and results and results[0].content.startswith("Error")


def offline_error_location_tool():
    """An expected error, handled inside the tool, says which layer caught it and the file:line it came from."""
    msg = read_file.invoke({"name": "../agent.py"})
    return "layer=tool" in msg and "tool=read_file" in msg and "raised at tool_bag/_workspace.py:" in msg


@tool
def crashing_tool() -> str:
    """Test tool that always raises (a bug the tool does not handle itself)."""
    raise RuntimeError("boom")


def offline_error_location_middleware():
    """An unexpected exception in a tool is caught by middleware: the agent keeps going and the
    error says layer=middleware and the file:line where it was raised."""
    a = agent_mod.build_agent(
        scripted(tool_call("crashing_tool", {}), AIMessage(content="recovered")),
        tools=[crashing_tool],
    )
    answer, msgs = run(a, "crash", new_thread())
    r = tool_results(msgs)
    return (
        answer == "recovered" and len(r) == 1 and r[0].status == "error"
        and "RuntimeError: boom" in r[0].content and "layer=middleware" in r[0].content
        and "raised at eval.py:" in r[0].content
    )


def offline_bad_tool_args():
    """Model sends wrong arguments; agent survives and reports the error to the model."""
    a = agent_mod.build_agent(scripted(
        tool_call("calculator", {"wrong_arg": 1}),
        AIMessage(content="recovered"),
    ))
    try:
        answer, msgs = run(a, "calc", new_thread())
    except Exception:
        return False
    results = tool_results(msgs)
    return answer == "recovered" and results and results[0].status == "error"


def offline_memory():
    """Same thread keeps history; a new thread starts empty."""
    a = agent_mod.build_agent(scripted(AIMessage(content="noted"), AIMessage(content="ok"), AIMessage(content="fresh")))
    t = new_thread()
    run(a, "my name is Alex", t)
    _, msgs = run(a, "what is my name?", t)
    _, other = run(a, "hi", new_thread())
    return len(msgs) == 4 and "Alex" in msgs[0].content and len(other) == 2


def offline_file_roundtrip():
    a = agent_mod.build_agent(scripted(
        tool_call("write_file", {"name": "eval_note.txt", "content": "banana"}),
        tool_call("read_file", {"name": "eval_note.txt"}),
        AIMessage(content="done"),
    ))
    _, msgs = run(a, "write then read", new_thread())
    results = tool_results(msgs)
    return len(results) == 2 and results[1].content == "banana"


# ---------- live tasks (real OpenAI model) ----------
def live_runnable():
    answer, _ = run(agent_mod.build_agent(), "Reply with exactly the word: pong", new_thread())
    return "pong" in answer.lower()


def live_uses_calculator():
    answer, msgs = run(agent_mod.build_agent(), "What is 123456 * 789? Use the calculator.", new_thread())
    used = any(r.name == "calculator" for r in tool_results(msgs))
    return used and "97406784" in answer.replace(",", "").replace(" ", "")


def live_uses_datetime():
    _, msgs = run(agent_mod.build_agent(), "What is today's date?", new_thread())
    return any(r.name == "current_datetime" for r in tool_results(msgs))


def live_tool_error_handling():
    answer, msgs = run(agent_mod.build_agent(), "Read the file nope_404.txt from the workspace.", new_thread())
    errored = any(r.content.startswith("Error") for r in tool_results(msgs))
    return errored and bool(answer.strip())


def live_memory():
    a = agent_mod.build_agent()
    t = new_thread()
    run(a, "My favourite colour is teal. Just say OK.", t)
    recalled, _ = run(a, "What is my favourite colour?", t)
    forgotten, _ = run(a, "What is my favourite colour? If you don't know, say UNKNOWN.", new_thread())
    return "teal" in recalled.lower() and "teal" not in forgotten.lower()


def live_file_roundtrip():
    a = agent_mod.build_agent()
    run(a, "Write the text 'kiwi-42' to a file named live_eval.txt.", new_thread())
    answer, _ = run(a, "What does the file live_eval.txt contain?", new_thread())
    return "kiwi-42" in answer


# Each category groups the offline (fake model) and live (real model) checks of one ability.
# See EVAL.md for what each category and task means.
CATEGORIES = {
    "1. Runnable": [offline_runnable, live_runnable],
    "2. Tool use": [offline_tool_call_loop, live_uses_calculator, live_uses_datetime],
    "3. Tool error handling": [
        offline_tool_errors_returned, offline_tool_error_recovery, offline_bad_tool_args,
        offline_error_location_tool, offline_error_location_middleware, live_tool_error_handling,
    ],
    "4. Memory": [offline_memory, live_memory],
    "5. File workflow": [offline_file_roundtrip, live_file_roundtrip],
}


def run_task(fn):
    try:
        ok = bool(fn())
    except Exception as e:
        print(f"  {fn.__name__}: Fail ({type(e).__name__}: {e})")
        return False
    print(f"  {fn.__name__}: {'Success' if ok else 'Fail'}")
    return ok


def main():
    workspace_existed = any(WORKSPACE.iterdir())
    live = "--offline" not in sys.argv and bool(os.getenv("OPENAI_API_KEY"))
    if "--offline" not in sys.argv and not live:
        print("(live tasks skipped: OPENAI_API_KEY not set)")

    summary = {}
    for category, tasks in CATEGORIES.items():
        tasks = [t for t in tasks if live or t.__name__.startswith("offline_")]
        print(f"\n[{category}]")
        summary[category] = [run_task(t) for t in tasks]

    for name in ("eval_note.txt", "live_eval.txt"):
        (WORKSPACE / name).unlink(missing_ok=True)
    if not workspace_existed and not any(WORKSPACE.iterdir()):
        shutil.rmtree(WORKSPACE, ignore_errors=True)

    print("\nSummary")
    for category, results in summary.items():
        status = "Success" if all(results) else "Fail"
        print(f"  {category}: {status} ({sum(results)}/{len(results)})")
    all_results = [r for results in summary.values() for r in results]
    print(f"\n{sum(all_results)}/{len(all_results)} passed")
    sys.exit(0 if all(all_results) else 1)


if __name__ == "__main__":
    main()
