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
import tempfile
import uuid
from contextlib import redirect_stdout

from dotenv import load_dotenv
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain.tools import tool
from pydantic import Field

import agent as agent_mod
import router as router_mod
from memory import long_term, short_term
from prompts import build_system_prompt
from tool_bag._subagent import SUB_TOOLS  # internal: only to check sub-agents can't recurse
from tool_bag.tools import TOOLS, WORKSPACE, calculator, memory, read_file, run_subagent, set_subagent_model, write_file

load_dotenv(override=True)  # .env wins over an old key left in the terminal


# ---------- helpers ----------
class ScriptedModel(GenericFakeChatModel):
    """Fake chat model that replies with a fixed list of messages and accepts tools."""

    def bind_tools(self, tools, **kwargs):
        return self


def scripted(*replies):
    return ScriptedModel(messages=iter(replies))


class RecordingModel(ScriptedModel):
    """Scripted model that also records the messages it was sent on each call."""

    seen: list = Field(default_factory=list)

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def tool_call(name, args, call_id=None):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id or uuid.uuid4().hex}])


def run(agent, question, thread_id):
    """Ask quietly. Returns (answer, all messages in the thread)."""
    with redirect_stdout(io.StringIO()):
        answer = agent_mod.answer(agent, question, thread_id)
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


BIG_FILE = "eval_big.txt"


def offline_tool_result_clearing():
    """Past CLEAR_TRIGGER, the model sees old tool results as a placeholder and only the last
    KEEP_TOOL_RESULTS in full; the stored history keeps everything and no summary is made."""
    (WORKSPACE / BIG_FILE).write_text("".join(f"line {i:05d} of a big file\n" for i in range(800)))
    reads = 8  # 8 x ~5K tokens = ~40K tokens: over the 30K trigger
    model = RecordingModel(messages=iter([
        *[tool_call("read_file", {"name": BIG_FILE}) for _ in range(reads)],
        tool_call("memory", {"command": "view"}),
        AIMessage(content="done"),
    ]))
    _, stored = run(agent_mod.build_agent(model), "read it many times", new_thread())
    seen = tool_results(model.seen[-1])
    cleared = [m for m in seen if m.content == short_term.PLACEHOLDER]
    full_reads = [m for m in seen if m.name == "read_file" and m.content != short_term.PLACEHOLDER]
    return (
        len(cleared) == reads + 1 - short_term.KEEP_TOOL_RESULTS     # older reads cleared
        and len(full_reads) == short_term.KEEP_TOOL_RESULTS - 1     # 3 newest reads + memory kept
        and all(m.name == "read_file" for m in cleared)             # memory is never cleared
        and all(m.content != short_term.PLACEHOLDER for m in tool_results(stored))  # history intact
        and short_term.visible_tokens(stored) < short_term.CLEAR_TRIGGER < short_term.SUMMARY_TRIGGER
    )


def offline_memory_tool():
    """Notes: create, list, view, edit, refuse bad paths and edits, show up in a new session's prompt."""
    call = lambda **args: memory.invoke(args)
    steps = [
        call(command="create", path="user.md", content="User profile\nName: Alex"),
        call(command="view"),
        call(command="str_replace", path="user.md", old_text="Alex", new_text="Sam"),
        call(command="view", path="user.md"),
        call(command="view", path="../agent.py"),
        call(command="str_replace", path="user.md", old_text="Bob", new_text="X"),
        call(command="view", path="missing.md"),
    ]
    new_session_prompt = build_system_prompt(TOOLS)
    deleted = call(command="delete", path="user.md")
    return (
        steps[0] == "Saved note user.md"
        and "user.md: User profile" in steps[1]
        and "Name: Sam" in steps[3]
        and all(r.startswith("Error") and "layer=tool" in r for r in steps[4:])
        and "user.md: User profile" in new_session_prompt
        and deleted == "Deleted note user.md" and long_term.index() == "(no notes yet)"
    )


def offline_file_roundtrip():
    a = agent_mod.build_agent(scripted(
        tool_call("write_file", {"name": "eval_note.txt", "content": "banana"}),
        tool_call("read_file", {"name": "eval_note.txt"}),
        AIMessage(content="done"),
    ))
    _, msgs = run(a, "write then read", new_thread())
    results = tool_results(msgs)
    return len(results) == 2 and results[1].content == "banana"


class BrokenModel(ScriptedModel):
    """Fake chat model whose every call fails (e.g. network down)."""

    def _generate(self, *args, **kwargs):
        raise RuntimeError("model down")


def routed(router, question, thread_id):
    """Ask through the router quietly. Returns (route, answer, all messages in the thread)."""
    with redirect_stdout(io.StringIO()):
        route, answer = router.answer(question, thread_id)
    agent = router.agent_for(route.level)
    return route, answer, agent.get_state({"configurable": {"thread_id": thread_id}}).values["messages"]


def offline_router_parses():
    """The router reads 'LEVEL: reason' replies and falls back to MEDIUM on anything else."""
    p = router_mod.parse_route
    return (
        p("HARD: three files to compare").level == "HARD"
        and p("easy: one fact").level == "EASY"
        and p("**MEDIUM**: one file").level == "MEDIUM"
        and p("I think this is quite hard").level == "MEDIUM"
        and p("").level == "MEDIUM"
    )


def offline_router_fallback():
    """If the router's model call fails, the question still goes through, as MEDIUM."""
    route = router_mod.Router(router_model=BrokenModel(messages=iter([]))).classify("anything")
    return route.level == "MEDIUM" and "router call failed" in route.reason


def offline_router_tools_by_level():
    """Only the HARD agent gets run_subagent and the sub-agent rules in its prompt."""
    names = lambda level: {t.name for t in router_mod.tools_for(level)}
    return (
        "run_subagent" in names("HARD")
        and "run_subagent" not in names("EASY") | names("MEDIUM")
        and "Sub-agent rules" in build_system_prompt(router_mod.tools_for("HARD"))
        and "Sub-agent rules" not in build_system_prompt(router_mod.tools_for("MEDIUM"))
    )


def offline_router_easy_plain_agent():
    """An EASY rating sends the question to the plain agent, which answers itself."""
    r = router_mod.Router(
        router_model=scripted(AIMessage(content="EASY: one fact")),
        agent_model=scripted(AIMessage(content="Paris")),
    )
    route, answer, msgs = routed(r, "capital of France?", new_thread())
    return route.level == "EASY" and answer == "Paris" and not tool_results(msgs)


def offline_router_hard_delegates():
    """A HARD rating sends the question to the main agent, which runs a helper with run_subagent."""
    set_subagent_model(lambda: scripted(AIMessage(content="part A done")))
    try:
        r = router_mod.Router(
            router_model=scripted(AIMessage(content="HARD: several parts")),
            agent_model=scripted(tool_call("run_subagent", {"task": "do part A"}), AIMessage(content="combined")),
        )
        route, answer, msgs = routed(r, "hard task", new_thread())
    finally:
        set_subagent_model(None)
    res = tool_results(msgs)
    return (route.level == "HARD" and answer == "combined"
            and len(res) == 1 and res[0].name == "run_subagent" and res[0].content == "part A done")


def offline_router_shared_memory():
    """The plain and HARD agents share one history: a HARD turn sees the earlier EASY turn."""
    r = router_mod.Router(
        router_model=scripted(AIMessage(content="EASY: chat"), AIMessage(content="HARD: big")),
        agent_model=scripted(AIMessage(content="noted"), AIMessage(content="ok")),
    )
    t = new_thread()
    routed(r, "my name is Alex", t)
    route, _, msgs = routed(r, "big task", t)
    return route.level == "HARD" and len(msgs) == 4 and "Alex" in msgs[0].content


def offline_subagent_uses_tools():
    """A sub-agent can call tools itself (here: the calculator) before answering."""
    set_subagent_model(lambda: scripted(tool_call("calculator", {"expression": "6*7"}), AIMessage(content="42")))
    try:
        return run_subagent.invoke({"task": "compute 6*7"}) == "42"
    finally:
        set_subagent_model(None)


def offline_subagent_no_recursion():
    """Sub-agents don't get run_subagent, so they can't spawn more sub-agents."""
    return "run_subagent" not in {t.name for t in SUB_TOOLS}


def offline_subagent_error():
    """If the sub-agent fails, run_subagent returns a located error instead of raising."""
    def broken():
        raise RuntimeError("model down")
    set_subagent_model(broken)
    try:
        msg = run_subagent.invoke({"task": "anything"})
    finally:
        set_subagent_model(None)
    return msg.startswith("Error") and "layer=tool" in msg and "tool=run_subagent" in msg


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
    # without the memory tool: this checks chat history only, so a saved note can't leak "teal"
    a = agent_mod.build_agent(tools=[t for t in TOOLS if t.name != "memory"])
    t = new_thread()
    run(a, "My favourite colour is teal. Just say OK.", t)
    recalled, _ = run(a, "What is my favourite colour?", t)
    forgotten, _ = run(a, "What is my favourite colour? If you don't know, say UNKNOWN.", new_thread())
    return "teal" in recalled.lower() and "teal" not in forgotten.lower()


def live_memory_across_sessions():
    """A fact saved in one session is known in a NEW session (new Router, new chat history)."""
    routed(router_mod.Router(), "Please remember for the future: my favourite tea is oolong.", new_thread())
    _, answer, _ = routed(router_mod.Router(), "What is my favourite tea? If you don't know, say UNKNOWN.", new_thread())
    for note in long_term.notes():
        note.unlink()
    return "oolong" in answer.lower()


def live_file_roundtrip():
    a = agent_mod.build_agent()
    run(a, "Write the text 'kiwi-42' to a file named live_eval.txt.", new_thread())
    answer, _ = run(a, "What does the file live_eval.txt contain?", new_thread())
    return "kiwi-42" in answer


def _sales(fruit, numbers):
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    return f"{fruit} sales this week:\n" + "\n".join(f"{d}: {n}" for d, n in zip(days, numbers))


# Totals: apples 1043, pears 672, plums 925, cherries 521.
DELEGATION_FILES = {
    "deleg_apples.txt": _sales("Apples", [137, 152, 98, 171, 143, 189, 153]),
    "deleg_pears.txt": _sales("Pears", [88, 104, 76, 93, 112, 97, 102]),
    "deleg_plums.txt": _sales("Plums", [121, 133, 147, 118, 139, 126, 141]),
    "deleg_cherries.txt": _sales("Cherries", [64, 71, 83, 59, 77, 92, 75]),
}


def subagent_calls(msgs):
    return [r for r in tool_results(msgs) if r.name == "run_subagent"]


HARD_QUESTION = (
    "Write a sales report. For EACH of deleg_apples.txt, deleg_pears.txt, deleg_plums.txt and "
    "deleg_cherries.txt: read it, calculate the weekly total and the daily average with the calculator, "
    "and find the best day. Then rank the four fruits by weekly total."
)


def live_router_easy():
    """The router rates a one-fact question EASY."""
    return router_mod.Router().classify("What is the capital of France?").level == "EASY"


def live_router_medium():
    """The router doesn't rate a small one-file task HARD."""
    route = router_mod.Router().classify("How many apples were sold in total? The numbers are in deleg_medium.txt.")
    return route.level in ("EASY", "MEDIUM")


def live_router_hard():
    """The router rates a multi-file report HARD."""
    return router_mod.Router().classify(HARD_QUESTION).level == "HARD"


def live_hard_uses_subagents():
    """End to end: a HARD question goes to the main agent, which splits it across several helpers."""
    WORKSPACE.mkdir(exist_ok=True)
    for name, text in DELEGATION_FILES.items():
        (WORKSPACE / name).write_text(text)
    route, answer, msgs = routed(router_mod.Router(), HARD_QUESTION, new_thread())
    return route.level == "HARD" and len(subagent_calls(msgs)) >= 2 and "1043" in answer.replace(",", "")


# Each category groups the offline (fake model) and live (real model) checks of one ability.
# See EVAL.md for what each category and task means.
CATEGORIES = {
    "1. Runnable": [offline_runnable, live_runnable],
    "2. Tool use": [offline_tool_call_loop, live_uses_calculator, live_uses_datetime],
    "3. Tool error handling": [
        offline_tool_errors_returned, offline_tool_error_recovery, offline_bad_tool_args,
        offline_error_location_tool, offline_error_location_middleware, live_tool_error_handling,
    ],
    "4. Memory": [
        offline_memory, offline_tool_result_clearing, offline_memory_tool,
        live_memory, live_memory_across_sessions,
    ],
    "5. File workflow": [offline_file_roundtrip, live_file_roundtrip],
    "6. Routing & delegation": [
        offline_router_parses, offline_router_fallback, offline_router_tools_by_level,
        offline_router_easy_plain_agent, offline_router_hard_delegates, offline_router_shared_memory,
        offline_subagent_uses_tools, offline_subagent_no_recursion, offline_subagent_error,
        live_router_easy, live_router_medium, live_router_hard, live_hard_uses_subagents,
    ],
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
    memory_dir = tempfile.mkdtemp(prefix="eval_memories_")
    long_term.use_memory_dir(memory_dir)  # never touch your real memories/ folder
    live = "--offline" not in sys.argv and bool(os.getenv("OPENAI_API_KEY"))
    if "--offline" not in sys.argv and not live:
        print("(live tasks skipped: OPENAI_API_KEY not set)")

    summary = {}
    for category, tasks in CATEGORIES.items():
        tasks = [t for t in tasks if live or t.__name__.startswith("offline_")]
        print(f"\n[{category}]")
        summary[category] = [run_task(t) for t in tasks]

    shutil.rmtree(memory_dir, ignore_errors=True)
    for name in ("eval_note.txt", "live_eval.txt", BIG_FILE, *DELEGATION_FILES):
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
