"""Router: the gate every question passes through BEFORE an agent runs.

    question -> guardrail.check_input() -> blocked? return its message (no model call)
             -> Router.classify() -> EASY / MEDIUM -> plain agent          (TOOLS)
                                  -> HARD          -> main agent + helpers (TOOLS + run_subagent)
             -> answer -> guardrail.check_output() -> user

1. A small model call rates the question, using the router's own prompt (ROUTER_PROMPT below).
   It only rates; it never answers the user.
2. The router builds (once, then reuses) the agent for that level:
   - EASY / MEDIUM: the plain agent from agent.py.
   - HARD: a main agent that also has run_subagent and the "Sub-agent rules" in its prompt
     (prompts.py). It splits the task and runs one helper agent per part (tool_bag/_subagent.py).
3. All agents share one checkpointer, so the conversation history is the same whichever
   agent answers a turn.

4. The final answer goes through guardrail.check_output() before it is returned.

If the rating call fails or gives an answer it can't read, the router falls back to MEDIUM
(the plain agent), so a broken router never blocks the user.

Try the router alone:  python router.py "your question"
"""

import os
import sys
from dataclasses import dataclass

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver

import agent as agent_mod
import guardrail
from tool_bag.tools import TOOLS, run_subagent

load_dotenv(override=True)

ROUTER_MODEL = os.getenv("ROUTER_MODEL") or os.getenv("OPENAI_MODEL", "gpt-6-luna")

LEVELS = ("EASY", "MEDIUM", "HARD")
FALLBACK = "MEDIUM"

ROUTER_PROMPT = """You are a router. You do NOT answer the user's request. You only rate how hard it is
for an assistant that has these tools:
{tools}

Levels:
- EASY: one step or one fact; at most one tool call.
- MEDIUM: a few steps on one topic; about 5 tool calls or fewer.
- HARD: 3 or more independent parts, where each part needs its own tool work (for example: read a
  file AND calculate with its numbers). These are split across helper agents that work in parallel.

Rules:
- Rate what the request asks for, not how long the message is.
- If unsure between two levels, pick the lower one: helper agents are slower and cost more.

Reply with exactly one line, LEVEL: short reason. For example:
MEDIUM: read one file and add up its numbers"""


@dataclass
class Route:
    level: str   # EASY, MEDIUM or HARD
    reason: str


def parse_route(text: str) -> Route:
    """Read 'LEVEL: reason' from the router model's reply. Anything else falls back to MEDIUM."""
    head, _, reason = text.strip().partition(":")
    level = head.strip().strip("*").upper()
    if level not in LEVELS:
        return Route(FALLBACK, f"fallback: could not read router reply {text.strip()[:80]!r}")
    return Route(level, reason.strip())


def tools_for(level: str):
    """The tools the agent for this level gets. Only HARD gets run_subagent."""
    return [*TOOLS, run_subagent] if level == "HARD" else list(TOOLS)


class Router:
    """Rates each question and hands it to the right agent. One Router per chat session.

    router_model: chat model that rates questions (default: ChatOpenAI(ROUTER_MODEL)).
    agent_model:  chat model for the agents (default: agent.py's OpenAI model). eval.py passes fakes.
    """

    def __init__(self, router_model=None, agent_model=None):
        self._router_model = router_model
        self._agent_model = agent_model
        self.checkpointer = InMemorySaver()  # shared by all agents: one conversation history
        self._agents = {}

    def _model(self):
        if self._router_model is None:
            from langchain_openai import ChatOpenAI

            self._router_model = ChatOpenAI(model=ROUTER_MODEL, timeout=30, max_retries=2)
        return self._router_model

    def classify(self, question: str) -> Route:
        prompt = ROUTER_PROMPT.format(
            tools="\n".join(f"- {t.name}: {t.description.splitlines()[0]}" for t in TOOLS)
        )
        try:
            reply = self._model().invoke([
                {"role": "system", "content": prompt},
                {"role": "user", "content": question},
            ])
        except Exception as e:
            return Route(FALLBACK, f"fallback: router call failed ({type(e).__name__}: {e})")
        return parse_route(reply.text)

    def agent_for(self, level: str):
        """Build the agent for a level on first use, then reuse it. EASY and MEDIUM share one."""
        key = "HARD" if level == "HARD" else "PLAIN"
        if key not in self._agents:
            self._agents[key] = agent_mod.build_agent(
                model=self._agent_model, tools=tools_for(level), checkpointer=self.checkpointer
            )
        return self._agents[key]

    def answer(self, question: str, thread_id: str) -> tuple[Route, str]:
        """The gate: input guardrail, rate the question, run the matching agent, output guardrail.
        Returns (route, answer). A blocked question returns Route("BLOCKED", reason) and the
        guardrail's message; no model is called."""
        checked = guardrail.check_input(question)
        if checked.notes:
            print(f"  [guardrail: {checked.reason}]")
        if not checked.ok:
            return Route("BLOCKED", checked.reason), checked.text
        route = self.classify(checked.text)
        print(f"  [router: {route.level} - {route.reason}]")
        raw = agent_mod.answer(self.agent_for(route.level), checked.text, thread_id)
        out = guardrail.check_output(raw)
        if out.notes:
            print(f"  [guardrail: {out.reason}]")
        return route, out.text


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is 2 + 2?"
    r = Router().classify(question)
    print(f"{r.level}: {r.reason}")
