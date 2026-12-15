# LangChain agent (OpenAI)

A tool-calling agent built with LangChain's `create_agent` and `ChatOpenAI`. It remembers the conversation within a session
and keeps notes across sessions (see [Memory](#memory)).
A router rates every question first and sends hard ones to a main agent that runs helper sub-agents.
See [agent_workflow.md](agent_workflow.md) for the whole flow.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then put your OPENAI_API_KEY in .env
```

## Run
```bash
python agent.py                    # interactive chat (/new = fresh conversation, exit = quit)
python agent.py "what is 2**20?"   # one-shot
```

## Tools
Defined in the `tool_bag/` package:

| Group | Tools |
|---|---|
| Basic | `calculator`, `update_plan` (the agent's step list, shown in the terminal) |
| Files (`workspace/`) | `list_files`, `read_file`, `write_file`, `edit_file` (replace exact text), `delete_file` (asks you y/N first) |
| Memory (`memories/`) | `memory_save` (write a whole note; empty deletes it), `memory_search` (keyword search, BM25) |
| User | `ask_user` (the agent asks you a question and waits for your answer) |
| Web | `web_search`, `web_extract` |

`ask_user` and `delete_file` need you at the terminal; with no terminal (piped input, `eval.py`)
they answer "no user available" instead of waiting. Sub-agents get only `calculator` and the file
tools without `delete_file`. There is no date tool: today's date is added to the end of the system
prompt on every model call (`DATE_MIDDLEWARE` in `prompts.py`).
Each tool lives in its own private module (`tool_bag/_calculator.py`, ...) with its helpers; always
import through the single route `tool_bag/tools.py`: `from tool_bag.tools import TOOLS, calculator`.
The file tools only touch the `workspace/` folder. To add a tool, create `tool_bag/_my_tool.py` with an
`@tool` function and a docstring (the model reads it), then import it in `tool_bag/tools.py` and
add it to `TOOLS` and `__all__`.

### Web tools
`web_search` (SearXNG) and `web_extract` (Crawl4AI) are thin wrappers around the `web/` package.
They need a local SearXNG in Docker and Chromium for Crawl4AI: see [web/README.md](web/README.md).
Every search and page read is saved under `web_store/` (git-ignored) for evals.
Smoke test (do the tools work? no grading, no OpenAI key): `python smoke_web.py`.

## Memory
The `memory/` package, following "clear tool output first, summarize last, keep facts in notes":
- **Short-term** (`memory/short_term`): the chat per `thread_id`, in RAM only. It is gone when you quit or type `/new`.
  Past 30K tokens, the model sees all but the last 4 tool results replaced by
  `[result cleared ...]`; the call (e.g. the file name) stays, so it can read again. If the history is still
  over 120K tokens after that, older messages are summarized (model: `SUMMARY_MODEL`, else `ROUTER_MODEL`,
  else `OPENAI_MODEL`). The numbers are at the top of `memory/short_term/__init__.py`.
- **Long-term** (`memory/long_term` + `memory_save` / `memory_search`): Markdown notes in `memories/` (git-ignored),
  kept across sessions. The agent saves lasting facts (who you are, preferences, things you ask it to
  remember); the list of notes goes into the system prompt when a session starts. You can read and edit
  the files yourself. Sub-agents don't get the memory tools.

## Router and sub-agents
Every question goes through the gate in `router.py` before any agent runs:
1. **Rate**: one small model call with the router's own prompt (`ROUTER_PROMPT`) rates it
   `EASY`, `MEDIUM` or `HARD`. You'll see `[router: HARD - reason]` in the chat.
2. **Pick the agent**: EASY and MEDIUM go to the plain agent (`TOOLS`). HARD goes to a main agent
   with `TOOLS + run_subagent` and the extra "Sub-agent rules" (`SUBAGENT_RULES` in `prompts.py`).
   It splits the task and runs one helper agent per part, in parallel.
3. All agents share one chat history (and the same notes), so a conversation continues whichever agent answers.

Helpers (`tool_bag/_subagent.py`) see only their task text and have the basic tools but not
`run_subagent`, so they can't spawn more helpers. If the router call fails, the question goes to the
plain agent as `MEDIUM`. Set `ROUTER_MODEL` in `.env` to rate with a cheaper model than `OPENAI_MODEL`.
Check a rating without running an agent: `python router.py "your question"`.

## Guardrails
`guardrail.py` checks every message in `Router.answer()`, with plain rules (no model call):
- **Input:** blocks empty or too-long messages and obvious prompt injection ("ignore previous
  instructions", "reveal your system prompt"); redacts secrets (API keys, passwords) before any model sees them.
- **Output:** replaces an empty answer or one that repeats the system prompt's rules; redacts secrets
  (including the values of your own `*_KEY` / `*_TOKEN` env vars); cuts very long answers.

You'll see `[guardrail: ...]` in the chat when one acts. Try it: `python guardrail.py "your text"`.

## Evaluation
```bash
python eval.py            # all tasks (live ones need OPENAI_API_KEY)
python eval.py --offline  # only the free, deterministic tasks
```
Checks 6 categories (runnable, tool use, tool error handling, memory, file workflow, routing & delegation) and prints
`task: Success` / `task: Fail` for each task plus a per-category summary.
See [EVAL.md](EVAL.md) for what each category and task tests.

## Errors
Tool errors are handled in 3 layers, and each message says where it came from:
```
Error: ValueError: path escapes the workspace folder [layer=tool | tool=read_file | raised at tool_bag/_workspace.py:13 in _safe_path]
```
- `layer=tool`: the tool expected the error and returned it (`tool_bag/_*.py`). Usually bad input from the model.
- `layer=middleware`: the tool raised something it didn't expect; `tool_middleware/middleware.py` caught it so the agent keeps going. Likely a bug: go to the `raised at` line.
- `[error] ...` in the chat: an error outside tools (API key, network), caught in `agent.py`'s `main()`.

Full tracebacks are appended to `logs/errors.log`. Message format: `tool_middleware/error_report.py`.
