# LangChain agent (OpenAI)

A tool-calling agent built with LangChain's `create_agent` and `ChatOpenAI`. It manages its own memory with tools: a pinned core memory
plus searchable memories that last across sessions (see [Memory](#memory)).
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
Defined in the `tool_bag/` package: `calculator`, `current_datetime`, `list_files`, `read_file`, `write_file`,
`memory_write`, `memory_update`, `memory_delete`, `memory_search`, `web_search`, `web_extract`.
Each tool lives in its own private module (`tool_bag/_calculator.py`, ...) with its helpers; always
import through the single route `tool_bag/tools.py`: `from tool_bag.tools import TOOLS, calculator`.
The file tools only touch the `workspace/` folder. To add a tool, create `tool_bag/_my_tool.py` with an
`@tool` function and a docstring (the model reads it), then import it in `tool_bag/tools.py` and
add it to `TOOLS` and `__all__`.

### Web tools
`web_search` (SearXNG) and `web_extract` (Crawl4AI) are thin wrappers around the private `tool_bag/_web/` package.
They need a local SearXNG in Docker and Chromium for Crawl4AI: see [tool_bag/_web/README.md](tool_bag/_web/README.md).
Every search and page read is saved under `web_store/` (git-ignored) for evals.
Smoke test (do the tools work? no grading, no OpenAI key): `python evals/smoke_web.py`.

## Memory
The agent manages its own memory with tools (`tool_bag/_memory.py`, storage in `memory/store.py`).
Nothing is saved unless the agent saves it.
- **Memories**: Markdown files in `memories/` (git-ignored), kept across sessions. Each is keyed by its
  file path (`user.md`, `projects/agent.md`; `.md` is optional) or by the ID `memory_write` gives it
  (`mem-1a2b3c4d.md`). Tools: `memory_write` (new memory), `memory_update` (replace text, or the whole
  memory with `old_text=""`), `memory_delete`, `memory_search` (ranked word search, or `key=` to read one in full).
- **Core memory**: the key `core` (`memories/core.md`). It is pinned in every system prompt with its size,
  e.g. `412 / 2,000 characters used`, so the agent sees when it is full. Edits over the limit are refused.
  The prompt is rebuilt before every model call, so an edit shows up on the next step.
- **Chat history**: the full chat per `thread_id` stays in RAM until you quit or type `/new`, but the model
  sees only the latest ~30K tokens (`memory/window.py`). Older messages drop out with no summary and the
  prompt says how many. The agent is told to save what it needs before that.

Limits are at the top of `memory/store.py` (`CORE_LIMIT`) and `memory/window.py` (`WINDOW_TOKENS`).
You can read and edit the files in `memories/` yourself. Sub-agents don't get the memory tools.

## Prompt preprocessing and sub-agents
Every question goes through the gate in `prompt_preprocessing.py` before any agent runs:
1. **Rate**: one small model call with the router's own prompt (`PREPROCESSING_PROMPT`) rates it
   `EASY`, `MEDIUM` or `HARD`. You'll see `[router: HARD - reason]` in the chat.
2. **Pick the agent**: EASY and MEDIUM go to the plain agent (`TOOLS`). HARD goes to a main agent
   with `TOOLS + run_subagent` and the extra "Sub-agent rules" (`SUBAGENT_RULES` in `prompts.py`).
   It splits the task and runs one helper agent per part, in parallel.
3. All agents share one chat history (and the same memories), so a conversation continues whichever agent answers.

Helpers (`tool_bag/_subagent.py`) see only their task text and have the basic tools but not
`run_subagent`, so they can't spawn more helpers. If the router call fails, the question goes to the
plain agent as `MEDIUM`. Set `ROUTER_MODEL` in `.env` to rate with a cheaper model than `OPENAI_MODEL`.
Check a rating without running an agent: `python prompt_preprocessing.py "your question"`.

## Evaluation
```bash
python evals/eval.py            # all tasks (live ones need OPENAI_API_KEY)
python evals/eval.py --offline  # only the free, deterministic tasks
```
Checks 6 categories (runnable, tool use, tool error handling, memory, file workflow, routing & delegation) and prints
`task: Success` / `task: Fail` for each task plus a per-category summary.
See [evals/EVAL.md](evals/EVAL.md) for what each category and task tests.

## Errors
Tool errors are handled in 3 layers, and each message says where it came from:
```
Error: ValueError: path escapes the workspace folder [layer=tool | tool=read_file | raised at tool_bag/_workspace.py:13 in _safe_path]
```
- `layer=tool`: the tool expected the error and returned it (`tool_bag/_*.py`). Usually bad input from the model.
- `layer=middleware`: the tool raised something it didn't expect; `error_handler/tool_middleware.py` caught it so the agent keeps going. Likely a bug: go to the `raised at` line.
- `[error] ...` in the chat: an error outside tools (API key, network), caught in `agent.py`'s `main()`.

Full tracebacks are appended to `logs/errors.log`. Message format: `error_handler/error_report.py`.
