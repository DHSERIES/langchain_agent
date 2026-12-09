# LangChain agent (OpenAI)

A tool-calling agent built with LangChain's `create_agent` and `ChatOpenAI`. It remembers the conversation within a session.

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
Defined in the `tool_bag/` package: `calculator`, `current_datetime`, `list_files`, `read_file`, `write_file`.
Each tool lives in its own private module (`tool_bag/_calculator.py`, ...) with its helpers; always
import through the single route `tool_bag/tools.py`: `from tool_bag.tools import TOOLS, calculator`.
The file tools only touch the `workspace/` folder. To add a tool, create `tool_bag/_my_tool.py` with an
`@tool` function and a docstring (the model reads it), then import it in `tool_bag/tools.py` and
add it to `TOOLS` and `__all__`.

## Evaluation
```bash
python eval.py            # all tasks (live ones need OPENAI_API_KEY)
python eval.py --offline  # only the free, deterministic tasks
```
Checks 5 categories (runnable, tool use, tool error handling, memory, file workflow) and prints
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
