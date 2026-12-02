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
Defined in `tools.py`: `calculator`, `current_datetime`, `list_files`, `read_file`, `write_file`.
The file tools only touch the `workspace/` folder. To add a tool, write a function with `@tool`
and a docstring (the model reads it), then add it to `TOOLS`.

## Evaluation
```bash
python eval.py            # all tasks (live ones need OPENAI_API_KEY)
python eval.py --offline  # only the free, deterministic tasks
```
Checks 5 categories (runnable, tool use, tool error handling, memory, file workflow) and prints
`task: Success` / `task: Fail` for each task plus a per-category summary.
See [EVAL.md](EVAL.md) for what each category and task tests.
