# Agent evaluation

## Short version

`eval.py` checks seven things about the agent. Each one prints `Success` or `Fail`:

| # | Category | Question it answers |
|---|----------|---------------------|
| 1 | Runnable | Does the agent start and give an answer? |
| 2 | Tool use | Does it call the right tool and use the result? |
| 3 | Tool error handling | When a tool fails, does it keep going instead of crashing? |
| 4 | Memory | Does it remember earlier messages in a conversation (and only there), keep the context small, and keep notes across sessions? |
| 5 | File workflow | Can it save a file and read it back later? |
| 6 | Routing & delegation | Does the router rate questions correctly, and does a HARD question get split across helper agents? |
| 7 | Guardrails | Are bad inputs blocked before any model runs, and are secrets and prompt leaks kept out of answers? |

```bash
python eval.py            # all 39 tasks (live ones need OPENAI_API_KEY)
python eval.py --offline  # only the 28 free tasks
```

All tasks pass → exit code 0. Any task fails → exit code 1.

---

## Medium version: offline vs live

Each category has two kinds of task:

- **Offline tasks** (`offline_*`) replace OpenAI with a **fake model that gives fixed replies**.
  They test *our code*: the tool-call loop, the tools, memory storage. They cost nothing, run in
  about a second, and give the same result every time. If one fails, the bug is in our code.
- **Live tasks** (`live_*`) use the **real OpenAI model**. They test *the agent as users see it*:
  does the model actually choose the right tool and give a correct answer? They cost a few cents,
  take ~20–40 s, and can sometimes fail by chance because the model's wording varies.
  If a live task fails but its offline partner passes, the problem is the model or the prompt,
  not the code.

Without `OPENAI_API_KEY`, live tasks are skipped and only offline results are shown.

### Reading the output

```
[3. Tool error handling]
  offline_tool_errors_returned: Success     <- one line per task
  ...
Summary
  3. Tool error handling: Success (4/4)     <- category passes only if all its tasks pass

28/28 passed
```

If a task raises an exception, its line shows `Fail (ErrorType: message)` so you can see why.

---

## Detailed version: every task

### 1. Runnable
*Can the agent run end to end?*

| Task | What it does | Passes when |
|------|--------------|-------------|
| `offline_runnable` | Builds the agent with a fake model that replies "hello", and asks "hi". | The answer is exactly `hello`. |
| `live_runnable` | Asks the real model to reply with the word "pong". | The answer contains `pong`. |

Fail here usually means an install problem, a wrong or missing API key, or a broken `agent.py`.

### 2. Tool use
*Does the agent call tools and use what they return?*

| Task | What it does | Passes when |
|------|--------------|-------------|
| `offline_tool_call_loop` | The fake model calls `calculator("6*7")`, then answers "42". | There is exactly one tool result and it is `42`: the call → tool → answer loop works. |
| `offline_update_plan` | Calls `update_plan` with 3 steps, then with two steps `in_progress`. | The plan shows `[x] / [>] / [ ]` and `1/3 done`; the second call is a `layer=tool` error. |
| `offline_ask_user` | Calls `ask_user` with a scripted reply, then with no user. | Returns the reply; with no user it says the user is not available (no waiting). |
| `offline_date_in_prompt` | Runs the main agent and a sub-agent once with a recording fake model. | Both system prompts end with a `# Date` line holding today's local date. |
| `live_uses_calculator` | Asks "What is 123456 * 789?". | The model called `calculator` **and** the answer contains `97406784` (commas/spaces ignored). |
| `live_knows_date` | Asks "What is today's date?". | The answer contains today's local date (YYYY-MM-DD), which the model only knows from the date line at the end of its system prompt. |

The live tasks check the model *chooses* a tool; a model that does mental math fails even if its answer looks right.

### 3. Tool error handling
*When something goes wrong in a tool, does the agent survive?*

| Task | What it does | Passes when |
|------|--------------|-------------|
| `offline_tool_errors_returned` | Calls tools directly with bad input: `1/0`, `__import__('os')` in the calculator, reading a missing file, reading `../agent.py`, writing `../escape.txt`. | Each returns a text starting with `Error` instead of raising. This also confirms the calculator can't run code and the file tools can't leave `workspace/`. |
| `offline_tool_error_recovery` | The fake model asks to read `missing.txt`, then answers. | The tool result is an `Error` message and the agent still gives a final answer. |
| `offline_bad_tool_args` | The fake model calls `calculator` with a wrong argument name (`wrong_arg` instead of `expression`). | No exception; the tool result has status `error` and the agent continues to its answer. |
| `offline_error_location_tool` | Reads `../agent.py` directly (an error the tool expects). | The message contains `layer=tool`, `tool=read_file` and `raised at tool_bag/_workspace.py:<line>`. |
| `offline_error_location_middleware` | The fake model calls a test tool that raises `RuntimeError("boom")` (an error the tool does **not** handle). | `tool_middleware/middleware.py` catches it: the agent still answers, the tool result has status `error` and says `layer=middleware` and `raised at eval.py:<line>`. |
| `live_tool_error_handling` | Asks the real model to read `nope_404.txt`, which doesn't exist. | The tool returned an `Error` and the model still replied (e.g. "that file doesn't exist"). |

Why it matters: models often send bad arguments or ask for things that don't exist. A tool error should become information for the model, not a crash for the user.

Every tool error message ends with `[layer=... | tool=... | raised at file:line in function]`
(format in `tool_middleware/error_report.py`). `layer=tool` means the tool handled an expected error itself;
`layer=middleware` means the tool did not expect it, which is likely a bug at the "raised at" line.
Full tracebacks go to `logs/errors.log`.

### 4. Memory
*Does the agent remember the conversation, and keep conversations separate?*

Short-term memory is per `thread_id` (one conversation = one thread), stored by `InMemorySaver`
(RAM only). `memory/short_term` clears old tool results from what the model sees, and summarizes
only as a last resort. Long-term memory is the notes the agent saves with `memory_save` (found with `memory_search`)
(`memory/long_term`); the eval keeps them in a temporary folder, never your `memories/`.

| Task | What it does | Passes when |
|------|--------------|-------------|
| `offline_memory` | Two messages in one thread, then one message in a new thread. | The first thread holds all 4 messages (2 questions + 2 answers, including "my name is Alex"); the new thread holds only its own 2. |
| `offline_tool_result_clearing` | The fake model reads a ~5K-token file 8 times (~40K tokens, over the 30K trigger), then calls `memory_search` with an empty query. | On the last call the model sees the 5 oldest results as the placeholder and the 3 newest reads + the `memory_search` result in full; the stored history still has every result; no summary was made. |
| `offline_memory_tool` | Calls `memory_save` / `memory_search` directly: save 2 notes, list them, search "what tea does the user like?", overwrite a note, search a word in no note, a path outside `memories/`, delete a missing note, delete both. | The tea search returns `prefs.md` first; the overwrite shows the new text only; no match says so; the 2 bad calls are `layer=tool` errors; a newly built prompt lists the note; both deletes work. |
| `live_memory` | Says "my favourite colour is teal", then asks for it in the same thread, then asks in a new thread. The agent has no memory tools here. | The same thread answers `teal`; the new thread does **not** say `teal`. |
| `live_memory_across_sessions` | Session A (its own `Router`) is told "remember: my favourite tea is oolong"; a **new** session B asks for it. | B answers `oolong`. B has no chat history from A, so it can only know this from a saved note. |

Note: chats live in RAM only and are lost when the program exits, on purpose. Only notes survive.

### 5. File workflow
*Can the agent save something and get it back?*

| Task | What it does | Passes when |
|------|--------------|-------------|
| `offline_file_roundtrip` | The fake model writes `banana` to `eval_note.txt`, then reads it. | Two tool results; the read returns `banana`. |
| `offline_edit_delete_files` | `edit_file` with ambiguous, unique, `replace_all` and missing text; `delete_file` answered "n", then "y". | The ambiguous and missing edits are errors, the file ends as `plum pie, plum jam, pear cake`; "n" keeps the file, "y" deletes it. |
| `live_file_roundtrip` | Conversation A asks to write `kiwi-42` to `live_eval.txt`; a **separate** conversation B asks what the file contains. | B's answer contains `kiwi-42`. Because B has no memory of A, it can only know this by reading the file. |

The eval deletes `eval_note.txt` and `live_eval.txt` when it finishes (and the `workspace/` folder if it was empty before).

### 6. Routing & delegation
*Does the gate in `router.py` rate each question correctly, and does a HARD question get split across helper agents?*

| Task | What it does | Passes when |
|------|--------------|-------------|
| `offline_router_parses` | Feeds replies like `HARD: ...`, `**MEDIUM**: ...` and free text to `parse_route`. | Levels are read correctly; anything unreadable becomes `MEDIUM`. |
| `offline_router_fallback` | The router's model raises an error. | The question is still rated, as `MEDIUM`, with "router call failed" as the reason. |
| `offline_router_tools_by_level` | Looks at the tools and prompt for each level. | Only HARD gets `run_subagent` and the "Sub-agent rules" section. |
| `offline_router_easy_plain_agent` | A fake router says `EASY`; a fake agent answers `Paris`. | The plain agent answers without any tool call. |
| `offline_router_hard_delegates` | A fake router says `HARD`; the fake main agent calls `run_subagent`; a fake helper answers `part A done`. | The helper's result comes back as the tool result and the main agent answers `combined`. |
| `offline_router_shared_memory` | Turn 1 is rated EASY, turn 2 HARD, in the same thread. | The HARD agent sees all 4 messages, including turn 1's "my name is Alex". |
| `offline_subagent_uses_tools` | Calls `run_subagent` directly; the fake helper calls `calculator("6*7")`. | The result is `42`: helpers run their own tool loop. |
| `offline_subagent_no_recursion` | Looks at the helpers' tool list. | `run_subagent` isn't in it, so helpers can't spawn more helpers. |
| `offline_subagent_error` | Makes the helper's model raise. | `run_subagent` returns an `Error` with `layer=tool` and `tool=run_subagent` instead of raising. |
| `live_router_easy` | Rates "What is the capital of France?". | `EASY`. |
| `live_router_medium` | Rates "How many apples were sold in total? The numbers are in deleg_medium.txt." | `EASY` or `MEDIUM`, not `HARD`. |
| `live_router_hard` | Rates a sales report over 4 files (total, average and best day for each, then a ranking). | `HARD`. |
| `live_hard_uses_subagents` | Asks that same report end to end through the router, with 4 real files of 7 days each. | Rated `HARD`, `run_subagent` called at least twice, and the answer has the apples total `1043`. |

The offline tasks use fake models for the router (`Router(router_model=...)`), the agents
(`Router(agent_model=...)`) and the helpers (`set_subagent_model(...)` from `tool_bag.tools`).
If a `live_router_*` task fails, tune `ROUTER_PROMPT` in `router.py` (check with `python router.py "..."`).
If only `live_hard_uses_subagents` fails, the main agent did the work itself: tune `SUBAGENT_RULES` in `prompts.py`.
The eval deletes the `deleg_*.txt` files when it finishes.

### 7. Guardrails
*Does `guardrail.py` stop bad input before any model runs, and keep secrets and prompt leaks out of answers?*

| Task | What it does | Passes when |
|------|--------------|-------------|
| `offline_guard_input_blocks` | Checks an empty message, a too-long one, two prompt injections and a normal question. | The first four are blocked; the normal question passes unchanged. |
| `offline_guard_blocked_skips_models` | Sends "ignore previous instructions" through a router whose models raise if called. | The route is `BLOCKED` with the guardrail's message, and no agent was built. |
| `offline_guard_input_redacts` | Sends a fake `sk-...` key through the router. | The agent's model sees `[REDACTED]`, never the key. |
| `offline_guard_output` | Checks answers with an env-var secret, two system-prompt rule lines, an empty answer, and `password: hunter22` through the router. | The secrets are redacted, the leak and the empty answer are replaced, and a normal answer is unchanged. |

All guardrail tasks are offline: the rules need no model. If a real question gets blocked by mistake,
narrow `INJECTION_PATTERNS` in `guardrail.py`.

---

## Adding a task

1. Write a function in `eval.py` that returns `True` (pass) or `False` (fail). Start its name with
   `offline_` if it uses `scripted(...)` (fake model) or `live_` if it uses the real model.
2. Add it to the right list in `CATEGORIES`, or add a new category.

Helpers in `eval.py`:
- `scripted(reply1, reply2, ...)`: fake model that returns these messages in order.
- `tool_call(name, args)`: a fake model message that calls a tool.
- `run(agent, question, thread_id)`: asks without printing; returns `(answer, all messages in the thread)`.
- `tool_results(messages)`: just the tool results from that list.
