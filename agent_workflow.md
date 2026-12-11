# Agent workflow

```mermaid
flowchart TD
    main["main()<br/>agent.py"] --> chat{"one-shot or chat loop"}
    chat -- "question" --> gate["Router.answer()<br/>router.py"]
    gate --> classify["classify()<br/>ROUTER_PROMPT"]
    classify -- "EASY / MEDIUM" --> plain["Plain agent<br/>TOOLS"]
    classify -- "HARD" --> lead["Main agent<br/>TOOLS + run_subagent"]
    lead -- "run_subagent(task) × N, in parallel" --> sub["Helper agents<br/>tool_bag/_subagent.py"]
    sub -- "results" --> lead
    plain --> ans["answer()"]
    lead --> ans
    ans -- "print answer" --> chat

    prompt["System prompt<br/>prompts.py<br/>(+ Sub-agent rules for HARD)"] -.-> plain
    prompt -.-> lead
    memory[("Short-term memory<br/>one InMemorySaver (RAM)<br/>+ clearing / summary")] -.-> plain
    memory -.-> lead
    notes[("Long-term notes<br/>memories/*.md")] <-. "memory tool" .-> plain
    notes <-. "memory tool" .-> lead
```

| Step | What happens |
|------|--------------|
| `main()` | Creates a `Router`, then answers one question (`python agent.py "..."`) or runs the chat loop. |
| `Router.classify()` | The gate. One small model call with the router's own prompt (`ROUTER_PROMPT` in `router.py`) rates the question `EASY`, `MEDIUM` or `HARD`. It never answers. If the call fails or the reply can't be read, it falls back to `MEDIUM`. |
| `Router.agent_for()` | Builds the agent for that level once, then reuses it. EASY/MEDIUM: the plain agent with `TOOLS`. HARD: a main agent with `TOOLS + run_subagent` and the "Sub-agent rules" (`SUBAGENT_RULES` in `prompts.py`) in its prompt. |
| Main agent → helpers | For HARD tasks, the main agent splits the task and calls `run_subagent` once per part. Each helper is a fresh agent that sees only its task text and has the basic tools but not `run_subagent`. |
| `answer()` | Runs the chosen agent and prints each tool call and result as it happens. |
| Short-term memory | All agents share one `InMemorySaver` (RAM only), so the history per `thread_id` is the same whichever agent answers a turn. Before each model call, `memory/short_term` clears old tool results past 30K tokens; past 120K (after clearing), older messages are summarized. |
| Long-term memory | The `memory` tool reads and writes notes in `memories/`. The list of notes goes into the system prompt when an agent is built (once per session). Sub-agents don't get it. |
| Middleware | If a tool crashes, it turns the crash into an `Error [layer=middleware ...]` message so the agent keeps going. |
