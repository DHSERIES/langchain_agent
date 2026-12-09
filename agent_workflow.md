# Agent workflow

```mermaid
flowchart TD
    main["main()<br/>agent.py"] --> build["build_agent()"]
    build --> chat{"one-shot or chat loop"}
    chat -- "question" --> ask["ask()"]
    ask --> model["Model<br/>ChatOpenAI"]
    model -- "tool call" --> mw["Middleware<br/>tool_middleware/"]
    mw --> tools["Tools<br/>tool_bag/tools.py"]
    tools -- "result or Error" --> model
    model -- "final answer" --> ask
    ask -- "print answer" --> chat

    prompt["System prompt<br/>prompts.py"] -.-> build
    memory[("Memory<br/>InMemorySaver")] -.-> build
```

| Step | What happens |
|------|--------------|
| `main()` | Builds the agent, then answers one question (`python agent.py "..."`) or runs the chat loop. |
| `build_agent()` | Combines the model, system prompt, tools, middleware and memory into one agent. |
| `ask()` | Sends the question and prints each tool call and result as it happens. |
| Model ↔ Tools | The model calls tools until it has enough to answer. Memory keeps the history per `thread_id`. |
| Middleware | If a tool crashes, it turns the crash into an `Error [layer=middleware ...]` message so the agent keeps going. |
