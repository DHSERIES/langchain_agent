# Agent architecture

## 1. Request flow: user call → router → agent loop → result

```mermaid
flowchart LR
    U([User call<br/>agent.py]) --> R{Router<br/>router.py<br/>classify}
    R -- "EASY / MEDIUM<br/>(or fallback)" --> P
    R -- HARD --> H

    subgraph P[Plain agent loop]
        direction TB
        PM[Model] -->|tool call| PT[Tools: TOOLS]
        PT -->|tool result| PM
    end

    subgraph H[Main agent loop]
        direction TB
        HM[Model] -->|tool call| HT[Tools: TOOLS + run_subagent]
        HT -->|tool result| HM
    end

    P --> RES([Result])
    H --> RES
    CP[(Shared checkpointer<br/>InMemorySaver)] -.- P
    CP -.- H
```

## 2. Agent components: tools, memory, sub-agents

```mermaid
flowchart TB
    A((Agent<br/>create_agent))

    A --> T[Tools<br/>tool_bag/]
    T --> T1[calculator]
    T --> T2[current_datetime]
    T --> T3[list_files]
    T --> T4[read_file]
    T --> T5[write_file]
    T -.- MW[Error middleware<br/>tool_middleware/]

    A --> M[Memory<br/>memory/]
    M --> MS[Short-term<br/>checkpointer + clear tool results<br/>+ summarization]
    M --> ML[Long-term<br/>memory tool: saved notes]

    A --> S[Sub-agents<br/>run_subagent, HARD only]
    S --> S1[Helper agent 1]
    S --> S2[Helper agent 2]
    S --> SN[Helper agent N]
    S1 & S2 & SN -.->|basic tools only,<br/>no memory, no run_subagent| T
```
