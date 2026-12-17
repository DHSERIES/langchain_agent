# AI Agent Architecture

## 1. Component Architecture (Overview)

```mermaid
flowchart
    U([User]) --> G[Input Guardrails]
    G --> O[Orchestrator]
    O <--> L[LLM]
    O <--> M[(Memory)]
    O <--> R[(Knowledge / RAG)]
    O <--> T[Tools]
    O --> F[Output Guardrails]
    F --> U
```

### 1a. Agent Core

```mermaid
flowchart
    IN([request]) --> CTX

    subgraph ORCH["Orchestrator"]
        CTX["Build context<br/>system prompt + history + tool schemas"]

        subgraph LOOP["Loop (until final answer or step limit)"]
            AG[Agent] <-->|call / result| TF[Tools]
        end

        CTX --> AG
    end

    AG -->|final answer| OUT([Answer])
```

### 1b. Agent Loop (ReAct)

```mermaid
flowchart
    Q([User task]) --> T[Thought<br/>LLM reasons about next step]
    T --> D{Need a tool?}
    D -->|Yes| A[Action<br/>call a tool]
    A --> OB[Observation<br/>tool result added to history]
    OB --> T
    D -->|No| ANS([Final answer])
```

### 1c. Memory

```mermaid
flowchart
    L{LLM} <--> H[("Chat history<br/>RAM, latest ~30K tokens in view")]
    H -.->|older| X["Drops out of view<br/>no summary"]
    L <-->|"memory_write / update / delete / search"| N[("Memories<br/>memories/*.md, by key")]
    N -->|"core.md, size / limit"| CORE["Core memory<br/>pinned in every prompt"]
    CORE --> L
```

### 1d. Tools

```mermaid
flowchart
    O[Orchestrator] --> E[Tool Executor<br/>+ error middleware]
    E --> B[Basic: calculator, datetime]
    E --> F[Files: workspace/]
    E --> M[Memory: memory_write, memory_update,<br/>memory_delete, memory_search]
    E --> W[Web: search, extract]
    E -.->|HARD tasks| S[Sub-agents]
```
