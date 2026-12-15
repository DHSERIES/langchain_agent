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
    IN([request]) --> RT

    subgraph ORCH["Orchestrator"]
        RT[Router] --> CTX["Build context<br/>system prompt + history + task level + tools + today's date"]

        subgraph LOOP["Loop (until final answer or step limit)"]
            AG[Agent] <-->|call / result| TF[Tools]
        end

        CTX --> AG
    end

    AG -->|final answer| OUT([Answer])
```

### 1b. Agent Loop (easy/normal)

```mermaid
flowchart
    Q([User task]) --> T[Thought<br/>LLM reasons about next step]
    T --> D{Need a tool?}
    D -->|Yes| A[Action<br/>call tools]
    A --> OB[Observation<br/>tool result or Error added to history]
    OB --> T
    D -->|No| ANS([Final answer])
```

### 1b. Agent Loop (hard)

```mermaid
flowchart
    Q([User task]) --> SP[Main agent<br/>splits the task into parts]
    SP -->|run_subagent, in parallel| S1[Sub-agent 1] & S2[Sub-agent 2] & S3[Sub-agent N]
    S1 & S2 & S3 -->|result or Error| C[Main agent<br/>combines the results]
    C --> ANS([Final answer])
```

Each sub-agent runs the easy/normal loop above with a fresh history (it only sees its task) and only
the calculator and file tools.

### 1c. Tools

```mermaid
flowchart
    O[Orchestrator] --> E[Tool Executor<br/>+ error middleware]
    E --> B[Basic: calculator, update_plan]
    E --> F["Files: list_files, read_file, write_file,<br/>edit_file, delete_file (asks y/N)"]
    E --> M[Memory: memory_save / memory_search]
    E --> U[User: ask_user]
    E --> W[Web: search, extract]
    E -.->|HARD tasks| S["Sub-agents<br/>calculator + files, no delete_file"]
```

- `update_plan`: the whole plan with a status per step; never cleared from the context.
- `memory_save` overwrites a whole note (empty content deletes it); `memory_search` ranks notes by keywords (BM25).
- `ask_user` and `delete_file` wait for you at the terminal; with nobody there they answer "no user available".


### 1d. Memory

```mermaid
flowchart
    L{LLM} <--> S[("Short-term<br/>chat history, RAM")]
    S -.->|too long| C["Clear old tool results,<br/>then summarize"]
    L <-->|memory tool| N[("Long-term<br/>memories/*.md")]
```

### 1e. Guardrails

`guardrail.py`, run by `Router.answer()` around every question. Plain rules: no model call.

```mermaid
flowchart
    U([User message]) --> IG{Input guardrail}
    IG -->|"empty, too long,<br/>prompt injection"| BL([Blocked: reason shown,<br/>no model called])
    IG -->|"ok (secrets redacted)"| O[Router + agent]
    O --> OG{Output guardrail}
    OG -->|"empty → fallback text<br/>prompt leak → refusal<br/>secrets → [REDACTED]<br/>too long → cut"| A([Answer to user])
```

| Guardrail | Checks | Action |
|---|---|---|
| Input | empty / over 20,000 chars | block |
| Input | prompt injection ("ignore previous instructions", "reveal your system prompt", ...) | block |
| Input | secrets (API keys, private keys, `password: ...`) | redact, then continue |
| Output | empty answer | replace with a fallback message |
| Output | 2+ rule lines of the system prompt word for word | replace with a refusal |
| Output | secrets, including this program's own keys from the environment | redact |
| Output | over 20,000 chars | cut |

Not covered: text that tools bring in (web pages, files); that would go in `tool_middleware/`.
