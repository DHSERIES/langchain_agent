User request
   │
   ▼
[Always-loaded core tools: 3–5 most used + tool_search]
   │
   ├─ need something else? → tool_search (BM25/regex/embeddings
   │                          over names + descriptions + params)
   │                          → returns top 3–5 tool definitions
   ▼
Model picks one tool + writes arguments
   │
   ▼
Harness checks before running:
  • arguments match the schema?
  • permission / human approval for risky actions?
   │
   ▼
Run tool → result back to model → loop