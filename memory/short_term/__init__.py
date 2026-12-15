"""Short-term memory: what the model sees of the current conversation (one thread_id).

The full history lives in the checkpointer (InMemorySaver): RAM only, gone when the program exits.
Two middlewares keep what the MODEL sees small, cheapest first:

1. Tool-result clearing (ContextEditingMiddleware + ClearToolUsesEdit)
   Once the history passes CLEAR_TRIGGER tokens, every tool result except the last
   KEEP_TOOL_RESULTS is replaced with PLACEHOLDER. The tool call itself (its name and args, e.g. the
   file name) stays, so the model can call the tool again if it needs the data: nothing is lost
   for good. Only the copy sent to the model is edited; the stored history keeps the full results.
   `memory_search` and `update_plan` results are never cleared, so the agent doesn't lose notes it
   just read or its plan.

2. Summarization (SummarizationMiddleware), the last resort
   If the history is STILL over SUMMARY_TRIGGER tokens after clearing, older messages are replaced
   by one summary and the last KEEP_MESSAGES stay. Summaries lose details, so the trigger is high.
   It counts tokens with visible_tokens(), i.e. AFTER clearing: raw tool output the model never
   sees doesn't trigger it.

Tune the numbers below against your own agent.
"""

from langchain.agents.middleware import (
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    SummarizationMiddleware,
)
from langchain_core.messages.utils import count_tokens_approximately

CLEAR_TRIGGER = 30_000     # tokens of history before old tool results are cleared
KEEP_TOOL_RESULTS = 4      # most recent tool results always kept in full
NEVER_CLEAR = ("memory_search", "update_plan")  # tools whose results are never cleared
PLACEHOLDER = "[result cleared to save space: call the tool again if you need it]"

SUMMARY_TRIGGER = 120_000  # tokens (after clearing) before older messages are summarized
KEEP_MESSAGES = 20         # most recent messages kept word for word after a summary

# clear_at_least is left at 0 on purpose: the edit is redone on every request from the full
# history, so a minimum would only ever clear that much, not everything older than the last KEEP.
CLEAR_TOOL_RESULTS = ClearToolUsesEdit(
    trigger=CLEAR_TRIGGER,
    keep=KEEP_TOOL_RESULTS,
    exclude_tools=NEVER_CLEAR,
    placeholder=PLACEHOLDER,
)


def visible_tokens(messages) -> int:
    """Approximate tokens of the history as the model sees it, i.e. after tool-result clearing."""
    edited = list(messages)  # apply() replaces list items; the stored messages are not changed
    CLEAR_TOOL_RESULTS.apply(edited, count_tokens=count_tokens_approximately)
    return count_tokens_approximately(edited)


def short_term_middleware(summary_model):
    """The short-term memory middlewares for create_agent. `summary_model` writes the summaries."""
    return [
        ContextEditingMiddleware(edits=[CLEAR_TOOL_RESULTS]),
        SummarizationMiddleware(
            model=summary_model,
            trigger=("tokens", SUMMARY_TRIGGER),
            keep=("messages", KEEP_MESSAGES),
            token_counter=visible_tokens,
        ),
    ]
