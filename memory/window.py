"""History window: the model sees only the latest WINDOW_TOKENS of the conversation.

The full chat stays in the checkpointer (InMemorySaver, RAM only) for the whole session. On each
model call, older messages are left out of what the model sees, with NO summary: the agent was told
(prompts.py) to save anything it needs with the memory_* tools before it drops out of view.

- The window starts at a user message, so a tool result is never shown without its call.
- The current turn (from the latest user message on) is always shown in full, even if it is
  bigger than the window.
- When messages are left out, a line saying how many is added to the system prompt.
"""

from langchain.agents.middleware import wrap_model_call
from langchain_core.messages import HumanMessage, SystemMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately

WINDOW_TOKENS = 30_000  # tokens of chat history the model sees (system prompt not counted)


def visible(messages) -> list:
    """The part of `messages` the model sees: a suffix that starts at a user message."""
    messages = list(messages)
    kept = trim_messages(
        messages,
        max_tokens=WINDOW_TOKENS,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
    )
    last_user = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    if len(kept) < len(messages) - last_user:  # the current turn alone is over the window
        kept = messages[last_user:]
    return kept


def hidden_note(count: int) -> str:
    return (
        f"\n\n[History: {count} older message(s) of this conversation are out of view and not saved "
        "anywhere. If you need something from them, check your memory with memory_search or ask the user.]"
    )


@wrap_model_call
def history_window(request, handler):
    """Middleware for create_agent: show the model only the latest part of the chat."""
    shown = visible(request.messages)
    dropped = len(request.messages) - len(shown)
    if not dropped:
        return handler(request)
    system = request.system_message.text if request.system_message else ""
    return handler(request.override(
        messages=shown,
        system_message=SystemMessage(content=system + hidden_note(dropped)),
    ))
