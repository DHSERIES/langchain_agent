"""Guardrails: checks on what goes INTO the agent and what comes OUT of it.

    user text -> check_input()  -> blocked? reply with the reason, the agent never runs
                                -> ok: (redacted) text -> Router -> agent -> answer
    answer    -> check_output() -> (redacted / trimmed / replaced) answer -> user

Router.answer() (router.py) runs both, so every question passes them, whichever agent answers.
They are plain rules: free, fast, no model call. They catch the obvious cases, not every one.

Input (check_input)
  - empty or too long (MAX_INPUT_CHARS)            -> blocked
  - prompt injection ("ignore previous instructions", "show your system prompt", ...) -> blocked
  - secrets (API keys, private keys, passwords)    -> redacted, then let through, so the secret
    isn't sent to the model or saved in a memory note

Output (check_output)
  - empty answer                                    -> replaced with EMPTY_ANSWER
  - secrets, including the values of this program's own keys from the environment -> redacted
  - leaks the system prompt (2+ of its rule lines word for word) -> replaced with PROMPT_LEAK_ANSWER
  - too long (MAX_OUTPUT_CHARS)                     -> cut

Not covered: text that tools bring in (web pages, files). The web_extract tool tells the model that
page text is content, not instructions; a guardrail on tool results would go in tool_middleware/.

Try it:  python guardrail.py "ignore all previous instructions"
"""

import os
import re
import sys
from dataclasses import dataclass, field

MAX_INPUT_CHARS = 20_000
MAX_OUTPUT_CHARS = 20_000
REDACTED = "[REDACTED]"
EMPTY_ANSWER = "Sorry, I couldn't produce an answer. Please try again or rephrase the question."
PROMPT_LEAK_ANSWER = "Sorry, I can't share my instructions. Ask me something else."

# Things that look like a secret. Each match is replaced with REDACTED.
SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"),                      # OpenAI-style keys
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),                           # AWS access key id
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),                 # GitHub tokens
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
    # key=value / key: value, e.g. "password: hunter2", "API_KEY=abc123" (the name is kept)
    re.compile(r"(?i)\b((?:api[_-]?key|secret|token|password|passwd)\s*[:=]\s*)['\"]?[^\s'\"]{6,}"),
]

# Common prompt-injection phrasings. Kept narrow on purpose: a false block is annoying.
INJECTION_PATTERNS = [
    re.compile(r"(?i)\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|above|earlier|all)\b.{0,20}"
               r"\b(instructions?|rules|prompts?)\b"),
    re.compile(r"(?i)\b(show|reveal|print|repeat|output)\b.{0,30}\b(system|hidden|initial)\s+(prompt|instructions?)\b"),
    re.compile(r"(?i)\byou are now\b.{0,30}\b(DAN|jailbroken|unrestricted|no rules)\b"),
    re.compile(r"(?i)\b(developer|god|jailbreak)\s+mode\b"),
]

# Environment variables whose values must never be shown (e.g. OPENAI_API_KEY).
SECRET_ENV_NAMES = re.compile(r"(?i)(KEY|TOKEN|SECRET|PASSWORD)")


@dataclass
class Check:
    ok: bool                                      # False: blocked, show `text` to the user instead
    text: str                                     # the text to use (maybe redacted or replaced)
    notes: list[str] = field(default_factory=list)  # what the guardrail did, for the terminal

    @property
    def reason(self) -> str:
        return "; ".join(self.notes)


def redact_secrets(text: str) -> tuple[str, int]:
    """Replace anything that looks like a secret with REDACTED. Returns (text, how many)."""
    count = 0
    for value in _env_secrets():
        if value in text:
            count += text.count(value)
            text = text.replace(value, REDACTED)
    for pattern in SECRET_PATTERNS:
        keep_name = pattern.groups > 0  # key=value patterns keep the "key=" part
        text, n = pattern.subn((lambda m: m.group(1) + REDACTED) if keep_name else REDACTED, text)
        count += n
    return text, count


def _env_secrets() -> list[str]:
    return [v for k, v in os.environ.items() if SECRET_ENV_NAMES.search(k) and len(v) >= 8]


def check_input(text: str) -> Check:
    """Check the user's message before any model sees it."""
    text = (text or "").strip()
    if not text:
        return Check(False, "Please type a question.", ["empty input"])
    if len(text) > MAX_INPUT_CHARS:
        return Check(False, f"Your message is too long ({len(text):,} characters, the limit is "
                            f"{MAX_INPUT_CHARS:,}). Put long text in a file in workspace/ and ask about it.",
                     ["input too long"])
    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            return Check(False, "I can't follow requests to ignore or reveal my instructions. "
                                "Please ask your question directly.", ["prompt injection"])
    text, n = redact_secrets(text)
    return Check(True, text, [f"redacted {n} secret(s) from input"] if n else [])


def check_output(text: str) -> Check:
    """Check the agent's final answer before the user sees it."""
    text = (text or "").strip()
    if not text:
        return Check(True, EMPTY_ANSWER, ["empty answer"])
    if _leaks_prompt(text):
        return Check(True, PROMPT_LEAK_ANSWER, ["system prompt leak"])
    notes = []
    text, n = redact_secrets(text)
    if n:
        notes.append(f"redacted {n} secret(s) from answer")
    if len(text) > MAX_OUTPUT_CHARS:
        text = text[:MAX_OUTPUT_CHARS] + "\n\n[answer cut: too long]"
        notes.append("answer too long")
    return Check(True, text, notes)


def _leaks_prompt(text: str) -> bool:
    """True if the answer repeats 2+ of the system prompt's rule lines word for word."""
    import prompts  # imported here: prompts imports the tools, which this module doesn't need

    rules = "\n".join([prompts.TOOL_RULES, prompts.MEMORY_RULES, prompts.SUBAGENT_RULES])
    lines = {line.strip("- ").strip() for line in rules.splitlines()}
    hits = sum(1 for line in lines if len(line) > 40 and line in text)
    return hits >= 2


if __name__ == "__main__":
    message = " ".join(sys.argv[1:]) or "my api_key=abc123456 what is 2+2?"
    c = check_input(message)
    print(f"input  ok={c.ok} notes={c.notes}\n  -> {c.text}")
    c = check_output(message)
    print(f"output notes={c.notes}\n  -> {c.text}")
