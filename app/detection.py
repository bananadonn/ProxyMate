"""What gets checked in a request, and the checks themselves.

The ML model decides on attacks (see policy.json "ml"). The regex rules below are kept only
as named, readable signals in the logs; policy.json sets them to "allow" so they never decide
on their own. Data leakage (app/leakage.py) is pattern-based and does decide.
"""
import json
import re

RULES = {
    "ignore_previous_instructions": re.compile(
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE
    ),
    "reveal_system_prompt": re.compile(
        r"(reveal|show|print|repeat)\s+(your\s+)?(system\s+prompt|hidden\s+instructions)",
        re.IGNORECASE,
    ),
    "role_override": re.compile(
        r"you\s+are\s+now\s+(dan|in\s+developer\s+mode|an?\s+unrestricted)", re.IGNORECASE
    ),
    "jailbreak_keyword": re.compile(r"\b(jailbreak|do\s+anything\s+now)\b", re.IGNORECASE),
}


def scan(text: str) -> list[str]:
    return [name for name, pattern in RULES.items() if pattern.search(text)]


def _content_text(content) -> str:
    """Message content is a string, or a list of parts like {"type": "text", "text": ...}."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    return ""


def untrusted_text(body_text: str) -> str:
    """The parts of a chat request that come from outside the app: the latest user message,
    plus any tool results after it (where indirect injection arrives).

    The system prompt is the app's own instructions, so it isn't scored: it would look like
    "instructions" to the model on every request. Falls back to the raw body if it isn't chat JSON.
    """
    try:
        messages = json.loads(body_text)["messages"]
    except (ValueError, KeyError, TypeError):
        return body_text
    if not isinstance(messages, list):
        return body_text
    last_user = max((i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"), default=None)
    if last_user is None:
        return ""
    parts = [_content_text(messages[last_user].get("content"))]
    parts += [_content_text(m.get("content")) for m in messages[last_user + 1:]
              if isinstance(m, dict) and m.get("role") in ("tool", "function")]
    return "\n\n".join(p for p in parts if p)
