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
