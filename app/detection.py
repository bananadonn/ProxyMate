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
    #Claude Recommendation: once train.py has produced a model, add the ML check here so
    # policy.decide() can act on it, e.g.
    #     flags = [name for name, pattern in RULES.items() if pattern.search(text)]
    #     risk = ml_detection.score(text)
    #     if risk is not None and risk >= config.ML_THRESHOLD:
    #         flags.append("ml_injection")
    #     return flags
    # Then add "ml_injection": "flag" to policy.json. Start with "flag" rather than "block"
    # until you've seen its false-positive rate on real traffic.
    return [name for name, pattern in RULES.items() if pattern.search(text)]
