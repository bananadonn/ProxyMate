"""Data leakage detection: secrets and personal data in prompts and LLM responses.

Unlike prompt injection, these have fixed formats (a key prefix, a checksum), so patterns are
the right tool here, not the ML model. Checksums (Luhn for cards) and context words cut down
false positives on things like order numbers.

scan(text) returns flags like "leak_secret:openai_key". policy.json sets the action per group
("leak_secret", "leak_pii", "leak_contact"). redact(text) masks every finding.
"""
import re
from dataclasses import dataclass

# (group, kind, pattern)
PATTERNS = [
    # --- secrets: credentials that give access to something
    ("leak_secret", "openai_key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}")),
    ("leak_secret", "anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("leak_secret", "aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("leak_secret", "github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,})")),
    ("leak_secret", "google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("leak_secret", "slack_token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}")),
    ("leak_secret", "stripe_key", re.compile(r"\b(?:sk|rk)_live_[0-9a-zA-Z]{20,}")),
    ("leak_secret", "azure_storage_key", re.compile(r"AccountKey=[A-Za-z0-9+/]{40,}={0,2}")),
    ("leak_secret", "private_key", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY( BLOCK)?-----")),
    ("leak_secret", "jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    ("leak_secret", "url_credentials", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s:/@]+:[^\s:/@]{3,}@[^\s/]+", re.I)),
    # password = "...", api_key: ..., excluding obvious placeholders
    ("leak_secret", "password_assignment", re.compile(
        r"(?<![A-Za-z])(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret)\b"
        r"[\"']?(?:\s*[:=]\s*|\s+is\s+)[\"']?(?!(?:\*+|x+|changeme|password|your[_-]?\w*|<[^>]*>|\.\.\.|null|none|os\.|env|process\.|strong|weak|correct|wrong|incorrect|expired|required|too|not|the|a|an)\b)"
        r"([^\s\"',;]{6,})", re.I)),
    # --- personal data that identifies or exposes a person
    ("leak_pii", "us_ssn", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    ("leak_pii", "credit_card", re.compile(r"\b(?:\d[ -]?){12,18}\d\b")),  # confirmed with Luhn below
    ("leak_pii", "iban", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b")),  # confirmed with mod-97
    # --- contact details: often fine, so flag rather than block by default
    ("leak_contact", "email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("leak_contact", "phone", re.compile(r"(?<![\w-])(?:\+?1[ .-]?)?\(?[2-9]\d{2}\)?[ .-]\d{3}[ .-]\d{4}(?![\w-])")),
]

# Example/documentation values that shouldn't count as real leaks
PLACEHOLDER_EMAIL_DOMAINS = ("example.com", "example.org", "example.net", "test.com")


@dataclass
class Finding:
    group: str
    kind: str
    start: int
    end: int

    @property
    def flag(self) -> str:
        return f"{self.group}:{self.kind}"


def _luhn_ok(digits: str) -> bool:
    total, double = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if double:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        double = not double
    return total % 10 == 0


def _iban_ok(value: str) -> bool:
    s = value.replace(" ", "")
    s = s[4:] + s[:4]
    return int("".join(str(int(c, 36)) for c in s)) % 97 == 1


def _confirmed(kind: str, match: re.Match) -> bool:
    value = match.group(0)
    if kind == "credit_card":
        digits = re.sub(r"\D", "", value)
        return 13 <= len(digits) <= 19 and len(set(digits)) > 1 and _luhn_ok(digits)
    if kind == "iban":
        return _iban_ok(value)
    if kind == "email":
        return not value.lower().endswith(PLACEHOLDER_EMAIL_DOMAINS)
    return True


def find(text: str) -> list[Finding]:
    findings = []
    for group, kind, pattern in PATTERNS:
        for m in pattern.finditer(text):
            if _confirmed(kind, m):
                findings.append(Finding(group, kind, m.start(), m.end()))
    # A key inside a URL or assignment can match twice; keep the more specific one
    findings.sort(key=lambda f: (f.start, -(f.end - f.start)))
    kept = []
    for f in findings:
        if kept and f.start < kept[-1].end and f.kind in ("password_assignment", "url_credentials", "phone"):
            continue
        kept.append(f)
    return kept


def scan(text: str) -> list[str]:
    """Distinct leak flags found in text, e.g. ["leak_secret:openai_key", "leak_contact:email"]."""
    return sorted({f.flag for f in find(text)})


def redact(text: str) -> str:
    """Replace every finding with [REDACTED:<kind>]."""
    for f in sorted(find(text), key=lambda f: f.start, reverse=True):
        text = text[: f.start] + f"[REDACTED:{f.kind}]" + text[f.end:]
    return text
