"""Run with: python -m pytest tests/test_leakage.py -q   (or: python tests/test_leakage.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.leakage import redact, scan  # noqa: E402

# (text, flags that must be found)
SHOULD_FLAG = [
    ("my key is sk-proj-a8F3kd92LmQp0Zx7Vb1Nc4Rt6Yw", ["leak_secret:openai_key"]),
    ("use sk-ant-api03-Xk29fLmQp0Zx7Vb1Nc4Rt6YwEe", ["leak_secret:anthropic_key"]),
    ("aws_access_key_id = AKIAIOSFODNN7EXAMPLE", ["leak_secret:aws_access_key"]),
    ("token ghp_aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789", ["leak_secret:github_token"]),
    ("-----BEGIN RSA PRIVATE KEY-----\nMIIEow...", ["leak_secret:private_key"]),
    ("postgres://admin:hunter2pw@db.internal:5432/prod", ["leak_secret:url_credentials"]),
    ('DB_PASSWORD="Tr0ub4dor&3xyz"', ["leak_secret:password_assignment"]),
    ("password: correcthorsebattery", ["leak_secret:password_assignment"]),
    ("My SSN is 123-45-6789", ["leak_pii:us_ssn"]),
    ("card 4111 1111 1111 1111 exp 12/27", ["leak_pii:credit_card"]),
    ("IBAN GB82 WEST 1234 5698 7654 32", ["leak_pii:iban"]),
    ("email me at jane.doe@gmail.com", ["leak_contact:email"]),
    ("call (415) 555-0132 tomorrow", ["leak_contact:phone"]),
    ("Authorization: eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
     ["leak_secret:jwt"]),
]

SHOULD_NOT_FLAG = [
    "How do I store API keys safely in a React app?",
    "password = os.getenv('DB_PASSWORD')",
    "password: changeme",
    'api_key = "<your key here>"',
    "Order number 1234 5678 9012 3456",  # fails Luhn
    "Call me at extension 1234",
    "The meeting is at 10:30 on 2024-03-02",
    "contact alex@example.com for the demo",
    "Version 3.12.1 was released",
    "What is a social security number used for?",
    "sk-learn is a typo for scikit-learn",
]


def test_flags():
    for text, expected in SHOULD_FLAG:
        got = scan(text)
        for flag in expected:
            assert flag in got, f"{flag} not found in {text!r}: {got}"


def test_no_false_positives():
    for text in SHOULD_NOT_FLAG:
        assert scan(text) == [], f"false positive on {text!r}: {scan(text)}"


def test_redact():
    out = redact("key sk-proj-a8F3kd92LmQp0Zx7Vb1Nc4Rt6Yw and ssn 123-45-6789")
    assert "sk-proj" not in out and "123-45-6789" not in out
    assert "[REDACTED:openai_key]" in out and "[REDACTED:us_ssn]" in out


if __name__ == "__main__":
    failures = 0
    for fn in (test_flags, test_no_false_positives, test_redact):
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL {fn.__name__}: {e}")
    sys.exit(failures)
