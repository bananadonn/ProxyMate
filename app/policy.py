import json
from pathlib import Path

POLICY_PATH = Path(__file__).resolve().parent.parent / "policy.json"
VALID_ACTIONS = {"allow", "flag", "block"}


def load_policy() -> dict:
    with open(POLICY_PATH) as f:
        policy = json.load(f)
    for action in [policy["default_action"], *policy["rules"].values()]:
        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action {action!r} in policy.json")
    return policy


POLICY = load_policy()


def decide(flags: list[str]) -> str:
    actions = [POLICY["rules"].get(name, POLICY["default_action"]) for name in flags]
    if "block" in actions:
        return "block"
    if "flag" in actions:
        return "flag"
    return "allow"
