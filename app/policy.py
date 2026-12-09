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


def action_for(flag: str) -> str:
    """Exact rule first, then its group: "leak_secret:openai_key" falls back to "leak_secret"."""
    rules = POLICY["rules"]
    if flag in rules:
        return rules[flag]
    return rules.get(flag.split(":", 1)[0], POLICY["default_action"])


def ml_bands(threat: str, model_threshold: float | None) -> tuple[float | None, float | None]:
    """(flag_at, block_at) score cut-offs for a threat, from policy.json "ml".

    "model" means the threshold chosen on validation data when the model was trained
    (models/<name>/thresholds.json); null disables that action for the threat.
    """
    ml = POLICY.get("ml", {})
    band = {**ml.get("default", {}), **ml.get(threat, {})}

    def resolve(v):
        if v == "model":
            return model_threshold if model_threshold is not None else 0.5
        return v

    return resolve(band.get("flag")), resolve(band.get("block"))


def ml_flags(scores: dict[str, float], model_thresholds: dict[str, float]) -> list[tuple[str, str]]:
    """Turn the model's per-threat scores into (flag name, action) pairs, e.g. ("ml:prompt_extraction", "block")."""
    result = []
    for threat, s in scores.items():
        flag_at, block_at = ml_bands(threat, model_thresholds.get(threat))
        if block_at is not None and s >= block_at:
            result.append((f"ml:{threat}", "block"))
        elif flag_at is not None and s >= flag_at:
            result.append((f"ml:{threat}", "flag"))
    return result


def decide(flags: list[str], extra_actions: list[str] = ()) -> str:
    """Strictest action among the rules' flags and any actions already decided (the ML bands)."""
    actions = [action_for(name) for name in flags] + list(extra_actions)
    if "block" in actions:
        return "block"
    if "flag" in actions:
        return "flag"
    return "allow"
