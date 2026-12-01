"""Versioned local governance-policy loading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class PolicyError(ValueError):
    pass


@dataclass(frozen=True)
class Policy:
    policy_id: str
    description: str
    minimum_trust: float
    require_source: bool
    require_evidence: bool
    allow_training: bool
    allowed_source_schemes: tuple[str, ...] = ()
    block_sensitive_content: bool = False


def load_policies(path: str | Path) -> dict[str, Policy]:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise PolicyError(f"Cannot read policy catalog '{path}': {exc}") from exc
    except json.JSONDecodeError as exc:
        raise PolicyError(f"Policy catalog '{path}' is not valid JSON: {exc.msg}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("policies"), list):
        raise PolicyError("Policy catalog must be an object with a 'policies' list.")

    policies: dict[str, Policy] = {}
    for entry in raw["policies"]:
        if not isinstance(entry, dict):
            raise PolicyError("Each policy must be an object.")
        try:
            required_booleans = ("require_source", "require_evidence", "allow_training")
            if any(type(entry[name]) is not bool for name in required_booleans):
                raise TypeError("policy booleans must be true or false")
            schemes = entry.get("allowed_source_schemes", [])
            if not isinstance(schemes, list) or not all(isinstance(scheme, str) and scheme.strip() for scheme in schemes):
                raise TypeError("allowed_source_schemes must be a list of non-empty strings")
            block_sensitive = entry.get("block_sensitive_content", False)
            if type(block_sensitive) is not bool:
                raise TypeError("block_sensitive_content must be true or false")
            policy = Policy(
                str(entry["id"]), str(entry["description"]), float(entry["minimum_trust"]),
                entry["require_source"], entry["require_evidence"], entry["allow_training"],
                tuple(scheme.strip().lower() for scheme in schemes), block_sensitive,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PolicyError("Each policy needs id, description, minimum_trust, require_source, require_evidence, and allow_training.") from exc
        if not policy.policy_id.strip() or not policy.description.strip() or not 0 <= policy.minimum_trust <= 1 or policy.policy_id in policies:
            raise PolicyError(f"Invalid or duplicate policy '{policy.policy_id or '<missing>'}'.")
        policies[policy.policy_id] = policy
    if not policies:
        raise PolicyError("Policy catalog must contain at least one policy.")
    return policies
