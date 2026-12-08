"""S3: verify an inventory answer encoded as a JSON object."""

import json


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def verify_json_answer(text: str, answer: int, truncated: bool = False) -> float:
    if truncated or not isinstance(text, str) or type(answer) is not int:
        return 0.0
    try:
        value = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return 0.0

    quantity = value.get("net_quantity") if isinstance(value, dict) else None
    return float(type(quantity) is int and quantity == answer)
