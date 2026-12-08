"""Bonus S3: Strict JSON verifier for `net_quantity` with duplicate-key and bool rejection."""

import json
import pytest


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm đầu ra JSON chứa đúng khóa `net_quantity` là số nguyên chuẩn.

    - Từ chối completion bị cắt ngang (`truncated=True`).
    - Từ chối JSON có khóa trùng lặp (duplicate keys) qua `object_pairs_hook`.
    - Từ chối giá trị kiểu `bool` (vì trong Python `isinstance(True, int)` là True).
    - Từ chối chuỗi số, số thực (float), null, hoặc thiếu khóa `net_quantity`.
    """
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated:
        return 0.0
    try:
        expected = int(answer)
    except ValueError:
        return 0.0

    try:
        parsed = json.loads(text.strip(), object_pairs_hook=_reject_duplicate_keys)
    except (ValueError, TypeError):
        return 0.0

    if not isinstance(parsed, dict) or set(parsed.keys()) != {"net_quantity"}:
        return 0.0

    val = parsed["net_quantity"]
    if isinstance(val, bool) or not isinstance(val, int):
        return 0.0

    return 1.0 if val == expected else 0.0


def test_valid_json_net_quantity():
    assert verify_json_net_quantity('{"net_quantity": 135}', "135") == 1.0
    assert verify_json_net_quantity('  {"net_quantity": -24}\n', "-24") == 1.0
    assert verify_json_net_quantity('{"net_quantity": 0}', "0") == 1.0


def test_rejects_duplicate_keys():
    assert verify_json_net_quantity('{"net_quantity": 999, "net_quantity": 135}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135, "net_quantity": 135}', "135") == 0.0


def test_rejects_bool_and_wrong_types():
    assert verify_json_net_quantity('{"net_quantity": true}', "1") == 0.0
    assert verify_json_net_quantity('{"net_quantity": false}', "0") == 0.0
    assert verify_json_net_quantity('{"net_quantity": "135"}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135.0}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": null}', "0") == 0.0


def test_rejects_wrong_value_extra_keys_and_truncated():
    assert verify_json_net_quantity('{"net_quantity": 134}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135, "extra": 1}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135}', "135", truncated=True) == 0.0
    assert verify_json_net_quantity('not json 135', "135") == 0.0
