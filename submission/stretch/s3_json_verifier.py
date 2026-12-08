"""Bonus S3: Verifier chặt cho đầu ra JSON có trường `net_quantity`.

Chặn:
- Khóa trùng lặp (duplicate keys) ở mọi cấp JSON object.
- Giá trị kiểu bool (True/False dù trong Python bool là lớp con của int).
- Giá trị kiểu float, str, None, list, dict hoặc số sai.
- Completion bị cắt ngang (truncated=True) hoặc chuỗi ngoài JSON.
"""

import json
import re

_CANONICAL_INT_RE = re.compile(r"(?:0|-?[1-9][0-9]*)", re.ASCII)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Khóa JSON bị trùng: {key!r}")
        obj[key] = value
    return obj


def parse_json_net_quantity(text: str) -> int | None:
    """Parse JSON object hợp lệ và trả về int của trường `net_quantity`, hoặc None."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        return None
    try:
        data = json.loads(stripped, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict) or "net_quantity" not in data:
        return None
    value = data["net_quantity"]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Trả 1.0 nếu JSON hợp lệ, không bị cắt, có `net_quantity` là int khớp `answer`; ngược lại 0.0."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or _CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0
    value = parse_json_net_quantity(text)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0
