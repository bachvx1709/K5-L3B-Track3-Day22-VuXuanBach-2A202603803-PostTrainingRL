"""Unit tests cho Bonus S3: JSON verifier cho trường `net_quantity`."""

import pytest

from submission.stretch.s3_json_verifier import parse_json_net_quantity, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer,expected",
    [
        ('{"net_quantity": 135}', "135", 1.0),
        ('  {"net_quantity": -24}\n', "-24", 1.0),
        ('{"net_quantity": 0}', "0", 1.0),
        ('{"reason": "39 - 10", "net_quantity": 29}', "29", 1.0),
    ],
)
def test_valid_json_net_quantity(text, answer, expected):
    assert verify_json_net_quantity(text, answer) == expected
    assert parse_json_net_quantity(text) == int(answer)


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 12, "net_quantity": 12}', "12"),
        ('{"net_quantity": 99, "net_quantity": 12}', "12"),
        ('{"meta": {"a": 1, "a": 2}, "net_quantity": 12}', "12"),
    ],
)
def test_rejects_duplicate_keys(text, answer):
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
    ],
)
def test_rejects_bool_values(text, answer):
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer) == 0.0


@pytest.mark.parametrize(
    "text,answer,truncated",
    [
        ('{"net_quantity": 136}', "135", False),          # sai giá trị
        ('{"net_quantity": 12.0}', "12", False),          # float thay vì int
        ('{"net_quantity": "12"}', "12", False),          # chuỗi thay vì int
        ('{"net_quantity": null}', "0", False),           # null
        ('{"quantity": 12}', "12", False),                # thiếu khóa net_quantity
        ('{"net_quantity": 12}', "12", True),             # bị cắt ngang
        ('Đáp số: {"net_quantity": 12}', "12", False),    # văn bản thừa ngoài JSON
        ('[12]', "12", False),                            # không phải JSON object
    ],
)
def test_rejects_wrong_or_malformed(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated) == 0.0
