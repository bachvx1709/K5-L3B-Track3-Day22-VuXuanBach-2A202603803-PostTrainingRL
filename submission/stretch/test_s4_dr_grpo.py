"""Unit tests với ví dụ tính tay cho Bonus S4 (Dr. GRPO & Sequence-Level IS)."""

import math

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.s4_dr_grpo import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    sequence_level_importance_ratio,
)


def test_hand_worked_dr_grpo_vs_grpo_advantages():
    """Ví dụ tính tay: nhóm rewards = [1, 0, 0, 1], G = 4.
    - Mean = 0.5
    - Dr. GRPO (không chia std): [+0.5, -0.5, -0.5, +0.5]
    - GRPO (chia std mẫu = sqrt(1/3) + 1e-4): [±0.86587543...]
    """
    rewards = [1.0, 0.0, 0.0, 1.0]
    dr_adv = dr_grpo_advantages(rewards, G=4)
    grpo_adv, _ = group_advantages(rewards, G=4, scale="group")
    assert dr_adv == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert abs(dr_adv[0]) < abs(grpo_adv[0])


def test_hand_worked_loss_aggregation_comparison():
    """Ví dụ tính tay cùng batch:
    per_token = [[-1.0], [1.0, 1.0, 1.0]], mask = [[1], [1, 1, 1]], max_completion_len = 4
    - GRPO:    ((-1/1) + (3/3)) / 2 = (-1 + 1) / 2 = 0.0
    - DAPO:    (-1 + 1 + 1 + 1) / 4 = 2 / 4 = 0.5
    - Dr.GRPO: (-1 + 1 + 1 + 1) / (2 * 4) = 2 / 8 = 0.25
    """
    per_token = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(per_token, mask, max_completion_len=4) == pytest.approx(0.25)


def test_hand_worked_sequence_level_is_ratio():
    """Ví dụ tính tay: log_ratios = [ln(2), ln(0.5), ln(4)], mask = [1, 1, 0].
    Chỉ giữ 2 token đầu: mean(log_ratio) = (ln(2) + ln(0.5)) / 2 = 0.0 -> ratio = exp(0) = 1.0.
    Với mask = [1, 0, 1]: mean = (ln(2) + ln(4)) / 2 = ln(sqrt(8)) -> ratio = sqrt(8).
    """
    log_ratios = [math.log(2.0), math.log(0.5), math.log(4.0)]
    assert sequence_level_importance_ratio(log_ratios, [1, 1, 0]) == pytest.approx(1.0)
    assert sequence_level_importance_ratio(log_ratios, [1, 0, 1]) == pytest.approx(math.sqrt(8.0))
