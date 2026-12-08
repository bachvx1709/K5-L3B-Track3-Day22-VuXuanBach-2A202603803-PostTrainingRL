"""Bonus S4: Biến thể objective Dr. GRPO (Liu et al., 2025) và Sequence-Level IS.

Hai điểm khác biệt chính của Dr. GRPO so với GRPO / DAPO:
1. Bỏ chia cho độ lệch chuẩn nhóm (scale='none'): A_i = r_i - mean(r_group),
   tránh thiên lệch độ khó (difficulty bias) khi nhóm dễ/khó có std nhỏ.
2. Gộp loss theo hằng số độ dài tối đa (batch_size * max_completion_len)
   thay vì chia theo độ dài từng completion |o_i|, loại bỏ thiên lệch độ dài
   (response-level length bias) trên cả completion đúng lẫn sai.
"""

import math


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Advantage không chia std nhóm: A_i = r_i - mean(group)."""
    if not isinstance(rewards, list) or not isinstance(G, int) or isinstance(G, bool) or G < 1:
        raise ValueError("Tham số không hợp lệ.")
    if len(rewards) % G != 0:
        raise ValueError("len(rewards) phải chia hết cho G.")
    advantages: list[float] = []
    for start in range(0, len(rewards), G):
        group = [float(r) for r in rewards[start:start + G]]
        mean_g = sum(group) / G
        advantages.extend(r - mean_g for r in group)
    return advantages


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_completion_len: int,
) -> float:
    """Gộp loss kiểu Dr. GRPO: tổng loss các token mask=1 chia cho (num_completions * max_completion_len)."""
    if not isinstance(max_completion_len, int) or isinstance(max_completion_len, bool) or max_completion_len < 1:
        raise ValueError("max_completion_len phải là int >= 1.")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số hàng.")
    if not per_token:
        return 0.0
    total_loss = 0.0
    for row_loss, row_mask in zip(per_token, mask):
        if len(row_loss) != len(row_mask):
            raise ValueError("Kích thước từng hàng phải khớp.")
        for val, m in zip(row_loss, row_mask):
            if m == 1:
                total_loss += float(val)
    return total_loss / (len(per_token) * max_completion_len)


def sequence_level_importance_ratio(token_log_ratios: list[float], mask: list[int]) -> float:
    """Tính tỷ số importance sampling cấp chuỗi (trung bình hình học): exp(mean(log_ratio))."""
    if len(token_log_ratios) != len(mask):
        raise ValueError("Độ dài token_log_ratios và mask phải bằng nhau.")
    kept = [float(lr) for lr, m in zip(token_log_ratios, mask) if m == 1]
    if not kept:
        return 1.0
    return math.exp(sum(kept) / len(kept))
