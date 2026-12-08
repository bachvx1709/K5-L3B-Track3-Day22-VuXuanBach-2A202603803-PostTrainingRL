"""Scalar exercises for grouped policy objectives."""

import math


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _as_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} phải là số thực hữu hạn: {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} phải hữu hạn: {value!r}")
    return out


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return math.sqrt(var)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là list.")
    if not _is_strict_int(G) or G < 1:
        raise ValueError(f"G phải là int >= 1: {G!r}")
    if scale not in ("group", "batch", "none"):
        raise ValueError(f"scale không hợp lệ: {scale!r}")
    eps_f = _as_finite_float(eps, "eps")
    if eps_f < 0.0:
        raise ValueError(f"eps phải >= 0: {eps!r}")

    vals = [_as_finite_float(r, "reward") for r in rewards]
    if len(vals) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if not vals:
        return ([], 0.0)

    batch_std = _sample_std(vals) if scale == "batch" else 0.0
    num_groups = len(vals) // G
    zero_std_groups = 0
    advantages: list[float] = []

    for start in range(0, len(vals), G):
        group = vals[start:start + G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)
        std_check = batch_std if scale == "batch" else std_g
        if std_check <= 1e-8:
            zero_std_groups += 1

        if scale == "none":
            denom = 1.0
        elif scale == "batch":
            denom = batch_std + eps_f
        else:
            denom = std_g + eps_f

        if denom == 0.0:
            advantages.extend(0.0 for _ in group)
        else:
            advantages.extend((r - mean_g) / denom for r in group)

    return (advantages, zero_std_groups / num_groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    r = _as_finite_float(ratio, "ratio")
    if r < 0.0:
        raise ValueError(f"ratio phải >= 0: {ratio!r}")
    a = _as_finite_float(adv, "adv")
    low = _as_finite_float(eps_low, "eps_low")
    if low < 0.0:
        raise ValueError(f"eps_low phải >= 0: {eps_low!r}")
    if eps_high is None:
        high = low
    else:
        high = _as_finite_float(eps_high, "eps_high")
        if high < 0.0:
            raise ValueError(f"eps_high phải >= 0: {eps_high!r}")

    clipped = min(max(r, 1.0 - low), 1.0 + high)
    return float(-min(r * a, clipped * a))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in ("grpo", "dapo"):
        raise ValueError(f"loss_type không hợp lệ: {loss_type!r}")
    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token và mask phải là list.")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số hàng.")

    comp_means: list[float] = []
    total_loss = 0.0
    total_tokens = 0

    for row_loss, row_mask in zip(per_token, mask):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list):
            raise ValueError("Mỗi hàng của per_token và mask phải là list.")
        if len(row_loss) != len(row_mask):
            raise ValueError("Kích thước từng hàng của per_token và mask phải bằng nhau.")
        row_sum = 0.0
        row_count = 0
        for val, m in zip(row_loss, row_mask):
            val_f = _as_finite_float(val, "token loss")
            if not _is_strict_int(m) or m not in (0, 1):
                raise ValueError(f"mask chỉ nhận int 0 hoặc 1: {m!r}")
            if m == 1:
                row_sum += val_f
                row_count += 1
        comp_means.append(row_sum / row_count if row_count > 0 else 0.0)
        total_loss += row_sum
        total_tokens += row_count

    if not per_token:
        return 0.0
    if loss_type == "grpo":
        return float(sum(comp_means) / len(comp_means))
    return float(total_loss / total_tokens) if total_tokens > 0 else 0.0
