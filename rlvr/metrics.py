"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _as_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} phải là số hữu hạn: {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} phải hữu hạn: {value!r}")
    return out


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError(f"Ngoài miền: n={n}, c={c}, k={k}.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict.")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError(f"iters phải là int >= 1: {iters!r}")
    if not _is_strict_int(seed):
        raise ValueError(f"seed phải là int: {seed!r}")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("Ba dict phải khác rỗng và có cùng tập ID.")

    by_family: dict[str, list[tuple[str, float]]] = {}
    total_delta = 0.0
    for rid in a:
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"ID không hợp lệ: {rid!r}")
        fam = families[rid]
        if not isinstance(fam, str) or not fam:
            raise ValueError(f"Tên họ không hợp lệ: {fam!r}")
        va = _as_finite_float(a[rid], "a")
        vb = _as_finite_float(b[rid], "b")
        delta = va - vb
        total_delta += delta
        by_family.setdefault(fam, []).append((rid, delta))

    grouped_deltas: list[list[float]] = []
    for fam in sorted(by_family):
        items = sorted(by_family[fam], key=lambda pair: pair[0])
        grouped_deltas.append([delta for _, delta in items])

    total_n = len(a)
    point_estimate = total_delta / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        draw_sum = 0.0
        for deltas in grouped_deltas:
            m = len(deltas)
            for _ in range(m):
                draw_sum += deltas[rng.randrange(m)]
        boot_means.append(draw_sum / total_n)

    boot_means.sort()
    lo_idx = max(0, min(iters - 1, math.ceil(0.025 * iters) - 1))
    hi_idx = max(0, min(iters - 1, math.ceil(0.975 * iters) - 1))
    return (float(point_estimate), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if isinstance(k_list, (str, bytes)):
        raise ValueError("k_list phải là dãy int dương.")
    try:
        ks = list(k_list)
    except TypeError as exc:
        raise ValueError("k_list không lặp được.") from exc
    if any(not _is_strict_int(k) or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError(f"k_list phải chứa các int dương duy nhất: {k_list!r}")

    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = {}
    pair_info: dict[tuple[str, str], dict] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        rid = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError(f"checkpoint không hợp lệ: {ckpt!r}")
        if not isinstance(fam, str) or not fam:
            raise ValueError(f"family không hợp lệ: {fam!r}")
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"id không hợp lệ: {rid!r}")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError(f"sample_idx không hợp lệ: {sample_idx!r}")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError(f"correct phải là int 0 hoặc 1: {correct!r}")
        if not _is_strict_int(length) or length < 0:
            raise ValueError(f"length không hợp lệ: {length!r}")

        pair_key = (ckpt, rid)
        info = pair_info.get(pair_key)
        if info is None:
            info = {"family": fam, "sample_indices": set(), "sampled": [], "greedy": []}
            pair_info[pair_key] = info
        elif info["family"] != fam:
            raise ValueError(f"Cặp ({ckpt}, {rid}) có nhiều hơn một họ.")

        if sample_idx in info["sample_indices"]:
            raise ValueError(f"Trùng sample_idx={sample_idx} trong ({ckpt}, {rid}).")
        info["sample_indices"].add(sample_idx)
        if greedy:
            info["greedy"].append(row)
        else:
            info["sampled"].append(row)
        by_ckpt.setdefault(ckpt, []).append(row)

    for (ckpt, rid), info in pair_info.items():
        if len(info["greedy"]) != 1 or len(info["sampled"]) < 1:
            raise ValueError(f"Cặp ({ckpt}, {rid}) phải có đúng 1 greedy và >= 1 mẫu thường.")
        n_sampled = len(info["sampled"])
        if any(k > n_sampled for k in ks):
            raise ValueError(f"k trong k_list vượt quá số mẫu thường ({n_sampled}) của ({ckpt}, {rid}).")

    def _compute_stats(subset_rows: list[dict], subset_pairs: list[dict]) -> dict:
        out: dict[str, float] = {}
        n_ids = len(subset_pairs)
        for k in ks:
            out[f"pass_at_{k}"] = sum(
                pass_at_k(len(p["sampled"]), sum(r["correct"] for r in p["sampled"]), k)
                for p in subset_pairs
            ) / n_ids
        out["greedy_accuracy"] = sum(p["greedy"][0]["correct"] for p in subset_pairs) / n_ids
        n_rows = len(subset_rows)
        out["format_rate"] = sum(1.0 for r in subset_rows if r["formatted"]) / n_rows
        out["truncation_rate"] = sum(1.0 for r in subset_rows if r["truncated"]) / n_rows
        out["mean_length"] = sum(r["length"] for r in subset_rows) / n_rows
        return out

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt):
        ckpt_rows = by_ckpt[ckpt]
        ckpt_pairs = [info for (c, _), info in pair_info.items() if c == ckpt]
        entry = _compute_stats(ckpt_rows, ckpt_pairs)

        fam_rows: dict[str, list[dict]] = {}
        fam_pairs: dict[str, list[dict]] = {}
        for row in ckpt_rows:
            fam_rows.setdefault(row["family"], []).append(row)
        for info in ckpt_pairs:
            fam_pairs.setdefault(info["family"], []).append(info)

        entry["by_family"] = {
            fam: _compute_stats(fam_rows[fam], fam_pairs[fam])
            for fam in sorted(fam_rows)
        }
        result[ckpt] = entry

    return result
