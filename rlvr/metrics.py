"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and len(value) > 0


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, and k must be integers")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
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
        raise ValueError("a, b, and families must be dicts")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters must be a positive integer")
    if not _is_int(seed):
        raise ValueError("seed must be an integer")

    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("a, b, and families must share the same non-empty set of IDs")

    by_family: dict[str, list[str]] = {}
    for row_id in sorted(keys):
        if not _is_nonempty_str(row_id):
            raise ValueError("All IDs must be non-empty strings")
        if not (_is_finite_number(a[row_id]) and _is_finite_number(b[row_id])):
            raise ValueError("a and b values must be finite numbers")
        fam = families[row_id]
        if not _is_nonempty_str(fam):
            raise ValueError("Family names must be non-empty strings")
        by_family.setdefault(fam, []).append(row_id)

    sorted_fam_deltas: list[list[float]] = []
    all_deltas: list[float] = []
    for fam in sorted(by_family.keys()):
        deltas = [float(a[row_id]) - float(b[row_id]) for row_id in by_family[fam]]
        sorted_fam_deltas.append(deltas)
        all_deltas.extend(deltas)

    total_ids = len(all_deltas)
    point_estimate = float(sum(all_deltas) / total_ids)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for deltas in sorted_fam_deltas:
            m = len(deltas)
            for _ in range(m):
                acc += deltas[rng.randrange(m)]
        boot_means.append(acc / total_ids)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (point_estimate, float(boot_means[lo_idx]), float(boot_means[hi_idx]))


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
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if isinstance(k_list, (str, bytes)) or not isinstance(k_list, (tuple, list)):
        raise ValueError("k_list must be a tuple or list of positive integers")
    ks = list(k_list)
    if not all(_is_int(k) and k >= 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list must contain unique positive integers")

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = {}
    pair_families: dict[tuple[str, str], str] = {}
    pair_indices: dict[tuple[str, str], set[int]] = {}
    pair_greedy: dict[tuple[str, str], int] = {}
    pair_sampled: dict[tuple[str, str], int] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        row_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(row_id)):
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if not (_is_int(sample_idx) and sample_idx >= 0):
            raise ValueError("sample_idx must be a non-negative integer")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bool")
        if not (_is_int(correct) and correct in (0, 1)):
            raise ValueError("correct must be int 0 or 1")
        if not (_is_int(length) and length >= 0):
            raise ValueError("length must be a non-negative integer")

        pair = (ckpt, row_id)
        if pair in pair_families:
            if pair_families[pair] != fam:
                raise ValueError(f"Inconsistent family for {pair}")
        else:
            pair_families[pair] = fam
            pair_indices[pair] = set()
            pair_greedy[pair] = 0
            pair_sampled[pair] = 0

        if sample_idx in pair_indices[pair]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for {pair}")
        pair_indices[pair].add(sample_idx)

        if greedy:
            pair_greedy[pair] += 1
        else:
            pair_sampled[pair] += 1

        by_ckpt.setdefault(ckpt, []).append(row)

    max_k = max(ks) if ks else 0
    for pair in pair_families:
        if pair_greedy[pair] != 1:
            raise ValueError(f"Pair {pair} must have exactly 1 greedy row, got {pair_greedy[pair]}")
        if pair_sampled[pair] < 1:
            raise ValueError(f"Pair {pair} must have at least 1 sampled row")
        if max_k > pair_sampled[pair]:
            raise ValueError(f"k={max_k} exceeds sampled count {pair_sampled[pair]} for {pair}")

    def _agg(subset: list[dict]) -> dict:
        by_id: dict[str, list[dict]] = {}
        for r in subset:
            by_id.setdefault(r["id"], []).append(r)

        result: dict[str, float] = {}
        for k in ks:
            vals = []
            for id_rows in by_id.values():
                sampled = [r for r in id_rows if not r["greedy"]]
                c = sum(r["correct"] for r in sampled)
                vals.append(pass_at_k(len(sampled), c, k))
            result[f"pass_at_{k}"] = float(sum(vals) / len(vals))

        greedy_rows = [r for r in subset if r["greedy"]]
        result["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / len(greedy_rows))
        total_rows = len(subset)
        result["format_rate"] = float(sum(1 for r in subset if r["formatted"]) / total_rows)
        result["truncation_rate"] = float(sum(1 for r in subset if r["truncated"]) / total_rows)
        result["mean_length"] = float(sum(r["length"] for r in subset) / total_rows)
        return result

    output: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        by_fam: dict[str, list[dict]] = {}
        for r in ckpt_rows:
            by_fam.setdefault(r["family"], []).append(r)

        entry = _agg(ckpt_rows)
        entry["by_family"] = {fam: _agg(by_fam[fam]) for fam in sorted(by_fam.keys())}
        output[ckpt] = entry

    return output
