"""Bonus S4: Dr. GRPO objective variant (Liu et al., 2025) with hand-worked examples & tests.

Dr. GRPO sửa hai thiên lệch (bias) của GRPO gốc:
1. Difficulty bias: bỏ chia cho `std` của nhóm (`A_i = r_i - mean(r_group)`), tránh phóng đại
   gradient ở các bài rất dễ hoặc rất khó (nơi `std` rất nhỏ).
2. Response-length bias: thay vì chia loss từng completion cho độ dài `|o_i|` (như GRPO) hay
   tổng số token trong batch (như DAPO), Dr. GRPO chia cho hằng số `max_len` cố định trên mọi
   completion: `L_dr_grpo = (1 / (B * max_len)) * sum_{i=1..B} sum_{t: mask_{i,t}=1} loss_{i,t}`.
"""

import math
import pytest


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Unnormalized group-centered advantages: A_i = r_i - mean(group)."""
    if not isinstance(rewards, list) or len(rewards) % G != 0 or G < 1:
        raise ValueError("Invalid rewards or G")
    out: list[float] = []
    for i in range(0, len(rewards), G):
        group = rewards[i : i + G]
        mean_g = sum(group) / G
        out.extend(float(r - mean_g) for r in group)
    return out


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Dr. GRPO constant-denominator loss aggregation: sum(kept_losses) / (B * max_len)."""
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < 1:
        raise ValueError("max_len must be a positive int")
    if len(per_token) != len(mask):
        raise ValueError("Shape mismatch")
    if not per_token:
        return 0.0
    total = 0.0
    for row_loss, row_mask in zip(per_token, mask):
        if len(row_loss) != len(row_mask):
            raise ValueError("Row length mismatch")
        for loss, m in zip(row_loss, row_mask):
            if m == 1:
                total += float(loss)
    return float(total / (len(per_token) * max_len))


def test_dr_grpo_advantages_hand_worked():
    # Ví dụ tính tay:
    # Nhóm 1 (khó, 1/4 đúng): [1, 0, 0, 0] -> mean = 0.25 -> A = [+0.75, -0.25, -0.25, -0.25]
    # Nhóm 2 (vừa, 2/4 đúng): [1, 1, 0, 0] -> mean = 0.50 -> A = [+0.50, +0.50, -0.50, -0.50]
    # (Trong GRPO gốc chia std, mẫu đúng của nhóm 1 có |A| = 0.75 / 0.5 = 1.5 lớn gấp 1.73 lần
    # nhóm 2 với |A| = 0.5 / 0.577 = 0.866; Dr. GRPO giữ tỷ lệ tuyến tính theo reward thô.)
    adv = dr_grpo_advantages([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], G=4)
    assert adv == pytest.approx([0.75, -0.25, -0.25, -0.25, 0.5, 0.5, -0.5, -0.5])


def test_dr_grpo_aggregate_loss_hand_worked():
    # Ví dụ tính tay:
    # Batch B = 2 completion, max_len = 4:
    #   comp 0 (ngắn, 1 token giữ): [-1.0], mask [1] -> tổng = -1.0
    #   comp 1 (dài, 3 token giữ): [1.0, 1.0, 1.0, 5.0], mask [1, 1, 1, 0] -> tổng = +3.0
    # Tổng loss giữ lại = -1.0 + 3.0 = +2.0.
    # Mẫu số cố định = B * max_len = 2 * 4 = 8.
    # => L_dr_grpo = 2.0 / 8 = 0.25.
    # (So với GRPO = 0.0 vì comp ngắn bị nhân trọng số 3x mỗi token; DAPO = 2.0 / 4 = 0.5.)
    tokens = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == pytest.approx(0.25)
    assert math.isfinite(dr_grpo_aggregate_loss([], [], max_len=4))
