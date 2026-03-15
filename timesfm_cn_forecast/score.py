"""ROI_Score 计算模块（固定，不修改）。

基础公式：
  Score = 0.7 * ROI + 0.2 * WinRate - 0.1 * (horizon / 5)

训练来源加分（归一化到同一量纲）：
  - "single": 无加分（基准）
  - "group":  +0.05，反映 group 训练的泛化稳定性溢价

最终分数统一归一化，跨来源可直接比较。
"""

from typing import List

# group 训练相对 single 训练的稳定性溢价
_GROUP_BONUS = 0.05

# 合法的训练来源
TRAIN_SOURCES = {"single", "group"}


def calculate_roi_score(
    roi: float,
    win_rate: float,
    horizon: int,
    train_source: str = "single",
) -> float:
    """计算单只股票的 ROI_Score。"""
    if not (0.0 <= win_rate <= 1.0):
        raise ValueError(f"win_rate 必须在 [0,1]，实际: {win_rate}")
    if horizon not in {1, 5}:
        raise ValueError(f"horizon 必须在 {{1,5}}，实际: {horizon}")
    if train_source not in TRAIN_SOURCES:
        raise ValueError(f"train_source 必须在 {TRAIN_SOURCES}，实际: {train_source}")

    base = 0.7 * roi + 0.2 * win_rate - 0.1 * (horizon / 5)
    bonus = _GROUP_BONUS if train_source == "group" else 0.0
    return round(base + bonus, 4)


def calculate_group_score(roi_scores: List[float]) -> dict:
    """
    从一组股票的 ROI_Score 列表计算组级别聚合指标。

    Returns:
        dict with keys: mean, median, std, min, max, count
    """
    if not roi_scores:
        return {"mean": 0.0, "median": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "count": 0}

    n = len(roi_scores)
    sorted_scores = sorted(roi_scores)
    mean = sum(roi_scores) / n
    mid = n // 2
    median = sorted_scores[mid] if n % 2 else (sorted_scores[mid - 1] + sorted_scores[mid]) / 2
    variance = sum((x - mean) ** 2 for x in roi_scores) / n
    std = variance ** 0.5

    return {
        "mean":   round(mean, 4),
        "median": round(median, 4),
        "std":    round(std, 4),
        "min":    round(sorted_scores[0], 4),
        "max":    round(sorted_scores[-1], 4),
        "count":  n,
    }
