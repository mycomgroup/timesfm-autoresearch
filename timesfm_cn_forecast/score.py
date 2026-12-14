"""ROI_Score 计算模块（统一真实收益口径 + 风险惩罚，移除人为 group 偏置加分）。

基础公式（兼容旧调用签名）：
  - 若提供 excess_roi / sharpe / max_dd：
      Score = 0.50 * excess_roi + 0.25 * roi + 0.15 * (win_rate - 0.5)
              + 0.10 * clip(sharpe, -3, 3) / 3.0 - 0.50 * abs(max_dd)
  - 若仅提供 roi / win_rate / horizon（向后兼容）：
      Score = 0.70 * roi + 0.20 * win_rate - 0.10 * (horizon / 5)

注：移除了旧版对 train_source="group" 硬编码 +0.05 的人为加分，避免扭曲实验搜索方向。
"""

from typing import List, Optional

TRAIN_SOURCES = {"single", "group"}


def calculate_roi_score(
    roi: float,
    win_rate: float,
    horizon: int,
    train_source: str = "single",
    sharpe: Optional[float] = None,
    max_dd: Optional[float] = None,
    excess_roi: Optional[float] = None,
) -> float:
    """计算单只股票的 ROI_Score（去偏置、可选风险调整）。"""
    if not (0.0 <= win_rate <= 1.0):
        raise ValueError(f"win_rate 必须在 [0,1]，实际: {win_rate}")
    if horizon not in {1, 5}:
        raise ValueError(f"horizon 必须在 {{1,5}}，实际: {horizon}")
    if train_source not in TRAIN_SOURCES:
        raise ValueError(f"train_source 必须在 {TRAIN_SOURCES}，实际: {train_source}")

    if sharpe is not None or max_dd is not None or excess_roi is not None:
        ex = roi if excess_roi is None else float(excess_roi)
        sh = 0.0 if sharpe is None else max(-3.0, min(3.0, float(sharpe)))
        dd = 0.0 if max_dd is None else abs(float(max_dd))
        score = (
            0.50 * ex
            + 0.25 * float(roi)
            + 0.15 * (float(win_rate) - 0.5)
            + 0.10 * (sh / 3.0)
            - 0.50 * dd
        )
        return round(score, 4)

    base = 0.7 * float(roi) + 0.2 * float(win_rate) - 0.1 * (horizon / 5)
    return round(base, 4)


def calculate_group_score(roi_scores: List[float]) -> dict:
    """从一组股票的 ROI_Score 列表计算组级别聚合指标。"""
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
