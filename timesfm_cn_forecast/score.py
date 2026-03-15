"""ROI_Score 计算模块（固定，不修改）。

基础公式：
  Score = 0.7 * ROI + 0.2 * WinRate - 0.1 * (horizon / 5)

训练来源加分（归一化到同一量纲）：
  - "single": 无加分（基准）
  - "group":  +0.05，反映 group 训练的泛化稳定性溢价

最终分数统一归一化，跨来源可直接比较。
"""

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
    """计算 ROI_Score（含训练来源加分，归一化到统一量纲）。

    Args:
        roi:          回测 ROI，任意实数。
        win_rate:     胜率，必须在 [0, 1]。
        horizon:      预测天数，必须在 {1, 5}。
        train_source: 训练数据来源，"single" 或 "group"。

    Returns:
        ROI_Score，保留 4 位小数。

    Raises:
        ValueError: 参数不合法时抛出。
    """
    if not (0.0 <= win_rate <= 1.0):
        raise ValueError(f"win_rate 必须在 [0,1]，实际: {win_rate}")
    if horizon not in {1, 5}:
        raise ValueError(f"horizon 必须在 {{1,5}}，实际: {horizon}")
    if train_source not in TRAIN_SOURCES:
        raise ValueError(f"train_source 必须在 {TRAIN_SOURCES}，实际: {train_source}")

    base = 0.7 * roi + 0.2 * win_rate - 0.1 * (horizon / 5)
    bonus = _GROUP_BONUS if train_source == "group" else 0.0
    return round(base + bonus, 4)
