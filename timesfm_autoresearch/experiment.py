"""
experiment.py — Agent 唯一可以修改的文件。

类比 autoresearch/train.py：修改这里来改变实验策略。

核心设计：训练数据来源 与 评估目标 是两个独立维度。
  - 训练数据：可以是目标股票自身历史（single），也可以是一组股票（group）
  - 评估：永远针对目标股票，用 ROI_Score 衡量

可以修改的内容：
  - TRAIN_SOURCE: "single"（用目标股票自身数据训练）或 "group"（用分组数据训练）
  - 特征工程、Adapter 架构、训练策略、Context 长度、数据预处理
  - timesfm_autoresearch/finetuning.py（训练逻辑本身就是实验的一部分）

不可以修改的内容（基础设施层）：
  - timesfm_cn_forecast/modeling.py, backtest.py, providers.py, features.py, score.py
  - data/ 下的数据库文件
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from timesfm_cn_forecast.backtest import run_backtest
from timesfm_cn_forecast.features import FeatureExtractor, get_feature_names
from timesfm_cn_forecast.providers import DataRequest, load_historical_data
from timesfm_autoresearch.finetuning import save_adapter, train_linear_adapter

# ---------------------------------------------------------------------------
# 超参数（Agent 可直接修改这些常量）
# ---------------------------------------------------------------------------

FEATURE_SET = "basic"   # "basic" | "technical" | "structural" | "full"
CONTEXT_LEN = 60        # 训练和推理时的上下文长度
TRAIN_DAYS = 60         # 用于训练 adapter 的历史天数（single 模式）
HORIZON = 1             # 预测天数: 1 或 5
TEST_DAYS = 20          # 回测评估天数

# 训练数据来源：
#   "single" — 只用目标股票自身的历史数据训练
#   "group"  — 用分组内所有股票的历史数据联合训练（需传入 group_symbols）
TRAIN_SOURCE = "single"

# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class ExperimentResult:
    symbol: str
    group: str
    win_rate: float   # HitRate / 100，来自回测
    roi: float        # 基于 HitRate 的 ROI 近似
    avg_return: float
    rmse: float
    horizon: int
    adapter_path: str
    train_source: str  # "single" | "group"
    status: str        # "ok" | "failed" | "no_data"


# ---------------------------------------------------------------------------
# 主入口（evaluate.py 调用这里）
# ---------------------------------------------------------------------------

def run_experiment(
    symbol: str,
    group: str,
    task_dir: Path,
    duckdb_path: str = "data/market.duckdb",
    group_symbols: Optional[List[str]] = None,
) -> ExperimentResult:
    """
    为单只股票运行完整实验：训练 adapter → 在目标股票上回测评估。

    训练数据来源由 TRAIN_SOURCE 控制：
      - "single": 只用 symbol 自身历史数据训练
      - "group":  用 group_symbols 内所有股票联合训练（group_symbols 为 None 时降级为 single）
    评估永远针对 symbol 本身。
    """
    adapter_path = task_dir / "adapter.pth"
    history_csv = task_dir / "history.csv"

    try:
        # 1. 加载目标股票数据（用于评估，以及 single 模式下的训练）
        df_target = _load_stock(symbol, duckdb_path)
        if df_target is None or len(df_target) < CONTEXT_LEN + TEST_DAYS:
            return _failed(symbol, group, "no_data")
        df_target.to_csv(history_csv, index=False)

        # 2. 训练 adapter
        if TRAIN_SOURCE == "group" and group_symbols:
            _train_from_group(group_symbols, duckdb_path, adapter_path)
        else:
            _train_from_single(df_target, adapter_path)

        # 3. 在目标股票上回测评估（训练数据来源不影响评估逻辑）
        stats_df = run_backtest(
            symbol=symbol,
            provider="local",
            start_date="2000-01-01",
            end_date="2099-01-01",
            context_lengths=[CONTEXT_LEN],
            horizon=HORIZON,
            test_days=TEST_DAYS,
            adapter_path=str(adapter_path),
            input_csv=str(history_csv),
        )

        if stats_df is None or stats_df.empty:
            return _failed(symbol, group, "failed")

        row = stats_df.loc[stats_df["RMSE"].idxmin()]
        hit_rate = float(row["HitRate"])
        mape = float(row["MAPE"])
        rmse = float(row["RMSE"])

        return ExperimentResult(
            symbol=symbol,
            group=group,
            win_rate=hit_rate / 100.0,
            roi=max(0.0, 1.0 - mape / 100.0),
            avg_return=(1.0 - mape / 100.0) * 100.0,
            rmse=rmse,
            horizon=HORIZON,
            adapter_path=str(adapter_path),
            train_source=TRAIN_SOURCE,
            status="ok",
        )

    except Exception as e:
        return _failed(symbol, group, f"failed: {e}")


# ---------------------------------------------------------------------------
# 训练逻辑（Agent 可修改）
# ---------------------------------------------------------------------------

def _train_from_single(df: pd.DataFrame, adapter_path: Path) -> None:
    """用目标股票自身历史数据训练 adapter。"""
    df = df.tail(TRAIN_DAYS + CONTEXT_LEN + HORIZON) if TRAIN_DAYS else df
    _fit_adapter([df], adapter_path, stock_code=None)


def _train_from_group(
    group_symbols: List[str],
    duckdb_path: str,
    adapter_path: Path,
) -> None:
    """用分组内所有股票的历史数据联合训练 adapter。"""
    frames = []
    for sym in group_symbols:
        df = _load_stock(sym, duckdb_path)
        if df is not None and len(df) >= CONTEXT_LEN + HORIZON + 10:
            frames.append(df.tail(TRAIN_DAYS + CONTEXT_LEN + HORIZON) if TRAIN_DAYS else df)
    if not frames:
        raise RuntimeError("分组内所有股票数据均不足，无法训练 group adapter。")
    _fit_adapter(frames, adapter_path, stock_code=f"group:{len(frames)}stocks")


def _fit_adapter(frames: List[pd.DataFrame], adapter_path: Path, stock_code: Optional[str]) -> None:
    """从多个 DataFrame 提取样本并训练 adapter。"""
    feature_names = get_feature_names(FEATURE_SET)
    ohlcv_cols = ["open", "high", "low", "close", "volume"]
    samples, targets, base_preds = [], [], []

    for df in frames:
        prices = df["value"].to_numpy(dtype=np.float32)
        ohlcv = df[ohlcv_cols].to_numpy(dtype=np.float32) if all(c in df.columns for c in ohlcv_cols) else None
        n = len(prices) - CONTEXT_LEN - HORIZON + 1
        for i in range(max(0, n)):
            ctx = prices[i: i + CONTEXT_LEN]
            target = prices[i + CONTEXT_LEN + HORIZON - 1]
            base_pred = ctx[-1]
            ohlcv_ctx = ohlcv[i: i + CONTEXT_LEN] if ohlcv is not None else None
            feats = FeatureExtractor.compute(ctx, base_pred, ohlcv_ctx, feature_names)
            samples.append(feats)
            targets.append(target)
            base_preds.append(base_pred)

    if not samples:
        raise ValueError("无法生成训练样本，数据量不足。")

    X = np.nan_to_num(np.array(samples, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.array(targets, dtype=np.float32)
    base = np.array(base_preds, dtype=np.float32)

    weights = train_linear_adapter(
        train_X=X, train_y=y, train_base=base,
        context_len=CONTEXT_LEN, horizon_len=HORIZON,
        feature_names=feature_names,
        stock_code=stock_code,
    )
    save_adapter(weights, str(adapter_path))


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _load_stock(symbol: str, duckdb_path: str) -> Optional[pd.DataFrame]:
    try:
        req = DataRequest(
            symbol=symbol,
            provider="duckdb",
            duckdb_path=duckdb_path,
            kline=True,
            value_column="close",
        )
        df = load_historical_data(req)
        return df if not df.empty else None
    except Exception:
        return None


def _failed(symbol: str, group: str, status: str) -> ExperimentResult:
    return ExperimentResult(
        symbol=symbol, group=group,
        win_rate=0.0, roi=0.0, avg_return=0.0, rmse=999.0,
        horizon=HORIZON, adapter_path="", train_source=TRAIN_SOURCE, status=status,
    )
