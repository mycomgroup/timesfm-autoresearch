"""
experiment.py — Agent 唯一可以修改的文件。

类比 autoresearch/train.py：修改这里来改变实验策略。

接口约定（不要改签名）：
  run_experiment(df_target, group, task_dir, group_dfs=None) -> ExperimentResult

evaluate.py 负责数据加载，传进来的 df_target / group_dfs 已经是干净的 DataFrame。
Agent 只需要关心：怎么训练 adapter、怎么评估。

可以修改的内容：
  - 顶部超参数常量
  - _train_from_single / _train_from_group / _fit_adapter（训练逻辑）
  - train_linear_adapter（模型本身：换 Ridge、非线性、集成等）
  - run_experiment 内部逻辑（谨慎修改，保持返回 ExperimentResult）

不可以修改的内容（基础设施层）：
  - timesfm_cn_forecast/ 下所有文件
  - timesfm_autoresearch/evaluate.py, log.py, setup.py
  - data/ 下的数据库文件
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pickle
import numpy as np
import pandas as pd
try:
    import torch
except ImportError:
    torch = None
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from timesfm_cn_forecast.backtest import run_backtest
from timesfm_cn_forecast.features import FeatureExtractor, get_feature_names

# ---------------------------------------------------------------------------
# 超参数（Agent 可直接修改这些常量）
# ---------------------------------------------------------------------------

FEATURE_SET  = "basic"   # "basic" | "technical" | "structural" | "full"
CONTEXT_LEN  = 60        # 训练和推理时的上下文长度
TRAIN_DAYS   = 60        # 用于训练 adapter 的历史天数（0 = 全量）
HORIZON      = 1         # 预测天数: 1 或 5
TEST_DAYS    = 60        # 回测评估天数

# 训练数据来源：
#   "single" — 只用目标股票自身的历史数据训练
#   "group"  — 用分组内所有股票的历史数据联合训练（需传入 group_dfs）
TRAIN_SOURCE = "single"

# 目标分组：Agent 可以修改这个列表来选择跑哪些指数
# 可用指数代码见 data/index_market.duckdb 的 index_info 表
# 常用：HS300（沪深300）、ZZ500（中证500）、ZZ1000（中证1000）
TARGET_GROUPS = ["HS300"]

# 每组随机抽样股票数（None = 全量，建议先用小样本快速验证）
SAMPLE_SIZE = 10

# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class AdapterWeights:
    coef: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    feature_names: List[str]
    context_len: int
    horizon_len: int
    stock_code: Optional[str] = None
    target_mode: str = "return"
    base_mode: str = "last_observed"


@dataclass
class ExperimentResult:
    symbol: str
    group: str
    win_rate: float    # HitRate / 100，来自回测
    roi: float         # 真实扣费累计收益率（小数口径）
    avg_return: float  # 真实扣费平均单期收益率（%）
    rmse: float
    horizon: int
    adapter_path: str
    train_source: str  # "single" | "group"
    status: str        # "ok" | "failed" | "no_data"
    sharpe: float = 0.0
    max_dd: float = 0.0
    excess_roi: float = 0.0
    ic: float = 0.0


# ---------------------------------------------------------------------------
# 主入口（evaluate.py 调用这里，不要改签名）
# ---------------------------------------------------------------------------

def run_experiment(
    df_target: pd.DataFrame,
    group: str,
    task_dir: Path,
    group_dfs: Optional[List[pd.DataFrame]] = None,
) -> ExperimentResult:
    """
    为单只股票运行完整实验：训练 adapter → 在目标股票上回测评估。

    Args:
        df_target:  目标股票的历史数据（由 evaluate.py 加载传入）
        group:      分组名称，仅用于记录
        task_dir:   本次实验的工作目录（存放 adapter.pth / history.csv）
        group_dfs:  TRAIN_SOURCE="group" 时，分组内所有股票的 DataFrame 列表

    训练数据来源由 TRAIN_SOURCE 控制：
      - "single": 只用 df_target 训练
      - "group":  用 group_dfs 联合训练（group_dfs 为 None 时降级为 single）
    评估永远针对 df_target。
    """
    symbol = str(df_target.attrs.get("symbol", "unknown"))
    adapter_path = task_dir / "adapter.pth"
    history_csv  = task_dir / "history.csv"

    try:
        if len(df_target) < CONTEXT_LEN + TEST_DAYS + HORIZON:
            return _failed(symbol, group, "no_data")

        df_target.to_csv(history_csv, index=False)

        # 严格切分训练段：排除最后 TEST_DAYS 天（所有回测 target 都落在最后 TEST_DAYS 天内），杜绝数据泄漏。
        df_train_target = _slice_train_frame(df_target)
        if TRAIN_SOURCE == "group" and group_dfs:
            train_group_dfs = [_slice_train_frame(gdf) for gdf in group_dfs]
            _train_from_group(train_group_dfs, adapter_path)
        else:
            _train_from_single(df_train_target, adapter_path)

        # 回测评估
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

        row      = stats_df.loc[stats_df["RMSE"].idxmin()]
        hit_rate = float(row["HitRate"])
        rmse     = float(row["RMSE"])
        avg_ret  = float(row.get("AvgRet", 0.0))
        cum_ret  = float(row.get("CumRet", 0.0))

        return ExperimentResult(
            symbol=symbol, group=group,
            win_rate=hit_rate / 100.0,
            # 使用真实扣费累计收益率（小数口径）替代旧版 1 - MAPE/100 伪 ROI
            roi=cum_ret / 100.0,
            avg_return=avg_ret,
            rmse=rmse, horizon=HORIZON,
            adapter_path=str(adapter_path),
            train_source=TRAIN_SOURCE, status="ok",
            sharpe=float(row.get("Sharpe", 0.0)),
            max_dd=float(row.get("MaxDD", 0.0)) / 100.0,
            excess_roi=float(row.get("ExcessCumRet", 0.0)) / 100.0,
            ic=float(row.get("IC", 0.0)),
        )

    except Exception as e:
        return _failed(symbol, group, f"failed: {e}")


# ---------------------------------------------------------------------------
# 训练逻辑（Agent 可修改）
# ---------------------------------------------------------------------------

def _slice_train_frame(df: pd.DataFrame) -> pd.DataFrame:
    """严格剔除最后 TEST_DAYS 行测试期数据，避免训练集看到测试期价格。"""
    if len(df) <= TEST_DAYS:
        return df.iloc[0:0].copy()
    return df.iloc[:-TEST_DAYS].copy()


def _train_from_single(df: pd.DataFrame, adapter_path: Path) -> None:
    """用目标股票自身历史数据（已剔除测试期）训练 adapter。"""
    df = df.tail(TRAIN_DAYS + CONTEXT_LEN + HORIZON) if TRAIN_DAYS else df
    _fit_adapter([df], adapter_path, stock_code=None)


def _train_from_group(group_dfs: List[pd.DataFrame], adapter_path: Path) -> None:
    """用分组内所有股票的历史数据（均已剔除测试期）联合训练 adapter。"""
    frames = [
        df.tail(TRAIN_DAYS + CONTEXT_LEN + HORIZON) if TRAIN_DAYS else df
        for df in group_dfs
        if len(df) >= CONTEXT_LEN + HORIZON + 10
    ]
    if not frames:
        raise RuntimeError("分组内所有股票数据均不足，无法训练 group adapter。")
    _fit_adapter(frames, adapter_path, stock_code=f"group:{len(frames)}stocks")


def _fit_adapter(frames: List[pd.DataFrame], adapter_path: Path, stock_code: Optional[str]) -> None:
    """从多个 DataFrame 提取样本并训练 adapter（收益率目标 + 显式 base_mode 对齐推理）。"""
    feature_names = get_feature_names(FEATURE_SET)
    ohlcv_cols    = ["open", "high", "low", "close", "volume"]
    samples, targets, base_preds, last_prices = [], [], [], []

    for df in frames:
        prices = df["value"].to_numpy(dtype=np.float32)
        ohlcv  = df[ohlcv_cols].to_numpy(dtype=np.float32) if all(c in df.columns for c in ohlcv_cols) else None
        n = len(prices) - CONTEXT_LEN - HORIZON + 1
        for i in range(max(0, n)):
            ctx        = prices[i: i + CONTEXT_LEN]
            last_p     = float(ctx[-1])
            target     = float(prices[i + CONTEXT_LEN + HORIZON - 1])
            if last_p <= 0 or target <= 0:
                continue
            base_pred  = last_p
            ohlcv_ctx  = ohlcv[i: i + CONTEXT_LEN] if ohlcv is not None else None
            feats      = FeatureExtractor.compute(ctx, base_pred, ohlcv_ctx, feature_names)

            samples.append(feats)
            targets.append(target)
            base_preds.append(base_pred)
            last_prices.append(last_p)

    if not samples:
        raise ValueError("无法生成训练样本，数据量不足。")

    X    = np.nan_to_num(np.array(samples,     dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y    = np.array(targets,     dtype=np.float32)
    base = np.array(base_preds,  dtype=np.float32)
    last = np.array(last_prices, dtype=np.float32)

    weights = train_linear_adapter(X, y, base, feature_names, stock_code, last_prices=last)
    _save_adapter(weights, str(adapter_path))


# ---------------------------------------------------------------------------
# 适配器训练（Agent 可修改：换模型、换正则化）
# ---------------------------------------------------------------------------

def train_linear_adapter(
    X: np.ndarray,
    y: np.ndarray,
    base: np.ndarray,
    feature_names: List[str],
    stock_code: Optional[str] = None,
    last_prices: Optional[np.ndarray] = None,
) -> AdapterWeights:
    """训练线性残差适配器（默认相对收益率目标 + 较强 L2 正则）。"""
    scaler    = StandardScaler()
    X_scaled  = scaler.fit_transform(X)
    raw_res   = np.asarray(y, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    if last_prices is not None:
        last = np.asarray(last_prices, dtype=np.float64)
        residuals = np.divide(raw_res, last, out=np.zeros_like(raw_res), where=np.abs(last) > 1e-8)
        residuals = np.clip(residuals, -0.5, 0.5)
        target_mode = "return"
    else:
        residuals = raw_res
        target_mode = "price_delta"

    model = Ridge(alpha=10.0, fit_intercept=True)
    model.fit(X_scaled, residuals)
    coef = np.append(model.coef_, model.intercept_).astype(np.float32)

    return AdapterWeights(
        coef=coef.astype(np.float32),
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
        feature_names=feature_names,
        context_len=CONTEXT_LEN,
        horizon_len=HORIZON,
        stock_code=stock_code,
        target_mode=target_mode,
        base_mode="last_observed",
    )


# ---------------------------------------------------------------------------
# 工具函数（固定，不需要修改）
# ---------------------------------------------------------------------------

def _save_adapter(weights: AdapterWeights, path: str) -> None:
    payload = {
        "adapter_coef": weights.coef,
        "scaler_mean":  weights.mean,
        "scaler_scale": weights.scale,
        "feature_names": weights.feature_names,
        "context_len":  weights.context_len,
        "horizon_len":  weights.horizon_len,
        "stock_code":   weights.stock_code,
        "target_mode":  weights.target_mode,
        "base_mode":    weights.base_mode,
    }
    if torch is not None:
        torch.save(payload, path)
    else:
        with open(path, "wb") as f:
            pickle.dump(payload, f)


def _failed(symbol: str, group: str, status: str) -> ExperimentResult:
    return ExperimentResult(
        symbol=symbol, group=group,
        win_rate=0.0, roi=0.0, avg_return=0.0, rmse=999.0,
        horizon=HORIZON, adapter_path="", train_source=TRAIN_SOURCE, status=status,
    )
