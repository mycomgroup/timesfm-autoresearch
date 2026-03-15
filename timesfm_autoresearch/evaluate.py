"""
evaluate.py — 固定评估器（不修改）。

职责：
  1. 从 DuckDB 加载数据（写死数据源，experiment.py 不关心数据）
  2. 调用 experiment.run_experiment，处理超时
  3. 计算 ROI_Score，返回 StockResult
"""

from __future__ import annotations

import signal
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pandas as pd

from timesfm_cn_forecast.providers import DataRequest, load_historical_data
from timesfm_cn_forecast.score import calculate_roi_score
from timesfm_autoresearch.experiment import ExperimentResult, run_experiment

# 写死数据路径，experiment.py 不需要关心
_DUCKDB_PATH = "data/market.duckdb"


@dataclass
class StockResult:
    symbol: str
    group: str
    roi_score: float
    roi: float
    win_rate: float
    horizon: int
    avg_return: float
    rmse: float
    status: str         # "keep" | "eval_failed" | "timeout" | "no_data"
    description: str


# ---------------------------------------------------------------------------
# 数据加载（内部，固定）
# ---------------------------------------------------------------------------

def _load_stock(symbol: str) -> Optional[pd.DataFrame]:
    """从 DuckDB 加载单只股票数据，失败返回 None。"""
    try:
        req = DataRequest(
            provider="duckdb",
            symbol=symbol,
            duckdb_path=_DUCKDB_PATH,
            kline=True,
            value_column="close",
        )
        df = load_historical_data(req)
        if df.empty:
            return None
        df.attrs["symbol"] = symbol
        return df
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 单只股票评估
# ---------------------------------------------------------------------------

def evaluate_stock(
    symbol: str,
    group: str,
    task_dir: Path,
    group_symbols: Optional[List[str]] = None,
    timeout_seconds: int = 600,
) -> StockResult:
    """
    评估单只股票。

    1. 加载 symbol 的历史数据
    2. 若 group_symbols 不为空，加载分组数据（供 group 训练模式使用）
    3. 调用 experiment.run_experiment，处理超时
    4. 计算 ROI_Score，返回 StockResult
    """
    task_dir.mkdir(parents=True, exist_ok=True)

    # 加载目标股票数据
    df_target = _load_stock(symbol)
    if df_target is None:
        return _make_result(symbol, group, None, "no_data", "load failed")

    # 加载分组数据（仅 group 模式需要）
    group_dfs: Optional[List[pd.DataFrame]] = None
    if group_symbols:
        group_dfs = [df for sym in group_symbols if (df := _load_stock(sym)) is not None]

    # 超时保护
    def _timeout_handler(signum, frame):
        raise TimeoutError(f"timeout after {timeout_seconds}s")

    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout_seconds)
    try:
        result: ExperimentResult = run_experiment(
            df_target=df_target,
            group=group,
            task_dir=task_dir,
            group_dfs=group_dfs,
        )
    except TimeoutError:
        return _make_result(symbol, group, None, "timeout", "experiment timed out")
    finally:
        signal.alarm(0)

    if result.status != "ok":
        mapped = "no_data" if result.status == "no_data" else "eval_failed"
        return _make_result(symbol, group, None, mapped, result.status)

    roi_score = calculate_roi_score(
        roi=result.roi,
        win_rate=result.win_rate,
        horizon=result.horizon,
        train_source=result.train_source,
    )

    return StockResult(
        symbol=symbol, group=group,
        roi_score=roi_score, roi=result.roi,
        win_rate=result.win_rate, horizon=result.horizon,
        avg_return=result.avg_return, rmse=result.rmse,
        status="keep",
        description=f"train_source={result.train_source}",
    )


# ---------------------------------------------------------------------------
# 分组批量评估
# ---------------------------------------------------------------------------

def evaluate_group(
    symbols: List[str],
    group: str,
    base_task_dir: Path,
    group_symbols: Optional[List[str]] = None,
    timeout_seconds: int = 600,
) -> List[StockResult]:
    """对一个 group 内所有股票逐只评估，返回结果列表。"""
    results = []
    for sym in symbols:
        task_dir = base_task_dir / group / sym
        r = evaluate_stock(
            symbol=sym,
            group=group,
            task_dir=task_dir,
            group_symbols=group_symbols,
            timeout_seconds=timeout_seconds,
        )
        results.append(r)
    return results


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def _make_result(
    symbol: str, group: str,
    result: Optional[ExperimentResult],
    status: str, description: str,
) -> StockResult:
    return StockResult(
        symbol=symbol, group=group,
        roi_score=0.0, roi=0.0, win_rate=0.0,
        horizon=1, avg_return=0.0, rmse=999.0,
        status=status, description=description,
    )
