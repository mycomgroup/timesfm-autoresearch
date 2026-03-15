"""
evaluate.py — 固定评估器（不修改）。

调用 experiment.run_experiment，处理超时，计算 ROI_Score，返回 StockResult。
"""

from __future__ import annotations

import signal
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from timesfm_cn_forecast.score import calculate_roi_score
from timesfm_autoresearch.experiment import ExperimentResult, run_experiment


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


def evaluate_stock(
    symbol: str,
    group: str,
    task_dir: Path,
    duckdb_path: str = "data/market.duckdb",
    group_symbols: Optional[List[str]] = None,
    timeout_seconds: int = 600,
) -> StockResult:
    """调用 experiment.run_experiment，计算 ROI_Score，返回 StockResult。超时自动标记。"""
    task_dir.mkdir(parents=True, exist_ok=True)

    def _timeout_handler(signum, frame):
        raise TimeoutError(f"evaluate_stock timeout after {timeout_seconds}s")

    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout_seconds)
    try:
        result: ExperimentResult = run_experiment(
            symbol=symbol,
            group=group,
            task_dir=task_dir,
            duckdb_path=duckdb_path,
            group_symbols=group_symbols,
        )
    except TimeoutError:
        return StockResult(
            symbol=symbol, group=group, roi_score=0.0, roi=0.0,
            win_rate=0.0, horizon=1, avg_return=0.0, rmse=999.0,
            status="timeout", description="experiment timed out",
        )
    finally:
        signal.alarm(0)

    if result.status != "ok":
        status_map = {"no_data": "no_data"}
        mapped = status_map.get(result.status, "eval_failed")
        return StockResult(
            symbol=symbol, group=group, roi_score=0.0, roi=0.0,
            win_rate=0.0, horizon=result.horizon, avg_return=0.0, rmse=result.rmse,
            status=mapped, description=result.status,
        )

    roi_score = calculate_roi_score(
        roi=result.roi,
        win_rate=result.win_rate,
        horizon=result.horizon,
        train_source=result.train_source,
    )

    return StockResult(
        symbol=symbol,
        group=group,
        roi_score=roi_score,
        roi=result.roi,
        win_rate=result.win_rate,
        horizon=result.horizon,
        avg_return=result.avg_return,
        rmse=result.rmse,
        status="keep",
        description=f"train_source={result.train_source}, adapter={result.adapter_path}",
    )


def evaluate_group(
    symbols: List[str],
    group: str,
    base_task_dir: Path,
    duckdb_path: str = "data/market.duckdb",
    group_symbols: Optional[List[str]] = None,
    timeout_seconds: int = 600,
) -> List[StockResult]:
    """对一个 group 内所有股票逐只评估。"""
    results = []
    for sym in symbols:
        task_dir = base_task_dir / group / sym
        r = evaluate_stock(
            symbol=sym,
            group=group,
            task_dir=task_dir,
            duckdb_path=duckdb_path,
            group_symbols=group_symbols,
            timeout_seconds=timeout_seconds,
        )
        results.append(r)
    return results
