#!/usr/bin/env python3
"""零样本基线评估：不训练 adapter，直接用原始 TimesFM 模型回测。"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from timesfm_cn_forecast.backtest import run_backtest
from timesfm_cn_forecast.config import MARKET_DUCKDB, INDEX_DUCKDB
from timesfm_cn_forecast.setup import get_group_symbols
from timesfm_autoresearch.log import init_log, append_result, write_top_k_csv, print_top_k_table
from timesfm_autoresearch.evaluate import StockResult


def _backtest_zero_shot(symbol: str, test_days: int, context_len: int, horizon: int) -> StockResult:
    try:
        stats_df = run_backtest(
            symbol=symbol,
            provider="duckdb",
            start_date="2000-01-01",
            end_date="2099-01-01",
            context_lengths=[context_len],
            horizon=horizon,
            test_days=test_days,
            adapter_path=None,
            duckdb_path=MARKET_DUCKDB,
        )
        if stats_df is None or stats_df.empty:
            return _failed(symbol, "empty")

        row      = stats_df.loc[stats_df["RMSE"].idxmin()]
        hit_rate = float(row["HitRate"]) / 100.0
        rmse     = float(row["RMSE"])
        avg_ret  = float(row.get("AvgRet", 0.0))
        cum_ret  = float(row.get("CumRet", 0.0))
        roi      = cum_ret / 100.0

        from timesfm_cn_forecast.score import calculate_roi_score
        roi_score = calculate_roi_score(
            roi=roi,
            win_rate=hit_rate,
            horizon=horizon,
            train_source="single",
            sharpe=float(row["Sharpe"]) if "Sharpe" in row else None,
            max_dd=float(row["MaxDD"]) / 100.0 if "MaxDD" in row else None,
            excess_roi=float(row["ExcessCumRet"]) / 100.0 if "ExcessCumRet" in row else None,
        )

        return StockResult(
            symbol=symbol, group="zero_shot",
            roi_score=roi_score, roi=roi,
            win_rate=hit_rate, horizon=horizon,
            avg_return=avg_ret, rmse=rmse,
            status="keep", description=f"zero_shot context={context_len}",
        )
    except Exception as e:
        return _failed(symbol, f"error: {e}")


def _failed(symbol: str, desc: str) -> StockResult:
    return StockResult(
        symbol=symbol, group="zero_shot",
        roi_score=0.0, roi=0.0, win_rate=0.0,
        horizon=1, avg_return=0.0, rmse=999.0,
        status="eval_failed", description=desc,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot baseline runner")
    parser.add_argument("--group",        type=str, required=True, help="指数代码，如 HS300")
    parser.add_argument("--sample-size",  type=int, default=10,    help="随机抽样股票数")
    parser.add_argument("--context-len",  type=int, default=60,    help="上下文长度")
    parser.add_argument("--horizon",      type=int, default=1,     help="预测步长 (1 或 5)")
    parser.add_argument("--test-days",    type=int, default=20,    help="回测天数")
    parser.add_argument("--min-days",     type=int, default=200,   help="最少历史天数")
    parser.add_argument("--output-dir",   type=str, default="outputs/baseline", help="输出目录")
    parser.add_argument("--log",          type=str, default="results.tsv", help="日志文件路径")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    init_log(args.log)

    symbols = get_group_symbols(args.group, min_days=args.min_days)
    if not symbols:
        print(f"未找到 {args.group} 的成分股，退出。")
        return

    random.seed(42)
    eval_symbols = random.sample(symbols, min(args.sample_size, len(symbols)))
    print(f"\n[{args.group}] 零样本基线评估：{len(eval_symbols)} 只股票")
    print(f"context_len={args.context_len}  horizon={args.horizon}  test_days={args.test_days}\n")

    results = []
    for sym in eval_symbols:
        r = _backtest_zero_shot(sym, args.test_days, args.context_len, args.horizon)
        print(f"  {sym}: status={r.status}  roi_score={r.roi_score:.4f}  win_rate={r.win_rate:.2f}")
        append_result(args.log, r)
        results.append(r)

    print_top_k_table(results, k=10)

    csv_path = output_dir / f"baseline_{args.group}_h{args.horizon}.csv"
    write_top_k_csv(results, str(csv_path), k=len(results))
    print(f"\n结果已保存至 {csv_path}")


if __name__ == "__main__":
    main()
