#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""回测验证与参数优化脚本（含交易成本、基准超额与多步非重叠复利）。"""

from __future__ import annotations

import argparse
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .modeling import 加载模型, 运行预测, 默认模型目录, load_advanced_model
from .providers import DataRequest, load_historical_data

DEFAULT_COST_BPS = 10.0
MAX_ABS_PERIOD_RETURN = 0.5
MAX_ABS_PERIOD_RETURN_MULTI = 0.8


def _sanitize_samples(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_baseline: np.ndarray,
    horizon: int,
):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_baseline = np.asarray(y_baseline, dtype=np.float64)
    limit = MAX_ABS_PERIOD_RETURN if horizon <= 1 else MAX_ABS_PERIOD_RETURN_MULTI
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.where(y_baseline > 0, y_true / y_baseline - 1.0, np.nan)
    valid = (
        np.isfinite(y_true)
        & np.isfinite(y_pred)
        & np.isfinite(y_baseline)
        & (y_baseline > 0)
        & (y_true > 0)
        & np.isfinite(ret)
        & (np.abs(ret) <= limit)
    )
    return y_true[valid], y_pred[valid], y_baseline[valid], int((~valid).sum())


def _net_returns(signals: np.ndarray, returns: np.ndarray, horizon: int, one_way_cost: float) -> np.ndarray:
    h = max(int(horizon), 1)
    n = len(signals)
    if n == 0:
        return np.array([], dtype=float)
    prev = np.zeros(n)
    nxt = np.zeros(n)
    if n > h:
        prev[h:] = signals[:-h]
        nxt[:-h] = signals[h:]
    entry = np.maximum(signals - prev, 0.0)
    exit_ = np.maximum(signals - nxt, 0.0)
    return signals * returns - one_way_cost * (entry + exit_)


def _compound(net: np.ndarray, horizon: int) -> float:
    h = max(int(horizon), 1)
    finals = [np.prod(1.0 + net[k::h]) - 1.0 for k in range(h) if len(net[k::h]) > 0]
    return float(np.mean(finals)) if finals else 0.0


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_baseline: Optional[np.ndarray] = None,
    horizon: int = 1,
    cost_bps: float = DEFAULT_COST_BPS,
) -> Dict[str, float]:
    """计算预测层 + 交易层评估指标（扣费、基准超额、多步非重叠复利）。"""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_baseline is None:
        if len(y_true) > 1:
            y_baseline = y_true[:-1]
            y_true = y_true[1:]
            y_pred = y_pred[1:]
        else:
            y_baseline = y_true.copy()

    y_true, y_pred, y_baseline, dropped = _sanitize_samples(y_true, y_pred, y_baseline, horizon)
    if len(y_true) == 0:
        return {
            "MAE": 0.0,
            "RMSE": 0.0,
            "MAPE": 0.0,
            "HitRate": 0.0,
            "DirHitRate": 0.0,
            "AvgRet": 0.0,
            "CumRet": 0.0,
            "GrossAvgRet": 0.0,
            "GrossCumRet": 0.0,
            "BenchAvgRet": 0.0,
            "BenchCumRet": 0.0,
            "ExcessAvgRet": 0.0,
            "ExcessCumRet": 0.0,
            "IC": 0.0,
            "Sharpe": 0.0,
            "MaxDD": 0.0,
            "TradeCount": 0.0,
            "DroppedSamples": float(dropped),
        }

    eps = 1e-8
    h = max(int(horizon), 1)
    one_way = float(cost_bps) / 1e4

    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ape = np.abs(y_true - y_pred)
    mape = float(np.mean(np.divide(ape, y_true, out=np.zeros_like(ape), where=y_true != 0)) * 100)

    diff_true = y_true - y_baseline
    diff_pred = y_pred - y_baseline
    true_dir = np.where(np.abs(diff_true) > eps, np.sign(diff_true), 0)
    pred_dir = np.where(np.abs(diff_pred) > eps, np.sign(diff_pred), 0)
    hit_rate = float(np.mean(true_dir == pred_dir) * 100)
    moved = true_dir != 0
    dir_hit_rate = float(np.mean(true_dir[moved] == pred_dir[moved]) * 100) if moved.any() else 0.0

    returns = np.divide(diff_true, y_baseline, out=np.zeros_like(diff_true), where=np.abs(y_baseline) > eps)
    pred_returns = np.divide(diff_pred, y_baseline, out=np.zeros_like(diff_pred), where=np.abs(y_baseline) > eps)
    signals = (diff_pred > eps).astype(float)

    net = _net_returns(signals, returns, h, one_way)
    gross = _net_returns(signals, returns, h, 0.0)
    bench = _net_returns(np.ones_like(signals), returns, h, one_way)

    avg_ret = float(np.mean(net) * 100)
    cum_ret = float(_compound(net, h) * 100)
    bench_avg = float(np.mean(bench) * 100)
    bench_cum = float(_compound(bench, h) * 100)

    if len(returns) >= 3 and np.std(pred_returns) > eps and np.std(returns) > eps:
        ic = float(pd.Series(pred_returns).corr(pd.Series(returns), method="spearman"))
        if not np.isfinite(ic):
            ic = 0.0
    else:
        ic = 0.0

    # 风险与换手指标：按非重叠子序列计算年化夏普与最大回撤
    sub_sharpes = []
    sub_mdds = []
    ann_factor = np.sqrt(252.0 / h)
    for k in range(h):
        sub = net[k::h]
        if len(sub) >= 2:
            sd = float(np.std(sub, ddof=1))
            sub_sharpes.append(float(np.mean(sub) / sd * ann_factor) if sd > eps else 0.0)
        if len(sub) >= 1:
            eq = np.cumprod(1.0 + sub)
            peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
            dd = eq / peak - 1.0
            sub_mdds.append(float(np.min(dd)) * 100.0)
    sharpe = float(np.mean(sub_sharpes)) if sub_sharpes else 0.0
    max_dd = float(np.mean(sub_mdds)) if sub_mdds else 0.0
    prev_sig = np.zeros_like(signals)
    if len(signals) > h:
        prev_sig[h:] = signals[:-h]
    trade_count = float(np.sum(np.abs(signals - prev_sig) > 0.5))

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "HitRate": hit_rate,
        "DirHitRate": dir_hit_rate,
        "AvgRet": avg_ret,
        "CumRet": cum_ret,
        "GrossAvgRet": float(np.mean(gross) * 100),
        "GrossCumRet": float(_compound(gross, h) * 100),
        "BenchAvgRet": bench_avg,
        "BenchCumRet": bench_cum,
        "ExcessAvgRet": avg_ret - bench_avg,
        "ExcessCumRet": cum_ret - bench_cum,
        "IC": ic,
        "Sharpe": sharpe,
        "MaxDD": max_dd,
        "TradeCount": trade_count,
        "DroppedSamples": float(dropped),
    }


def run_backtest(
    symbol: str,
    provider: str,
    start_date: str,
    end_date: str,
    context_lengths: List[int],
    horizon: int = 5,
    test_days: int = 20,
    adapter_path: Optional[str] = None,
    input_csv: Optional[str] = None,
    duckdb_path: Optional[str] = None,
    cost_bps: float = DEFAULT_COST_BPS,
):
    """运行滚动回测（严格使用 horizon 步目标价，返回扣费交易指标与基准超额）。"""
    print(f"开始为 {symbol} 运行回测验证 (Provider: {provider}, horizon={horizon})...")

    h = max(int(horizon), 1)
    max_context = max(context_lengths)
    req = DataRequest(
        symbol=symbol,
        provider=provider,
        start=start_date,
        end=end_date,
        kline=True if adapter_path else False,
        input_csv=input_csv,
        value_column="value" if provider == "local" else "close",
        duckdb_path=duckdb_path,
    )
    df = load_historical_data(req)

    if len(df) < max_context + test_days + h - 1:
        print(f"数据量不足：需要至少 {max_context + test_days + h - 1} 天，实际仅有 {len(df)} 天。")
        return None

    for col in ("value", "open", "high", "low", "close"):
        if col in df.columns:
            df.loc[pd.to_numeric(df[col], errors="coerce") <= 0, col] = np.nan
    df = df.ffill().bfill()

    prices = df["value"].to_numpy(dtype=np.float32)

    model_dir = 默认模型目录()
    if adapter_path:
        model = load_advanced_model(model_dir, adapter_path)
        ohlcv_cols = ["open", "high", "low", "close", "volume"]
        ohlcv_data = df[ohlcv_cols].to_numpy(dtype=np.float32) if all(c in df.columns for c in ohlcv_cols) else None
    else:
        model = 加载模型(model_dir)
        ohlcv_data = None

    all_stats = []

    # 所有测试样本的 target = prices[i + h - 1] 恰好落在最后 test_days 天：
    # [len(prices) - test_days, len(prices))，从而只要训练数据截断到 iloc[:-test_days] 就绝对无泄漏。
    start_idx = len(prices) - test_days - h + 1
    end_idx = len(prices) - h + 1

    for clen in context_lengths:
        preds = []
        actuals = []
        baselines = []

        for i in range(max(clen, start_idx), end_idx):
            context = prices[i - clen : i]
            target = float(prices[i + h - 1])
            baseline = float(prices[i - 1])

            if adapter_path:
                ohlcv_context = [ohlcv_data[i - clen : i]] if ohlcv_data is not None else None
                pts, _ = model.forecast(
                    inputs=[context.astype(np.float32)],
                    horizon=h,
                    ohlcv_inputs=ohlcv_context,
                )
                pred_val = float(pts[0, h - 1])
            else:
                pts, _ = 运行预测(model, context.astype(np.float32), clen, h)
                pred_val = float(pts[h - 1])

            preds.append(pred_val)
            actuals.append(target)
            baselines.append(baseline)

        metrics = calculate_metrics(
            np.asarray(actuals, dtype=np.float64),
            np.asarray(preds, dtype=np.float64),
            y_baseline=np.asarray(baselines, dtype=np.float64),
            horizon=h,
            cost_bps=cost_bps,
        )
        metrics["ContextLen"] = clen
        all_stats.append(metrics)

    stats_df = pd.DataFrame(all_stats)
    print(f"\n回测结果汇总 (T+{h} 预测与交易指标):")
    print(stats_df.to_string(index=False))

    best_clen = stats_df.loc[stats_df["RMSE"].idxmin(), "ContextLen"]
    print(f"\n建议：对于 {symbol}，最优上下文长度为 {int(best_clen)} (基于最小 RMSE)。")

    return stats_df


def main():
    parser = argparse.ArgumentParser(description="TimesFM 滚动回测工具")
    parser.add_argument("--symbol", type=str, required=True, help="股票代码")
    parser.add_argument("--provider", type=str, default="duckdb", help="数据源 (local / duckdb)")
    parser.add_argument("--start", type=str, default="2023-01-01", help="开始日期")
    parser.add_argument("--test-days", type=int, default=20, help="回测天数")
    parser.add_argument("--horizon", type=int, default=5, help="预测步长")
    parser.add_argument("--adapter", type=str, help="适配器路径 (可选)")
    parser.add_argument("--input-csv", type=str, help="本地 CSV 数据路径 (配合 --provider local)")
    parser.add_argument("--duckdb-path", type=str, help="DuckDB 文件路径 (market.duckdb)")
    parser.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS, help="单边交易成本(bp)，默认 10bp")

    args = parser.parse_args()

    context_lengths = [30, 60, 90, 128, 256, 512]
    run_backtest(
        symbol=args.symbol,
        provider=args.provider,
        start_date=args.start,
        end_date="2026-03-10",
        context_lengths=context_lengths,
        horizon=args.horizon,
        test_days=args.test_days,
        adapter_path=args.adapter,
        input_csv=args.input_csv,
        duckdb_path=args.duckdb_path,
        cost_bps=args.cost_bps,
    )


if __name__ == "__main__":
    main()
