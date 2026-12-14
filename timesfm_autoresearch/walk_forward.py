#!/usr/bin/env python3
"""
Walk-Forward 多窗口样本外验证与抗过拟合压力测试模块。

功能：
  1. 严格 Purged Walk-Forward 滚动切分（默认 5 个不重叠 40 日测试折 = 200 交易日样本外）
  2. 支持 A 股次日开盘执行（T+1 Open）+ 涨跌停/停牌成交约束 + 1x/2x/3x 成本压力测试
  3. 对等权组合样本外日收益做 Block Bootstrap 95% 置信区间检验 + Leave-One-Stock-Out 敏感性分析
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from timesfm_cn_forecast.config import MARKET_DUCKDB
from timesfm_cn_forecast.features import FeatureExtractor, get_feature_names
from timesfm_cn_forecast.providers import DataRequest, load_historical_data
from timesfm_cn_forecast.setup import get_group_symbols


@dataclass(frozen=True)
class StrategySpec:
    name: str
    feature_set: str
    train_source: str  # "single" | "group"
    train_days: int    # 0 = expanding window
    alpha: float
    context_len: int = 60
    horizon: int = 1


def _load_group_frames(group: str, min_days: int = 200) -> Dict[str, pd.DataFrame]:
    symbols = get_group_symbols(group, min_days=min_days)
    frames: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        req = DataRequest(
            provider="duckdb",
            symbol=sym,
            duckdb_path=MARKET_DUCKDB,
            kline=True,
            value_column="close",
        )
        df = load_historical_data(req)
        if not df.empty:
            for col in ("value", "open", "high", "low", "close"):
                if col in df.columns:
                    df.loc[pd.to_numeric(df[col], errors="coerce") <= 0, col] = np.nan
            df = df.ffill().bfill()
            frames[sym] = df.reset_index(drop=True)
    return frames


def _extract_samples(
    df: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    context_len: int,
    horizon: int,
    feature_names: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """从 df[start_idx:end_idx] 提取 (X, y_return)，严格保证 target 索引 < end_idx。"""
    prices = df["value"].to_numpy(dtype=np.float32)
    ohlcv_cols = ["open", "high", "low", "close", "volume"]
    ohlcv = df[ohlcv_cols].to_numpy(dtype=np.float32) if all(c in df.columns for c in ohlcv_cols) else None

    xs, ys = [], []
    first_i = max(start_idx, 0)
    last_i = end_idx - context_len - horizon + 1
    for i in range(first_i, max(first_i, last_i)):
        ctx = prices[i : i + context_len]
        last_p = float(ctx[-1])
        target = float(prices[i + context_len + horizon - 1])
        if last_p <= 0 or target <= 0:
            continue
        ret = (target - last_p) / last_p
        if abs(ret) > 0.5:
            continue
        ohlcv_ctx = ohlcv[i : i + context_len] if ohlcv is not None else None
        feats = FeatureExtractor.compute(ctx, last_p, ohlcv_ctx, feature_names)
        xs.append(feats)
        ys.append(ret)

    if not xs:
        return np.empty((0, len(feature_names)), dtype=np.float32), np.empty((0,), dtype=np.float64)
    X = np.nan_to_num(np.asarray(xs, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.clip(np.asarray(ys, dtype=np.float64), -0.5, 0.5)
    return X, y


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[StandardScaler, Ridge]:
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(X_s, y)
    return scaler, model


def _simulate_stock_series(
    df: pd.DataFrame,
    signals: Dict[int, float],
    pred_rets: Dict[int, float],
    exec_mode: str = "t1_open",
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    """
    按指定执行口径模拟单只股票日收益序列。
    - close:    t 日收盘出信号，按 t 日收盘 -> t+1 日收盘结算
    - t1_open:  t 日收盘出信号，按 t+1 日开盘成交 -> t+2 日开盘结算，带涨跌停/停牌成交过滤
    """
    closes = df["close"].to_numpy(dtype=np.float64)
    opens = df["open"].to_numpy(dtype=np.float64)
    vols = df["volume"].to_numpy(dtype=np.float64)
    dates = df["date"].to_numpy()
    one_way = cost_bps / 1e4

    rows = []
    pos = 0.0
    sorted_idx = sorted(signals.keys())
    for t in sorted_idx:
        desired = float(signals[t])
        pred_r = float(pred_rets[t])
        if exec_mode == "close":
            if t + 1 >= len(closes):
                continue
            raw_ret = closes[t + 1] / closes[t] - 1.0 if closes[t] > 0 else 0.0
            new_pos = desired
            trade_dt = dates[t + 1]
        else:
            # T+1 开盘调仓，持有至 T+2 开盘
            if t + 2 >= len(opens):
                continue
            prev_c = closes[t]
            o1, o2 = opens[t + 1], opens[t + 2]
            v1 = vols[t + 1]
            # 停牌或一字涨跌停（开盘相对昨收波动 >= 9.8%）则无法调仓，维持原仓位
            gap_ret = (o1 / prev_c - 1.0) if prev_c > 0 else 0.0
            untradable = (v1 <= 0) or (desired > pos and gap_ret >= 0.098) or (desired < pos and gap_ret <= -0.098)
            new_pos = pos if untradable else desired
            raw_ret = (o2 / o1 - 1.0) if o1 > 0 else 0.0
            trade_dt = dates[t + 1]

        if not np.isfinite(raw_ret) or abs(raw_ret) > 0.5:
            raw_ret = 0.0
        turnover = abs(new_pos - pos)
        net_ret = new_pos * raw_ret - one_way * turnover
        rows.append((trade_dt, net_ret, raw_ret, pred_r, turnover, new_pos))
        pos = new_pos

    return pd.DataFrame(rows, columns=["date", "net_ret", "bench_ret", "pred_ret", "turnover", "pos"])


def _calc_portfolio_stats(daily_net: np.ndarray, daily_bench: np.ndarray) -> Dict[str, float]:
    n = len(daily_net)
    if n == 0:
        return {"CumRet": 0.0, "BenchCumRet": 0.0, "ExcessCumRet": 0.0, "Sharpe": 0.0, "MaxDD": 0.0, "WinRate": 0.0}
    eq = np.cumprod(1.0 + daily_net)
    beq = np.cumprod(1.0 + daily_bench)
    cum = float(eq[-1] - 1.0) * 100.0
    bcum = float(beq[-1] - 1.0) * 100.0
    sd = float(np.std(daily_net, ddof=1)) if n >= 2 else 0.0
    sharpe = float(np.mean(daily_net) / sd * np.sqrt(252.0)) if sd > 1e-12 else 0.0
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(np.min(eq / peak - 1.0)) * 100.0
    win = float(np.mean(daily_net > 0)) * 100.0
    return {
        "CumRet": cum,
        "BenchCumRet": bcum,
        "ExcessCumRet": cum - bcum,
        "Sharpe": sharpe,
        "MaxDD": mdd,
        "WinRate": win,
    }


def _block_bootstrap_excess(
    daily_net: np.ndarray,
    daily_bench: np.ndarray,
    block_size: int = 5,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """对日超额收益做定长 Block Bootstrap，检验年化超额收益是否显著大于 0。"""
    ex = daily_net - daily_bench
    n = len(ex)
    if n < block_size:
        return {"mean_ann_excess": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    max_start = n - block_size
    boot_ann = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        sample = np.concatenate([ex[s : s + block_size] for s in starts])[:n]
        boot_ann[b] = float(np.mean(sample) * 252.0 * 100.0)
    return {
        "mean_ann_excess": float(np.mean(ex) * 252.0 * 100.0),
        "ci_low": float(np.percentile(boot_ann, 2.5)),
        "ci_high": float(np.percentile(boot_ann, 97.5)),
        "p_value": float(np.mean(boot_ann <= 0.0)),
    }


def run_walk_forward(
    group: str = "HS300",
    n_folds: int = 5,
    fold_days: int = 40,
    specs: Optional[List[StrategySpec]] = None,
) -> None:
    frames = _load_group_frames(group)
    if not frames:
        raise RuntimeError(f"未加载到 {group} 数据")

    symbols = sorted(frames.keys())
    min_len = min(len(df) for df in frames.values())
    total_oos = n_folds * fold_days
    oos_start = min_len - total_oos - 2  # 留出 T+2 开盘结算空间
    if oos_start < 120:
        raise ValueError(f"历史长度不足：{min_len} 天，无法划分 {n_folds}×{fold_days} 折样本外。")

    if specs is None:
        specs = [
            StrategySpec("S1_Orig_Single_Basic_60d",  "basic",   "single", 60,  10.0),
            StrategySpec("S2_Single_FullV2_120d",     "full_v2", "single", 120, 50.0),
            StrategySpec("S3_Group_Basic_Expanding",  "basic",   "group",  0,   50.0),
            StrategySpec("S4_Group_FullV2_Expanding", "full_v2", "group",  0,   100.0),
        ]

    print(f"=== Purged Walk-Forward 样本外验证 ({group}, {len(symbols)} 只股票, {n_folds} 折 × {fold_days} 天 = {total_oos} 交易日) ===")
    sample_df = frames[symbols[0]]
    print(f"数据区间: {sample_df['date'].iloc[0].strftime('%Y-%m-%d')} ~ {sample_df['date'].iloc[-1].strftime('%Y-%m-%d')}")
    print(f"样本外起点: {sample_df['date'].iloc[oos_start].strftime('%Y-%m-%d')}\n")

    exec_scenarios = [
        ("close_10bp",   "close",   10.0),
        ("t1_open_10bp", "t1_open", 10.0),
        ("t1_open_20bp", "t1_open", 20.0),
        ("t1_open_30bp", "t1_open", 30.0),
    ]

    summary_rows = []
    for spec in specs:
        feat_names = get_feature_names(spec.feature_set)
        # 为每只股票收集全部 5 折的样本外信号（严格逐折重训，绝不使用未来数据）
        stock_signals: Dict[str, Dict[int, float]] = {s: {} for s in symbols}
        stock_preds: Dict[str, Dict[int, float]] = {s: {} for s in symbols}

        for fold in range(n_folds):
            f_start = oos_start + fold * fold_days
            f_end = f_start + fold_days
            # Purged gap = horizon，确保训练目标价严格在 f_start 之前
            train_end = f_start - spec.horizon
            train_start = max(0, train_end - (spec.train_days + spec.context_len + spec.horizon)) if spec.train_days > 0 else 0

            if spec.train_source == "group":
                Xs, ys = [], []
                for sym in symbols:
                    X_i, y_i = _extract_samples(frames[sym], train_start, train_end, spec.context_len, spec.horizon, feat_names)
                    if len(X_i) > 0:
                        Xs.append(X_i)
                        ys.append(y_i)
                scaler, model = _fit_ridge(np.vstack(Xs), np.concatenate(ys), spec.alpha)
                fold_models = {sym: (scaler, model) for sym in symbols}
            else:
                fold_models = {}
                for sym in symbols:
                    X_i, y_i = _extract_samples(frames[sym], train_start, train_end, spec.context_len, spec.horizon, feat_names)
                    fold_models[sym] = _fit_ridge(X_i, y_i, spec.alpha)

            # 在当前折 f_start .. f_end-1 逐日生成信号
            for sym in symbols:
                df = frames[sym]
                prices = df["value"].to_numpy(dtype=np.float32)
                ohlcv = df[["open", "high", "low", "close", "volume"]].to_numpy(dtype=np.float32)
                sc, mdl = fold_models[sym]
                for t in range(f_start, f_end):
                    ctx = prices[t - spec.context_len + 1 : t + 1]
                    ohlcv_ctx = ohlcv[t - spec.context_len + 1 : t + 1]
                    feats = FeatureExtractor.compute(ctx, float(ctx[-1]), ohlcv_ctx, feat_names)
                    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).reshape(1, -1)
                    pred_ret = float(mdl.predict(sc.transform(feats))[0])
                    stock_preds[sym][t] = pred_ret
                    stock_signals[sym][t] = 1.0 if pred_ret > 1e-8 else 0.0

        # 评估不同执行与成本情景
        for sc_name, exec_mode, bps in exec_scenarios:
            per_stock_dfs = {}
            ics = []
            turnovers = []
            for sym in symbols:
                sdf = _simulate_stock_series(frames[sym], stock_signals[sym], stock_preds[sym], exec_mode=exec_mode, cost_bps=bps)
                per_stock_dfs[sym] = sdf.set_index("date")
                if len(sdf) >= 5 and sdf["pred_ret"].std() > 1e-12 and sdf["bench_ret"].std() > 1e-12:
                    ic = float(sdf["pred_ret"].corr(sdf["bench_ret"], method="spearman"))
                    if np.isfinite(ic):
                        ics.append(ic)
                turnovers.append(float(sdf["turnover"].mean()))

            # 等权组合日收益
            net_mat = pd.concat([d["net_ret"].rename(s) for s, d in per_stock_dfs.items()], axis=1).fillna(0.0)
            ben_mat = pd.concat([d["bench_ret"].rename(s) for s, d in per_stock_dfs.items()], axis=1).fillna(0.0)
            port_net = net_mat.mean(axis=1).to_numpy()
            port_ben = ben_mat.mean(axis=1).to_numpy()
            st = _calc_portfolio_stats(port_net, port_ben)

            # 仅对主压力口径 t1_open_10bp 计算 Bootstrap / LOSO / 分折胜率
            boot_p = np.nan
            boot_ci = ""
            loso_min_sh = np.nan
            folds_beat = ""
            if sc_name == "t1_open_10bp":
                bt = _block_bootstrap_excess(port_net, port_ben)
                boot_p = bt["p_value"]
                boot_ci = f"[{bt['ci_low']:+.1f}%, {bt['ci_high']:+.1f}%]"
                loso_sharpes = []
                for drop_sym in symbols:
                    keep_cols = [s for s in symbols if s != drop_sym]
                    sub_net = net_mat[keep_cols].mean(axis=1).to_numpy()
                    sub_ben = ben_mat[keep_cols].mean(axis=1).to_numpy()
                    loso_sharpes.append(_calc_portfolio_stats(sub_net, sub_ben)["Sharpe"])
                loso_min_sh = float(min(loso_sharpes))
                # 分折跑赢基准折数
                beat_cnt = 0
                for fk in range(n_folds):
                    s0, s1 = fk * fold_days, (fk + 1) * fold_days
                    fst = _calc_portfolio_stats(port_net[s0:s1], port_ben[s0:s1])
                    if fst["ExcessCumRet"] > 0:
                        beat_cnt += 1
                folds_beat = f"{beat_cnt}/{n_folds}"

            summary_rows.append({
                "Strategy": spec.name,
                "Scenario": sc_name,
                "CumRet%": round(st["CumRet"], 2),
                "Bench%": round(st["BenchCumRet"], 2),
                "Excess%": round(st["ExcessCumRet"], 2),
                "Sharpe": round(st["Sharpe"], 2),
                "MaxDD%": round(st["MaxDD"], 2),
                "MeanIC": round(float(np.mean(ics)) if ics else 0.0, 3),
                "DailyTurn": round(float(np.mean(turnovers)), 3),
                "FoldsBeat": folds_beat,
                "LOSO_MinSh": round(loso_min_sh, 2) if np.isfinite(loso_min_sh) else "",
                "Boot_p": round(boot_p, 3) if np.isfinite(boot_p) else "",
                "Boot_AnnEx_95CI": boot_ci,
            })

    res_df = pd.DataFrame(summary_rows)
    print(res_df.to_string(index=False))
    res_df.to_csv("/tmp/outputs/walk_forward_summary.csv", index=False)
    print("\n完整汇总已保存至 /tmp/outputs/walk_forward_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="HS300")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold-days", type=int, default=40)
    args = parser.parse_args()
    run_walk_forward(group=args.group, n_folds=args.folds, fold_days=args.fold_days)
