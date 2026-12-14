#!/usr/bin/env python3
"""
严谨抗过拟合迭代验证：
- 30 只真实沪深 300 成分股 × 200 交易日样本外（5 折 × 40 天）
- 严格区分 验证集（前 3 折 = 120 天）与 锁定样本外 Holdout（后 2 折 = 80 天）
- 全部采用 T+1 开盘执行 + 涨跌停/停牌成交约束 + 10bp/20bp/30bp 成本压力测试 + Block Bootstrap
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from timesfm_cn_forecast.features import FeatureExtractor, get_feature_names
from timesfm_autoresearch.walk_forward import (
    _block_bootstrap_excess,
    _calc_portfolio_stats,
    _load_group_frames,
)


def _align_universe(frames: Dict[str, pd.DataFrame]) -> Tuple[pd.DatetimeIndex, Dict[str, pd.DataFrame]]:
    """按共同交易日对齐全部股票，确保截面无日期错位。"""
    common_dates = None
    for df in frames.values():
        ds = pd.DatetimeIndex(df["date"])
        common_dates = ds if common_dates is None else common_dates.intersection(ds)
    common_dates = common_dates.sort_values()
    aligned = {}
    for sym, df in frames.items():
        sub = df.set_index("date").loc[common_dates].reset_index()
        aligned[sym] = sub
    return common_dates, aligned


def _build_panel(
    aligned: Dict[str, pd.DataFrame],
    symbols: List[str],
    feature_names: List[str],
    context_len: int,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    预计算完整面板，避免重复特征计算：
      X_panel: (T, N, F)
      y_ret:   (T, N)  未来 horizon 日收益率 (close[t+h]/close[t] - 1)
      o_ret:   (T, N)  T+1 开盘到 T+2 开盘单日收益率
      untradable_buy:  (T, N)  T+1 停牌或一字涨停无法买入
      untradable_sell: (T, N)  T+1 停牌或一字跌停无法卖出
    """
    T = len(aligned[symbols[0]])
    N = len(symbols)
    F = len(feature_names)
    X_panel = np.full((T, N, F), np.nan, dtype=np.float32)
    y_ret = np.full((T, N), np.nan, dtype=np.float64)
    o_ret = np.zeros((T, N), dtype=np.float64)
    ut_buy = np.zeros((T, N), dtype=bool)
    ut_sell = np.zeros((T, N), dtype=bool)

    for j, sym in enumerate(symbols):
        df = aligned[sym]
        closes = df["close"].to_numpy(dtype=np.float64)
        opens = df["open"].to_numpy(dtype=np.float64)
        vols = df["volume"].to_numpy(dtype=np.float64)
        prices32 = closes.astype(np.float32)
        ohlcv32 = df[["open", "high", "low", "close", "volume"]].to_numpy(dtype=np.float32)

        for t in range(context_len - 1, T):
            ctx = prices32[t - context_len + 1 : t + 1]
            ohlcv_ctx = ohlcv32[t - context_len + 1 : t + 1]
            X_panel[t, j, :] = FeatureExtractor.compute(ctx, float(ctx[-1]), ohlcv_ctx, feature_names)
            if t + horizon < T and closes[t] > 0:
                r = closes[t + horizon] / closes[t] - 1.0
                if abs(r) <= 0.8:
                    y_ret[t, j] = r
            if t + 2 < T and opens[t + 1] > 0 and closes[t] > 0:
                r_o = opens[t + 2] / opens[t + 1] - 1.0
                o_ret[t, j] = r_o if abs(r_o) <= 0.5 else 0.0
                gap = opens[t + 1] / closes[t] - 1.0
                v1 = vols[t + 1]
                ut_buy[t, j] = (v1 <= 0) or (gap >= 0.098)
                ut_sell[t, j] = (v1 <= 0) or (gap <= -0.098)

    X_panel = np.nan_to_num(X_panel, nan=0.0, posinf=0.0, neginf=0.0)
    return X_panel, y_ret, o_ret, ut_buy, ut_sell


def _simulate_weights(
    target_w: np.ndarray,
    o_ret: np.ndarray,
    ut_buy: np.ndarray,
    ut_sell: np.ndarray,
    t_start: int,
    t_end: int,
    cost_bps: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """按目标权重矩阵 target_w[t, j] 在 T+1 开盘执行模拟，返回组合日净收益、基准日收益和日均单边换手。"""
    N = target_w.shape[1]
    one_way = cost_bps / 1e4
    w = np.zeros(N, dtype=np.float64)
    net_list, bench_list, turn_list = [], [], []

    for t in range(t_start, t_end):
        des = target_w[t].copy()
        new_w = des.copy()
        # 涨停/停牌无法加仓，跌停/停牌无法减仓
        for j in range(N):
            if des[j] > w[j] and ut_buy[t, j]:
                new_w[j] = w[j]
            elif des[j] < w[j] and ut_sell[t, j]:
                new_w[j] = w[j]
        # 若因涨跌停约束导致总权重超 1，按比例缩放可调部分（简化处理：裁剪到 <= 1）
        s_w = float(np.sum(new_w))
        if s_w > 1.0:
            new_w = new_w / s_w

        turnover = float(np.sum(np.abs(new_w - w))) / 2.0  # 单边换手口径（买+卖/2）
        # 双边交易成本 = one_way * sum(|new_w - w|)
        cost = one_way * float(np.sum(np.abs(new_w - w)))
        port_r = float(np.dot(new_w, o_ret[t])) - cost
        bench_r = float(np.mean(o_ret[t]))
        net_list.append(port_r)
        bench_list.append(bench_r)
        turn_list.append(turnover)
        w = new_w

    return np.asarray(net_list), np.asarray(bench_list), float(np.mean(turn_list))


def _cs_zscore(X_slice: np.ndarray) -> np.ndarray:
    """横截面逐日标准化 (T, N, F) -> (T, N, F)。"""
    mu = np.mean(X_slice, axis=1, keepdims=True)
    sd = np.std(X_slice, axis=1, keepdims=True)
    return np.clip(np.divide(X_slice - mu, sd, out=np.zeros_like(X_slice), where=sd > 1e-8), -3.0, 3.0)


def main() -> None:
    frames = _load_group_frames("HS300", min_days=300)
    dates, aligned = _align_universe(frames)
    symbols = sorted(aligned.keys())
    T = len(dates)
    N = len(symbols)
    context_len = 60

    n_folds = 5
    fold_days = 40
    total_oos = n_folds * fold_days
    oos_start = T - total_oos - 2
    val_end = oos_start + 3 * fold_days       # Folds 1-3 (120d)
    holdout_start = val_end                   # Folds 4-5 (80d)
    holdout_end = oos_start + total_oos

    print(f"=== 30 只沪深 300 真实数据抗过拟合迭代验证 (T={T}, N={N}) ===")
    print(f"对齐区间: {dates[0].strftime('%Y-%m-%d')} ~ {dates[-1].strftime('%Y-%m-%d')}")
    print(f"验证集 (Folds 1-3, 120d): {dates[oos_start].strftime('%Y-%m-%d')} ~ {dates[val_end-1].strftime('%Y-%m-%d')}")
    print(f"锁定样本外 Holdout (Folds 4-5, 80d): {dates[holdout_start].strftime('%Y-%m-%d')} ~ {dates[holdout_end-1].strftime('%Y-%m-%d')}\n")

    feat_full = get_feature_names("full_v2")
    # 预计算 h=1 与 h=5 两个面板
    X1, y1, o_ret, ut_buy, ut_sell = _build_panel(aligned, symbols, feat_full, context_len, horizon=1)
    X5, y5, _, _, _ = _build_panel(aligned, symbols, feat_full, context_len, horizon=5)
    X5_cs = _cs_zscore(X5)

    # 等权市场净值用于 H3 趋势过滤（仅使用 <= t 日收盘价，绝无前视）
    close_mat = np.column_stack([aligned[s]["close"].to_numpy(dtype=np.float64) for s in symbols])
    mkt_idx = np.mean(close_mat / close_mat[0:1, :], axis=1)
    mkt_ma60 = pd.Series(mkt_idx).rolling(60, min_periods=20).mean().to_numpy()
    mkt_ma20 = pd.Series(mkt_idx).rolling(20, min_periods=10).mean().to_numpy()

    def build_weights(mode: str) -> np.ndarray:
        W = np.zeros((T, N), dtype=np.float64)
        for fold in range(n_folds):
            f_start = oos_start + fold * fold_days
            f_end = f_start + fold_days

            if mode == "H0_Daily_Single_Binary":
                # 对照基线：单股 120d Ridge(50), h=1, 每日二元信号等权
                train_end = f_start - 1
                train_start = max(context_len - 1, train_end - 120)
                for j in range(N):
                    X_tr = X1[train_start:train_end, j, :]
                    y_tr = y1[train_start:train_end, j]
                    mask = np.isfinite(y_tr)
                    sc = StandardScaler()
                    mdl = Ridge(alpha=50.0).fit(sc.fit_transform(X_tr[mask]), y_tr[mask])
                    preds = mdl.predict(sc.transform(X1[f_start:f_end, j, :]))
                    W[f_start:f_end, j] = np.where(preds > 0.0, 1.0 / N, 0.0)

            elif mode == "H1_Weekly_Pooled_Deadband":
                # 周频换仓 (每5天), 池化 Ridge(200), h=5, 预测收益 > +0.5% 才持有
                train_end = f_start - 5
                train_start = context_len - 1
                X_tr = X5[train_start:train_end].reshape(-1, len(feat_full))
                y_tr = y5[train_start:train_end].reshape(-1)
                mask = np.isfinite(y_tr)
                sc = StandardScaler()
                mdl = Ridge(alpha=200.0).fit(sc.fit_transform(X_tr[mask]), y_tr[mask])
                cur_w = np.zeros(N, dtype=np.float64)
                for t in range(f_start, f_end):
                    if (t - f_start) % 5 == 0:
                        preds = mdl.predict(sc.transform(X5[t]))
                        sel = preds > 0.005
                        cur_w = np.where(sel, 1.0 / max(int(sel.sum()), 1), 0.0) if sel.any() else np.zeros(N)
                    W[t] = cur_w

            elif mode in ("H2_Weekly_CS_Top20Pct", "H3_Weekly_CS_Top20Pct_Trend"):
                # 周频换仓, 截面标准化特征预测相对超额收益 (y - cs_mean), 持有 Top 20% (6只)
                train_end = f_start - 5
                train_start = context_len - 1
                y_ex = y5[train_start:train_end] - np.nanmean(y5[train_start:train_end], axis=1, keepdims=True)
                X_tr = X5_cs[train_start:train_end].reshape(-1, len(feat_full))
                y_tr = y_ex.reshape(-1)
                mask = np.isfinite(y_tr)
                mdl = Ridge(alpha=500.0).fit(X_tr[mask], y_tr[mask])
                top_k = max(1, int(round(N * 0.2)))
                cur_w = np.zeros(N, dtype=np.float64)
                for t in range(f_start, f_end):
                    if (t - f_start) % 5 == 0:
                        scores = mdl.predict(X5_cs[t])
                        top_idx = np.argsort(scores)[-top_k:]
                        cur_w = np.zeros(N, dtype=np.float64)
                        cur_w[top_idx] = 1.0 / top_k
                        if mode == "H3_Weekly_CS_Top20Pct_Trend":
                            # 仅看 <= t 日市场均线：强趋势满仓，弱势降仓至 30%
                            if mkt_idx[t] < mkt_ma60[t] and mkt_idx[t] < mkt_ma20[t]:
                                cur_w *= 0.3
                    W[t] = cur_w
        return W

    modes = [
        "H0_Daily_Single_Binary",
        "H1_Weekly_Pooled_Deadband",
        "H2_Weekly_CS_Top20Pct",
        "H3_Weekly_CS_Top20Pct_Trend",
    ]

    val_rows = []
    hold_rows = []
    for mode in modes:
        W = build_weights(mode)
        # 1) 验证集 (Folds 1-3, 120d)
        v_net10, v_ben10, v_turn = _simulate_weights(W, o_ret, ut_buy, ut_sell, oos_start, val_end, 10.0)
        v_net30, _, _ = _simulate_weights(W, o_ret, ut_buy, ut_sell, oos_start, val_end, 30.0)
        vs10 = _calc_portfolio_stats(v_net10, v_ben10)
        vs30 = _calc_portfolio_stats(v_net30, v_ben10)
        vbt = _block_bootstrap_excess(v_net10, v_ben10)
        val_rows.append({
            "Strategy": mode,
            "Val_10bp%": round(vs10["CumRet"], 2),
            "Val_Ex10%": round(vs10["ExcessCumRet"], 2),
            "Val_Ex30%": round(vs30["ExcessCumRet"], 2),
            "Val_Sharpe": round(vs10["Sharpe"], 2),
            "Val_MaxDD%": round(vs10["MaxDD"], 2),
            "DailyTurn": round(v_turn, 3),
            "Val_Boot_p": round(vbt["p_value"], 3),
        })

        # 2) 锁定样本外 Holdout (Folds 4-5, 80d) + 10/20/30bp 压力测试
        h_net10, h_ben10, h_turn = _simulate_weights(W, o_ret, ut_buy, ut_sell, holdout_start, holdout_end, 10.0)
        h_net20, _, _ = _simulate_weights(W, o_ret, ut_buy, ut_sell, holdout_start, holdout_end, 20.0)
        h_net30, _, _ = _simulate_weights(W, o_ret, ut_buy, ut_sell, holdout_start, holdout_end, 30.0)
        hs10 = _calc_portfolio_stats(h_net10, h_ben10)
        hs20 = _calc_portfolio_stats(h_net20, h_ben10)
        hs30 = _calc_portfolio_stats(h_net30, h_ben10)
        hbt = _block_bootstrap_excess(h_net10, h_ben10)
        hold_rows.append({
            "Strategy": mode,
            "Hold_10bp%": round(hs10["CumRet"], 2),
            "Bench%": round(hs10["BenchCumRet"], 2),
            "Hold_Ex10%": round(hs10["ExcessCumRet"], 2),
            "Hold_Ex20%": round(hs20["ExcessCumRet"], 2),
            "Hold_Ex30%": round(hs30["ExcessCumRet"], 2),
            "Hold_Sharpe": round(hs10["Sharpe"], 2),
            "Hold_MaxDD%": round(hs10["MaxDD"], 2),
            "DailyTurn": round(h_turn, 3),
            "Hold_Boot_p": round(hbt["p_value"], 3),
        })

    print("--- 阶段 A：验证集表现 (Folds 1-3, 120 交易日, T+1 开盘) ---")
    vdf = pd.DataFrame(val_rows)
    print(vdf.to_string(index=False))
    print("\n--- 阶段 B：锁定样本外 Holdout 表现 (Folds 4-5, 80 交易日, T+1 开盘) ---")
    hdf = pd.DataFrame(hold_rows)
    print(hdf.to_string(index=False))

    vdf.to_csv("/tmp/outputs/iter_val_summary.csv", index=False)
    hdf.to_csv("/tmp/outputs/iter_holdout_summary.csv", index=False)


if __name__ == "__main__":
    main()
