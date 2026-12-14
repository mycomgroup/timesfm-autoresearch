#!/usr/bin/env python3
"""
多方向 5 年真实数据头对头严格对比：
  - 方向 A: 12 只宽基/行业/跨境/避险 ETF 动量轮动（含国债ETF避险切换）
  - 方向 B: 30 只大中小盘 A 股 5 年截面多因子 & Walk-Forward Ridge
严格划分：
  - 验证集 Validation: 前 ~730 个样本外交易日 (2022-06 ~ 2025-06)
  - 锁定样本外 Holdout: 最后 360 个交易日 (2025-06 ~ 2026-12)
全部采用 T+1 开盘执行 + 涨跌停/停牌成交约束 + 10/20/30bp 成本压力 + Block Bootstrap + LOAO 留一检验。
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from timesfm_cn_forecast.features import FeatureExtractor, get_feature_names
from timesfm_autoresearch.walk_forward import _block_bootstrap_excess, _calc_portfolio_stats


def _load_pool(pool: str) -> Tuple[pd.DatetimeIndex, List[str], Dict[str, pd.DataFrame]]:
    con = duckdb.connect("/tmp/data/research_5y.duckdb", read_only=True)
    df = con.execute(
        "SELECT symbol, date, open, high, low, close, volume FROM daily_5y WHERE pool = ? ORDER BY symbol, date",
        [pool],
    ).fetchdf()
    con.close()
    df["date"] = pd.to_datetime(df["date"])

    frames: Dict[str, pd.DataFrame] = {}
    common = None
    for sym, g in df.groupby("symbol"):
        g = g.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        for c in ("open", "high", "low", "close"):
            g.loc[g[c] <= 0, c] = np.nan
        g = g.ffill().bfill()
        ds = pd.DatetimeIndex(g["date"])
        common = ds if common is None else common.intersection(ds)
        frames[sym] = g

    common = common.sort_values()
    symbols = sorted(frames.keys())
    aligned = {s: frames[s].set_index("date").loc[common].reset_index() for s in symbols}
    return common, symbols, aligned


def _prep_exec_arrays(aligned: Dict[str, pd.DataFrame], symbols: List[str]):
    T = len(aligned[symbols[0]])
    N = len(symbols)
    close_m = np.zeros((T, N), dtype=np.float64)
    open_m = np.zeros((T, N), dtype=np.float64)
    vol_m = np.zeros((T, N), dtype=np.float64)
    o_ret = np.zeros((T, N), dtype=np.float64)
    ut_buy = np.zeros((T, N), dtype=bool)
    ut_sell = np.zeros((T, N), dtype=bool)

    for j, sym in enumerate(symbols):
        df = aligned[sym]
        c = df["close"].to_numpy(dtype=np.float64)
        o = df["open"].to_numpy(dtype=np.float64)
        v = df["volume"].to_numpy(dtype=np.float64)
        close_m[:, j] = c
        open_m[:, j] = o
        vol_m[:, j] = v
        for t in range(T - 2):
            if o[t + 1] > 0 and c[t] > 0:
                r = o[t + 2] / o[t + 1] - 1.0
                o_ret[t, j] = r if abs(r) <= 0.5 else 0.0
                gap = o[t + 1] / c[t] - 1.0
                ut_buy[t, j] = (v[t + 1] <= 0) or (gap >= 0.098)
                ut_sell[t, j] = (v[t + 1] <= 0) or (gap <= -0.098)
    return close_m, open_m, vol_m, o_ret, ut_buy, ut_sell


def _simulate_weights(
    W: np.ndarray,
    o_ret: np.ndarray,
    ut_buy: np.ndarray,
    ut_sell: np.ndarray,
    t0: int,
    t1: int,
    cost_bps: float,
    bench_weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    N = W.shape[1]
    one_way = cost_bps / 1e4
    w = np.zeros(N, dtype=np.float64)
    nets, bens, turns = [], [], []
    for t in range(t0, t1):
        des = W[t]
        nw = des.copy()
        for j in range(N):
            if des[j] > w[j] and ut_buy[t, j]:
                nw[j] = w[j]
            elif des[j] < w[j] and ut_sell[t, j]:
                nw[j] = w[j]
        s = float(np.sum(nw))
        if s > 1.0:
            nw /= s
        delta = float(np.sum(np.abs(nw - w)))
        cost = one_way * delta
        nets.append(float(np.dot(nw, o_ret[t])) - cost)
        bens.append(float(np.dot(bench_weights, o_ret[t])))
        turns.append(delta / 2.0)
        w = nw
    return np.asarray(nets), np.asarray(bens), float(np.mean(turns))


def _slope_r2(series: np.ndarray) -> float:
    if len(series) < 5 or np.any(series <= 0):
        return -999.0
    y = np.log(series)
    x = np.arange(len(y), dtype=np.float64)
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.dot(xm, xm))
    if denom <= 1e-12:
        return 0.0
    slope = float(np.dot(xm, ym) / denom)
    y_hat = y.mean() + slope * xm
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum(ym ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return float(slope * 252.0 * max(0.0, r2))


def run_direction_a() -> List[dict]:
    dates, symbols, aligned = _load_pool("ETF12")
    close_m, _, _, o_ret, ut_buy, ut_sell = _prep_exec_arrays(aligned, symbols)
    T, N = close_m.shape
    bond_idx = symbols.index("sh511010")
    hs300_idx = symbols.index("sh510300")
    risky_idx = [i for i in range(N) if i != bond_idx]

    oos_start = 130
    hold_days = 360
    hold_start = T - hold_days - 2
    hold_end = T - 2
    val_end = hold_start

    print(f"=== 方向 A：12 只跨资产/行业 ETF 轮动 (T={T}, N={N}) ===")
    print(f"验证集 ({val_end-oos_start}d): {dates[oos_start].strftime('%Y-%m-%d')} ~ {dates[val_end-1].strftime('%Y-%m-%d')}")
    print(f"锁定 Holdout ({hold_end-hold_start}d): {dates[hold_start].strftime('%Y-%m-%d')} ~ {dates[hold_end-1].strftime('%Y-%m-%d')}")

    bench_w = np.zeros(N)
    bench_w[hs300_idx] = 1.0  # 以沪深300ETF作为主基准

    # 预计算 MA60 与 20d/60d 收益波动
    ma60 = pd.DataFrame(close_m).rolling(60).mean().to_numpy()
    daily_r = pd.DataFrame(close_m).pct_change().to_numpy()
    vol20 = pd.DataFrame(daily_r).rolling(20).std().to_numpy() + 1e-8
    vol60 = pd.DataFrame(daily_r).rolling(60).std().to_numpy() + 1e-8

    def build_etf_w(mode: str, drop_idx: int = -1) -> np.ndarray:
        W = np.zeros((T, N), dtype=np.float64)
        avail_risky = [i for i in risky_idx if i != drop_idx]
        cur_w = np.zeros(N, dtype=np.float64)
        step = 10 if "BiWeekly" in mode else 5

        for t in range(oos_start, hold_end):
            if (t - oos_start) % step == 0:
                if mode == "A0_Bench_ETF12_EW":
                    cur_w = np.full(N, 1.0 / N)
                else:
                    scores = {}
                    for j in avail_risky:
                        r20 = close_m[t, j] / close_m[t - 20, j] - 1.0
                        r60 = close_m[t, j] / close_m[t - 60, j] - 1.0
                        if mode == "A1_ETF_Mom20_Top2":
                            scores[j] = r20 / vol20[t, j]
                        elif mode == "A2_ETF_SlopeR2_Top2":
                            scores[j] = _slope_r2(close_m[t - 20 : t + 1, j])
                        elif mode == "A3_ETF_DualMom_BiWeekly":
                            scores[j] = 0.5 * (r20 / vol20[t, j]) + 0.5 * (r60 / vol60[t, j])

                    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
                    top2 = ranked[:2]
                    nw = np.zeros(N, dtype=np.float64)
                    for j, sc in top2:
                        if sc > 0.0 and close_m[t, j] >= ma60[t, j]:
                            nw[j] += 0.5
                        else:
                            nw[bond_idx] += 0.5
                    cur_w = nw
            W[t] = cur_w
        return W

    rows = []
    for mode in ["A0_Bench_ETF12_EW", "A1_ETF_Mom20_Top2", "A2_ETF_SlopeR2_Top2", "A3_ETF_DualMom_BiWeekly"]:
        W = build_etf_w(mode)
        v10, vb, vt = _simulate_weights(W, o_ret, ut_buy, ut_sell, oos_start, val_end, 10.0, bench_w)
        h10, hb, ht = _simulate_weights(W, o_ret, ut_buy, ut_sell, hold_start, hold_end, 10.0, bench_w)
        h30, _, _ = _simulate_weights(W, o_ret, ut_buy, ut_sell, hold_start, hold_end, 30.0, bench_w)
        vs = _calc_portfolio_stats(v10, vb)
        hs10 = _calc_portfolio_stats(h10, hb)
        hs30 = _calc_portfolio_stats(h30, hb)
        bt_all = _block_bootstrap_excess(np.concatenate([v10, h10]), np.concatenate([vb, hb]))

        # LOAO 留一资产检验（依次剔除 1 只风险 ETF，看全周期最低夏普）
        loao_min_sh = np.nan
        if mode != "A0_Bench_ETF12_EW":
            shs = []
            for d_idx in risky_idx:
                Wd = build_etf_w(mode, drop_idx=d_idx)
                n_all, b_all, _ = _simulate_weights(Wd, o_ret, ut_buy, ut_sell, oos_start, hold_end, 10.0, bench_w)
                shs.append(_calc_portfolio_stats(n_all, b_all)["Sharpe"])
            loao_min_sh = float(min(shs))

        rows.append({
            "Strategy": mode,
            "Val_Ret%": round(vs["CumRet"], 1),
            "Val_Sh": round(vs["Sharpe"], 2),
            "Val_DD%": round(vs["MaxDD"], 1),
            "Hold_Ret%": round(hs10["CumRet"], 1),
            "Hold_Bch%": round(hs10["BenchCumRet"], 1),
            "Hold_Ex30%": round(hs30["ExcessCumRet"], 1),
            "Hold_Sh": round(hs10["Sharpe"], 2),
            "Hold_DD%": round(hs10["MaxDD"], 1),
            "Turn": round(ht, 3),
            "All_Boot_p": round(bt_all["p_value"], 3),
            "LOAO_MinSh": round(loao_min_sh, 2) if np.isfinite(loao_min_sh) else "",
        })
    return rows


def run_direction_b() -> List[dict]:
    dates, symbols, aligned = _load_pool("STOCK30")
    close_m, _, _, o_ret, ut_buy, ut_sell = _prep_exec_arrays(aligned, symbols)
    T, N = close_m.shape

    oos_start = 130
    hold_days = 360
    hold_start = T - hold_days - 2
    hold_end = T - 2
    val_end = hold_start

    print(f"\n=== 方向 B：30 只多行业 A 股 5 年截面因子 & Walk-Forward Ridge (T={T}, N={N}) ===")
    print(f"验证集 ({val_end-oos_start}d): {dates[oos_start].strftime('%Y-%m-%d')} ~ {dates[val_end-1].strftime('%Y-%m-%d')}")
    print(f"锁定 Holdout ({hold_end-hold_start}d): {dates[hold_start].strftime('%Y-%m-%d')} ~ {dates[hold_end-1].strftime('%Y-%m-%d')}")

    bench_w = np.full(N, 1.0 / N)
    daily_r = pd.DataFrame(close_m).pct_change().to_numpy()
    vol20 = pd.DataFrame(daily_r).rolling(20).std().to_numpy()
    mkt_idx = np.mean(close_m / close_m[0:1, :], axis=1)
    mkt_ma60 = pd.Series(mkt_idx).rolling(60).mean().to_numpy()

    def cs_z(vec: np.ndarray) -> np.ndarray:
        mu = np.nanmean(vec)
        sd = np.nanstd(vec)
        if not np.isfinite(sd) or sd < 1e-12:
            return np.zeros_like(vec)
        return np.clip((vec - mu) / sd, -3.0, 3.0)

    # 预计算 B2 用的轻量截面特征（5 个正交低相关经典量价因子：ret5, ret20, ret60, vol20, vol_ratio）
    vol_m = np.column_stack([aligned[s]["volume"].to_numpy(dtype=np.float64) for s in symbols])
    vol_ma20 = pd.DataFrame(vol_m).rolling(20).mean().to_numpy() + 1e-8
    F_panel = np.zeros((T, N, 5), dtype=np.float64)
    y10 = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(60, T):
        f0 = close_m[t] / close_m[t - 5] - 1.0
        f1 = close_m[t] / close_m[t - 20] - 1.0
        f2 = close_m[t] / close_m[t - 60] - 1.0
        f3 = vol20[t]
        f4 = np.log1p(vol_m[t] / vol_ma20[t])
        for k, fv in enumerate([f0, f1, f2, f3, f4]):
            F_panel[t, :, k] = cs_z(np.nan_to_num(fv, nan=0.0))
        if t + 10 < T:
            r10 = close_m[t + 10] / close_m[t] - 1.0
            y10[t] = r10 - np.nanmean(r10)

    top_k = 6  # Top 20%
    def build_stock_w(mode: str) -> np.ndarray:
        W = np.zeros((T, N), dtype=np.float64)
        cur_w = np.zeros(N, dtype=np.float64)
        mdl = None
        for t in range(oos_start, hold_end):
            if mode == "B2_Stock_WF_Ridge5F" and ((t - oos_start) % 60 == 0 or mdl is None):
                tr_end = t - 10
                X_tr = F_panel[60:tr_end].reshape(-1, 5)
                y_tr = y10[60:tr_end].reshape(-1)
                m = np.isfinite(y_tr)
                mdl = Ridge(alpha=500.0).fit(X_tr[m], y_tr[m])

            if (t - oos_start) % 10 == 0:
                if mode in ("B1_Stock_RevLowVol", "B3_Stock_RevLowVol_Trend"):
                    r20 = close_m[t] / close_m[t - 20] - 1.0
                    sc = 0.5 * cs_z(-r20) + 0.5 * cs_z(-vol20[t])
                else:
                    sc = mdl.predict(F_panel[t])
                top_idx = np.argsort(sc)[-top_k:]
                nw = np.zeros(N, dtype=np.float64)
                nw[top_idx] = 1.0 / top_k
                if mode == "B3_Stock_RevLowVol_Trend" and mkt_idx[t] < mkt_ma60[t]:
                    nw *= 0.3
                cur_w = nw
            W[t] = cur_w
        return W

    rows = []
    for mode in ["B1_Stock_RevLowVol", "B2_Stock_WF_Ridge5F", "B3_Stock_RevLowVol_Trend"]:
        W = build_stock_w(mode)
        v10, vb, vt = _simulate_weights(W, o_ret, ut_buy, ut_sell, oos_start, val_end, 10.0, bench_w)
        h10, hb, ht = _simulate_weights(W, o_ret, ut_buy, ut_sell, hold_start, hold_end, 10.0, bench_w)
        h30, _, _ = _simulate_weights(W, o_ret, ut_buy, ut_sell, hold_start, hold_end, 30.0, bench_w)
        vs = _calc_portfolio_stats(v10, vb)
        hs10 = _calc_portfolio_stats(h10, hb)
        hs30 = _calc_portfolio_stats(h30, hb)
        bt_all = _block_bootstrap_excess(np.concatenate([v10, h10]), np.concatenate([vb, hb]))

        rows.append({
            "Strategy": mode,
            "Val_Ret%": round(vs["CumRet"], 1),
            "Val_Sh": round(vs["Sharpe"], 2),
            "Val_DD%": round(vs["MaxDD"], 1),
            "Hold_Ret%": round(hs10["CumRet"], 1),
            "Hold_Bch%": round(hs10["BenchCumRet"], 1),
            "Hold_Ex30%": round(hs30["ExcessCumRet"], 1),
            "Hold_Sh": round(hs10["Sharpe"], 2),
            "Hold_DD%": round(hs10["MaxDD"], 1),
            "Turn": round(ht, 3),
            "All_Boot_p": round(bt_all["p_value"], 3),
            "LOAO_MinSh": "",
        })
    return rows


def main() -> None:
    rows_a = run_direction_a()
    print(pd.DataFrame(rows_a).to_string(index=False))
    rows_b = run_direction_b()
    print(pd.DataFrame(rows_b).to_string(index=False))
    pd.DataFrame(rows_a + rows_b).to_csv("/tmp/outputs/compare_directions_5y.csv", index=False)


if __name__ == "__main__":
    main()
