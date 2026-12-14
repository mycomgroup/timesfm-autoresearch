from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from timesfm_cn_forecast.backtest import calculate_metrics
from timesfm_cn_forecast.modeling import (
    AdapterWeights,
    BASE_MODE_LAST_OBSERVED,
    BASE_MODE_TIMESFM,
    LinearAdapter,
    TARGET_MODE_RETURN,
    AdvancedStockModel,
    load_advanced_model,
)
from timesfm_cn_forecast.score import calculate_group_score, calculate_roi_score
from timesfm_autoresearch import experiment as exp
from timesfm_autoresearch.walk_forward import (
    _block_bootstrap_excess,
    _calc_portfolio_stats,
    _extract_samples,
    _simulate_stock_series,
)


class EdgeCasesAndRefactorsTests(unittest.TestCase):
    # --- 1. modeling.py boundary tests ---
    def test_last_observed_skips_base_model_and_saves_load_cycle(self) -> None:
        rng = np.random.default_rng(7)
        prices = 30.0 + np.cumsum(rng.normal(0.0, 0.5, size=150)).astype(np.float32)
        df = pd.DataFrame({"value": np.maximum(prices, 1.0)})
        with tempfile.TemporaryDirectory() as tmp:
            pth = Path(tmp) / "adapter.pth"
            exp._fit_adapter([df], pth, stock_code="edge_test")
            adv = load_advanced_model(model_dir=None, adapter_path=str(pth))
            self.assertIsNone(adv.base_model)
            pts, qts = adv.forecast(inputs=[df["value"].to_numpy()[-exp.CONTEXT_LEN :]], horizon=exp.HORIZON)
            self.assertEqual(pts.shape, (1, exp.HORIZON))
            self.assertEqual(qts.shape, (1, exp.HORIZON, 3))
            self.assertTrue(np.all(np.isfinite(pts)))

    def test_timesfm_mode_without_base_model_raises(self) -> None:
        w = AdapterWeights(
            coef=np.array([0.0, 0.0], dtype=np.float32),
            mean=np.array([0.0], dtype=np.float32),
            scale=np.array([1.0], dtype=np.float32),
            feature_names=["pct_change"],
            context_len=10,
            horizon_len=1,
            target_mode=TARGET_MODE_RETURN,
            base_mode=BASE_MODE_TIMESFM,
        )
        m = AdvancedStockModel(base_model=None, adapter=LinearAdapter(w))
        with self.assertRaises(RuntimeError):
            m.forecast(inputs=[np.linspace(10.0, 11.0, 10, dtype=np.float32)], horizon=1)
        with self.assertRaises(ValueError):
            m.forecast(inputs=[np.linspace(10.0, 11.0, 10, dtype=np.float32)], horizon=0)

    # --- 2. score.py boundary tests ---
    def test_score_no_group_bias_and_risk_penalties(self) -> None:
        s_single = calculate_roi_score(0.05, 0.55, 1, "single", sharpe=1.2, max_dd=-0.08, excess_roi=0.03)
        s_group = calculate_roi_score(0.05, 0.55, 1, "group", sharpe=1.2, max_dd=-0.08, excess_roi=0.03)
        self.assertEqual(s_single, s_group)

        # MaxDD 无论正负号都应惩罚分数
        s_dd_neg = calculate_roi_score(0.05, 0.55, 1, "single", sharpe=1.0, max_dd=-0.10, excess_roi=0.05)
        s_dd_pos = calculate_roi_score(0.05, 0.55, 1, "single", sharpe=1.0, max_dd=0.10, excess_roi=0.05)
        self.assertEqual(s_dd_neg, s_dd_pos)
        s_no_dd = calculate_roi_score(0.05, 0.55, 1, "single", sharpe=1.0, max_dd=0.0, excess_roi=0.05)
        self.assertLess(s_dd_neg, s_no_dd)

        # Sharpe 截断在 [-3, 3]
        s_sh3 = calculate_roi_score(0.0, 0.5, 1, "single", sharpe=3.0, max_dd=0.0, excess_roi=0.0)
        s_sh99 = calculate_roi_score(0.0, 0.5, 1, "single", sharpe=99.0, max_dd=0.0, excess_roi=0.0)
        self.assertEqual(s_sh3, s_sh99)

        # 非法参数校验
        with self.assertRaises(ValueError):
            calculate_roi_score(0.1, 1.2, 1)
        with self.assertRaises(ValueError):
            calculate_roi_score(0.1, 0.5, 3)
        with self.assertRaises(ValueError):
            calculate_roi_score(0.1, 0.5, 1, "invalid")

        # 空分组统计
        self.assertEqual(calculate_group_score([])["count"], 0)
        self.assertEqual(calculate_group_score([0.1, 0.3])["median"], 0.2)

    # --- 3. backtest.py boundary tests ---
    def test_backtest_metrics_edge_cases(self) -> None:
        # 全 NaN / 零价 / 极端跳变样本
        m_empty = calculate_metrics(np.array([np.nan, 0.0]), np.array([1.0, 1.0]), np.array([1.0, 0.0]))
        self.assertEqual(m_empty["CumRet"], 0.0)
        self.assertEqual(m_empty["Sharpe"], 0.0)
        self.assertEqual(m_empty["MaxDD"], 0.0)

        # 常数价格序列（零波动）不应产生 NaN
        flat = np.full(15, 10.0)
        m_flat = calculate_metrics(flat, flat + 0.1, y_baseline=flat, horizon=1, cost_bps=10.0)
        for k, v in m_flat.items():
            self.assertTrue(np.isfinite(v), f"{k} is not finite: {v}")
        self.assertEqual(m_flat["IC"], 0.0)

        # 成本单调性：cost_bps 越高净收益越低
        base = np.full(10, 100.0)
        y_true = np.array([101, 99, 102, 98, 101, 100, 103, 99, 102, 101], dtype=float)
        y_pred = np.array([101, 99, 101, 99, 101, 99, 101, 99, 101, 99], dtype=float)
        m0 = calculate_metrics(y_true, y_pred, y_baseline=base, horizon=1, cost_bps=0.0)
        m30 = calculate_metrics(y_true, y_pred, y_baseline=base, horizon=1, cost_bps=30.0)
        self.assertLess(m30["CumRet"], m0["CumRet"])
        self.assertGreater(m0["TradeCount"], 0.0)

    # --- 4. walk_forward.py A-share execution & leakage boundary tests ---
    def test_ashare_suspension_and_limit_up_down_guards(self) -> None:
        dates = pd.date_range("2026-01-01", periods=6, freq="B")
        # day 1: 停牌 (vol=0); day 2: 一字涨停 (+10%); day 3: 正常可买; day 4: 一字跌停 (-10%) 卖不出
        df = pd.DataFrame({
            "date": dates,
            "open":   [10.0, 10.0, 11.0, 11.0, 9.9,  9.9],
            "high":   [10.0, 10.0, 11.0, 11.0, 9.9,  9.9],
            "low":    [10.0, 10.0, 11.0, 11.0, 9.9,  9.9],
            "close":  [10.0, 10.0, 11.0, 11.0, 9.9,  9.9],
            "volume": [1000, 0.0,  1000, 1000, 1000, 1000],
        })
        # t=0 信号买 -> t+1=1 停牌买不进 (pos=0)
        # t=1 信号买 -> t+1=2 涨停(+10%)买不进 (pos=0)
        # t=2 信号买 -> t+1=3 正常买入 (pos=1)
        # t=3 信号卖 -> t+1=4 跌停(-10%)卖不出 (pos=1)
        signals = {0: 1.0, 1: 1.0, 2: 1.0, 3: 0.0}
        preds = {0: 0.02, 1: 0.02, 2: 0.02, 3: -0.02}
        sim = _simulate_stock_series(df, signals, preds, exec_mode="t1_open", cost_bps=10.0)
        self.assertEqual(sim["pos"].tolist(), [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(sim["turnover"].tolist(), [0.0, 0.0, 1.0, 0.0])

    def test_extract_samples_strict_boundary_no_leak(self) -> None:
        df = pd.DataFrame({
            "value": np.linspace(10.0, 20.0, 100, dtype=np.float32),
            "open":  np.linspace(10.0, 20.0, 100, dtype=np.float32),
            "high":  np.linspace(10.1, 20.1, 100, dtype=np.float32),
            "low":   np.linspace(9.9, 19.9, 100, dtype=np.float32),
            "close": np.linspace(10.0, 20.0, 100, dtype=np.float32),
            "volume": np.full(100, 1000.0, dtype=np.float32),
        })
        # end_idx=80, context_len=60, horizon=5 -> 样本数应为 80 - 60 - 5 + 1 = 16
        X, y = _extract_samples(df, 0, 80, context_len=60, horizon=5, feature_names=["pct_change", "volatility"])
        self.assertEqual(X.shape, (16, 2))
        self.assertEqual(y.shape, (16,))
        # 数据不足时返回空数组而不报错
        X_e, y_e = _extract_samples(df, 0, 30, context_len=60, horizon=1, feature_names=["pct_change"])
        self.assertEqual(len(X_e), 0)
        self.assertEqual(len(y_e), 0)

    def test_bootstrap_and_portfolio_stats_edge_cases(self) -> None:
        # 空数组
        st = _calc_portfolio_stats(np.array([]), np.array([]))
        self.assertEqual(st["CumRet"], 0.0)
        # 短于 block_size
        bt_short = _block_bootstrap_excess(np.array([0.01, 0.02]), np.array([0.0, 0.0]), block_size=5)
        self.assertEqual(bt_short["p_value"], 1.0)
        # 严格正超额 -> p=0
        bt_pos = _block_bootstrap_excess(np.full(50, 0.01), np.zeros(50), block_size=5, n_boot=200)
        self.assertEqual(bt_pos["p_value"], 0.0)
        # 全零超额 -> p=1
        bt_zero = _block_bootstrap_excess(np.zeros(50), np.zeros(50), block_size=5, n_boot=200)
        self.assertEqual(bt_zero["p_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
