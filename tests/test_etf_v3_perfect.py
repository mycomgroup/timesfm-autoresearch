from __future__ import annotations

import ast
import errno
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from timesfm_autoresearch import run_etf_v3_daily_live as live
from timesfm_autoresearch.etf_rp_runner import (
    PRESETS,
    _block_bootstrap_excess,
    _calc_portfolio_stats,
    compute_single_tranche,
    generate_live_signal,
    simulate_v3_exact,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JQ_SCRIPT = REPO_ROOT / "strategies" / "joinquant_etf_rp_rotation_v3_final.py"


class EtfV3PerfectTests(unittest.TestCase):
    def test_zero_lookahead_bit_for_bit_invariance(self) -> None:
        rng = np.random.default_rng(123)
        base = np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=(120, 6)), axis=0) * 10.0
        mutated = base.copy()
        mutated[90:, :] *= 3.5  # 极端篡改第 90 天之后的未来价格

        for cfg in PRESETS.values():
            w1 = compute_single_tranche(base[:90], [1, 2, 3, 4, 5], 0, cfg)
            w2 = compute_single_tranche(mutated[:90], [1, 2, 3, 4, 5], 0, cfg)
            self.assertTrue(np.array_equal(w1, w2))
            self.assertLessEqual(float(np.sum(w1)), 1.0 + 1e-12)
            self.assertTrue(np.all(w1 >= 0.0))

    def test_exact_parity_local_engine_vs_joinquant_v3(self) -> None:
        self.assertTrue(JQ_SCRIPT.exists(), f"Missing {JQ_SCRIPT}")
        src = JQ_SCRIPT.read_text(encoding="utf-8")

        rng = np.random.default_rng(99)
        jq_codes = [
            "511010.XSHG", "510300.XSHG", "510500.XSHG", "159915.XSHE", "588000.XSHG",
            "510880.XSHG", "512010.XSHG", "512480.XSHG", "512880.XSHG", "159928.XSHE",
            "518880.XSHG", "513100.XSHG",
        ]
        prices = np.cumprod(1.0 + rng.normal(0.001, 0.012, size=(90, len(jq_codes))), axis=0) * 2.0

        jq_mod = types.ModuleType("jqdata")

        class _Sec:
            paused = False
            high_limit = 999.0
            low_limit = 0.0
            last_price = 2.0

        jq_mod.g = types.SimpleNamespace()
        jq_mod.log = types.SimpleNamespace(info=lambda x: None)
        jq_mod.set_benchmark = lambda x: None
        jq_mod.set_option = lambda k, v: None
        jq_mod.OrderCost = lambda **kw: kw
        jq_mod.set_order_cost = lambda c, type=None: None
        jq_mod.PriceRelatedSlippage = lambda x: x
        jq_mod.set_slippage = lambda s, type=None: None
        jq_mod.run_daily = lambda fn, time=None: None
        jq_mod.get_current_data = lambda: {c: _Sec() for c in jq_codes}
        jq_mod.attribute_history = lambda code, cnt, unit, fields, df=True: pd.DataFrame(
            {"close": prices[-cnt:, jq_codes.index(code)]}
        )
        jq_mod.order_target_value = lambda c, v: None
        sys.modules["jqdata"] = jq_mod

        try:
            ns = {}
            exec(compile(src, str(JQ_SCRIPT), "exec"), ns)
            jq_w_dict = ns["_calc_single_tranche_weights"](None)
            jq_vec = np.array([jq_w_dict.get(c, 0.0) for c in jq_codes], dtype=np.float64)
        finally:
            sys.modules.pop("jqdata", None)

        local_vec = compute_single_tranche(prices, list(range(1, len(jq_codes))), 0, PRESETS["O2_Balanced"])
        self.assertTrue(np.allclose(jq_vec, local_vec, atol=1e-6), f"jq={jq_vec}\nlocal={local_vec}")

    def test_multi_regime_5y_cash_and_allocation_invariants(self) -> None:
        """1,200 日多市况（牛市/急跌/震荡/随机停牌/一字涨跌停）下资金严格守恒 <= 0.9950。"""
        rng = np.random.default_rng(2026)
        T, N = 1200, 12
        rets = rng.normal(0.0004, 0.016, size=(T, N))
        rets[:, 0] = rng.normal(0.00015, 0.001, size=T)  # bond
        rets[300:360, 1:] -= 0.008  # crash regime
        rets[700:780, 1:5] += 0.005  # bull rotation
        close_m = np.cumprod(1.0 + rets, axis=0) * 2.0
        open_m = close_m * (1.0 + rng.normal(0.0, 0.003, size=(T, N)))
        vol_m = np.full((T, N), 50000.0)
        # 注入随机停牌和极端跳空涨跌停
        vol_m[400:405, 3] = 0.0
        open_m[500, 2] = close_m[499, 2] * 1.10
        open_m[505, 2] = close_m[504, 2] * 0.90

        bench_w = np.zeros(N)
        bench_w[1] = 1.0
        risky_idx = list(range(1, N))

        for key, cfg in PRESETS.items():
            res = simulate_v3_exact(close_m, open_m, vol_m, risky_idx, 0, bench_w, cfg, 130, T - 4, delay=1, cost_bps=10.0)
            self.assertLessEqual(res["max_alloc"], 0.9950 + 1e-9, f"{key} exceeded 0.995 cap")
            self.assertTrue(np.all(np.isfinite(res["net"])))
            self.assertTrue(np.all(res["w_hist"] >= -1e-12))
            stats = _calc_portfolio_stats(res["net"], res["bench"])
            bt = _block_bootstrap_excess(res["net"], res["bench"], n_trials=100)
            self.assertTrue(np.isfinite(stats["Sharpe"]))
            self.assertGreaterEqual(bt["p_value"], 0.0)
            self.assertLessEqual(bt["p_value"], 1.0)

    def test_paused_and_limit_guards_in_v3_sim(self) -> None:
        T, N = 80, 3
        close_m = np.column_stack([
            np.linspace(100.0, 102.0, T),  # bond (0)
            np.linspace(1.0, 1.5, T),      # strong risky (1)
            np.linspace(1.0, 0.9, T),      # weak risky (2)
        ])
        open_m = close_m.copy()
        vol_m = np.full((T, N), 10000.0)
        # 强制第 71 天（t=70 的 T+1 执行日）全部停牌 -> 当日仓位应保持 0
        vol_m[71, :] = 0.0
        bench_w = np.array([0.0, 1.0, 0.0])
        res = simulate_v3_exact(close_m, open_m, vol_m, [1, 2], 0, bench_w, PRESETS["O2_Balanced"], 70, 75, delay=1, cost_bps=10.0)
        self.assertAlmostEqual(float(np.sum(res["w_hist"][0])), 0.0, places=9)

    def test_joinquant_ast_compatibility(self) -> None:
        src = JQ_SCRIPT.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            self.assertNotIsInstance(node, ast.JoinedStr)
            self.assertNotIsInstance(node, ast.MatMult)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotEqual(node.func.id, "sum")

    def test_daily_live_single_etf_suspension_union_alignment(self) -> None:
        dates = pd.bdate_range("2026-01-05", periods=90)
        syms = [s for s, _ in live.ETF12]
        raw = {}
        for s in syms:
            n_rows = len(dates) - (1 if s == "sz159928" else 0)
            raw[s] = pd.DataFrame({
                "date": dates[:n_rows],
                "open": 1.0 + 0.002 * np.arange(n_rows),
                "close": 1.0 + 0.002 * np.arange(n_rows),
                "high": 1.01,
                "low": 0.99,
                "volume": 1e6,
            })
        d_al, c_m, v_m, paused_l, anom = live.align_universe_bars(raw, syms)
        self.assertEqual(d_al[-1], dates[-1])
        self.assertEqual(paused_l, ["sz159928"])
        self.assertEqual(v_m[-1, syms.index("sz159928")], 0.0)
        self.assertEqual(anom, [])

    def test_daily_live_all_paused_no_keyerror_and_parity_with_runner(self) -> None:
        dates = pd.bdate_range("2026-01-05", periods=90)
        syms = [s for s, _ in live.ETF12]
        name_map = dict(live.ETF12)
        rng = np.random.default_rng(7)
        c_m = np.cumprod(1.0 + rng.normal(0.001, 0.01, size=(90, len(syms))), axis=0) * 2.0
        v_m = np.full((90, len(syms)), 1e5)
        bond_idx = syms.index(live.BOND_SYMBOL)
        risky_idx = [i for i in range(len(syms)) if i != bond_idx]

        # 全停牌不崩溃
        empty_df = live.build_preset_signal_df(dates, syms, name_map, c_m, np.zeros_like(v_m), risky_idx, bond_idx, live.PRESETS[0])
        self.assertEqual(list(empty_df.columns), live.SIGNAL_COLUMNS)
        self.assertEqual(len(empty_df), 0)

        # 与 etf_rp_runner.generate_live_signal 位级一致
        df_runner = generate_live_signal(dates, syms, name_map, c_m, v_m, risky_idx, bond_idx, PRESETS["O2_Balanced"])
        df_live = live.build_preset_signal_df(dates, syms, name_map, c_m, v_m, risky_idx, bond_idx, live.PRESETS[0])
        m_runner = df_runner.set_index("Symbol")["TargetWeight%"].to_dict()
        m_live = df_live[df_live["TargetWeight%"] > 0].set_index("Symbol")["TargetWeight%"].to_dict()
        self.assertEqual(m_runner, m_live)

    def test_daily_live_anomaly_gate_and_action_labels(self) -> None:
        dates = pd.bdate_range("2026-01-05", periods=90)
        syms = [s for s, _ in live.ETF12]
        raw = {
            s: pd.DataFrame({
                "date": dates,
                "open": np.full(len(dates), 2.0),
                "close": np.full(len(dates), 2.0),
                "high": np.full(len(dates), 2.01),
                "low": np.full(len(dates), 1.99),
                "volume": np.full(len(dates), 1e6),
            })
            for s in syms
        }
        raw["sh510300"].loc[raw["sh510300"].index[-1], "close"] = 2.8  # +40%
        _, _, _, _, anom = live.align_universe_bars(raw, syms)
        self.assertTrue(any("sh510300" in a for a in anom))

        act, note = live.classify_action(0.20, 0.30, 0.02, paused=True)
        self.assertEqual(act, "减仓卖出")
        self.assertIn("停牌", note)

    def test_daily_live_enospc_fallback(self) -> None:
        df = pd.DataFrame(columns=live.SIGNAL_COLUMNS)
        orig_to_csv = pd.DataFrame.to_csv
        calls = []

        def flaky_to_csv(self_df, path, *args, **kwargs):
            calls.append(str(path))
            if len(calls) == 1:
                raise OSError(errno.ENOSPC, "No space left on device")
            return orig_to_csv(self_df, path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(pd.DataFrame, "to_csv", autospec=True, side_effect=flaky_to_csv):
                csv_p, md_p, json_p = live._write_outputs_with_fallback(
                    Path(tmp) / "full_disk", "2026-12-11", df, "# ok", {"status": "LIVE_UPDATED"}
                )
            self.assertEqual(len(calls), 2)
            self.assertTrue(csv_p.exists() and md_p.exists() and json_p.exists())
            self.assertIn("/dev/shm/daily_v3_live", str(csv_p))


if __name__ == "__main__":
    unittest.main()
