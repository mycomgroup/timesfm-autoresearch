from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from timesfm_autoresearch import experiment as exp
from timesfm_cn_forecast.backtest import calculate_metrics
from timesfm_cn_forecast.modeling import (
    BASE_MODE_LAST_OBSERVED,
    TARGET_MODE_RETURN,
    AdvancedStockModel,
    LinearAdapter,
    load_adapter,
)


class _FakeBaseModel:
    def forecast(self, horizon: int, inputs: list[np.ndarray], **kwargs):
        pts = np.array([[float(inp[-1]) + 2.0 + step for step in range(horizon)] for inp in inputs], dtype=np.float32)
        qts = np.array(
            [[[pts[i, step] - 1.0, pts[i, step], pts[i, step] + 1.0] for step in range(horizon)] for i in range(len(inputs))],
            dtype=np.float32,
        )
        return pts, qts


class AutoresearchFixesTests(unittest.TestCase):
    def test_slice_train_frame_excludes_test_days_completely(self) -> None:
        df = pd.DataFrame({"value": np.arange(1, 201, dtype=np.float32)})
        train_df = exp._slice_train_frame(df)
        self.assertEqual(len(train_df), 200 - exp.TEST_DAYS)
        # 测试期最后 TEST_DAYS 行的值绝不出现在训练段中
        test_vals = set(df["value"].iloc[-exp.TEST_DAYS :].tolist())
        train_vals = set(train_df["value"].tolist())
        self.assertTrue(test_vals.isdisjoint(train_vals))

    def test_fit_adapter_and_inference_match_dimensions_and_semantics(self) -> None:
        rng = np.random.default_rng(123)
        prices = 20.0 + np.cumsum(rng.normal(0.02, 0.3, size=200)).astype(np.float32)
        df = pd.DataFrame({"value": np.maximum(prices, 1.0)})

        with tempfile.TemporaryDirectory() as tmp:
            pth = Path(tmp) / "adapter.pth"
            exp._fit_adapter([df], pth, stock_code="test")
            weights = load_adapter(str(pth))

        self.assertEqual(weights.target_mode, TARGET_MODE_RETURN)
        self.assertEqual(weights.base_mode, BASE_MODE_LAST_OBSERVED)
        self.assertEqual(len(weights.coef), len(weights.feature_names) + 1)

        model = AdvancedStockModel(base_model=_FakeBaseModel(), adapter=LinearAdapter(weights))
        pts, qts = model.forecast(inputs=[df["value"].to_numpy()[-exp.CONTEXT_LEN :]], horizon=exp.HORIZON)
        self.assertEqual(pts.shape, (1, exp.HORIZON))
        self.assertEqual(qts.shape, (1, exp.HORIZON, 3))

    def test_backtest_metrics_include_net_return_and_excess(self) -> None:
        base = np.full(10, 100.0)
        y_true = np.full(10, 101.0)
        y_pred = np.full(10, 102.0)
        m = calculate_metrics(y_true, y_pred, y_baseline=base, horizon=5, cost_bps=10.0)
        self.assertIn("AvgRet", m)
        self.assertIn("CumRet", m)
        self.assertIn("ExcessCumRet", m)
        self.assertIn("IC", m)
        self.assertLess(m["CumRet"], m["GrossCumRet"])

    def test_features_are_scale_invariant_and_gap_down_is_negative(self) -> None:
        from timesfm_cn_forecast.features import FEATURE_SETS, FeatureExtractor

        self.assertIn("full_v2", FEATURE_SETS)
        ctx = np.linspace(10.0, 12.0, 40, dtype=np.float32)
        # 构造跳空低开 K 线：前一日 low=11.8，今日 open=11.0 < 11.8
        ohlcv = np.column_stack([ctx, ctx * 1.01, ctx * 0.99, ctx, np.full(40, 1000.0, dtype=np.float32)])
        ohlcv[-2] = [11.9, 12.0, 11.8, 11.95, 1000.0]
        ohlcv[-1] = [11.0, 11.5, 10.9, 11.4, 1200.0]
        f1 = FeatureExtractor.compute(ctx, float(ctx[-1]) * 1.01, ohlcv, FEATURE_SETS["full_v2"])
        f10 = FeatureExtractor.compute(ctx * 10.0, float(ctx[-1]) * 10.0 * 1.01, ohlcv * np.array([10, 10, 10, 10, 1], dtype=np.float32), FEATURE_SETS["full_v2"])
        self.assertTrue(np.allclose(f1, f10, atol=1e-5))
        gap_idx = FEATURE_SETS["full_v2"].index("gap")
        self.assertEqual(float(f1[gap_idx]), -1.0)

    def test_modeling_horizon_mismatch_batch_guard_and_provider_dedup(self) -> None:
        from timesfm_cn_forecast.modeling import AdapterWeights, BASE_MODE_TIMESFM, TARGET_MODE_PRICE_DELTA
        from timesfm_cn_forecast.providers import _standardize_output

        class _MutatingBase(_FakeBaseModel):
            def forecast(self, horizon: int, inputs: list[np.ndarray], **kwargs):
                pts, qts = super().forecast(horizon=horizon, inputs=inputs, **kwargs)
                inputs += [np.zeros(3, dtype=np.float32)] * 3
                return pts, qts

        w = AdapterWeights(
            coef=np.array([1.0], dtype=np.float32), mean=np.array([], dtype=np.float32), scale=np.array([], dtype=np.float32),
            feature_names=[], context_len=5, horizon_len=5, target_mode=TARGET_MODE_PRICE_DELTA, base_mode=BASE_MODE_TIMESFM,
        )
        m = AdvancedStockModel(base_model=_MutatingBase(), adapter=LinearAdapter(w))
        user_inputs = [np.linspace(10.0, 12.0, 5, dtype=np.float32)]
        pts, _ = m.forecast(inputs=user_inputs, horizon=5)
        self.assertEqual(len(user_inputs), 1)
        self.assertEqual(pts.shape, (1, 5))
        with self.assertRaisesRegex(ValueError, "horizon"):
            m.forecast(inputs=user_inputs, horizon=1)

        raw = pd.DataFrame([{"date": "2026-03-02", "close": 10.0}, {"date": "2026-03-02", "close": 10.5}, {"date": "2026-03-03", "close": 11.0}])
        dedup = _standardize_output(raw, "date", "close", "000001", extra_cols=[])
        self.assertEqual(len(dedup), 2)
        self.assertAlmostEqual(float(dedup.iloc[0]["close"]), 10.5)


if __name__ == "__main__":
    unittest.main()
