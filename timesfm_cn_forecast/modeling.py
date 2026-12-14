import os
import pickle
import sys
try:
    import torch
except ImportError:
    torch = None
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

def _find_project_root() -> Path:
    """寻找当前项目的根目录（即包含 local_timesfm_model 的目录）。"""
    for parent in [Path(__file__).resolve()] + list(Path(__file__).resolve().parents):
        if (parent / "local_timesfm_model").exists() or (parent / "pyproject.toml").exists():
            return parent
    return Path(__file__).resolve().parents[2]

PROJECT_ROOT = _find_project_root()

def _find_timesfm_src() -> Path | None:
    """寻找 timesfm 核心库源码路径。"""
    env_root = os.environ.get("TIMESFM_REPO")
    if env_root:
        repo_root = Path(env_root).expanduser().resolve()
        return repo_root / "src"

    # 尝试在同级或上级目录寻找原仓库
    for parent in [PROJECT_ROOT] + list(PROJECT_ROOT.parents):
        upstream = parent / "timesfm" / "src"
        if upstream.exists():
            return upstream
        # 如果当前项目本身就在原仓库内（作为技能）
        if (parent / "src" / "timesfm").exists():
            return parent / "src"
    return None

UPSTREAM_SRC = _find_timesfm_src()
if UPSTREAM_SRC and str(UPSTREAM_SRC) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_SRC))

try:
    from timesfm import TimesFM_2p5_200M_torch, ForecastConfig
except ImportError:
    TimesFM_2p5_200M_torch = None
    ForecastConfig = None

from .features import FeatureExtractor

# ---------------------------------------------------------------------------
# Adapter 推理侧数据结构（训练侧在 experiment.py）
# ---------------------------------------------------------------------------

from dataclasses import dataclass
from typing import List, Optional as _Opt

TARGET_MODE_PRICE_DELTA = "price_delta"
TARGET_MODE_RETURN = "return"
BASE_MODE_TIMESFM = "timesfm"
BASE_MODE_LAST_OBSERVED = "last_observed"


def infer_base_mode(feature_names: List[str], mean: np.ndarray, scale: np.ndarray) -> str:
    if "base_pred" not in feature_names:
        return BASE_MODE_TIMESFM
    idx = feature_names.index("base_pred")
    try:
        m = float(np.asarray(mean).reshape(-1)[idx])
        sc = float(np.asarray(scale).reshape(-1)[idx])
    except (IndexError, ValueError):
        return BASE_MODE_TIMESFM
    if abs(m) < 1e-9 and (sc < 1e-8 or abs(sc - 1.0) < 1e-6):
        return BASE_MODE_LAST_OBSERVED
    return BASE_MODE_TIMESFM


@dataclass
class AdapterWeights:
    coef: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    feature_names: List[str]
    context_len: int
    horizon_len: int
    stock_code: _Opt[str] = None
    target_mode: str = TARGET_MODE_PRICE_DELTA
    base_mode: str = BASE_MODE_TIMESFM


class LinearAdapter:
    def __init__(self, weights: AdapterWeights):
        self.weights = weights

    def apply(self, features: np.ndarray) -> np.ndarray:
        """应用残差修正，返回 shape (N,) 的残差数组。"""
        scale = self.weights.scale + 1e-9
        scaled = (features - self.weights.mean) / scale
        ones = np.ones((scaled.shape[0], 1), dtype=np.float32)
        X_aug = np.concatenate([scaled, ones], axis=1)
        return X_aug @ self.weights.coef

    def base_value(self, timesfm_point: float, last_observed: float) -> float:
        if self.weights.base_mode == BASE_MODE_LAST_OBSERVED:
            return float(last_observed)
        return float(timesfm_point)

    def adjust_point(self, features: np.ndarray, timesfm_point: float, last_observed: float) -> float:
        raw = float(self.apply(features.reshape(1, -1))[0])
        base = self.base_value(timesfm_point, last_observed)
        delta = raw * float(last_observed) if self.weights.target_mode == TARGET_MODE_RETURN else raw
        return base + delta


def load_adapter(path: str) -> AdapterWeights:
    """从 .pth 文件加载适配器权重（无 torch 环境自动回退 pickle）。"""
    if torch is not None:
        try:
            data = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            with open(path, "rb") as f:
                data = pickle.load(f)
    else:
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
        except Exception as exc:
            raise ImportError(f"加载 torch 序列化权重 {path} 需要安装 torch: {exc}") from exc
    target_mode = data.get("target_mode") or TARGET_MODE_PRICE_DELTA
    base_mode = data.get("base_mode") or infer_base_mode(
        data["feature_names"], data["scaler_mean"], data["scaler_scale"]
    )
    return AdapterWeights(
        coef=data["adapter_coef"],
        mean=data["scaler_mean"],
        scale=data["scaler_scale"],
        feature_names=data["feature_names"],
        context_len=data["context_len"],
        horizon_len=data["horizon_len"],
        stock_code=data.get("stock_code"),
        target_mode=target_mode,
        base_mode=base_mode,
    )

def 默认模型目录() -> str:
    env_model_path = os.environ.get("TIMESFM_MODEL_PATH")
    if env_model_path:
        return str(Path(env_model_path).expanduser().resolve())
    return str(PROJECT_ROOT / "local_timesfm_model")

def 加载模型(model_dir: str | None) -> "TimesFM_2p5_200M_torch":
    实际目录 = model_dir or 默认模型目录()
    if TimesFM_2p5_200M_torch is None:
        raise ImportError("未发现 timesfm 库，请确保环境配置正确。")
    # huggingface_hub >= 1.0 不再传 proxies/resume_download 给 _from_pretrained
    # 直接调用 _from_pretrained 绕过版本不兼容问题
    model = TimesFM_2p5_200M_torch._from_pretrained(
        model_id=str(实际目录),
        revision=None,
        cache_dir=None,
        force_download=False,
        proxies=None,
        resume_download=None,
        local_files_only=True,
        token=None,
    )
    model.compile(
        ForecastConfig(
            max_context=1024,
            max_horizon=256,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=False,
            fix_quantile_crossing=True,
        )
    )
    return model

def 运行预测(
    model: TimesFM_2p5_200M_torch,
    序列: np.ndarray,
    context_length: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    输入 = 序列[-context_length:] if 序列.size > context_length else 序列
    点预测, 分位数预测 = model.forecast(horizon=horizon, inputs=[输入.astype(np.float32)])
    return 点预测[0], 分位数预测[0]

class AdvancedStockModel:
    """
    高级股票预测模型包装类。
    支持：
    1. TimesFM 基础预测。
    2. 线性适配器 (Linear Adapter) 残差修正。
    """
    def __init__(
        self, 
        base_model: Optional[TimesFM_2p5_200M_torch] = None, 
        adapter: Optional[LinearAdapter] = None
    ):
        self.base_model = base_model
        self.adapter = adapter
        self.device = torch.device("cpu") if torch is not None else "cpu"
        
        if self.base_model and hasattr(self.base_model, 'model'):
            self.base_model.model.to(self.device)

    def forecast(
        self, 
        inputs: List[np.ndarray], 
        horizon: int,
        ohlcv_inputs: Optional[List[np.ndarray]] = None,
        **kwargs
    ):
        """
        进行预测。如果加载了适配器，则应用残差修正。
        """
        horizon = int(horizon)
        if horizon <= 0:
            raise ValueError(f"horizon 必须为正整数，当前为 {horizon}。")

        skip_base = (
            self.adapter is not None
            and self.adapter.weights.base_mode == BASE_MODE_LAST_OBSERVED
        )

        if skip_base:
            # base_mode=last_observed 时适配器不使用 TimesFM 输出，直接以最后观测值构造占位矩阵，避免无效大模型推理
            last_vals = np.array([float(ctx[-1]) for ctx in inputs], dtype=np.float32)
            pts = np.repeat(last_vals[:, None], horizon, axis=1)
            qts = np.repeat(pts[:, :, None], 3, axis=2)
        else:
            if not self.base_model:
                raise RuntimeError("基础 TimesFM 模型未加载。")
            # 1. 基础预测（浅拷贝防止 TimesFM 在 batch_size > 1 时原地 padding 修改 inputs 列表）
            pts, qts = self.base_model.forecast(horizon=horizon, inputs=list(inputs), **kwargs)

        # 2. 如果没有适配器，直接返回基础预测
        if not self.adapter:
            return pts, qts

        # 3. 应用适配器修正（与训练语义及 horizon 步索引对齐）
        adapter_horizon = getattr(self.adapter.weights, "horizon_len", None)
        if adapter_horizon is not None and int(adapter_horizon) > 0 and int(adapter_horizon) != horizon:
            raise ValueError(
                f"推理 horizon ({horizon}) 与适配器训练 horizon_len ({adapter_horizon}) 不匹配，"
                f"请确认加载了对应周期的适配器权重。"
            )
        step = horizon - 1
        if step >= pts.shape[1]:
            raise ValueError(f"基础模型输出步数 ({pts.shape[1]}) 小于目标 horizon ({horizon})。")
        adjusted_pts = pts.copy()
        adjusted_qts = qts.copy()
        expected_dim = len(self.adapter.weights.coef) - 1
        for i, context in enumerate(inputs):
            last_observed = float(context[-1])
            timesfm_point = float(pts[i, step])
            base_val = self.adapter.base_value(timesfm_point, last_observed)
            ohlcv_context = ohlcv_inputs[i] if ohlcv_inputs and len(ohlcv_inputs) > i else None
            feature_names = self.adapter.weights.feature_names
            features = FeatureExtractor.compute(context, base_val, ohlcv_context=ohlcv_context, feature_names=feature_names)
            if features.shape[0] != expected_dim:
                raise ValueError(
                    f"适配器特征维度不匹配: 期望 {expected_dim}, 实际 {features.shape[0]}。feature_names={feature_names}"
                )

            adapted_point = self.adapter.adjust_point(features, timesfm_point, last_observed)
            shift = adapted_point - timesfm_point
            adjusted_pts[i, step] = adapted_point
            adjusted_qts[i, step, :] += shift

        return adjusted_pts, adjusted_qts

def load_advanced_model(
    model_dir: Optional[str] = None,
    adapter_path: Optional[str] = None,
) -> AdvancedStockModel:
    """加载高级模型；若适配器 base_mode=last_observed 则跳过加载 TimesFM 权重以大幅提速。"""
    adapter = None
    if adapter_path and os.path.exists(adapter_path):
        print(f"正在加载微调适配器: {adapter_path}")
        weights = load_adapter(adapter_path)
        adapter = LinearAdapter(weights)

    if adapter is not None and adapter.weights.base_mode == BASE_MODE_LAST_OBSERVED:
        return AdvancedStockModel(base_model=None, adapter=adapter)

    if TimesFM_2p5_200M_torch is None:
        raise ImportError("未发现 timesfm 库，请确保环境配置正确。")

    base_model = 加载模型(model_dir)
    return AdvancedStockModel(base_model, adapter)
