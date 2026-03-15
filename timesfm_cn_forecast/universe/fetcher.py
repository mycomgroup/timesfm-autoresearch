"""
指数成份股拉取模块（仅本地数据源）。

支持两种数据来源:
  - "industry_csv": 从本地 industry_category.csv 按申万三级行业名过滤
  - "concept_csv":  从本地 concept_category.csv 按概念名过滤

注意：原 "akshare" 在线拉取已移除，宽基指数（HS300/ZZ500 等）需提前将成份股
写入 index_market.duckdb，或改用 industry_csv / concept_csv 分组。
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_DEFAULT_INDUSTRY_CSV = "data/industry_category.csv"
_DEFAULT_CONCEPT_CSV = "data/concept_category.csv"

# ---------------------------------------------------------------------------
# INDEX_MAP — 仅保留本地 CSV 数据源的分组
# ---------------------------------------------------------------------------
INDEX_MAP: dict[str, dict] = {
    # ── 申万三级行业分组（来自 industry_category.csv） ────────────────────────
    "ind_消费电子": {
        "source": "industry_csv",
        "category": "消费电子零部件及组装III",
        "prefix_filter": [],
        "description": "申万行业：消费电子零部件及组装",
    },
    "ind_军工电子": {
        "source": "industry_csv",
        "category": "军工电子III",
        "prefix_filter": [],
        "description": "申万行业：军工电子",
    },
    "ind_芯片": {
        "source": "industry_csv",
        "category": "数字芯片设计III",
        "prefix_filter": [],
        "description": "申万行业：数字芯片设计",
    },
    "ind_IT服务": {
        "source": "industry_csv",
        "category": "IT服务III",
        "prefix_filter": [],
        "description": "申万行业：IT服务",
    },
    "ind_医疗耗材": {
        "source": "industry_csv",
        "category": "医疗耗材III",
        "prefix_filter": [],
        "description": "申万行业：医疗耗材",
    },
    "ind_化学制剂": {
        "source": "industry_csv",
        "category": "化学制剂III",
        "prefix_filter": [],
        "description": "申万行业：化学制剂",
    },
    "ind_汽车底盘": {
        "source": "industry_csv",
        "category": "底盘与发动机系统III",
        "prefix_filter": [],
        "description": "申万行业：底盘与发动机系统",
    },
    "ind_化工": {
        "source": "industry_csv",
        "category": "其他化学制品III",
        "prefix_filter": [],
        "description": "申万行业：其他化学制品",
    },
    "ind_半导体设备": {
        "source": "industry_csv",
        "category": "半导体设备III",
        "prefix_filter": [],
        "description": "申万行业：半导体设备",
    },
    "ind_软件开发": {
        "source": "industry_csv",
        "category": "横向通用软件III",
        "prefix_filter": [],
        "description": "申万行业：横向通用软件",
    },
    "ind_影视院线": {
        "source": "industry_csv",
        "category": "影视动漫制作III",
        "prefix_filter": [],
        "description": "申万行业：影视动漫",
    },
    "ind_白酒": {
        "source": "industry_csv",
        "category": "白酒III",
        "prefix_filter": [],
        "description": "申万行业：白酒",
    },
    "ind_乘用车": {
        "source": "industry_csv",
        "category": "综合乘用车III",
        "prefix_filter": [],
        "description": "申万行业：乘用车",
    },
    "ind_电池": {
        "source": "industry_csv",
        "category": "锂电池III",
        "prefix_filter": [],
        "description": "申万行业：锂电池",
    },
    # ── 概念分组（来自 concept_category.csv）──────────────────────────────────
    "con_低空经济": {
        "source": "concept_csv",
        "category": "低空经济",
        "prefix_filter": [],
        "description": "概念：低空经济",
    },
    "con_比亚迪链": {
        "source": "concept_csv",
        "category": "比亚迪概念",
        "prefix_filter": [],
        "description": "概念：比亚迪产业链",
    },
    "con_汽车零部件": {
        "source": "concept_csv",
        "category": "汽车零部件概念",
        "prefix_filter": [],
        "description": "概念：汽车零部件",
    },
    "con_军民融合": {
        "source": "concept_csv",
        "category": "军民融合",
        "prefix_filter": [],
        "description": "概念：军民融合",
    },
    "con_信创": {
        "source": "concept_csv",
        "category": "信创",
        "prefix_filter": [],
        "description": "概念：信创（国产软件）",
    },
    "con_氢能源": {
        "source": "concept_csv",
        "category": "氢能源",
        "prefix_filter": [],
        "description": "概念：氢能源",
    },
    "con_新能源": {
        "source": "concept_csv",
        "category": "新能源",
        "prefix_filter": [],
        "description": "概念：新能源",
    },
    "con_人工智能": {
        "source": "concept_csv",
        "category": "人工智能大模型",
        "prefix_filter": [],
        "description": "概念：人工智能大模型",
    },
    "con_算力租赁": {
        "source": "concept_csv",
        "category": "算力租赁",
        "prefix_filter": [],
        "description": "概念：算力中心/租赁",
    },
    "con_固态电池": {
        "source": "concept_csv",
        "category": "固态电池",
        "prefix_filter": [],
        "description": "概念：固态电池",
    },
    "con_英伟达概念": {
        "source": "concept_csv",
        "category": "英伟达概念",
        "prefix_filter": [],
        "description": "概念：英伟达产业链",
    },
    "con_华为概念": {
        "source": "concept_csv",
        "category": "华为鸿蒙",
        "prefix_filter": [],
        "description": "概念：华为鸿蒙",
    },
}

# 动态追加更多热门行业
try:
    _extra_inds = [
        "股份制银行III", "房地产开发III", "电池化学品III", "显示器件III", "火电III",
        "生猪养殖III", "通信网络设备及器件III", "证券III", "中药III", "风力发电III",
        "光伏辅材III", "电网自动化III", "医疗设备III", "工程机械整机III", "白色家电III",
    ]
    for _cat in _extra_inds:
        _key = f"ind_{_cat.replace('III', '')}"
        if _key not in INDEX_MAP:
            INDEX_MAP[_key] = {
                "source": "industry_csv",
                "category": _cat,
                "prefix_filter": [],
                "description": f"申万行业：{_cat}",
            }

    _extra_cons = [
        "储能", "机器人概念", "工业母机", "量子通信", "脑机接口", "飞行汽车(eVTOL)",
        "虚拟现实", "跨境电商", "央企国企改革", "高股息100", "超级品牌", "工业4.0",
    ]
    for _cat in _extra_cons:
        _key = f"con_{_cat.replace('(eVTOL)', '')}"
        if _key not in INDEX_MAP:
            INDEX_MAP[_key] = {
                "source": "concept_csv",
                "category": _cat,
                "prefix_filter": [],
                "description": f"概念：{_cat}",
            }
except Exception:
    pass


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------

def _xshare_to_pure_code(code: str) -> str:
    """将 '000001.XSHE' / '600001.XSHG' 格式转换为 6 位纯数字。"""
    parts = code.split(".")
    return parts[0].strip().zfill(6) if len(parts) == 2 else str(code).strip().zfill(6)


def _fetch_from_csv(
    index_symbol: str,
    cfg: dict,
    csv_path: str,
    code_col: str = "code",
    name_col: str | None = None,
    category_col: str = "category",
) -> pd.DataFrame:
    """从本地 CSV 按 category 名过滤成份股。"""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV 文件不存在: {path}")

    cat_value = cfg["category"]
    df_all = pd.read_csv(path)
    df = df_all[df_all[category_col] == cat_value].copy()

    if df.empty:
        logger.warning(f"[{index_symbol}] 在 {csv_path} 中未找到分类: {cat_value}")
        return pd.DataFrame(columns=["akshare_code", "code", "name", "in_date"])

    df["code"] = df[code_col].apply(_xshare_to_pure_code)
    df["akshare_code"] = cat_value
    df["in_date"] = None
    df["name"] = df[name_col].fillna("") if name_col and name_col in df.columns else ""

    logger.info(f"[{index_symbol}] 从 CSV 读取 {len(df)} 条，分类: {cat_value}")
    return df[["akshare_code", "code", "name", "in_date"]]


# ---------------------------------------------------------------------------
# 主接口
# ---------------------------------------------------------------------------

def fetch_constituents(
    index_symbol: str,
    industry_csv: str = _DEFAULT_INDUSTRY_CSV,
    concept_csv: str = _DEFAULT_CONCEPT_CSV,
    duckdb_path: str = "data/index_market.duckdb",
) -> pd.DataFrame:
    """
    从本地 CSV 读取指定分组的成份股，规范化后返回 DataFrame。

    Args:
        index_symbol: 分组代号，如 'ind_消费电子', 'con_低空经济'。
        industry_csv: industry_category.csv 路径。
        concept_csv:  concept_category.csv 路径。

    Returns:
        DataFrame with columns: [index_symbol, akshare_code, code, name, in_date, fetched_at]
    """
    if index_symbol not in INDEX_MAP:
        valid = list(INDEX_MAP.keys())
        raise ValueError(f"不支持的分组: {index_symbol}，可用选项: {valid}")

    cfg = INDEX_MAP[index_symbol]
    source = cfg.get("source")

    if source == "industry_csv":
        merged = _fetch_from_csv(
            index_symbol, cfg, industry_csv,
            code_col="code", name_col=None, category_col="category",
        )
    elif source == "concept_csv":
        merged = _fetch_from_csv(
            index_symbol, cfg, concept_csv,
            code_col="code", name_col="name", category_col="category",
        )
    else:
        raise ValueError(
            f"[{index_symbol}] source='{source}' 不支持（本版本仅支持 industry_csv / concept_csv）。"
            f"\n宽基指数成份股请提前写入 {duckdb_path}，再通过 query_constituents 查询。"
        )

    # 去重 + 前缀过滤
    merged = merged.drop_duplicates(subset=["code"]).reset_index(drop=True)
    prefix_filter = cfg.get("prefix_filter", [])
    if prefix_filter:
        before = len(merged)
        merged = merged[
            merged["code"].apply(lambda c: not any(c.startswith(p) for p in prefix_filter))
        ].reset_index(drop=True)
        logger.info(f"[{index_symbol}] 前缀过滤: {before} -> {len(merged)} 只")

    limit = cfg.get("limit")
    if isinstance(limit, int) and limit > 0:
        merged = merged.head(limit).reset_index(drop=True)

    merged["index_symbol"] = index_symbol
    merged["fetched_at"] = datetime.now(tz=timezone.utc)
    logger.info(f"[{index_symbol}] 完成，共 {len(merged)} 只。")
    return merged[["index_symbol", "akshare_code", "code", "name", "in_date", "fetched_at"]]
