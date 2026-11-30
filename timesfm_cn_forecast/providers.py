#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""历史数据提供方（仅本地数据源：local / duckdb）。"""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass

import pandas as pd


@dataclass
class DataRequest:
    provider: str
    symbol: str | None = None
    start: str | None = None
    end: str | None = None
    input_csv: str | None = None
    input_parquet: str | None = None
    duckdb_path: str | None = None
    date_column: str = "date"
    value_column: str = "close"
    # 以下字段保留以兼容现有调用方，但不再使用
    auto_fetch_akshare: bool = False
    oss_file_template: str = "{symbol}.csv"
    oss_date_column: str = "日期"
    oss_value_column: str = "close"
    tushare_field: str = "close"
    akshare_adjust: str = ""
    kline: bool = False


def normalize_symbol(symbol: str, target: str) -> str:
    """统一的代码归一化入口。target: duckdb/db 等。"""
    s = symbol.lower()
    pure_code = "".join(filter(str.isdigit, s)).zfill(6)

    if target in {"duckdb", "db"}:
        if s.startswith(("sh", "sz", "bj")):
            return s
        if pure_code.startswith("6"):
            return "sh" + pure_code
        if pure_code.startswith(("0", "3")):
            return "sz" + pure_code
        if pure_code.startswith(("4", "8")):
            return "bj" + pure_code
        return pure_code

    return pure_code


def batch_load_historical_data(
    symbols: list[str],
    provider: str,
    start: str | None = None,
    end: str | None = None,
    **kwargs,
) -> pd.DataFrame:
    """批量加载多只股票，返回宽表 (Index=date, Columns=symbol)。"""
    frames = []
    for s in symbols:
        try:
            req = DataRequest(
                provider=provider,
                symbol=s,
                start=start,
                end=end,
                input_csv=kwargs.get("input_csv"),
                input_parquet=kwargs.get("input_parquet"),
                date_column=kwargs.get("date_column", "date"),
                value_column=kwargs.get("value_column", "close"),
                kline=kwargs.get("kline", False),
                duckdb_path=kwargs.get("duckdb_path"),
            )
            df = load_historical_data(req)
            if not df.empty:
                frames.append(df.set_index("date")["value"].rename(s))
        except Exception as e:
            print(f"加载股票 {s} 数据失败: {e}")

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).sort_index()


def load_historical_data(req: DataRequest) -> pd.DataFrame:
    if req.provider == "local":
        return _load_from_local(req)
    if req.provider == "duckdb":
        return _load_from_duckdb(req)
    raise ValueError(
        f"不支持的数据源: {req.provider}。本版本仅支持 local / duckdb。"
    )


# ---------------------------------------------------------------------------
# local
# ---------------------------------------------------------------------------

def _load_from_local(req: DataRequest) -> pd.DataFrame:
    if req.input_csv:
        df = pd.read_csv(req.input_csv)
    elif req.input_parquet:
        df = pd.read_parquet(req.input_parquet)
    else:
        raise ValueError("local 模式必须提供 --input-csv 或 --input-parquet")

    if req.kline:
        ohlc_cols = ["open", "high", "low", "close", "volume", "开盘", "最高", "最低", "收盘", "成交量"]
        extra_cols = [c for c in ohlc_cols if c in df.columns and c != req.date_column]
        return _standardize_output(df, req.date_column, req.value_column, req.symbol, extra_cols=extra_cols)

    return _standardize_output(df, req.date_column, req.value_column, req.symbol)


# ---------------------------------------------------------------------------
# duckdb
# ---------------------------------------------------------------------------

def _load_from_duckdb(req: DataRequest) -> pd.DataFrame:
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError("使用 duckdb 数据源前请安装 duckdb") from exc

    if not req.duckdb_path:
        raise ValueError("duckdb 模式必须提供 --duckdb-path")
    if not req.symbol:
        raise ValueError("duckdb 模式必须提供 --symbol")

    db_symbol = normalize_symbol(req.symbol, "db")
    con = duckdb.connect(req.duckdb_path, read_only=True)
    try:
        sql = "SELECT date, open, high, low, close, volume FROM daily_data WHERE symbol = ?"
        params: list[object] = [db_symbol]
        if req.start:
            sql += " AND date >= ?"
            params.append(req.start)
        if req.end:
            sql += " AND date <= ?"
            params.append(req.end)
        sql += " ORDER BY date"
        df = con.execute(sql, params).fetchdf()
    finally:
        con.close()

    if df.empty:
        raise ValueError(f"DuckDB 未返回数据: {req.symbol}")

    val_col = req.value_column or "close"
    if req.kline:
        extra_cols = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
        return _standardize_output(df, "date", val_col, req.symbol, extra_cols=extra_cols)

    return _standardize_output(df, "date", val_col, req.symbol)


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------

def _standardize_output(
    df: pd.DataFrame,
    date_col: str,
    val_col: str,
    symbol: str | None,
    extra_cols: list[str] | None = None,
) -> pd.DataFrame:
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    std_map = {
        "开盘": "open", "最高": "high", "最低": "low",
        "成交量": "volume", "vol": "volume", "收盘": "close",
    }
    rename_map = {date_col: "date", val_col: "value"}
    if extra_cols:
        for col in extra_cols:
            if col in std_map:
                rename_map[col] = std_map[col]

    df = df.rename(columns=rename_map)

    if "close" not in df.columns and "value" in df.columns:
        df["close"] = df["value"]
    elif "value" not in df.columns and "close" in df.columns:
        df["value"] = df["close"]

    target_cols = [c for c in ["date", "value", "open", "high", "low", "close", "volume"] if c in df.columns]
    return (
        df[target_cols]
        .dropna(subset=["date"])
        .sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="本地数据加载工具")
    parser.add_argument("--provider", choices=["local", "duckdb"], required=True)
    parser.add_argument("--symbol", type=str, help="股票代码，例如 002594")
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--input-csv", type=str)
    parser.add_argument("--duckdb-path", type=str)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--kline", action="store_true", default=False)
    args = parser.parse_args()

    req = DataRequest(
        provider=args.provider,
        symbol=args.symbol,
        start=args.start,
        end=args.end,
        input_csv=args.input_csv,
        kline=args.kline,
        duckdb_path=args.duckdb_path,
    )
    df = load_historical_data(req)
    print(f"加载 {len(df)} 行")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"已保存至 {args.output}")
