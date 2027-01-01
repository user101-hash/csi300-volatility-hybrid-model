# -*- coding: utf-8 -*-
"""数据一致性诊断：r*100 与 pct_chg 偏差来源。
为什么单独查：偏差 0.455 个百分点远大于四舍五入误差（约 0.001），
说明某几天的 pct_chg 或 close 有问题。若 close 有断点，波动率目标会失真，
必须先定位再决定是否剔除。"""
import os
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 优先读环境变量 INDEX_DB 指向的 SQLite；否则读仓库内的 CSV（无需数据库）
db = Path(os.environ.get("INDEX_DB", ROOT / "data" / "raw" / "index_daily.db"))
if db.exists():
    with sqlite3.connect(db) as con:
        df = pd.read_sql("""select date,open,high,low,close,volume,amount,turnover_pct,pct_chg
                            from index_daily where index_code='000300' order by date""", con)
else:
    df = pd.read_csv(
        ROOT / "data" / "raw" / "index_daily.csv",
        dtype={"index_code": str},
        encoding="utf-8-sig",
    )
    df = df[df["index_code"] == "000300"][
        ["date", "open", "high", "low", "close", "volume", "amount",
         "turnover_pct", "pct_chg"]
    ].copy()
df["date"] = pd.to_datetime(df["date"])
df["r"] = np.log(df["close"] / df["close"].shift(1))
df["r_pct"] = df["r"] * 100
df["diff"] = (df["r_pct"] - df["pct_chg"]).abs()

print("偏差分布:")
print(df["diff"].describe().round(6).to_string())
for q in [0.99, 0.999, 1.0]:
    print(f"  {q*100:.1f}% 分位: {df['diff'].quantile(q):.6f}")

print("\n最大偏差 TOP 12:")
top = df.nlargest(12, "diff")[["date", "close", "preclose_na" if False else "pct_chg", "r_pct", "diff"]]
top = df.nlargest(12, "diff")[["date", "close", "pct_chg", "r_pct", "diff"]]
print(top.to_string(index=False))

print("\n这些日期前后 3 行的原始数据（检查 close 是否跳变）:")
for d in df.nlargest(3, "diff")["date"]:
    i = df.index[df["date"] == d][0]
    print(f"\n--- {d.date()} (idx {i}) ---")
    print(df.iloc[max(0, i-2):i+3][["date", "open", "high", "low", "close", "pct_chg", "r_pct", "diff"]]
          .to_string(index=False))

# 检查是否存在"close 与次日 open 不连续"的断点（指数不该有跳空超过 15%）
df["gap"] = np.log(df["open"] / df["close"].shift(1)).abs() * 100
print("\n隔夜跳空(绝对值%) TOP 8:")
print(df.nlargest(8, "gap")[["date", "close", "open", "gap"]].to_string(index=False))

print("\n单日收益绝对值 TOP 8:")
df["abs_r_pct"] = df["r_pct"].abs()
print(df.nlargest(8, "abs_r_pct")[["date", "r_pct", "pct_chg"]].to_string(index=False))
