# -*- coding: utf-8 -*-
"""SARIMA 拟合诊断：为什么 log(v_d) 上 ARMA 会退化到边界？
打印每个候选的 sigma2 / 序列方差 / AIC / 根，判断是"真退化"还是"约束太紧"。
"""
import sys, warnings, logging
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
logging.getLogger("statsmodels").setLevel(logging.ERROR)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import load_model_df, SARIMA_Y, Split
from statsmodels.tsa.statespace.sarimax import SARIMAX

df = load_model_df()
tr, _, _ = Split().masks(df)
# ⚠️ 必须传 pd.Series（不要传 ndarray）：传 ndarray 时 res.params 是 numpy 数组，
# 没有 .get("sigma2")，会导致所有诊断"失败"——我第一次就踩了这个坑。
y_series = pd.Series(df.loc[tr, SARIMA_Y].to_numpy())
y = y_series.to_numpy()
vy = np.var(y)
print(f"n={len(y)}, var(y)={vy:.4f}, std={np.std(y):.4f}, 范围 [{y.min():.2f}, {y.max():.2f}]")

# 也试一下标准化后的序列（数值优化通常更稳）
ys_series = (y_series - y_series.mean()) / y_series.std()

print("\n%-30s %10s %10s %12s %10s %8s" % ("设定", "AIC", "sigma2", "sigma2/var", "converged", "iter"))
for label, yy, name in (("原始", y_series, "y"), ("标准化", ys_series, "z")):
    for order, sorder in [((1,0,0), (0,0,0,5)), ((2,0,0),(0,0,0,5)),
                          ((1,0,1),(0,0,0,5)), ((3,0,0),(0,0,0,5)),
                          ((0,0,2),(0,0,0,5)), ((1,0,1),(1,0,1,5)),
                          ((2,0,1),(1,0,1,5))]:
        try:
            m = SARIMAX(yy, order=order, seasonal_order=sorder,
                        enforce_stationarity=True, enforce_invertibility=True)
            r = m.fit(disp=False, maxiter=1000)
            s2 = float(r.params.get("sigma2", np.nan))
            ratio = s2 / np.var(yy)
            print("%-30s %10.2f %10.4f %12.4f %10s %8s" % (
                f"{name} ARIMA{order}x{sorder[:3]}", r.aic, s2, ratio,
                r.mle_retvals.get("converged"), r.mle_retvals.get("iterations")))
        except Exception as e:
            print("%-30s 失败: %s" % (f"{name} ARIMA{order}", repr(e)[:60]))

# 检查 AR(1) 单独拟合的细节
print("\n--- AR(1) 细节 ---")
m = SARIMAX(y_series, order=(1,0,0), seasonal_order=(0,0,0,5))
r = m.fit(disp=False, maxiter=1000)
print("params:", r.params.round(5).to_dict())
print("arroots:", r.arroots, "| sigma2/var:", float(r.params["sigma2"])/vy)
print("iterations:", r.mle_retvals.get("iterations"))
