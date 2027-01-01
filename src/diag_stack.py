# -*- coding: utf-8 -*-
"""诊断：堆叠为什么在样本外远差于 OOF 上的 CV？
检查 (a) 堆叠预测是否塌缩/偏移；(b) 元特征在验证期与 OOF 期的分布是否漂移。
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent

d = pd.read_csv(ROOT / "output" / "task3_valid_predictions.csv",
                parse_dates=["date"], encoding="utf-8-sig")

print("=" * 84)
print("1) 验证期：堆叠 vs 其三个输入，h=1")
print("=" * 84)
a = d["rv1"].to_numpy()
for m in ["SARIMA", "GARCH(1,1)", "单LSTM", "混合堆叠"]:
    f = d[f"{m}_h1"].to_numpy()
    q = np.mean(a / f - np.log(a / f) - 1)
    print(f"{m:<10} 均值={f.mean():.3e} 中位={np.median(f):.3e} "
          f"std={f.std():.3e} min={f.min():.3e} max={f.max():.3e} QLIKE={q:.4f}")
print(f"{'实现':<10} 均值={a.mean():.3e} 中位={np.median(a):.3e}")

print("\n堆叠预测与实现的相关系数（各 h）:")
for h in range(1, 6):
    aa = d[f"rv{h}"].to_numpy()
    ff = d[f"混合堆叠_h{h}"].to_numpy()
    print(f"  h={h}: corr={np.corrcoef(aa, ff)[0,1]:.3f}, "
          f"预测均值/实现均值 = {ff.mean()/aa.mean():.3f}")

print("\n" + "=" * 84)
print("2) 元特征分布：OOF 期（2010-2015） vs 验证期（2016-2019）")
print("=" * 84)
# 重建元特征：log(基模型预测)
oof_stat, val_stat = {}, {}
for name in ["SARIMA", "GARCH(1,1)", "单LSTM"]:
    lv = np.log(np.maximum(d[f"{name}_h1"].to_numpy(), 1e-12))
    val_stat[name] = (np.mean(lv), np.std(lv), np.quantile(lv, 0.01),
                      np.quantile(lv, 0.99))
# OOF 期的元特征只能从 task3 的中间结果拿到；这里用"训练期的目标分布"做代理对照
feat = pd.read_csv(ROOT / "data" / "features.csv", parse_dates=["date"],
                   encoding="utf-8-sig")
dev = feat[(feat["date"] >= "2010-07-20") & (feat["date"] <= "2015-12-31")]
val = feat[(feat["date"] >= "2016-01-04") & (feat["date"] <= "2019-12-31")]
for nm, sub in (("OOF期(2010-2015)", dev), ("验证期(2016-2019)", val)):
    lr = np.log(np.maximum(sub["rv1"].to_numpy(), 1e-12))
    print(f"{nm}: log(rv1) 均值={lr.mean():.3f} std={lr.std():.3f} "
          f"1%={np.quantile(lr,0.01):.2f} 99%={np.quantile(lr,0.99):.2f}")
    print(f"    rv1 均值={sub['rv1'].mean():.3e}  rv_m 均值={sub['rv_m'].mean():.3e}")

print("\n关键：元特征在验证期的取值是否落在 OOF 期范围内？")
for name in ["SARIMA", "GARCH(1,1)", "单LSTM"]:
    mu, sd, lo, hi = val_stat[name]
    lr = np.log(np.maximum(val["rv1"].to_numpy(), 1e-12))
    print(f"  {name:<10} 验证期 log(预测): 均值={mu:.3f} std={sd:.3f} "
          f"[{lo:.2f},{hi:.2f}]  |  同期 log(rv1) 均值={lr.mean():.3f}")

print("\n" + "=" * 84)
print("3) 最差日：堆叠预测在哪些日子失控")
print("=" * 84)
f = d["混合堆叠_h1"].to_numpy()
loss = a / f - np.log(a / f) - 1
top = np.argsort(loss)[::-1][:8]
print(d.iloc[top][["date", "rv1"]].assign(
    堆叠=f[top], LSTM=d["单LSTM_h1"].to_numpy()[top],
    GARCH=d["GARCH(1,1)_h1"].to_numpy()[top], 损失=loss[top]).to_string(index=False))

print("\n问题定位：堆叠在这些日子给出的是否是异常小的值？")
print(f"  堆叠预测 1% 分位 = {np.quantile(f,0.01):.3e}, 5% = {np.quantile(f,0.05):.3e}")
print(f"  实现 1% 分位 = {np.quantile(a,0.01):.3e}")
