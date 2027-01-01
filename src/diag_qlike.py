# -*- coding: utf-8 -*-
"""诊断：为什么 QLIKE 会出现 3595 这种荒谬值？堆叠为什么反而不如基模型？
检查每个模型预测值的分布、QLIKE 的分解、以及是否被少数极端日主导。
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import qlike

ROOT = Path(__file__).resolve().parent.parent
d = pd.read_csv(ROOT / "output" / "task3_valid_predictions.csv",
                parse_dates=["date"], encoding="utf-8-sig")
print(f"验证期 {len(d)} 行, {d['date'].min().date()} ~ {d['date'].max().date()}")

models = ["随机游走", "历史均值", "HAR-RV", "GARCH(1,1)", "GJR-GARCH",
          "SARIMA", "单LSTM", "单XGBoost", "混合堆叠"]
h = 1
a = d[f"rv{h}"].to_numpy()

print(f"\n{'模型':<12} {'预测均值':>10} {'预测中位':>10} {'预测最小':>10} "
      f"{'实现均值':>10} {'QLIKE':>9} {'截尾QLIKE':>10} {'f<0.1a占比':>10}")
print("-" * 90)
rows = []
for m in models:
    f = d[f"{m}_h{h}"].to_numpy()
    q = qlike(a, f)
    # 截尾：去掉损失最大的 1% 后重算（检验是否被极端日主导）
    loss = np.maximum(a, 1e-12) / np.maximum(f, 1e-12) \
        - np.log(np.maximum(a, 1e-12) / np.maximum(f, 1e-12)) - 1
    thr = np.quantile(loss, 0.99)
    q_trim = float(np.mean(loss[loss <= thr]))
    frac = float(np.mean(f < 0.1 * a))
    print(f"{m:<12} {f.mean():>10.3e} {np.median(f):>10.3e} {f.min():>10.3e} "
          f"{a.mean():>10.3e} {q:>9.4f} {q_trim:>10.4f} {frac*100:>9.2f}%")
    rows.append({"模型": m, "QLIKE": q, "截尾QLIKE": q_trim,
                 "f<0.1a占比": frac,
                 "预测均值": f.mean(), "实现均值": a.mean()})

# 找出对 QLIKE 贡献最大的 10 个交易日
print("\n对 QLIKE 贡献最大的 10 天（以混合堆叠为例）:")
f = d[f"混合堆叠_h{h}"].to_numpy()
loss = a / f - np.log(a / f) - 1
top = np.argsort(loss)[::-1][:10]
print(d.iloc[top][["date", f"rv{h}"]].assign(
    预测=f[top], 损失=loss[top]).to_string(index=False))

# 这些日子的 r_t^2（随机游走预测的分母）
print("\n随机游走为什么爆炸：检查 r_t^2 的极小值")
r2 = d["随机游走_h1"].to_numpy()   # = r_t^2
print(f"  r_t^2 最小值 = {r2.min():.3e}, 1%分位 = {np.quantile(r2,0.01):.3e}")
print(f"  对应 QLIKE 贡献最大日的 r_t^2 = {r2[np.argsort(-(a/r2))[:5]]}")
print(f"  → 这些日子收益几乎为 0，r_t^2 ~ 1e-9，用它预测方差必然灾难性低估")

# 逐 h 看各模型的相对表现（截尾 QLIKE）
print("\n" + "=" * 90)
print("各 h 的截尾 QLIKE（去掉损失最大的 1%，抗极端日）")
print("=" * 90)
recs = []
for hh in range(1, 6):
    aa = d[f"rv{hh}"].to_numpy()
    for m in models:
        ff = d[f"{m}_h{hh}"].to_numpy()
        q = qlike(aa, ff)
        loss = aa / ff - np.log(aa / ff) - 1
        thr = np.quantile(loss, 0.99)
        recs.append({"h": hh, "模型": m, "QLIKE": q,
                     "截尾QLIKE": float(np.mean(loss[loss <= thr]))})
tab = pd.DataFrame(recs)
for hh in range(1, 6):
    sub = tab[tab["h"] == hh].sort_values("截尾QLIKE")
    print(f"\nh={hh}: " + " | ".join(
        f"{r['模型']}={r['截尾QLIKE']:.3f}" for _, r in sub.iterrows()))

tab.to_csv(ROOT / "output" / "task3_qlike_diagnostic.csv", index=False,
           encoding="utf-8-sig", float_format="%.6g")
print(f"\n[输出] {ROOT / 'output' / 'task3_qlike_diagnostic.csv'}")
