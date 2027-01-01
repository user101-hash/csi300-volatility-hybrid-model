# -*- coding: utf-8 -*-
"""从已保存的验证期预测 CSV 重绘样本外对比图（不重跑模型）。
改成画"线性堆叠"——因为 XGBoost 堆叠在 h=1 已确认失效（QLIKE 2.45），
画它没有信息量。"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

d = pd.read_csv(ROOT / "output" / "task3_valid_predictions.csv",
                parse_dates=["date"], encoding="utf-8-sig")

# 图7：线性堆叠 vs 实现（h=1 与 h=5 两联图）
fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.0), sharex=True)
for ax, h in zip(axes, (1, 5)):
    real = np.sqrt(d[f"rv{h}"].to_numpy() * 252) * 100
    pred = np.sqrt(d[f"线性堆叠_h{h}"].to_numpy() * 252) * 100
    ax.plot(d["date"], real, color="#7f7f7f", lw=0.7, alpha=0.85,
            label=f"已实现波动率（{h}日，年化）")
    ax.plot(d["date"], pred, color="#c00000", lw=0.9,
            label=f"线性堆叠预测（h={h}）")
    ax.fill_between(d["date"], 0, 20, color="#2e75b6", alpha=0.07)
    ax.set_ylabel("年化波动率 (%)")
    ax.set_title(f"验证期（2016–2019）样本外预测 vs 实现：h={h}")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_ylim(0, max(real.max(), pred.max()) * 1.15)
fig.tight_layout()
fig.savefig(FIG / "fig7_oos_linear_h1_h5.png")
plt.close(fig)

# 图8：QLIKE 柱状图，高亮"线性堆叠"与"混合堆叠"两个融合方案
ev = pd.read_csv(ROOT / "output" / "task3_valid_evaluation.csv",
                 encoding="utf-8-sig")
piv = ev.pivot_table(index="模型", columns="h", values="QLIKE")

order_pref = ["线性堆叠", "混合堆叠"]
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
for ax, hh in zip(axes, (1, 5)):
    sub = piv[hh].sort_values()
    colors = []
    for n in sub.index:
        if n == "线性堆叠":
            colors.append("#c00000")
        elif n == "混合堆叠":
            colors.append("#ed7d31")
        else:
            colors.append("#2e75b6")
    ax.barh(range(len(sub)), sub.to_numpy(), color=colors)
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels(sub.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("QLIKE（越小越好）")
    ax.set_title(f"验证期 QLIKE（h={hh}）")
    for i, v in enumerate(sub.to_numpy()):
        ax.text(v * 1.01, i, f"{v:.3f}", va="center", fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "fig8_qlike_comparison.png")
plt.close(fig)
print("已重绘 fig7_oos_linear_h1_h5.png 与 fig8_qlike_comparison.png")
print(piv.round(4).to_string())
