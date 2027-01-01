# -*- coding: utf-8 -*-
"""
verify_outputs.py —— 发布前自动校验（不重训模型，秒级完成）

为什么需要这个脚本：
  一个可复现仓库最容易坏掉的地方不是代码语法，而是“结果表被改了、
  报告里的数字却还是旧的”。本脚本把报告与 README 中最关键的几条口径
  写成断言：只要有人重跑后结果漂移，或者误改了 CSV，就会立即 FAIL。

运行：
    python src/verify_outputs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
DATA = ROOT / "data"

failures: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    """打印单条检查结果；失败时记录到 failures，最后统一以非零退出码结束。"""
    if cond:
        print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))
    else:
        print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))
        failures.append(name)


def main() -> int:
    # ---------------------------------------------------------------
    # 1) 数据规模与关键字段
    # ---------------------------------------------------------------
    feat = pd.read_csv(DATA / "features.csv", encoding="utf-8-sig")
    check("features.csv 行数 = 5101", len(feat) == 5101, f"实际 {len(feat)}")
    check("features.csv 含 rv1..rv5 目标", all(f"rv{h}" in feat.columns for h in range(1, 6)))
    check("features.csv 日期从 2005-01-04 开始", str(feat["date"].iloc[0])[:10] == "2005-01-04",
          str(feat["date"].iloc[0]))
    check("target rv1 有效观测 = 5100", int(feat["rv1"].notna().sum()) == 5100)

    # ---------------------------------------------------------------
    # 2) 样本外 QLIKE 主表
    # ---------------------------------------------------------------
    q = pd.read_csv(OUT / "task4_oos_qlike_pivot.csv", encoding="utf-8-sig", index_col=0)
    for m in ["线性堆叠", "GARCH(1,1)", "随机游走(RV22)", "等权融合", "单LSTM"]:
        assert m in q.index, f"缺少模型 {m}"
    # 线性堆叠相对 GARCH 的改善区间：1.3%–3.0%
    imp_garch = [1 - q.loc["线性堆叠", str(h)] / q.loc["GARCH(1,1)", str(h)] for h in range(1, 6)]
    check("线性堆叠 vs GARCH 改善 1.3%–3.0%",
          all(0.0125 <= x <= 0.0305 for x in imp_garch),
          ", ".join(f"h{h+1}={x*100:.2f}%" for h, x in enumerate(imp_garch)))
    # 线性堆叠相对 RV22 的改善：4.5%–13%
    imp_rv = [1 - q.loc["线性堆叠", str(h)] / q.loc["随机游走(RV22)", str(h)] for h in range(1, 6)]
    check("线性堆叠 vs RV22 改善 4.5%–13%",
          all(0.045 <= x <= 0.13 for x in imp_rv),
          ", ".join(f"h{h+1}={x*100:.2f}%" for h, x in enumerate(imp_rv)))

    # ---------------------------------------------------------------
    # 3) DM 检验口径：vs GARCH 不显著、vs RV22 显著、vs 历史均值显著
    # ---------------------------------------------------------------
    dm = pd.read_csv(OUT / "task4_dm_tests.csv", encoding="utf-8-sig")
    g = dm[dm["对比"].str.contains("GARCH(1,1)", regex=False)]
    rv = dm[dm["对比"].str.contains("随机游走(RV22)", regex=False)]
    hm = dm[dm["对比"].str.contains("历史均值", regex=False)]
    check("DM(Holm) vs GARCH(1,1) 全部不显著",
          len(g) == 5 and (g["p_holm"] > 0.05).all(),
          ", ".join(f"h{r.h}={r.p_holm:.3f}" for r in g.itertuples()))
    check("DM(Holm) vs RV22 全部显著",
          len(rv) == 5 and (rv["p_holm"] < 0.05).all(),
          ", ".join(f"h{r.h}={r.p_holm:.4f}" for r in rv.itertuples()))
    check("DM(Holm) vs 历史均值 全部显著",
          len(hm) == 5 and (hm["p_holm"] < 0.05).all())

    # ---------------------------------------------------------------
    # 4) 关键负面结果
    # ---------------------------------------------------------------
    av = pd.read_csv(OUT / "task3_valid_qlike_pivot.csv", encoding="utf-8-sig", index_col=0)
    check("XGBoost 元学习器验证期 h=1 QLIKE > 2.0（被否决）",
          av.loc["混合堆叠", "1"] > 2.0, f"{av.loc['混合堆叠', '1']:.3f}")
    check("验证期线性堆叠优于 GARCH",
          all(av.loc["线性堆叠", str(h)] < av.loc["GARCH(1,1)", str(h)] for h in range(1, 6)))
    abl = pd.read_csv(OUT / "task4_ablation_stack.csv", encoding="utf-8-sig", index_col=0)
    full = abl.loc["完整(3模型)"]
    no_lstm = abl.loc["移除LSTM层"]
    check("消融：移除 LSTM 不劣化（h=5 误差 ≤ 完整模型）",
          no_lstm["5"] <= full["5"] + 1e-9,
          f"完整={full['5']:.4f}, 移除LSTM={no_lstm['5']:.4f}")

    # ---------------------------------------------------------------
    # 5) VaR 口径
    # ---------------------------------------------------------------
    var = pd.read_csv(OUT / "task5_var_backtest.csv", encoding="utf-8-sig")
    lin95 = var[(var["模型"] == "线性堆叠") & (var["置信度"].astype(str).str.contains("95"))]
    gar95 = var[(var["模型"] == "GARCH(1,1)") & (var["置信度"].astype(str).str.contains("95"))]
    check("95% VaR：线性堆叠通过 Kupiec",
          len(lin95) == 1 and str(lin95.iloc[0]["通过(5%)"]).strip() == "是")
    check("95% VaR：GARCH 未通过 Kupiec（过度保守）",
          len(gar95) == 1 and str(gar95.iloc[0]["通过(5%)"]).strip() == "否")

    # ---------------------------------------------------------------
    # 6) 文件清单完整性
    # ---------------------------------------------------------------
    outs = list(OUT.glob("*.csv"))
    figs = list((ROOT / "figures").glob("*.png"))
    required_figs = {
        "fig1_timeseries.png", "fig2_acf_pacf.png", "fig3_weekday.png",
        "fig4_corr_heatmap.png", "fig5_sarima_series.png", "fig6_garch_condvol.png",
        "fig7_oos_linear_h1_h5.png", "fig8_qlike_comparison.png", "fig9_oos_qlike.png",
        "fig10_stack_weights.png", "fig11_cumulative_loss_diff.png",
        "fig12_shap_single_xgb.png", "fig13_shap_dependence.png",
        "fig14_meta_shap_vs_weights.png", "fig15_leverage_crosssection.png",
        "fig16_var_backtest.png",
    }
    missing = sorted(required_figs - {p.name for p in figs})
    check("output 下 CSV 至少 45 个", len(outs) >= 45, f"实际 {len(outs)}")
    check("figures 下 16 张核心图齐全", not missing,
          "缺少：" + ", ".join(missing) if missing else f"实际 {len(figs)} 张")
    check("报告 PDF 存在", (ROOT / "report" / "research_report_csi300_volatility.pdf").exists())

    # ---------------------------------------------------------------
    # 汇总
    # ---------------------------------------------------------------
    print("\n" + "=" * 64)
    if failures:
        print(f"校验失败 {len(failures)} 项：" + "；".join(failures))
        return 1
    print("全部校验通过：结果表与 README/报告口径一致。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
