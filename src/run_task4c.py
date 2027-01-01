# -*- coding: utf-8 -*-
"""
================================================================================
任务四 · 补充检验：窗口长度敏感性（只针对 GARCH）
================================================================================
为什么只测 GARCH：
  任务四主结果里 GARCH 在 h≥3 明显变差（h=5 QLIKE 2.54，而 LSTM 0.48）。
  我的机制假说是：**扩张窗口让 GARCH 的无条件方差 ω/(1-ρ) 被 2005-2015 的
  高波动期长期拖住**，于是它在低波动的 2016-2025 系统性高估。
  这个假说可以直接检验：把 GARCH 的训练窗从"扩张"换成"滚动 5 年 / 8 年"，
  如果 QLIKE 大幅改善，假说成立。

为什么不全量重跑 LSTM 的窗长敏感性：
  每个配置要重训 20 次 LSTM（约 10 分钟）。而窗长影响的主要是"长期方差估计"，
  这在 GARCH 上是纯参数估计问题、几秒钟就能扫完；LSTM 靠输入特征里的
  log_rv_m（22 日窗）自我更新，对训练窗长度不敏感。
  因此用 GARCH 做机制检验 + 在报告中说明 LSTM 未做，是成本/信息比最优的取舍。

产出 output/task4_window_sensitivity.csv
     output/task4_garch_longrun_drift.csv
================================================================================
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import logging
logging.getLogger("statsmodels").setLevel(logging.ERROR)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import (  # noqa: E402
    HORIZONS, OUT_DIR, SEED, load_model_df, qlike, variance_floor,
)
from models_nn import H_MAX, set_seed  # noqa: E402
import pipeline as P  # noqa: E402
from run_task4 import INIT_TRAIN_END, OOS_END, make_windows  # noqa: E402

set_seed(SEED)
TD = 252


def main() -> None:
    t0 = time.time()
    print("=" * 78)
    print("任务四 · 窗口长度敏感性（GARCH）")
    print("=" * 78)

    df = load_model_df()
    windows = make_windows(df, INIT_TRAIN_END, OOS_END)
    dates = df["date"]
    dev_mask = dates <= pd.Timestamp(INIT_TRAIN_END)
    floors = np.array([variance_floor(df[f"rv{h}"].to_numpy()[dev_mask])
                       for h in HORIZONS])

    configs = {"扩张窗(全部历史)": 0, "滚动 8 年": 8 * TD, "滚动 5 年": 5 * TD}

    rows = []
    drift = []
    for w, win in enumerate(windows):
        pr = win["pred_pos"]
        realized = df[[f"rv{h}" for h in HORIZONS]].to_numpy()[pr].astype(float)
        for name, lookback in configs.items():
            tr = win["train_pos"] if lookback == 0 else win["train_pos"][-lookback:]
            fc, info = P.garch_predict(df, tr, pr)
            prm = info["params"]
            # GARCH 的无条件（长期）方差：
            #   sigma2_bar = omega / (1 - alpha - gamma/2 - beta)
            rho = prm["alpha"] + prm["gamma"] / 2 + prm["beta"]
            lr_var = prm["omega"] / max(1e-8, (1 - rho))
            # arch 里 omega 的单位是"百分数²"，还原为小数方差
            lr_var_dec = lr_var / (P.GARCH_SCALE ** 2)
            drift.append({
                "window": w, "配置": name, "n_train": len(tr),
                "持续性": rho, "长期方差": lr_var_dec,
                "样本外实现均值(h=1)": float(np.nanmean(realized[:, 0])),
                "长期方差/实现均值": lr_var_dec / float(np.nanmean(realized[:, 0])),
            })
            for k, h in enumerate(HORIZONS):
                y = realized[:, k]
                v = np.isfinite(y)
                rows.append({"窗长配置": name, "h": h,
                             "QLIKE": qlike(y[v], fc[v, k], floor=floors[k])})
        print(f"  窗口 {w+1:2d}/{len(windows)}  完成  ({time.time()-t0:.1f}s)")

    tab = pd.DataFrame(rows)
    piv = tab.pivot_table(index="窗长配置", columns="h", values="QLIKE").round(4)
    print("\nGARCH 在不同训练窗长下的样本外 QLIKE：")
    print(piv.to_string())
    piv.to_csv(OUT_DIR / "task4_window_sensitivity.csv", encoding="utf-8-sig",
               float_format="%.6g")

    dr = pd.DataFrame(drift)
    print("\nGARCH 长期方差 vs 样本外实现均值（漂移诊断）：")
    dr_sum = dr.groupby("配置")[["持续性", "长期方差", "样本外实现均值(h=1)",
                                 "长期方差/实现均值"]].mean()
    print(dr_sum.round(5).to_string())
    dr.to_csv(OUT_DIR / "task4_garch_longrun_drift.csv", index=False,
              encoding="utf-8-sig", float_format="%.8g")

    print(f"\n总耗时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
