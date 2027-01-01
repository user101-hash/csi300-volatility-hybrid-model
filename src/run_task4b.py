# -*- coding: utf-8 -*-
"""
================================================================================
任务四 · 补充实验：消融 / 稳健性 / 危机期
================================================================================
不重跑 walk-forward（604 秒），直接读取 task4_wf_state.npz，做三类补充：

  A. 消融实验
     A1 移除堆叠组件（SARIMA / GARCH / LSTM）—— 用已有基模型预测重算，免费
     A2 移除 LSTM 的输入特征组（GARCH条件方差 / 量价）—— 需重训 LSTM（单次切分）
     A3 移除"融合层"（对比单模型与等权）

  B. 稳健性检验
     B1 换波动率代理：用 Parkinson 方差 park_h 替代 rv_h 重算 QLIKE（免费）
     B2 换方差下界：0.1% / 5%（默认 1%）重算 QLIKE（免费）
     B3 分时段：2016-2019 vs 2020-2025（免费）
     B4 逐年在 task4_by_year.csv 已有

  C. 危机期单独评估
     2008 / 2015 / 2020 三段，各自用**危机前的全部数据**训练、只预测危机期。
     为什么这样设计：主设计的初始训练窗是 2005-2015，导致 2008 与 2015 都在
     训练集内、不可能样本外评估。这里用"危机前训练"的方式补上，是唯一严谨的做法。
     注意 2008 危机前只有约 3 年数据（700+ 天），训练样本偏少，结果仅供参考。
================================================================================
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
import logging
logging.getLogger("statsmodels").setLevel(logging.ERROR)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import (  # noqa: E402
    FIG_DIR, HORIZONS, OUT_DIR, SEED, feature_columns, load_model_df, qlike,
    variance_floor,
)
from models_nn import H_MAX, TARGET_SCALE, WINDOW, TrainConfig, set_seed  # noqa: E402
import pipeline as P  # noqa: E402
from run_task4 import (  # noqa: E402
    dm_test, equal_weight_stack, holm_correction, online_linear_stack,
)

set_seed(SEED)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DengXian"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"

SUB3 = ("sarima", "garch", "lstm")


# ==============================================================================
# 0. 载入 walk-forward 状态
# ==============================================================================
def load_state(df: pd.DataFrame) -> dict:
    """载入主 walk-forward 的结果（不重跑模型）。

    注意 npz 里的键是**中文模型名**（pred_SARIMA、pred_GARCH(1,1) 等），
    这里映射回内部短名，方便后续代码引用。
    """
    z = np.load(OUT_DIR / "task4_wf_state.npz", allow_pickle=True)
    pos = z["pos"]
    key_map = {
        "sarima": "pred_SARIMA",
        "garch": "pred_GARCH(1,1)",
        "gjr": "pred_GJR-GARCH",
        "lstm": "pred_单LSTM",
        "har": "pred_HAR-RV",
        "rw": "pred_随机游走(RV22)",
        "hist": "pred_历史均值",
        "xgb_single": "pred_单XGBoost",
        "equal": "pred_等权融合",
        "stack_saved": "pred_线性堆叠",
    }
    base = {k: z[v] for k, v in key_map.items()}
    return {"pos": pos, "window_id": z["window_id"],
            "dates": pd.to_datetime(z["dates"]),
            "realized": z["realized"], "base": base,
            "floors": np.array([variance_floor(
                df[f"rv{h}"].to_numpy()[df["date"] <= pd.Timestamp("2015-12-31")])
                for h in HORIZONS])}


# ==============================================================================
# A. 消融
# ==============================================================================
def ablation_stack(st: dict) -> pd.DataFrame:
    """A1/A3：改堆叠用的基模型子集，重算 QLIKE（不重训任何模型）。

    这一步之所以免费：融合权重只是已有基模型预测的线性组合，
    换个子集重估权重是纯线性代数，秒级完成。
    """
    base, realized, wid = st["base"], st["realized"], st["window_id"]
    variants = {
        "完整(3模型)": ("sarima", "garch", "lstm"),
        "移除SARIMA层": ("garch", "lstm"),
        "移除GARCH层": ("sarima", "lstm"),
        "移除LSTM层": ("sarima", "garch"),
        "仅LSTM": ("lstm",),
        "仅GARCH": ("garch",),
        "仅SARIMA": ("sarima",),
    }
    rows = []
    for name, sub in variants.items():
        if len(sub) == 1:
            pred = base[sub[0]]                      # 单模型，无需融合
        else:
            pred = online_linear_stack(base, realized, wid, subset=sub)
        for k, h in enumerate(HORIZONS):
            y = realized[:, k]
            v = np.isfinite(y)
            rows.append({"消融方案": name, "h": h,
                         "QLIKE": qlike(y[v], pred[v, k], floor=st["floors"][k])})
    tab = pd.DataFrame(rows)
    piv = tab.pivot_table(index="消融方案", columns="h", values="QLIKE")
    return piv.round(4)


def ablation_lstm_features(df: pd.DataFrame, cfg: TrainConfig) -> pd.DataFrame:
    """A2：移除 LSTM 的输入特征组，重新训练 LSTM 对比。

    为什么只在单次切分（2005-2015 训练 → 2016-2019 验证）上做：
      完整 walk-forward 下每变体要重训 20 次 LSTM（约 10 分钟/变体）。
      消融的目的是"看特征组有没有用"，单次切分足够回答，
      且成本从 20 分钟降到 20 秒。这是有意的取舍，需在报告中说明。
    """
    dates = df["date"]
    dev = np.where(dates <= pd.Timestamp("2015-12-31"))[0]
    val = np.where((dates > pd.Timestamp("2015-12-31")) &
                   (dates <= pd.Timestamp("2019-12-31")))[0]

    # 先拟合一次 GARCH，拿到条件方差特征（各变体共用同一 GARCH 参数）
    _, info_g = P.garch_predict(df, dev, val)
    sig2 = P.garch_sigma2_feature(df, dev, info_g["params"])

    full_feats = list(P.LSTM_FEATURES)
    variants = {
        "完整": full_feats,
        "去GARCH条件方差": [f for f in full_feats if f != "garch_sig2"],
        "去量价特征": [f for f in full_feats
                       if f not in ("vol_chg", "turnover", "amihud")],
        "去长记忆特征": [f for f in full_feats
                         if f not in ("log_v_d", "log_rv_m")],
    }
    rows = []
    for name, feats in variants.items():
        P.LSTM_FEATURES = feats          # 临时替换模块级特征清单
        fc, info = P.lstm_predict(df, dev, val, sig2, cfg)
        for k, h in enumerate(HORIZONS):
            y = df[f"rv{h}"].to_numpy()[val]
            v = np.isfinite(y)
            rows.append({"LSTM特征方案": name, "n_features": len(feats),
                         "h": h, "QLIKE": qlike(y[v], fc[v, k],
                                                floor=st_floors[k])})
        print(f"    LSTM变体[{name}]: {len(feats)} 个特征, "
              f"best_epoch={info['best_epoch']}")
    P.LSTM_FEATURES = full_feats          # 恢复，避免影响后续
    tab = pd.DataFrame(rows)
    return tab.pivot_table(index="LSTM特征方案", columns="h",
                           values="QLIKE").round(4)


# ==============================================================================
# B. 稳健性
# ==============================================================================
def robustness_proxy(df: pd.DataFrame, st: dict) -> pd.DataFrame:
    """B1：用 Parkinson 方差 park_h 作为实现方差的代理，重算 QLIKE。

    为什么这是最重要的稳健性检验之一：
      QLIKE 是对"代理"计算的，如果只在 r² 代理上成立，说明结论依赖特定代理。
      Parkinson 方差用日内高低价，抽样噪声比 r² 小得多（单日 r² 的噪声约是
      真实方差的 2 倍标准差）。若排名在两种代理下一致，结论更可信。
    """
    pos = st["pos"]
    park = df[[f"park{h}" for h in HORIZONS]].to_numpy()[pos].astype(float)
    models = {
        "线性堆叠": st["stack"], "GARCH(1,1)": st["base"]["garch"],
        "单LSTM": st["base"]["lstm"], "HAR-RV": st["base"]["har"],
        "随机游走(RV22)": st["base"]["rw"],
    }
    rows = []
    for k, h in enumerate(HORIZONS):
        for name, arr in models.items():
            # 注意：park_h 在样本末尾有 NaN（未来 h 天不可得），
            # 而 models.qlike 用 np.mean（不是 nanmean），不掩码会整列变 NaN，
            # pivot_table 再把 NaN 丢掉 → 结果变成空 DataFrame。
            # 我第一版就是漏了这一步，B1 输出空表。
            for proxy_name, ysrc in (("rv(r²)", st["realized"][:, k]),
                                     ("Parkinson", park[:, k])):
                m = np.isfinite(ysrc) & np.isfinite(arr[:, k]) & (ysrc > 0)
                rows.append({
                    "代理": proxy_name, "h": h, "模型": name,
                    "QLIKE": qlike(ysrc[m], arr[m, k], floor=st["floors"][k]),
                    "n": int(m.sum())})
    tab = pd.DataFrame(rows)
    return tab.pivot_table(index=["代理", "模型"], columns="h",
                           values="QLIKE").round(4)


def robustness_floor(df: pd.DataFrame, st: dict) -> pd.DataFrame:
    """B2：方差下界取 0.1% / 1% / 5% 三种，检查 QLIKE 排名是否稳定。"""
    pos = st["pos"]
    models = {
        "线性堆叠": st["stack"], "GARCH(1,1)": st["base"]["garch"],
        "单LSTM": st["base"]["lstm"], "随机游走(RV22)": st["base"]["rw"],
    }
    rows = []
    for rel in (0.001, 0.01, 0.05):
        fl = np.array([variance_floor(
            df[f"rv{h}"].to_numpy()[df["date"] <= pd.Timestamp("2015-12-31")],
            rel=rel) for h in HORIZONS])
        for k, h in enumerate(HORIZONS):
            y = st["realized"][:, k]
            v = np.isfinite(y)
            for name, arr in models.items():
                rows.append({"下界比例": f"{rel:.1%}", "h": h, "模型": name,
                             "QLIKE": qlike(y[v], arr[v, k], floor=fl[k])})
    tab = pd.DataFrame(rows)
    return tab.pivot_table(index=["下界比例", "模型"], columns="h",
                           values="QLIKE").round(4)


def robustness_subsample(st: dict) -> pd.DataFrame:
    """B3：2016-2019 vs 2020-2025 两个子期，检查结论稳定性。"""
    yr = st["dates"].year
    models = {
        "线性堆叠": st["stack"], "GARCH(1,1)": st["base"]["garch"],
        "单LSTM": st["base"]["lstm"], "随机游走(RV22)": st["base"]["rw"],
    }
    rows = []
    for label, m in (("2016-2019", yr <= 2019), ("2020-2025", yr >= 2020)):
        for k, h in enumerate(HORIZONS):
            y = st["realized"][m, k]
            v = np.isfinite(y)
            for name, arr in models.items():
                rows.append({"子期": label, "h": h, "模型": name,
                             "QLIKE": qlike(y[v], arr[m, k][v],
                                            floor=st["floors"][k])})
    tab = pd.DataFrame(rows)
    return tab.pivot_table(index=["子期", "模型"], columns="h",
                           values="QLIKE").round(4)


# ==============================================================================
# C. 危机期（危机前训练 → 只预测危机期）
# ==============================================================================
def crisis_test(df: pd.DataFrame, cfg: TrainConfig) -> pd.DataFrame:
    """对 2008 / 2015 / 2020 三段危机，用危机前的数据训练、只预测危机期。

    为什么必须"危机前训练"：
      若用包含危机的数据训练再预测危机期，那是样本内拟合，毫无意义。
      这里严格只用在危机开始日之前的数据估参数。
    """
    dates = df["date"]
    crises = [("2008金融危机", "2008-01-01", "2008-12-31"),
              ("2015股灾", "2015-06-01", "2015-09-30"),
              ("2020疫情", "2020-01-20", "2020-04-30")]
    rows = []
    print("\n[危机期] 危机前训练 → 只预测危机期")
    for name, a, b in crises:
        tr = np.where(dates < pd.Timestamp(a))[0]
        pr = np.where((dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b)))[0]
        # purge 训练集末尾 H_MAX 行
        tr = tr[:-H_MAX]
        if len(tr) < 300 or len(pr) < 20:
            print(f"  {name}: 训练 {len(tr)} / 预测 {len(pr)} → 样本不足，跳过")
            continue
        t0 = time.time()
        res = P.fit_predict_bases(df, tr, pr, cfg, verbose=False)
        realized = df[[f"rv{h}" for h in HORIZONS]].to_numpy()[pr].astype(float)
        stack = online_linear_stack(res, realized, np.zeros(len(pr), int),
                                   subset=SUB3, warmup=1)
        fl = np.array([variance_floor(df[f"rv{h}"].to_numpy()[tr])
                       for h in HORIZONS])
        models = {"线性堆叠": stack, "GARCH(1,1)": res["garch"],
                  "单LSTM": res["lstm"], "随机游走(RV22)": res["rw"]}
        for k, h in enumerate(HORIZONS):
            y = realized[:, k]
            v = np.isfinite(y)
            for mn, arr in models.items():
                rows.append({"危机": name, "训练样本": len(tr), "h": h,
                             "模型": mn,
                             "QLIKE": qlike(y[v], arr[v, k], floor=fl[k])})
        print(f"  {name}: 训练 {len(tr)} 行(至 {dates.iloc[tr[-1]].date()}), "
              f"预测 {len(pr)} 行, {time.time()-t0:.1f}s")
    tab = pd.DataFrame(rows)
    return tab.pivot_table(index=["危机", "模型"], columns="h",
                           values="QLIKE").round(4)


# ==============================================================================
# 权重演化（图）
# ==============================================================================
def stack_weight_history(st: dict) -> pd.DataFrame:
    """重算在线堆叠的权重随窗口的演化，用于作图与解释。

    为什么值得单独看：任务三发现"h 越大 LSTM 权重越高"，这里要检验
    这个结论在真正的样本外滚动中是否稳定。
    """
    from scipy.optimize import minimize

    base, realized, wid = st["base"], st["realized"], st["window_id"]
    wins = np.unique(wid)
    out = []
    for k, h in enumerate(HORIZONS):
        A = np.column_stack([np.log(np.maximum(base[m][:, k], 1e-12))
                             for m in SUB3])
        a = np.maximum(realized[:, k], 1e-12)
        w_cur = np.ones(3) / 3
        for wi in wins:
            hist = wid < wi
            if hist.sum() >= 200:
                Ah, ah = A[hist], a[hist]

                def obj(x):
                    w = np.abs(x) + 1e-9
                    w = w / w.sum()
                    f = np.exp(Ah @ w)
                    return float(np.mean(ah / f - np.log(ah / f) - 1.0))

                r = minimize(obj, w_cur, method="Nelder-Mead",
                             options={"xatol": 1e-8, "fatol": 1e-10,
                                      "maxiter": 3000})
                ww = np.abs(r.x) + 1e-9
                w_cur = ww / ww.sum()
            out.append({"window_id": int(wi), "h": h,
                        "SARIMA": w_cur[0], "GARCH": w_cur[1],
                        "LSTM": w_cur[2]})
    return pd.DataFrame(out)


# ==============================================================================
# 主流程
# ==============================================================================
st_floors = None


def main() -> None:
    global st_floors
    t_start = time.time()
    print("=" * 78)
    print("任务四 · 补充实验：消融 / 稳健性 / 危机期")
    print("=" * 78)

    df = load_model_df()
    st = load_state(df)
    st_floors = st["floors"]
    pos, wid, realized, base = st["pos"], st["window_id"], st["realized"], st["base"]

    # 主结果里的线性堆叠预测（与任务四主脚本同一算法），保存备用
    st["stack"] = online_linear_stack(base, realized, wid, subset=SUB3)

    cfg = TrainConfig(window=WINDOW, hidden=32, n_layers=1, dropout=0.1,
                      lr=1e-3, batch_size=64, max_epochs=150, patience=15,
                      seed=SEED, verbose=False)

    # ---------- A1/A3 消融 ----------
    print("\n[A1] 移除堆叠组件（免费：只重估融合权重）")
    abl = ablation_stack(st)
    print(abl.to_string())
    abl.to_csv(OUT_DIR / "task4_ablation_stack.csv", encoding="utf-8-sig",
               float_format="%.6g")

    print("\n[A2] 移除 LSTM 输入特征组（需重训 LSTM，单次切分 2005-2015→2016-2019）")
    abl2 = ablation_lstm_features(df, cfg)
    print(abl2.to_string())
    abl2.to_csv(OUT_DIR / "task4_ablation_lstm_features.csv", encoding="utf-8-sig",
                float_format="%.6g")

    # ---------- B 稳健性 ----------
    print("\n[B1] 换波动率代理（rv → Parkinson）")
    rb1 = robustness_proxy(df, st)
    print(rb1.to_string())
    rb1.to_csv(OUT_DIR / "task4_robust_proxy.csv", encoding="utf-8-sig",
               float_format="%.6g")

    print("\n[B2] 换方差下界（0.1% / 1% / 5%）")
    rb2 = robustness_floor(df, st)
    print(rb2.to_string())
    rb2.to_csv(OUT_DIR / "task4_robust_floor.csv", encoding="utf-8-sig",
               float_format="%.6g")

    print("\n[B3] 子期稳定性（2016-2019 vs 2020-2025）")
    rb3 = robustness_subsample(st)
    print(rb3.to_string())
    rb3.to_csv(OUT_DIR / "task4_robust_subsample.csv", encoding="utf-8-sig",
               float_format="%.6g")

    # ---------- C 危机期 ----------
    cr = crisis_test(df, cfg)
    print("\n[C] 危机期 QLIKE")
    print(cr.to_string())
    cr.to_csv(OUT_DIR / "task4_crisis.csv", encoding="utf-8-sig",
              float_format="%.6g")

    # ---------- 权重演化 ----------
    print("\n[权重演化] 在线堆叠的各组件权重")
    wh = stack_weight_history(st)
    wsum = wh.groupby("h")[["SARIMA", "GARCH", "LSTM"]].mean()
    print(wsum.round(3).to_string())
    wh.to_csv(OUT_DIR / "task4_stack_weights.csv", index=False,
              encoding="utf-8-sig", float_format="%.6g")

    # ---------- 图 ----------
    _plot_all(st, wh, abl)

    print(f"\n总耗时 {time.time() - t_start:.1f}s")


def _plot_all(st: dict, wh: pd.DataFrame, abl: pd.DataFrame) -> None:
    """三张图：QLIKE 对比、权重演化、累计损失差。"""
    # 图 9：QLIKE 对比（h=1 与 h=5）
    ev = pd.read_csv(OUT_DIR / "task4_oos_evaluation.csv", encoding="utf-8-sig")
    piv = ev.pivot_table(index="模型", columns="h", values="QLIKE")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for ax, hh in zip(axes, (1, 5)):
        sub = piv[hh].sort_values()
        colors = ["#c00000" if n == "线性堆叠" else
                  ("#ed7d31" if "GARCH" in n or "SARIMA" in n else "#2e75b6")
                  for n in sub.index]
        ax.barh(range(len(sub)), sub.to_numpy(), color=colors)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(sub.index, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("QLIKE（越小越好）")
        ax.set_title(f"样本外 QLIKE（2016–2025, h={hh}）")
        for i, v in enumerate(sub.to_numpy()):
            ax.text(v * 1.01, i, f"{v:.3f}", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_oos_qlike.png")
    plt.close(fig)

    # 图 10：权重随时间演化（5 个 h 各一条）
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        sub = wh[wh["h"] == h]
        for col, c in (("SARIMA", "#2e75b6"), ("GARCH", "#ed7d31"),
                       ("LSTM", "#c00000")):
            ax.plot(sub["window_id"], sub[col], marker="o", ms=2.5, lw=1.2,
                    color=c, label=col)
        ax.set_title(f"h={h}")
        ax.set_xlabel("窗口编号")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("融合权重")
    axes[-1].legend(fontsize=8, loc="center right")
    fig.suptitle("在线线性堆叠的组件权重演化（每个 h 的权重只用此前样本外数据估计）",
                 y=1.02, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_stack_weights.png")
    plt.close(fig)

    # 图 11：累计 QLIKE 损失差（混合 vs GARCH / 混合 vs LSTM），h=1 与 h=5
    from run_task4 import qlike_loss_series
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, hh in zip(axes, (1, 5)):
        k = hh - 1
        y = st["realized"][:, k]
        v = np.isfinite(y)
        d_g = (qlike_loss_series(y[v], st["stack"][v, k], st["floors"][k])
               - qlike_loss_series(y[v], st["base"]["garch"][v, k],
                                   st["floors"][k]))
        d_l = (qlike_loss_series(y[v], st["stack"][v, k], st["floors"][k])
               - qlike_loss_series(y[v], st["base"]["lstm"][v, k],
                                   st["floors"][k]))
        ax.plot(st["dates"][v], np.cumsum(d_g), color="#ed7d31", lw=1.4,
                label="vs GARCH(1,1)")
        ax.plot(st["dates"][v], np.cumsum(d_l), color="#2e75b6", lw=1.4,
                label="vs 单LSTM")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"累计 QLIKE 损失差（h={hh}）")
        ax.set_ylabel("累计差（<0 表示混合更好）")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_cumulative_loss_diff.png")
    plt.close(fig)
    print("[图] fig9_oos_qlike.png / fig10_stack_weights.png / fig11_cumulative_loss_diff.png")


if __name__ == "__main__":
    main()
