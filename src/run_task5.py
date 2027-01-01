# -*- coding: utf-8 -*-
"""
================================================================================
任务五 · 结果解释（经济学家翻译官）
================================================================================
五个部分：

A. SHAP 分析单 XGBoost（35 个原始特征）
   —— 回答"什么特征真的驱动沪深300 的波动率"。
   注意：这不是堆叠元学习器，而是独立训练的 35 特征 XGBoost 基准。
   为什么单独做它：任务四已证明 XGBoost 元学习器失败（只有 3 个高度共线输入），
   对它做 SHAP 只能看出"它偏信谁"，看不出经济含义。真正的经济信息在 35 特征模型里。

B. SHAP 分析失败的元学习器 + 线性堆叠权重对照
   —— 回答"为什么融合层不行"，并检验"危机时 GARCH 权重上升"这个假说。

C. 牛/熊/震荡分段的业绩差异与原因

D. 杠杆效应的经济含义（含 5 只指数的横截面检验）
   —— 用沪市/深市、大盘/中盘/小盘/成长的对比，定位"A 股杠杆效应弱"的原因。

E. 把 QLIKE 差异翻译成经济价值（VaR 击穿率 + Kupiec 检验）
   —— "QLIKE 低 2%" 对非专业人士无意义；"95% VaR 击穿次数从 X 降到 Y" 有。
================================================================================
"""
from __future__ import annotations

import sys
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
    FIG_DIR, HORIZONS, OUT_DIR, SEED, Standardizer, extract_garch_params,
    feature_columns, fit_garch, load_model_df, mse, qlike, variance_floor,
)
from models_nn import H_MAX, TARGET_SCALE, WINDOW, TrainConfig, set_seed  # noqa: E402
import pipeline as P  # noqa: E402
import stacking as S  # noqa: E402
from run_task4 import dm_test, holm_correction  # noqa: E402

set_seed(SEED)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DengXian"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"

SUB3 = ("sarima", "garch", "lstm")

# 特征的中文名与金融含义（SHAP 图与表格要用）
FEATURE_CN = {
    "r": "当日收益率", "r2": "当日收益平方", "abs_r": "绝对收益",
    "r_lag1": "滞后1日收益", "r_lag2": "滞后2日收益", "r_lag3": "滞后3日收益",
    "r_lag4": "滞后4日收益", "r_lag5": "滞后5日收益",
    "rv_d": "当日已实现方差", "rv_w": "5日已实现方差", "rv_m": "22日已实现方差",
    "log_rv_d": "log当日方差", "log_rv_w": "log5日方差", "log_rv_m": "log22日方差",
    "park_d": "当日Parkinson方差", "park_w": "Parkinson周均值",
    "park_m": "Parkinson月均值", "log_park_w": "log Parkinson周均值",
    "v_d": "低噪声日方差代理", "log_v_d": "log低噪声日方差",
    "vol_ratio": "当日/月度波动倍数",
    "vol_chg": "成交量变化率", "log_amount": "log成交额",
    "turnover": "换手率", "turnover_ratio": "换手率/均值",
    "amihud": "Amihud非流动性", "hl_range": "日内振幅", "gap": "隔夜跳空",
    "adr": "涨跌家数比", "up_ratio": "上涨家数占比", "adr_chg": "涨跌家数比变化",
    "ma_gap20": "距20日均线偏离", "mom5": "5日动量", "mom20": "20日动量",
    "dow": "星期", "month": "月份",
}


def cn(name: str) -> str:
    return FEATURE_CN.get(name, name)


# ==============================================================================
# 数据与模型准备
# ==============================================================================
def build_dev_valid(df: pd.DataFrame):
    d = df["date"]
    dev = np.where(d <= pd.Timestamp("2015-12-31"))[0]
    val = np.where((d > pd.Timestamp("2015-12-31")) &
                   (d <= pd.Timestamp("2019-12-31")))[0]
    return dev, val


def train_single_xgb_for_shap(df: pd.DataFrame, dev: np.ndarray,
                              val: np.ndarray) -> dict:
    """训练 35 特征的 XGBoost（reg:gamma）并返回每个 h 的模型，供 SHAP 使用。"""
    feats = feature_columns(df)
    X = df[feats].to_numpy(dtype=np.float64)
    Y = df[[f"rv{h}" for h in HORIZONS]].to_numpy() * TARGET_SCALE
    Y = np.maximum(np.nan_to_num(Y, nan=1e-5), 1e-5)
    scaler = Standardizer().fit(X[dev])
    Xs = scaler.transform(X)

    models = {}
    for k, h in enumerate(HORIZONS):
        cut = int(len(dev) * 0.85)
        tr, va = dev[:cut - H_MAX], dev[cut:]
        y_all = Y[:, k]                     # 注意：必须按位置索引取子集，
        m = S.fit_xgb(Xs[tr], y_all[tr],    # 不能把全长数组直接当训练标签
                      Xs[va], y_all[va],
                      params={"n_estimators": 500, "max_depth": 3,
                              "learning_rate": 0.05}, early_stopping=40)
        models[h] = m
    return {"models": models, "X_val": Xs[val], "feats": feats, "val": val}


# ==============================================================================
# A. SHAP 分析单 XGBoost
# ==============================================================================
def shap_single_xgb(rs: dict) -> pd.DataFrame:
    """对 35 特征 XGBoost 在验证期做 SHAP，输出每个 h 的特征重要性。

    SHAP 值的经济读法：
      对第 i 个观测、第 j 个特征，SHAP 值 = "该特征把预测从基准值推高/推低了多少"
      （单位是模型输出空间，这里是 Gamma 的 log 链接空间，即 log 方差）。
      正的 SHAP 值 = 该特征使预测波动率上升。
    """
    import shap

    feats = rs["feats"]
    X_val = rs["X_val"]
    rows = []
    imp_all = {}
    for k, h in enumerate(HORIZONS):
        model = rs["models"][h]
        expl = shap.TreeExplainer(model)
        sv = expl.shap_values(X_val)
        sv = np.asarray(sv)
        if sv.ndim == 3:            # 老版本 shap 可能返回 (n, feat, out)
            sv = sv[:, :, 0]
        imp = np.abs(sv).mean(axis=0)
        imp_all[h] = pd.Series(imp, index=feats)
        for j, f in enumerate(feats):
            rows.append({"h": h, "特征": f, "中文名": cn(f),
                         "平均|SHAP|": float(imp[j])})
    tab = pd.DataFrame(rows)
    piv = tab.pivot_table(index=["特征", "中文名"], columns="h",
                          values="平均|SHAP|")
    return piv


def plot_shap_importance(piv: pd.DataFrame) -> None:
    """图 12：两个 h 的特征重要性 Top 12（横条图）。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    for ax, h in zip(axes, (1, 5)):
        s = piv[h].sort_values(ascending=False).head(12)
        labels = [cn(i[0]) for i in s.index]
        ax.barh(range(len(s)), s.to_numpy(), color="#2e75b6")
        ax.set_yticks(range(len(s)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("平均 |SHAP|（对 log 方差预测的推动量）")
        ax.set_title(f"XGBoost 特征重要性（h={h}，验证期 2016–2019）")
        for i, v in enumerate(s.to_numpy()):
            ax.text(v * 1.01, i, f"{v:.3f}", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig12_shap_single_xgb.png")
    plt.close(fig)


def shap_dependence(rs: dict, feats: list[str]) -> None:
    """图 13：关键特征的 SHAP 依赖图（特征值 → SHAP 值），看是否单调、有无阈值。"""
    import shap

    model = rs["models"][1]        # h=1
    expl = shap.TreeExplainer(model)
    sv = np.asarray(expl.shap_values(rs["X_val"]))
    if sv.ndim == 3:
        sv = sv[:, :, 0]
    X_val = rs["X_val"]

    # 只画在 Top 重要性里的特征
    imp = np.abs(sv).mean(axis=0)
    top_idx = np.argsort(imp)[::-1][:4]

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, j in zip(axes, top_idx):
        ax.scatter(X_val[:, j], sv[:, j], s=3, alpha=0.35, color="#c00000")
        ax.axhline(0, color="k", lw=0.7)
        ax.set_xlabel(f"{cn(feats[j])}（标准化值）")
        ax.set_ylabel("SHAP 值")
        ax.set_title(cn(feats[j]), fontsize=10)
        ax.grid(alpha=0.2)
    fig.suptitle("SHAP 依赖图（h=1）：特征取值如何影响 log 方差预测", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig13_shap_dependence.png")
    plt.close(fig)


# ==============================================================================
# B. 元学习器 SHAP + 线性堆叠权重对照
# ==============================================================================
def shap_meta_and_weights(df: pd.DataFrame, dev: np.ndarray, val: np.ndarray,
                          cfg: TrainConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """对失败的 XGBoost 元学习器做 SHAP，并与线性堆叠权重对照。

    元学习器只有 3 个输入（三个基模型的 log 预测），所以 SHAP 的重要性
    直接就是"三个基模型的相对重要性"。这正好回答用户要求的
    "各基础模型的重要性"。
    """
    from scipy.optimize import minimize
    import shap

    # 1) 在 dev 上生成 OOF（4 折扩张窗口），用于训练元学习器
    n = len(dev)
    edges = [int(n * (0.5 + 0.5 * k / 4)) for k in range(5)]
    oof = {m: np.full((n, H_MAX), np.nan) for m in SUB3}
    mask = np.zeros(n, dtype=bool)
    print("   生成 OOF（4 折，用于训练元学习器）...")
    for k in range(4):
        tr_rel = np.arange(0, max(100, edges[k] - H_MAX))
        va_rel = np.arange(edges[k], edges[k + 1])
        res = P.fit_predict_bases(df, dev[tr_rel], dev[va_rel], cfg, verbose=False)
        for m in SUB3:
            oof[m][va_rel] = res[m]
        mask[va_rel] = True

    Y = df[[f"rv{h}" for h in HORIZONS]].to_numpy() * TARGET_SCALE
    Y = np.maximum(np.nan_to_num(Y, nan=1e-5), 1e-5)
    idx = np.where(mask)[0]

    names = ["SARIMA", "GARCH", "LSTM"]
    imp_rows, w_rows, regime_rows = [], [], []

    # 2) 训练元学习器 + SHAP；同时用线性堆叠（同 OOF）算权重
    for k, h in enumerate(HORIZONS):
        A_oof = np.column_stack([np.log(np.maximum(oof[m][idx, k], 1e-12))
                                 for m in SUB3])
        y_oof = Y[dev[idx], k]
        meta = S.fit_xgb(A_oof, y_oof,
                         params={"n_estimators": 300, "max_depth": 3,
                                 "learning_rate": 0.05})

        # 验证期的元特征
        res_val = P.fit_predict_bases(df, dev, val, cfg, verbose=False)
        A_val = np.column_stack([np.log(np.maximum(res_val[m][:, k], 1e-12))
                                 for m in SUB3])
        expl = shap.TreeExplainer(meta)
        sv = np.asarray(expl.shap_values(A_val))
        if sv.ndim == 3:
            sv = sv[:, :, 0]
        imp = np.abs(sv).mean(axis=0)
        for j, nm in enumerate(names):
            imp_rows.append({"h": h, "基模型": nm, "平均|SHAP|": float(imp[j])})

        # 分波动区间看 SHAP（检验"危机时 GARCH 权重上升"的假说）
        rv1 = df["rv1"].to_numpy()[val]
        q = np.nanquantile(rv1, [1 / 3, 2 / 3])
        for label, m in (("低波动", rv1 <= q[0]), ("中波动", (rv1 > q[0]) & (rv1 <= q[1])),
                         ("高波动", rv1 > q[1])):
            for j, nm in enumerate(names):
                regime_rows.append({"h": h, "波动区间": label, "基模型": nm,
                                    "平均|SHAP|": float(np.abs(sv[m, j]).mean())})

        # 线性堆叠权重（同一 OOF 上最小化 QLIKE）
        a_oof = np.maximum(df[[f"rv{h}" for h in HORIZONS]].to_numpy()[dev[idx], k], 1e-12)

        def obj(w):
            w = np.abs(w) + 1e-9
            w = w / w.sum()
            f = np.exp(A_oof @ w)
            return float(np.mean(a_oof / f - np.log(a_oof / f) - 1.0))

        r_ = minimize(obj, np.ones(3) / 3, method="Nelder-Mead",
                      options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 3000})
        w = np.abs(r_.x) + 1e-9
        w = w / w.sum()
        for j, nm in enumerate(names):
            w_rows.append({"h": h, "基模型": nm, "线性堆叠权重": float(w[j])})

    imp_tab = pd.DataFrame(imp_rows).pivot_table(index="基模型", columns="h",
                                                values="平均|SHAP|").round(4)
    w_tab = pd.DataFrame(w_rows).pivot_table(index="基模型", columns="h",
                                            values="线性堆叠权重").round(4)
    reg_tab = pd.DataFrame(regime_rows)
    reg_tab.to_csv(OUT_DIR / "task5_meta_shap_by_regime.csv", index=False,
                   encoding="utf-8-sig", float_format="%.6g")
    return imp_tab, w_tab, reg_tab


def plot_meta_shap(imp_tab: pd.DataFrame, w_tab: pd.DataFrame,
                   reg_tab: pd.DataFrame) -> None:
    """图 14：元学习器 SHAP 重要性 vs 线性堆叠权重 vs 分区间重要性。"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

    ax = axes[0]
    x = np.arange(len(HORIZONS))
    for nm, c in (("SARIMA", "#2e75b6"), ("GARCH", "#ed7d31"), ("LSTM", "#c00000")):
        ax.plot(x, imp_tab.loc[nm].to_numpy(), marker="o", color=c, label=nm)
    ax.set_xticks(x)
    ax.set_xticklabels([f"h={h}" for h in HORIZONS])
    ax.set_ylabel("元学习器 SHAP 重要性")
    ax.set_title("XGBoost 元学习器：偏信哪个基模型")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    for nm, c in (("SARIMA", "#2e75b6"), ("GARCH", "#ed7d31"), ("LSTM", "#c00000")):
        ax.plot(x, w_tab.loc[nm].to_numpy(), marker="s", color=c, label=nm)
    ax.set_xticks(x)
    ax.set_xticklabels([f"h={h}" for h in HORIZONS])
    ax.set_ylabel("权重")
    ax.set_title("线性堆叠：实际使用的融合权重")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[2]
    sub = reg_tab[reg_tab["h"] == 1].pivot_table(index="波动区间", columns="基模型",
                                                 values="平均|SHAP|")
    sub = sub.reindex(["低波动", "中波动", "高波动"])
    for nm, c in (("SARIMA", "#2e75b6"), ("GARCH", "#ed7d31"), ("LSTM", "#c00000")):
        ax.plot(range(3), sub[nm].to_numpy(), marker="o", color=c, label=nm)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["低波动", "中波动", "高波动"])
    ax.set_ylabel("平均 |SHAP|")
    ax.set_title("h=1：元学习器对不同波动状态的依赖")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig14_meta_shap_vs_weights.png")
    plt.close(fig)


# ==============================================================================
# C. 牛/熊/震荡分段
# ==============================================================================
def regime_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """分析三个市场状态下的业绩差异，并给出量化背景（波动水平、极端日占比）。"""
    reg = pd.read_csv(OUT_DIR / "task4_by_regime.csv", encoding="utf-8-sig")
    reg = reg[reg["牛熊"].isin(["牛市", "熊市", "震荡"])]

    # 用 walk-forward 状态算每个状态的"市场背景"
    z = np.load(OUT_DIR / "task4_wf_state.npz", allow_pickle=True)
    pos = z["pos"]
    r2 = df["r2"].to_numpy()[pos]
    ret = df["r"].to_numpy()[pos]
    dates = df["date"].iloc[pos]

    close = df["close"].to_numpy()
    ln_c = np.log(close)
    ret250 = np.full(len(df), np.nan)
    ret250[250:] = ln_c[250:] - ln_c[:-250]
    lab = np.where(ret250[pos] > 0.10, "牛市",
                   np.where(ret250[pos] < -0.10, "熊市", "震荡"))

    bg = []
    for nm in ("牛市", "熊市", "震荡"):
        m = lab == nm
        bg.append({"牛熊": nm, "n": int(m.sum()),
                   "年化波动(%)": float(np.sqrt(np.nanmean(r2[m]) * 252) * 100),
                   "平均日收益(bp)": float(np.nanmean(ret[m]) * 1e4),
                   "|r|>2%占比": float(np.mean(np.abs(ret[m]) > 0.02) * 100),
                   "累计收益(%)": float((np.exp(np.nansum(ret[m])) - 1) * 100)})
    bg = pd.DataFrame(bg)
    print("\n[C] 各市场状态的量化背景：")
    print(bg.round(2).to_string(index=False))

    # 各状态下的 QLIKE（h=1 与 h=5）与相对 GARCH 的改善
    piv = reg.pivot_table(index=["牛熊", "模型"], columns="h", values="QLIKE")
    rows = []
    for nm in ("牛市", "熊市", "震荡"):
        for h in (1, 5):
            g = piv.loc[(nm, "GARCH(1,1)"), h]
            for mdl in ("线性堆叠", "单LSTM", "随机游走(RV22)"):
                v = piv.loc[(nm, mdl), h]
                rows.append({"牛熊": nm, "h": h, "模型": mdl, "QLIKE": v,
                             "相对GARCH改善(%)": (g - v) / g * 100})
    tab = pd.DataFrame(rows).pivot_table(index=["牛熊", "h"], columns="模型",
                                         values="相对GARCH改善(%)").round(2)
    print("\n    相对 GARCH 的 QLIKE 改善（%，正=更好）：")
    print(tab.to_string())
    tab.to_csv(OUT_DIR / "task5_regime_improvement.csv", encoding="utf-8-sig",
               float_format="%.4g")
    bg.to_csv(OUT_DIR / "task5_regime_background.csv", index=False,
              encoding="utf-8-sig", float_format="%.6g")
    return tab, bg


# ==============================================================================
# D. 杠杆效应的横截面检验
# ==============================================================================
def load_index_returns(code: str) -> pd.Series:
    """读取任意指数日线（优先 SQLite，缺省读仓库 CSV），返回对数收益率序列。"""
    import os
    import sqlite3

    root = Path(__file__).resolve().parent.parent
    db = Path(os.environ.get("INDEX_DB", root / "data" / "raw" / "index_daily.db"))
    if db.exists():
        with sqlite3.connect(db) as con:
            d = pd.read_sql(
                f"SELECT date, close FROM index_daily WHERE index_code='{code}' "
                f"ORDER BY date", con)
    else:
        d = pd.read_csv(
            root / "data" / "raw" / "index_daily.csv",
            dtype={"index_code": str},
            encoding="utf-8-sig",
        )
        d = d[d["index_code"] == code][["date", "close"]].copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date")
    return np.log(d["close"]).diff().dropna()


def leverage_cross_section() -> pd.DataFrame:
    """对 5 只宽基指数分别估计 GJR-GARCH 的杠杆项 γ，并计算半方差不对称比。

    为什么要做横截面：
      如果"A 股杠杆效应弱"是全局现象，那所有指数都应该 γ≈0；
      如果只在大盘股弱、小盘股强，说明原因是**投资者结构/投机程度**，
      而不是"中国市场普遍没有杠杆效应"这种笼统说法。
      这是一个可以用现有数据直接检验的、比空谈更有力的证据。
    """
    indices = [("000016", "上证50（超大盘）"), ("000300", "沪深300（大盘）"),
               ("000905", "中证500（中盘）"), ("000852", "中证1000（小盘）"),
               ("399006", "创业板指（成长）")]
    rows = []
    print("\n[D] 杠杆效应横截面：5 只宽基指数")
    for code, name in indices:
        try:
            r = load_index_returns(code)
            r = r[r.index >= pd.Timestamp("2005-01-01")]
            r_pct = r * 100
            res = fit_garch(r_pct, o=1, dist="t")
            prm = extract_garch_params(res)
            gamma_p = float(res.pvalues["gamma[1]"])

            # 半方差不对称比：E[RV_{t+1} | r_t<0] / E[RV_{t+1} | r_t>0]
            r2 = r ** 2
            fwd = r2.shift(-1).dropna()
            rs = r.loc[fwd.index]
            neg = fwd[rs < 0].mean()
            pos = fwd[rs > 0].mean()
            ratio = float(neg / pos)

            rows.append({"指数": name, "代码": code, "n": len(r),
                         "gamma": prm["gamma"], "gamma_p": gamma_p,
                         "alpha": prm["alpha"], "beta": prm["beta"],
                         "nu": prm["nu"],
                         "半方差不对称比": ratio,
                         "年化波动(%)": float(r.std() * np.sqrt(252) * 100)})
            print(f"  {name:16s} n={len(r):5d}  gamma={prm['gamma']:+.5f} "
                  f"(p={gamma_p:.3f})  不对称比={ratio:.3f}  "
                  f"年化波动={r.std()*np.sqrt(252)*100:.1f}%")
        except Exception as e:
            print(f"  {name}: 失败 {repr(e)[:60]}")
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT_DIR / "task5_leverage_crosssection.csv", index=False,
               encoding="utf-8-sig", float_format="%.6g")
    return tab


def plot_leverage_cross_section(tab: pd.DataFrame) -> None:
    """图 15：杠杆项的横截面——按指数规模排序看 γ 与不对称比。"""
    if tab.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    order = ["上证50（超大盘）", "沪深300（大盘）", "中证500（中盘）",
             "中证1000（小盘）", "创业板指（成长）"]
    sub = tab.set_index("指数").reindex([o for o in order if o in set(tab["指数"])])

    ax = axes[0]
    colors = ["#c00000" if p < 0.05 else "#7f7f7f" for p in sub["gamma_p"]]
    ax.bar(range(len(sub)), sub["gamma"].to_numpy(), color=colors)
    ax.set_xticks(range(len(sub)))
    ax.set_xticklabels(sub.index, rotation=20, fontsize=8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("GJR 杠杆项 γ")
    ax.set_title("杠杆项系数（红=5% 显著，灰=不显著）")

    ax = axes[1]
    ax.bar(range(len(sub)), sub["半方差不对称比"].to_numpy(), color="#2e75b6")
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_xticks(range(len(sub)))
    ax.set_xticklabels(sub.index, rotation=20, fontsize=8)
    ax.set_ylabel("E[RV|跌] / E[RV|涨]")
    ax.set_title("半方差不对称比（>1 表示下跌后波动更大）")
    for i, v in enumerate(sub["半方差不对称比"].to_numpy()):
        ax.text(i, v * 1.005, f"{v:.3f}", ha="center", fontsize=7)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig15_leverage_crosssection.png")
    plt.close(fig)


# ==============================================================================
# E. 经济价值：VaR 击穿率
# ==============================================================================
def kupiec_pof(x: int, n: int, p: float) -> tuple[float, float]:
    """Kupiec (1995) 失败率检验（Proportion of Failures）。

    H0：实际击穿率 = 目标 p。
      LR = -2 ln[ (1-p)^(n-x) p^x / ((1-x/n)^(n-x) (x/n)^x) ] ~ χ²(1)
    p 值小 → 拒绝"模型 VaR 正确"。
    """
    from scipy import stats as sps
    if x == 0 or x == n:
        return np.nan, np.nan
    pi = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = (n - x) * np.log(1 - pi) + x * np.log(pi)
    lr = -2 * (ll0 - ll1)
    return float(lr), float(1 - sps.chi2.cdf(lr, df=1))


def var_backtest(df: pd.DataFrame) -> pd.DataFrame:
    """把波动率预测转成 1 日 VaR，比较各模型的击穿率。

    经济含义：QLIKE 是统计量，不好解释；VaR 击穿率是监管与风控的通用语言。
      95% VaR 的目标击穿率是 5%，99% 是 1%。
      击穿率显著高于目标 = 模型系统性低估风险 → 风控失效。
    """
    z = np.load(OUT_DIR / "task4_wf_state.npz", allow_pickle=True)
    pos = z["pos"]
    r_all = df["r"].to_numpy()
    # 目标：t+1 日的实际收益（rv1 = r_{t+1}^2，但符号需从原始序列取）
    nxt = np.where(pos + 1 < len(df), pos + 1, len(df) - 1)
    r_next = r_all[nxt]

    models = {"等权融合": z["pred_等权融合"], "线性堆叠": z["pred_线性堆叠"],
              "GARCH(1,1)": z["pred_GARCH(1,1)"], "SARIMA": z["pred_SARIMA"],
              "单LSTM": z["pred_单LSTM"], "单XGBoost": z["pred_单XGBoost"],
              "随机游走(RV22)": z["pred_随机游走(RV22)"]}

    from scipy import stats as sps
    rows = []
    for name, fc in models.items():
        sigma = np.sqrt(np.maximum(fc[:, 0], 1e-12))
        for alpha, zq in ((0.05, sps.norm.ppf(0.95)), (0.01, sps.norm.ppf(0.99))):
            var = zq * sigma
            exc = (r_next < -var)
            ok = np.isfinite(r_next) & np.isfinite(var)
            x, n = int(exc[ok].sum()), int(ok.sum())
            lr, pv = kupiec_pof(x, n, alpha)
            rows.append({"模型": name, "置信度": f"{1-alpha:.0%}",
                         "目标击穿率": alpha, "实际击穿率": x / n,
                         "击穿次数": x, "n": n,
                         "倍数(实际/目标)": (x / n) / alpha,
                         "Kupiec_LR": lr, "p值": pv,
                         "通过(5%)": "是" if (np.isfinite(pv) and pv > 0.05) else "否"})
    tab = pd.DataFrame(rows)
    print("\n[E] VaR 回测（1 日，正态分位数）")
    print(tab.round(4).to_string(index=False))
    tab.to_csv(OUT_DIR / "task5_var_backtest.csv", index=False,
               encoding="utf-8-sig", float_format="%.6g")
    return tab


def plot_var(tab: pd.DataFrame) -> None:
    """图 16：各模型的 VaR 实际击穿率 vs 目标击穿率。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.2))
    for ax, conf in zip(axes, ("95%", "99%")):
        sub = tab[tab["置信度"] == conf]
        target = sub["目标击穿率"].iloc[0]
        colors = ["#c00000" if m in ("线性堆叠", "等权融合") else "#2e75b6"
                  for m in sub["模型"]]
        ax.bar(range(len(sub)), sub["实际击穿率"].to_numpy() * 100, color=colors)
        ax.axhline(target * 100, color="k", ls="--", lw=1,
                   label=f"目标 {target*100:.0f}%")
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(sub["模型"], rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("实际击穿率 (%)")
        ax.set_title(f"{conf} VaR 击穿率")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig16_var_backtest.png")
    plt.close(fig)


# ==============================================================================
# 主流程
# ==============================================================================
def main() -> None:
    print("=" * 78)
    print("任务五 · 结果解释")
    print("=" * 78)

    df = load_model_df()
    dev, val = build_dev_valid(df)
    cfg = TrainConfig(window=WINDOW, hidden=32, n_layers=1, dropout=0.1,
                      lr=1e-3, batch_size=64, max_epochs=150, patience=15,
                      seed=SEED, verbose=False)

    # ---------- A. 单 XGBoost 的 SHAP ----------
    print("\n[A] 训练 35 特征 XGBoost 并做 SHAP（验证期 2016–2019）")
    rs = train_single_xgb_for_shap(df, dev, val)
    piv = shap_single_xgb(rs)
    print("\n    特征重要性 Top 12（h=1）：")
    print(piv[1].sort_values(ascending=False).head(12).round(4).to_string())
    print("\n    特征重要性 Top 12（h=5）：")
    print(piv[5].sort_values(ascending=False).head(12).round(4).to_string())
    piv.to_csv(OUT_DIR / "task5_shap_single_xgb.csv", encoding="utf-8-sig",
               float_format="%.6g")
    plot_shap_importance(piv)
    shap_dependence(rs, rs["feats"])

    # ---------- B. 元学习器 SHAP vs 线性权重 ----------
    print("\n[B] 元学习器 SHAP 与线性堆叠权重对照")
    imp_tab, w_tab, reg_tab = shap_meta_and_weights(df, dev, val, cfg)
    print("\n    元学习器 SHAP 重要性：")
    print(imp_tab.to_string())
    print("\n    线性堆叠权重：")
    print(w_tab.to_string())
    imp_tab.to_csv(OUT_DIR / "task5_meta_shap_importance.csv", encoding="utf-8-sig")
    w_tab.to_csv(OUT_DIR / "task5_linear_weights.csv", encoding="utf-8-sig")
    plot_meta_shap(imp_tab, w_tab, reg_tab)

    # ---------- C. 分市场状态 ----------
    _ = regime_analysis(df)

    # ---------- D. 杠杆横截面 ----------
    lev = leverage_cross_section()
    plot_leverage_cross_section(lev)

    # ---------- E. VaR 经济价值 ----------
    vt = var_backtest(df)
    plot_var(vt)

    print(f"\n[输出] 表格 → {OUT_DIR}")
    print(f"[图]   fig12 / fig13 / fig14 / fig15 / fig16")


if __name__ == "__main__":
    main()
