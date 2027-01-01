# -*- coding: utf-8 -*-
"""
================================================================================
任务四 · 实验与评估
================================================================================
内容
  1. Walk-forward 滚动窗口样本外预测（初始窗 2005-2015，每半年重估一次）
  2. QLIKE / MSE 按 h=1..5 报告
  3. 完整基准：RV22随机游走 / 历史均值 / HAR-RV / GARCH / GJR / SARIMA /
              单LSTM / 单XGBoost / 等权融合 / 线性堆叠
  4. Diebold-Mariano 检验（Newey-West HAC，滞后 = max(h-1, 5)）+ Holm 多重比较校正
  5. 消融实验（移除 SARIMA / GARCH / LSTM 组件）
  6. 稳健性检验（换波动率代理、换方差下界、牛熊与危机分段、逐年）

--------------------------------------------------------------------------------
三个关键设计决策（为什么这样写）
--------------------------------------------------------------------------------
D1. **重估频率 6 个月**：训练窗扩展式（expanding）。每半年把新数据纳入训练、
    重新估计全部参数。这是唯一能检验"结论是否只是训练期/验证期波动水平差异
    造成的假象"的方法（任务三第 4.1 节提出的怀疑）。
    训练集末尾 purge 5 行，避免 h 步目标的最后几行伸进样本外期。

D2. **线性堆叠用"在线权重"**：每个窗口的融合权重只用**此前已经实现的样本外
    预测**来估计，第一窗口用等权。
    为什么：若用当前窗口内的 OOF 重新估权重，需要每窗口额外训练 4 次 LSTM，
    计算量翻 5 倍；而"用历史样本外表现定权重"完全不含未来信息，且更贴近实盘
    （实盘只能用已实现的记录来决定模型权重）。这是有意的、可解释的简化，
    不是偷懒。

D3. **DM 检验的损失差用逐日 QLIKE**，HAC 滞后阶取 max(h-1, 5)：
    多步预测的目标重叠 h-1 天，滞后至少 h-1；再取 5 是月内自相关的保守下界。
    同时对"混合 vs 各基准"这一族检验做 Holm 校正，控制多重比较的假阳性。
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
    FIG_DIR, HORIZONS, OUT_DIR, SEED, Split, Standardizer, feature_columns,
    load_model_df, mse, qlike, variance_floor,
)
from models_nn import H_MAX, TARGET_SCALE, WINDOW, TrainConfig, set_seed  # noqa: E402
import pipeline as P  # noqa: E402
import stacking as S  # noqa: E402

set_seed(SEED)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DengXian"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

# ---- Walk-forward 配置 ----
INIT_TRAIN_END = "2015-12-31"     # 主设计：初始训练窗末
OOS_END = "2025-12-31"
REFIT_MONTHS = 6                  # 每半年重估
SUPP_INIT_END = "2012-12-31"      # 补充设计（为覆盖 2015 股灾，样本外从 2013 开始）
PURGE = H_MAX


# ==============================================================================
# 1. Walk-forward 窗口构造
# ==============================================================================
def make_windows(df: pd.DataFrame, init_end: str, oos_end: str,
                 step_months: int = REFIT_MONTHS) -> list[dict]:
    """构造扩张式滚动窗口。

    每个窗口 = {train_end_pos, pred_pos}
      · 训练集 = 0 .. (train_end_pos - PURGE)，即包含全部历史；
      · 预测期 = train_end_pos+1 .. 下一个重估日。

    为什么训练集要 purge 最后 5 行：
      目标 rv_h 用到 t+1..t+h 的收益。若训练集最后 5 行紧邻预测期，
      它们的目标里就含有预测期的收益 → 训练时"提前看过答案"。
    这是任务二 T4 演示过的边界污染，量小但必须处理。
    """
    dates = df["date"]
    end_ts = pd.Timestamp(oos_end)
    # 重估时点：从 init_end 之后每 step_months 个月一次，直到 oos_end
    cps = pd.date_range(pd.Timestamp(init_end) + pd.offsets.MonthBegin(1),
                        end_ts, freq=f"{step_months}MS")
    cps = list(cps) + [end_ts + pd.Timedelta(days=1)]   # 补上末端

    windows = []
    for i in range(len(cps) - 1):
        a, b = cps[i], cps[i + 1]
        pred_pos = np.where((dates >= a) & (dates < b))[0]
        if len(pred_pos) == 0:
            continue
        train_end_pos = int(pred_pos[0]) - 1
        train_end_pos -= PURGE
        if train_end_pos < 300:          # 训练样本太少则跳过
            continue
        windows.append({
            "train_pos": np.arange(0, train_end_pos + 1),
            "pred_pos": pred_pos,
            "start": str(dates.iloc[pred_pos[0]].date()),
            "end": str(dates.iloc[pred_pos[-1]].date()),
        })
    return windows


# ==============================================================================
# 2. 走步预测
# ==============================================================================
def run_walk_forward(df: pd.DataFrame, windows: list[dict],
                     cfg: TrainConfig, tag: str = "main") -> dict:
    """对每个窗口重估基模型并收集样本外预测。

    返回 dict：
      dates        : (N,) 预测起点日期
      pos          : (N,) 全局行位置
      base         : {模型名: (N, 5)} 方差预测
      xgb_single   : (N, 5) 单 XGBoost（直接吃原始特征）
      window_id    : (N,) 属于第几个窗口（在线堆叠要用）
    """
    feats = feature_columns(df)
    names = ["sarima", "garch", "gjr", "lstm", "har", "rw", "hist"]

    # 逐窗口收集
    recs = {k: [] for k in names}
    recs["xgb_single"] = []
    all_pos, all_win = [], []

    print(f"\n[{tag}] Walk-forward：{len(windows)} 个窗口")
    t_all = time.time()
    for w, win in enumerate(windows):
        t0 = time.time()
        tr, pr = win["train_pos"], win["pred_pos"]
        res = P.fit_predict_bases(df, tr, pr, cfg, verbose=False)
        for k in names:
            recs[k].append(res[k])
        # 单 XGBoost 基准（每窗口重训）
        xgb = _fit_single_xgb(df, tr, pr, feats)
        recs["xgb_single"].append(xgb)
        all_pos.append(pr)
        all_win.append(np.full(len(pr), w))

        print(f"  [{tag}] 窗口 {w+1:2d}/{len(windows)}  {win['start']}~{win['end']} "
              f"(训练 {len(tr)})  {time.time()-t0:.1f}s")
    print(f"[{tag}] 总耗时 {time.time()-t_all:.1f}s")

    out = {"dates": df["date"].to_numpy()[np.concatenate(all_pos)],
           "pos": np.concatenate(all_pos),
           "window_id": np.concatenate(all_win),
           "base": {k: np.vstack(recs[k]) for k in names},
           "xgb_single": np.vstack(recs["xgb_single"])}
    return out


def _fit_single_xgb(df: pd.DataFrame, train_pos: np.ndarray,
                    pred_pos: np.ndarray, feats: list[str]) -> np.ndarray:
    """单 XGBoost：直接吃 35 个原始特征，reg:gamma 目标（=2×QLIKE）。"""
    X = df[feats].to_numpy(dtype=np.float64)
    Y = df[[f"rv{h}" for h in HORIZONS]].to_numpy() * TARGET_SCALE
    Y = np.maximum(np.nan_to_num(Y, nan=1e-5), 1e-5)
    scaler = Standardizer().fit(X[train_pos])
    Xs = scaler.transform(X)
    out = np.empty((len(pred_pos), H_MAX))
    for k in range(len(HORIZONS)):
        y = Y[:, k]
        cut = int(len(train_pos) * 0.85)
        tr = train_pos[:cut - PURGE]
        va = train_pos[cut:]
        m = S.fit_xgb(Xs[tr], y[tr], Xs[va], y[va],
                      params={"n_estimators": 500, "max_depth": 3,
                              "learning_rate": 0.05}, early_stopping=40)
        out[:, k] = m.predict(Xs[pred_pos]) / TARGET_SCALE
    return np.maximum(out, 1e-10)


# ==============================================================================
# 3. 在线堆叠（权重只用历史样本外预测估计）
# ==============================================================================
def online_linear_stack(base: dict, realized: np.ndarray, window_id: np.ndarray,
                        subset: tuple = ("sarima", "garch", "lstm"),
                        warmup: int = 1) -> np.ndarray:
    """在线线性堆叠：每个窗口的权重只用**此前窗口**的样本外表现估计。

    参数
      base      : {模型名: (N,5)} 样本外方差预测
      realized  : (N,5) 实现方差（用于拟合权重）
      window_id : (N,) 每个观测所属窗口编号
      subset    : 用哪些基模型（消融实验靠改这个实现）
      warmup    : 前几个窗口用等权（没有历史可估权重）

    返回 (N,5) 融合预测。

    实现细节：在 log 空间做几何加权平均 f = exp(Σ w_k log f_k)，
      权重 w 在单纯形上最小化 QLIKE。几何平均对单个模型的极端高估不敏感，
      比算术平均稳健（任务三验证期已验证）。
    """
    from scipy.optimize import minimize

    n, H = len(window_id), len(HORIZONS)
    out = np.full((n, H), np.nan)
    wins = np.unique(window_id)
    w_equal = np.ones(len(subset)) / len(subset)

    for k in range(H):
        A_all = np.column_stack([np.log(np.maximum(base[m][:, k], 1e-12))
                                 for m in subset])
        a_all = np.maximum(realized[:, k], 1e-12)
        w_cur = w_equal
        for wi in wins:
            mask = window_id == wi
            # 用"此前的窗口"估权重：window_id < wi
            hist = (window_id < wi)
            if hist.sum() >= 200:
                A, a = A_all[hist], a_all[hist]

                def obj(x):
                    w = np.abs(x) + 1e-9
                    w = w / w.sum()
                    f = np.exp(A @ w)
                    return float(np.mean(a / f - np.log(a / f) - 1.0))

                res = minimize(obj, w_cur, method="Nelder-Mead",
                               options={"xatol": 1e-8, "fatol": 1e-10,
                                        "maxiter": 3000})
                w = np.abs(res.x) + 1e-9
                w_cur = w / w.sum()
            out[mask, k] = np.exp(A_all[mask] @ w_cur)
    return np.maximum(out, 1e-12)


def equal_weight_stack(base: dict,
                       subset: tuple = ("sarima", "garch", "lstm")) -> np.ndarray:
    """等权几何融合（对照）。"""
    return np.exp(np.mean([np.log(np.maximum(base[m], 1e-12)) for m in subset],
                          axis=0))


# ==============================================================================
# 4. 评估
# ==============================================================================
def evaluate(preds: dict, y_true: np.ndarray, floors: np.ndarray,
             tag: str = "OOS") -> pd.DataFrame:
    """逐 h 计算 QLIKE 与 MSE。y_true 为 (N,5) 实现方差。"""
    rows = []
    for k, h in enumerate(HORIZONS):
        y = y_true[:, k]
        valid = np.isfinite(y)
        for name, arr in preds.items():
            f = arr[:, k]
            rows.append({
                "期间": tag, "h": h, "模型": name,
                "QLIKE": qlike(y[valid], f[valid], floor=floors[k]),
                "MSE": mse(y[valid], f[valid]),
                "n": int(valid.sum()),
            })
    return pd.DataFrame(rows)


def qlike_loss_series(y: np.ndarray, f: np.ndarray, floor: float) -> np.ndarray:
    """逐观测 QLIKE 损失（DM 检验需要损失差的序列，而不是平均值）。"""
    a = np.maximum(np.asarray(y, float), floor)
    fr = np.maximum(np.asarray(f, float), floor)
    return a / fr - np.log(a / fr) - 1.0


# ==============================================================================
# 5. Diebold-Mariano 检验（HAC）
# ==============================================================================
def newey_west_var(d: np.ndarray, lag: int) -> tuple[float, float]:
    """Newey-West 长期方差估计。返回 (长期方差, 使用的滞后阶)。

        Ω = γ0 + 2 Σ_{l=1..L} (1 - l/(L+1)) γ_l
    其中 γ_l 是 d 的 l 阶自协方差，Bartlett 核权重 (1-l/(L+1))。
    """
    d = d[np.isfinite(d)]
    n = len(d)
    dc = d - d.mean()
    gamma0 = float(np.dot(dc, dc) / n)
    omega = gamma0
    for l in range(1, lag + 1):
        cov = float(np.dot(dc[l:], dc[:-l]) / n)
        omega += 2.0 * (1.0 - l / (lag + 1.0)) * cov
    return omega, lag


def dm_test(y: np.ndarray, f1: np.ndarray, f2: np.ndarray, h: int,
            floor: float) -> dict:
    """Diebold-Mariano 检验：H0 = 两个预测的期望 QLIKE 相同。

    统计量 DM = mean(d) / sqrt(Ω / n)，d = L(f1) - L(f2)。
    DM < 0 表示模型 1 更好（损失更小）。

    ⚠️ 为什么滞后阶必须 >= h-1：
      多步预测（h>1）的目标窗口互相重叠：rv_h[t] 与 rv_h[t+1] 共享 h-1 个收益。
      这使损失差 d_t 存在 (h-1) 阶的移动平均结构。若只用 lag=1，
      长期方差被严重低估，DM 统计量被高估，p 值虚低 → 假阳性。
      这里取 lag = max(h-1, 5)：h-1 是理论下界，5 是月内自相关的保守补充。
    """
    from scipy import stats as sps

    l1 = qlike_loss_series(y, f1, floor)
    l2 = qlike_loss_series(y, f2, floor)
    d = l1 - l2
    m = np.isfinite(d)
    d = d[m]
    n = len(d)
    if n < 50:
        return {"DM": np.nan, "p": np.nan, "lag": 0, "n": n}

    lag = max(h - 1, 5)
    omega, lag_used = newey_west_var(d, lag)
    if omega <= 0:
        return {"DM": np.nan, "p": np.nan, "lag": lag_used, "n": n}
    stat = float(d.mean() / np.sqrt(omega / n))
    p = float(2 * (1 - sps.norm.cdf(abs(stat))))   # 双侧
    return {"DM": stat, "p": p, "lag": lag_used, "n": n}


def holm_correction(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni 逐步校正，控制族错误率(FWER)。

    为什么要做：同一个"混合模型 vs 各基准"的假设族里有 9 个检验。
    在 5% 水平下，即使所有模型等价，也预期有 9*0.05=0.45 个假阳性。
    不做校正 = 只要跑够多基准，总能挑出一个"显著"的。
    """
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)      # 保证单调不减
        adj[idx] = min(1.0, running)
    return adj.tolist()


# ==============================================================================
# 6. 期间划分（牛/熊/震荡/危机）
# ==============================================================================
def regime_labels(df: pd.DataFrame, pos: np.ndarray) -> pd.DataFrame:
    """按"过去 250 日累计收益"划分牛熊，并标注危机期。

    划分规则（事先定义，不针对结果调整）：
      · 牛：过去 250 个交易日对数收益 > +10%
      · 熊：< -10%
      · 震荡：其余
    为什么用过去 250 日（回看）而不是"未来 250 日"：
      未来收益划分会造成前视偏差（用未来信息给当前观测贴标签）。
      回看口径下标签在 t 时刻已知，符合实盘可操作性。
    危机期用固定日期（外生事件，非数据挑选）。
    """
    close = df["close"].to_numpy()
    ret250 = np.full(len(df), np.nan)
    # 250 日滚动对数收益（只用过去，无前视）
    ln_c = np.log(close)
    ret250[250:] = ln_c[250:] - ln_c[:-250]

    lab = np.where(ret250 > 0.10, "牛市",
                   np.where(ret250 < -0.10, "熊市", "震荡"))
    out = pd.DataFrame({"pos": pos,
                        "ret250": ret250[pos],
                        "regime": lab[pos]})
    # 危机期（固定日历区间，来自公开事件，非事后挑选）
    d = df["date"].iloc[pos].to_numpy()
    crisis = np.full(len(pos), "", dtype=object)
    crisis_defs = [("2008-01-01", "2008-12-31", "2008金融危机"),
                   ("2015-06-01", "2015-09-30", "2015股灾"),
                   ("2020-01-20", "2020-04-30", "2020疫情")]
    for a, b, nm in crisis_defs:
        m = (d >= np.datetime64(a)) & (d <= np.datetime64(b))
        crisis[m] = nm
    out["crisis"] = crisis
    return out


# ==============================================================================
# 7. 主流程
# ==============================================================================
def main() -> None:
    t_start = time.time()
    print("=" * 78)
    print("任务四 · Walk-forward 样本外评估")
    print("=" * 78)

    df = load_model_df()
    dates = df["date"]

    # 方差下界：固定为"初始训练段均值×1%"（任务三已确定的口径）
    dev_mask = dates <= pd.Timestamp(INIT_TRAIN_END)
    floors = np.array([variance_floor(df[f"rv{h}"].to_numpy()[dev_mask])
                       for h in HORIZONS])
    print(f"[方差下界] {np.array2string(floors, precision=3)}")

    cfg = TrainConfig(window=WINDOW, hidden=32, n_layers=1, dropout=0.1,
                      lr=1e-3, batch_size=64, max_epochs=150, patience=15,
                      seed=SEED, verbose=False)

    # ---------- 主设计：初始 2005-2015，样本外 2016-2025 ----------
    windows = make_windows(df, INIT_TRAIN_END, OOS_END, REFIT_MONTHS)
    print(f"[主设计] {len(windows)} 个窗口，"
          f"样本外 {windows[0]['start']} ~ {windows[-1]['end']}")
    wf = run_walk_forward(df, windows, cfg, tag="主设计")

    # 实现方差（目标）
    realized = df[[f"rv{h}" for h in HORIZONS]].to_numpy()[wf["pos"]].astype(float)

    # ---------- 组织所有预测 ----------
    preds = {
        "SARIMA": wf["base"]["sarima"],
        "GARCH(1,1)": wf["base"]["garch"],
        "GJR-GARCH": wf["base"]["gjr"],
        "单LSTM": wf["base"]["lstm"],
        "HAR-RV": wf["base"]["har"],
        "随机游走(RV22)": wf["base"]["rw"],
        "历史均值": wf["base"]["hist"],
        "单XGBoost": wf["xgb_single"],
    }
    subset3 = ("sarima", "garch", "lstm")
    preds["等权融合"] = equal_weight_stack(wf["base"], subset3)
    preds["线性堆叠"] = online_linear_stack(wf["base"], realized,
                                            wf["window_id"], subset3)

    # ---------- 主评估 ----------
    ev = evaluate(preds, realized, floors, tag="OOS")
    piv = ev.pivot_table(index="模型", columns="h", values="QLIKE").sort_values(1)
    piv_mse = ev.pivot_table(index="模型", columns="h", values="MSE").sort_values(1)

    print("\n" + "=" * 78)
    print("样本外 QLIKE（2016-2025，越小越好）")
    print("=" * 78)
    print(piv.round(4).to_string())
    print("\n样本外 MSE:")
    print(piv_mse.sort_values(1).to_string(float_format=lambda x: f"{x:.4e}"))

    ev.to_csv(OUT_DIR / "task4_oos_evaluation.csv", index=False,
              encoding="utf-8-sig", float_format="%.10g")
    piv.to_csv(OUT_DIR / "task4_oos_qlike_pivot.csv", encoding="utf-8-sig",
               float_format="%.6g")

    # 保存逐日预测
    pd.DataFrame({
        "date": wf["dates"],
        "window_id": wf["window_id"],
        **{f"rv{h}": realized[:, i] for i, h in enumerate(HORIZONS)},
        **{f"{m}_h{h}": preds[m][:, i]
           for m in preds for i, h in enumerate(HORIZONS)},
    }).to_csv(OUT_DIR / "task4_oos_predictions.csv", index=False,
              encoding="utf-8-sig", float_format="%.8g")

    # ---------- DM 检验 ----------
    print("\n" + "=" * 78)
    print("Diebold-Mariano 检验：线性堆叠 vs 各基准")
    print("=" * 78)
    base_models = [m for m in preds if m not in ("线性堆叠", "等权融合")]
    dm_rows = []
    for k, h in enumerate(HORIZONS):
        y = realized[:, k]
        valid = np.isfinite(y)
        pvals, rows_h = [], []
        for bm in base_models:
            r = dm_test(y[valid], preds["线性堆叠"][valid, k],
                        preds[bm][valid, k], h, floors[k])
            rows_h.append({"h": h, "对比": f"线性堆叠 vs {bm}",
                           "DM": r["DM"], "p_raw": r["p"],
                           "lag": r["lag"], "n": r["n"]})
            pvals.append(r["p"] if np.isfinite(r["p"]) else 1.0)
        adj = holm_correction(pvals)
        for row, pa in zip(rows_h, adj):
            row["p_holm"] = pa
            row["显著(5%,Holm)"] = "是" if pa < 0.05 else "否"
            dm_rows.append(row)
    dm = pd.DataFrame(dm_rows)
    print(dm.round(4).to_string(index=False))
    dm.to_csv(OUT_DIR / "task4_dm_tests.csv", index=False, encoding="utf-8-sig",
              float_format="%.6g")

    # ---------- 逐年 ----------
    year = pd.to_datetime(wf["dates"]).year
    yr_rows = []
    for yy in np.unique(year):
        m = year == yy
        for k, h in enumerate(HORIZONS):
            y = realized[m, k]
            v = np.isfinite(y)
            for name in ("线性堆叠", "GARCH(1,1)", "随机游走(RV22)", "单LSTM"):
                yr_rows.append({"年": int(yy), "h": h, "模型": name,
                                "QLIKE": qlike(y[v], preds[name][m, k][v],
                                               floor=floors[k])})
    yr = pd.DataFrame(yr_rows)
    yr.to_csv(OUT_DIR / "task4_by_year.csv", index=False, encoding="utf-8-sig",
              float_format="%.6g")

    # ---------- 期间分段 ----------
    reg = regime_labels(df, wf["pos"])
    seg_rows = []
    for col, label in (("regime", "牛熊"), ("crisis", "危机")):
        for val in reg[col].unique():
            if val == "":
                continue
            m = (reg[col] == val).to_numpy()
            if m.sum() < 60:
                continue
            for k, h in enumerate(HORIZONS):
                y = realized[m, k]
                v = np.isfinite(y)
                for name in ("线性堆叠", "GARCH(1,1)", "随机游走(RV22)", "单LSTM"):
                    seg_rows.append({label: val, "h": h, "模型": name,
                                     "n": int(v.sum()),
                                     "QLIKE": qlike(y[v], preds[name][m, k][v],
                                                    floor=floors[k])})
    seg = pd.DataFrame(seg_rows)
    seg.to_csv(OUT_DIR / "task4_by_regime.csv", index=False,
               encoding="utf-8-sig", float_format="%.6g")
    print("\n[期间分段]")
    print(seg.pivot_table(index=["牛熊", "模型"], columns="h",
                          values="QLIKE").round(3).to_string())

    # ---------- 保存核心结果 ----------
    np.savez(OUT_DIR / "task4_wf_state.npz",
             pos=wf["pos"], window_id=wf["window_id"],
             dates=wf["dates"].astype("datetime64[D]").astype(str),
             realized=realized,
             **{f"pred_{m}": preds[m] for m in preds})

    print(f"\n[输出] {OUT_DIR / 'task4_oos_evaluation.csv'}")
    print(f"[输出] {OUT_DIR / 'task4_oos_predictions.csv'}")
    print(f"[输出] {OUT_DIR / 'task4_dm_tests.csv'}")
    print(f"\n总耗时 {time.time() - t_start:.1f}s")

    return {"preds": preds, "realized": realized, "wf": wf, "floors": floors,
            "df": df, "windows": windows, "cfg": cfg}


if __name__ == "__main__":
    RESULT = main()
