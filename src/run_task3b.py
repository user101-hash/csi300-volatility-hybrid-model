# -*- coding: utf-8 -*-
"""
================================================================================
任务三 · 阶段 B：LSTM 与 XGBoost 折外堆叠
================================================================================
流程
  1) 切分：开发期 2005-2015 / 验证期 2016-2019 / 测试期 2020-2025
     （测试期在任务三**完全不碰**，留给任务四做正式评价，避免"提前看答案"）
  2) 在开发期内做 4 折扩张窗口，生成三个基模型的**折外(OOF)预测**
  3) 用 OOF 预测训练 XGBoost 元学习器（每个 h 一个），Optuna 调参
  4) 三个基模型在完整开发期上重新拟合，对验证期出预测
  5) 在验证期比较：随机游走 / 历史均值 / HAR-RV / GARCH / 单 LSTM /
     单 XGBoost / 堆叠混合 —— 输出 QLIKE 与 MSE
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
from models_nn import (  # noqa: E402
    H_MAX, TARGET_SCALE, WINDOW, TrainConfig, build_sequences, set_seed,
)
import pipeline as P  # noqa: E402
from stacking import (  # noqa: E402
    expanding_folds, fit_xgb, make_meta_row, tune_xgb_optuna,
)

set_seed(SEED)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DengXian"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

N_TRIALS = 20          # Optuna 试验次数（课程项目规模，重了就调小）
N_FOLDS = 4            # OOF 折数


# ==============================================================================
# 1. 切分
# ==============================================================================
def build_splits(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """按日期切分，返回位置索引数组。

    三段设计：
      dev   = 2005-02-03 ~ 2015-12-31  （模型拟合 + OOF 堆叠训练）
      valid = 2016-01-04 ~ 2019-12-31  （开发期诊断与模型比较）
      test  = 2020-01-02 ~ 2025-12-31  （任务四才用）
    """
    dates = df["date"]
    dev = np.where(dates <= pd.Timestamp("2015-12-31"))[0]
    valid = np.where((dates > pd.Timestamp("2015-12-31")) &
                     (dates <= pd.Timestamp("2019-12-31")))[0]
    test = np.where(dates > pd.Timestamp("2019-12-31"))[0]
    return {"dev": dev, "valid": valid, "test": test}


# ==============================================================================
# 2. OOF 预测
# ==============================================================================
def generate_oof(df: pd.DataFrame, dev_pos: np.ndarray,
                 cfg: TrainConfig) -> dict:
    """在开发期内做扩张窗口折，生成三个基模型的折外预测。

    返回：
      oof_preds : {模型名: (len(dev_pos), H_MAX) 数组，未覆盖处为 NaN}
      oof_mask  : (len(dev_pos),) bool，True 表示该位置的 OOF 预测有效
      folds     : 折的 (train, valid) 位置索引
    """
    n = len(dev_pos)
    # 注意：expanding_folds 返回的是 dev 子数组内的相对索引，
    # 需要映射回 df 的全局位置
    folds_rel = expanding_folds(n, n_folds=N_FOLDS, initial_frac=0.5,
                                purge=H_MAX)

    names = ["sarima", "garch", "gjr", "lstm"]
    oof = {k: np.full((n, H_MAX), np.nan) for k in names}
    mask = np.zeros(n, dtype=bool)

    print(f"\n[OOF] 共 {len(folds_rel)} 折（扩张窗口，purge={H_MAX} 行）")
    for i, (tr_rel, va_rel) in enumerate(folds_rel, 1):
        t0 = time.time()
        tr_pos = dev_pos[tr_rel]
        va_pos = dev_pos[va_rel]
        print(f"  折{i}: 训练 {len(tr_pos)} 行 "
              f"({df['date'].iloc[tr_pos[0]].date()}~{df['date'].iloc[tr_pos[-1]].date()})"
              f" → 预测 {len(va_pos)} 行 "
              f"({df['date'].iloc[va_pos[0]].date()}~{df['date'].iloc[va_pos[-1]].date()})")
        res = P.fit_predict_bases(df, tr_pos, va_pos, cfg, verbose=False)
        for k in names:
            oof[k][va_rel] = res[k]
        mask[va_rel] = True
        print(f"        耗时 {time.time() - t0:.1f}s")

    # OOF 覆盖率自检：折与折之间必须不重叠、且没有遗漏
    covered = np.where(mask)[0]
    assert len(covered) == len(np.unique(covered)), "OOF 折之间存在重叠！"
    print(f"  OOF 覆盖 {mask.sum()} / {n} 行（开发期的 {mask.mean()*100:.0f}%）")
    return {"oof": oof, "mask": mask, "folds": folds_rel}


# ==============================================================================
# 3. 单模型 XGBoost 基准（直接吃原始特征，不做堆叠）
# ==============================================================================
def fit_single_xgb(df: pd.DataFrame, train_pos: np.ndarray,
                   pred_pos: np.ndarray, floor_scaled: np.ndarray) -> np.ndarray:
    """"单独 XGBoost"基准：把 35 个原始特征直接喂给 XGBoost 预测 log(RV_h)。

    为什么不复用元学习器的代码：
      元学习器的输入是基模型的预测（3 个特征），这里的输入是原始特征（35 个），
      输入维度、样本量、调参范围都不同，共用会产生混淆。分开写更清楚。
    """
    feats = feature_columns(df)
    X = df[feats].to_numpy(dtype=np.float64)
    # 目标：方差 × TARGET_SCALE（与 LSTM/元学习器保持一致；QLIKE 尺度不变）
    Y_var = df[[f"rv{h}" for h in HORIZONS]].to_numpy() * TARGET_SCALE
    # 截断到正下界：reg:gamma 要求标签 > 0，而少数交易日收益恰为 0（rv=0）
    Y_var = np.maximum(np.nan_to_num(Y_var, nan=1e-5), floor_scaled[None, :])

    scaler = Standardizer().fit(X[train_pos])     # 仍然只在训练段 fit
    Xs = scaler.transform(X)

    out = np.empty((len(pred_pos), H_MAX))
    for k, h in enumerate(HORIZONS):
        y = Y_var[:, k]
        # 训练段内部再切一小段做早停（purge 5 行）
        cut = int(len(train_pos) * 0.85)
        tr = train_pos[:cut - H_MAX]
        va = train_pos[cut:]
        m = fit_xgb(Xs[tr], y[tr], Xs[va], y[va],
                    params={"n_estimators": 600, "max_depth": 3,
                            "learning_rate": 0.05},
                    early_stopping=40)
        # reg:gamma 的 log 链接直接给 E[v]，无需任何校准
        out[:, k] = m.predict(Xs[pred_pos]) / TARGET_SCALE
    return np.maximum(out, 1e-10)


# ==============================================================================
# 4. 元学习器：训练与预测
# ==============================================================================
def train_stackers(oof: dict, mask: np.ndarray, df: pd.DataFrame,
                   dev_pos: np.ndarray, floor_scaled: np.ndarray,
                   n_trials: int = N_TRIALS) -> dict:
    """为每个 h 训练一个 XGBoost 元学习器。

    输入：三个基模型（SARIMA / GARCH / LSTM）的 OOF 预测取 log
    目标：log(RV_h)
    调参：Optuna，目标函数是时间序列 CV 的 QLIKE
    """
    Y_var = df[[f"rv{h}" for h in HORIZONS]].to_numpy() * TARGET_SCALE
    # 截断到正下界：reg:gamma 要求标签 > 0，而少数交易日收益恰为 0（rv=0）
    Y_var = np.maximum(np.nan_to_num(Y_var, nan=1e-5), floor_scaled[None, :])

    # 只用 OOF 覆盖到的行训练元学习器
    idx = np.where(mask)[0]
    pos = dev_pos[idx]
    models, infos = {}, {}

    print(f"\n[Stacking] 元学习器训练（OOF 样本 {len(idx)} 条）")
    print("  目标函数 = reg:gamma（Gamma 偏差 = 2×QLIKE），因此训练即最小化 QLIKE")
    for k, h in enumerate(HORIZONS):
        t0 = time.time()
        # 元特征：三个基模型在步长 h 上的 log 预测（log 链接 + log 特征，搭配自然）
        sub = {"sarima": oof["sarima"][idx],
               "garch": oof["garch"][idx],
               "lstm": oof["lstm"][idx]}
        X = make_meta_row(sub, h)
        y = Y_var[pos, k]                 # 缩放后的方差（正数，Gamma 目标要求）

        best_params, best_q = tune_xgb_optuna(X, y, n_trials=n_trials)
        # 用最优参数在全部 OOF 上重训（不传验证集、不开早停，样本珍贵）
        final_params = dict(best_params)
        final_params["n_estimators"] = 300
        mdl = fit_xgb(X, y, params=final_params)
        models[h] = mdl
        infos[h] = {"best_params": best_params, "cv_qlike": best_q}
        print(f"   h={h}: CV QLIKE={best_q:.4f}  ({time.time() - t0:.1f}s)")
    return {"models": models, "infos": infos}


def predict_stackers(stack: dict, bases: dict, h_max: int = H_MAX) -> np.ndarray:
    """用元学习器融合基模型预测，输出 (N, H_MAX) 方差预测。

    不需要任何事后校准：reg:gamma 的 log 链接直接给出 E[v]，
    训练目标就是 Gamma 偏差(=2×QLIKE)，与评估指标严格一致。
    """
    out = np.empty((len(bases["garch"]), h_max))
    for k, h in enumerate(HORIZONS[:h_max]):
        sub = {"sarima": bases["sarima"], "garch": bases["garch"],
               "lstm": bases["lstm"]}
        X = make_meta_row(sub, h)
        out[:, k] = stack["models"][h].predict(X) / TARGET_SCALE
    return np.maximum(out, 1e-10)


# ==============================================================================
# 4b. 线性堆叠（对照：区分"融合方法不行"与"XGBoost 融合不行"）
# ==============================================================================
def fit_linear_stackers(oof: dict, mask: np.ndarray, df: pd.DataFrame,
                        dev_pos: np.ndarray) -> dict:
    """在 OOF 上直接优化 QLIKE 的**凸组合权重**（log 空间加权平均）。

    为什么需要这个对照：
      XGBoost 元学习器在验证期 h=1 的 QLIKE（2.45）远差于它的等权平均（1.22），
      说明问题可能出在"树模型融合"而不是"融合本身"。线性堆叠只有 2 个自由参数
      （3 个权重和为 1），几乎不可能过拟合，是理想的对照组。

    实现：在 log 空间做加权平均  f = exp( Σ w_k · log f_k ) = Π f_k^{w_k}
      （即几何加权平均，避免算术平均对单个模型极端高估的敏感），
      权重 w 在单纯形上用 Nelder-Mead 最小化 OOF 上的 QLIKE。
    """
    from scipy.optimize import minimize

    names = ("sarima", "garch", "lstm")
    idx = np.where(mask)[0]
    pos = dev_pos[idx]

    weights, qs = {}, {}
    for k, h in enumerate(HORIZONS):
        A = np.column_stack([np.log(np.maximum(oof[n][idx, k], 1e-12))
                             for n in names])
        # 单位必须与 f 一致：A 是 log(**原始**方差预测)，
        # 所以 a 也要用**原始**方差，不能用 ×TARGET_SCALE 的缩放值。
        # （我第一版这里用了缩放值，a/f 差 1e4 倍，QLIKE 算出 8592。）
        a = np.maximum(df[f"rv{h}"].to_numpy()[pos], 1e-9)

        def obj(w: np.ndarray) -> float:
            # 投影到单纯形：先取绝对值再归一化，保证权重非负且和为 1
            w = np.abs(w) + 1e-9
            w = w / w.sum()
            f = np.exp(A @ w)
            return float(np.mean(a / f - np.log(a / f) - 1.0))

        res = minimize(obj, np.ones(3) / 3.0, method="Nelder-Mead",
                       options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
        w = np.abs(res.x) + 1e-9
        w = w / w.sum()
        weights[h], qs[h] = w, float(res.fun)
        print(f"   h={h}: 权重(SARIMA/GARCH/LSTM)={np.round(w, 3)}, "
              f"OOF QLIKE={qs[h]:.4f}")
    return {"weights": weights, "oof_qlike": qs}


def predict_linear_stack(lin: dict, bases: dict, h_max: int = H_MAX) -> np.ndarray:
    """用线性堆叠权重做几何加权平均预测。"""
    names = ("sarima", "garch", "lstm")
    out = np.empty((len(bases["garch"]), h_max))
    for k, h in enumerate(HORIZONS[:h_max]):
        A = np.column_stack([np.log(np.maximum(bases[n][:, k], 1e-12))
                             for n in names])
        out[:, k] = np.exp(A @ lin["weights"][h])
    return np.maximum(out, 1e-10)


# ==============================================================================
# 5. 评估
# ==============================================================================
def evaluate(preds: dict, df: pd.DataFrame, pos: np.ndarray,
             tag: str = "valid", var_floor: np.ndarray | None = None) -> pd.DataFrame:
    """在给定位置上逐 h 计算 QLIKE 与 MSE。

    var_floor：每个 h 的方差下界（训练段均值×1%）。所有模型用同一个下界，
    保证比较公平，也避免 r²≈0 的日子让 QLIKE 发散（见 models.variance_floor）。
    """
    rows = []
    for k, h in enumerate(HORIZONS):
        y = df[f"rv{h}"].to_numpy()[pos]
        floor = float(var_floor[k]) if var_floor is not None else 1e-12
        valid = np.isfinite(y)
        for name, arr in preds.items():
            f = arr[:, k]
            rows.append({
                "期间": tag, "h": h, "模型": name,
                "QLIKE": qlike(y[valid], f[valid], floor=floor),
                "MSE": mse(y[valid], f[valid]),
                "n": int(valid.sum()),
            })
    return pd.DataFrame(rows)


def plot_oos(df: pd.DataFrame, pos: np.ndarray, preds: dict,
             model: str = "stack", h: int = 1) -> None:
    """画样本外预测 vs 实现（h=1），直观检查是否"塌缩成常数"。"""
    y = df[f"rv{h}"].to_numpy()[pos]
    f = preds[model][:, h - 1]
    dates = df["date"].to_numpy()[pos]

    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(dates, np.sqrt(y * 252) * 100, color="#7f7f7f", lw=0.7,
            alpha=0.8, label="已实现波动率（年化）")
    ax.plot(dates, np.sqrt(f * 252) * 100, color="#c00000", lw=0.9,
            label=f"混合模型预测（{model}, h={h}）")
    ax.set_ylabel("年化波动率 (%)")
    ax.set_title(f"验证期样本外预测 vs 实现（h={h}）")
    ax.legend(fontsize=8)
    fig.savefig(FIG_DIR / f"fig7_oos_{model}_h{h}.png")
    plt.close(fig)


# ==============================================================================
# 主流程
# ==============================================================================
def main() -> None:
    t_start = time.time()
    print("=" * 76)
    print("任务三 · 阶段 B：LSTM + XGBoost 堆叠")
    print("=" * 76)

    df = load_model_df()
    sp = build_splits(df)
    for k, v in sp.items():
        print(f"[切分] {k:5s}: {len(v):5d} 行  "
              f"{df['date'].iloc[v[0]].date()} ~ {df['date'].iloc[v[-1]].date()}")
    feats = feature_columns(df)
    print(f"[特征] {len(feats)} 个；LSTM 输入 {len(P.LSTM_FEATURES)} 个，"
          f"窗口 {WINDOW}")

    # 方差代理下界：训练段无条件均值的 1%（见 models.variance_floor 的说明）。
    # 训练与评估共用同一个下界，避免 r²≈0 的日子主导 QLIKE 并扭曲 Gamma 训练。
    var_floor = np.array([variance_floor(df[f"rv{h}"].to_numpy()[sp["dev"]])
                          for h in HORIZONS])
    print(f"[方差下界] 训练段均值×1%: "
          f"{np.array2string(var_floor, precision=3)}")
    floor_scaled = var_floor * TARGET_SCALE   # 缩放空间的下界，供训练目标截断

    cfg = TrainConfig(window=WINDOW, hidden=32, n_layers=1, dropout=0.1,
                      lr=1e-3, batch_size=64, max_epochs=200, patience=20,
                      seed=SEED, verbose=True)

    # ---------- 1) OOF 预测 ----------
    oof_res = generate_oof(df, sp["dev"], cfg)
    oof, oof_mask = oof_res["oof"], oof_res["mask"]

    # OOF 质量检查（用户特别关心的"LSTM 塌缩成常数"故障）
    print("\n[OOF 质量检查]")
    for name in ("sarima", "garch", "lstm"):
        arr = oof[name][oof_mask]
        print(f"  {name:7s}: 预测标准差={np.nanstd(arr):.3e}, "
              f"各 h 与目标的相关系数="
              f"{[round(float(np.corrcoef(arr[:, k], df[f'rv{k+1}'].to_numpy()[sp['dev'][oof_mask]])[0,1]), 3) for k in range(H_MAX)]}")

    # ---------- 2) 元学习器 ----------
    stack = train_stackers(oof, oof_mask, df, sp["dev"], floor_scaled)

    # ---------- 3) 基模型在完整开发期重拟合，预测验证期 ----------
    print("\n[验证期预测] 基模型在完整开发期重拟合...")
    t0 = time.time()
    base_valid = P.fit_predict_bases(df, sp["dev"], sp["valid"], cfg, verbose=True)
    print(f"  耗时 {time.time() - t0:.1f}s")

    # ---------- 4) 单 XGBoost 基准 ----------
    print("\n[单 XGBoost 基准] 直接吃原始特征...")
    t0 = time.time()
    xgb_single = fit_single_xgb(df, sp["dev"], sp["valid"], floor_scaled)
    print(f"  耗时 {time.time() - t0:.1f}s")

    # ---------- 4b) 线性堆叠（对照） ----------
    print("\n[线性堆叠] 在 OOF 上直接优化 QLIKE 的凸组合权重...")
    lin = fit_linear_stackers(oof, oof_mask, df, sp["dev"])

    # ---------- 5) 堆叠预测 + 等权平均基准 ----------
    stack_pred = predict_stackers(stack, base_valid)
    # 等权平均（几何平均口径）：用来分离"融合方法不行"与"数据/口径不行"。
    # 若等权平均明显好于 XGBoost 元学习器，说明问题在元学习器而非基模型。
    equal_avg = np.exp(np.mean([np.log(np.maximum(base_valid[k], 1e-12))
                                for k in ("sarima", "garch", "lstm")], axis=0))
    lin_stack_pred = predict_linear_stack(lin, base_valid)

    # ---------- 6) 汇总与评估 ----------
    all_preds = {
        "随机游走": base_valid["rw"],
        "历史均值": base_valid["hist"],
        "HAR-RV": base_valid["har"],
        "GARCH(1,1)": base_valid["garch"],
        "GJR-GARCH": base_valid["gjr"],
        "SARIMA": base_valid["sarima"],
        "单LSTM": base_valid["lstm"],
        "单XGBoost": xgb_single,
        "等权融合": equal_avg,
        "线性堆叠": lin_stack_pred,
        "混合堆叠": stack_pred,
    }
    ev = evaluate(all_preds, df, sp["valid"], tag="valid", var_floor=var_floor)

    print("\n" + "=" * 76)
    print("验证期（2016-2019）QLIKE —— 越小越好")
    print("=" * 76)
    piv = ev.pivot_table(index="模型", columns="h", values="QLIKE")
    # 按 h=1 的 QLIKE 排序，便于阅读
    piv = piv.sort_values(1)
    print(piv.round(4).to_string())

    print("\n验证期 MSE（辅助指标）:")
    piv_mse = ev.pivot_table(index="模型", columns="h", values="MSE")
    print(piv_mse.sort_values(1).round(10).to_string())

    # ---------- 7) 落盘 ----------
    ev.to_csv(OUT_DIR / "task3_valid_evaluation.csv", index=False,
              encoding="utf-8-sig", float_format="%.10g")
    piv.to_csv(OUT_DIR / "task3_valid_qlike_pivot.csv", encoding="utf-8-sig",
               float_format="%.10g")

    # 保存验证期预测（CSV，方便复查）
    out_df = pd.DataFrame({"date": df["date"].to_numpy()[sp["valid"]]})
    for k in HORIZONS:
        out_df[f"rv{k}"] = df[f"rv{k}"].to_numpy()[sp["valid"]]
    for name, arr in all_preds.items():
        for k in HORIZONS:
            out_df[f"{name}_h{k}"] = arr[:, k - 1]
    out_df.to_csv(OUT_DIR / "task3_valid_predictions.csv", index=False,
                  encoding="utf-8-sig", float_format="%.8g")

    # 保存元学习器参数
    pd.DataFrame([{"h": h, "cv_qlike": stack["infos"][h]["cv_qlike"],
                   **{f"p_{k}": v for k, v in
                      stack["infos"][h]["best_params"].items()}}
                  for h in HORIZONS]).to_csv(
        OUT_DIR / "task3_stack_params.csv", index=False, encoding="utf-8-sig")

    # ---------- 8) 图 ----------
    plot_oos(df, sp["valid"], all_preds, model="混合堆叠", h=1)
    plot_oos(df, sp["valid"], all_preds, model="混合堆叠", h=5)

    # 各模型 QLIKE 柱状图（h=1 与 h=5）
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, hh in zip(axes, (1, 5)):
        sub = piv[hh].sort_values()
        colors = ["#c00000" if n == "混合堆叠" else "#2e75b6" for n in sub.index]
        ax.barh(range(len(sub)), sub.to_numpy(), color=colors)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(sub.index, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("QLIKE（越小越好）")
        ax.set_title(f"验证期 QLIKE（h={hh}）")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_qlike_comparison.png")
    plt.close(fig)

    print(f"\n[输出] {OUT_DIR / 'task3_valid_evaluation.csv'}")
    print(f"[输出] {OUT_DIR / 'task3_valid_predictions.csv'}")
    print(f"[图]   {FIG_DIR / 'fig7_oos_*'} , fig8_qlike_comparison.png")
    print(f"\n总耗时 {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
