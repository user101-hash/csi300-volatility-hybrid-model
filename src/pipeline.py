# -*- coding: utf-8 -*-
"""
================================================================================
pipeline.py — 基模型流水线（任务三开发 + 任务四 walk-forward 复用）
================================================================================
提供唯一入口：

    fit_predict_bases(df, train_pos, pred_pos, cfg) -> dict

给定"训练行位置集合"与"预测行位置集合"，产出三个基模型
（SARIMA / GARCH / LSTM）以及 HAR-RV、随机游走、历史均值基准
在预测集合上的 h=1..5 方差预测。

为什么要把"拟合 → 预测"封装成一个函数：
  1) OOF 堆叠需要对 4 个折分别调用它（每折的 train_pos 不同）；
  2) 任务四的 walk-forward 需要对每个滚动窗口调用它；
  3) 封装后，"训练集只含训练段"这条铁律只有一处实现，不会在多个脚本里走样。

防泄漏的三处关键设计
  · GARCH 与 SARIMA 的参数只在 train_pos 上估计；对预测期只是用固定参数
    把新观测"过滤"进状态，绝不重新估参数；
  · LSTM 的 Standardizer 与目标 z-score 参数只在 train_pos 上 fit；
  · 所有模型的目标都是 rv{h}，而特征矩阵里绝不含 rv1..rv5。
================================================================================
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models import (
    GARCH_SCALE, HORIZONS, SARIMA_S, SARIMA_Y, Split,
    Standardizer, extract_garch_params, fit_garch, fit_sarima,
    garch_filter, garch_multi_step, garch_rolling_forecast,
    load_model_df, log_to_var, qlike_optimal_scale, sarima_rolling_forecast,
    zscore_train, feature_columns,
)
from models_nn import (
    H_MAX, TARGET_SCALE, WINDOW, TrainConfig, build_sequences, predict_lstm,
    train_lstm,
)

# ------------------------------------------------------------------------------
# 固定模型设定（在任务三阶段 A 用训练段数据选定，之后各折沿用）
# ------------------------------------------------------------------------------
# SARIMA 定阶结果：AIC 最优 ARIMA(3,0,1)x(1,0,0,5)。
# ⚠️ 注意 ar.S.L5 的 p=0.576 → 季节项不显著，"SARIMA"实际退化为 ARIMA(3,0,1)。
#    这里仍保留 (1,0,0,5) 设定以保持与题目一致，并在报告中如实说明其无效。
SARIMA_ORDER = (3, 0, 1)
SARIMA_SORDER = (1, 0, 0, 5)

# LSTM 输入特征。选择依据：
#   · r / r2 / log_v_d    —— 收益率与其波动率（用户要求的"收益率序列"核心）
#   · garch_sig2          —— GARCH 条件方差（用户要求"GARCH 条件方差"）
#   · vol_chg / turnover  —— 量能（用户要求"成交量/换手率特征"）
#   · amihud / hl_range / gap / adr / log_rv_m —— 补充的流动性与情绪信息
# 说明：没有放 dow/month。任务二已证明周内效应在 log(v_d) 上很弱（F=2.63），
#       而月份作为序数对神经网络无意义（会在 12→1 处制造假跳变）。
LSTM_FEATURES = ["r", "r2", "log_v_d", "garch_sig2", "vol_chg", "turnover",
                 "amihud", "hl_range", "gap", "adr", "log_rv_m"]


# ==============================================================================
# 1. GARCH 条件方差（作为 LSTM 输入特征）
# ==============================================================================
def garch_sigma2_feature(df: pd.DataFrame, train_pos: np.ndarray,
                         prm: dict) -> np.ndarray:
    """用训练段估出的 GARCH 参数，把条件方差递推过滤**整条**收益序列。

    为什么这是一个合法特征：
      sigma2_t = Var(r_t | 信息到 t-1)，它在 t 日开盘前就已确定，
      属于"≤t 的信息"，放进特征不会穿越。
      参数只在 train_pos 上估计，不涉及预测期的信息。

    返回形状 (T,) 的数组，单位是**小数方差**（已从百分数² 还原）。
    """
    r_pct = (df["r"] * GARCH_SCALE).to_numpy()
    # 序列开头的 NaN 用 0 临时填充（这些位置不会被当作有效样本使用）
    r_pct = np.where(np.isnan(r_pct), 0.0, r_pct)
    sig2 = garch_filter(r_pct, prm) / (GARCH_SCALE ** 2)
    return sig2


# ==============================================================================
# 2. 基模型：SARIMA
# ==============================================================================
def sarima_predict(df: pd.DataFrame, train_pos: np.ndarray,
                   pred_pos: np.ndarray, h_max: int = H_MAX
                   ) -> tuple[np.ndarray, dict]:
    """拟合 SARIMA 并对 pred_pos 的每个起点输出 h=1..h_max 的**方差**预测。

    关键点：
      · 拟合在标准化序列 z 上进行（见 models.zscore_train 的血泪说明）；
      · 参数固定，用 res.append 把真实观测逐个喂进滤波器 → 逐日前瞻预测；
      · 还原到方差空间时必须做 **Jensen 修正** exp(mu + Var/2)，
        否则会系统性低估方差（低估倍数 = exp(Var/2) ≈ 1.4 倍）。
    """
    z_all = df[SARIMA_Y]
    z_train, y_mu, y_sd = zscore_train(pd.Series(z_all.iloc[train_pos].to_numpy()))
    res = fit_sarima(z_train, SARIMA_ORDER, SARIMA_SORDER)

    tr_end = int(train_pos.max())
    pred_end = int(pred_pos.max())
    # 需要喂进滤波器的路径：从训练段末端之后一直到最后一个预测起点
    path_pos = np.arange(tr_end + 1, pred_end + 1)
    if len(path_pos) == 0:
        raise ValueError("预测起点必须在训练段之后")
    z_path = (z_all.iloc[path_pos].to_numpy() - y_mu) / y_sd

    mu_z, var_z = sarima_rolling_forecast(res, z_path, h_max)
    # 标准化尺度 → log(v) 尺度
    mu_y = y_mu + y_sd * mu_z
    var_y = (y_sd ** 2) * var_z
    # Jensen 修正 → 第 k 天**单日**方差的条件期望 E[v_{t+k}]
    fc_daily = np.exp(mu_y + var_y / 2.0)

    # ⚠️ 关键：目标 rv_h = Σ_{i=1..h} r²_{t+i} 是**累计**方差。
    # 而上面得到的是第 k 天那一天的单日方差。必须沿 h 方向累加，
    # 否则 h 步预测会系统性偏低约 h 倍！
    # 实测证据（修复前）：SARIMA 的 h=5 QLIKE 是 3.51，而"预测只有真实值 1/5"
    # 对应的理论 QLIKE = 5 - ln5 - 1 = 2.39；GARCH 的 h=5 是 2.54，同样吻合。
    # 这个 bug 会伪装成"SARIMA/GARCH 多步预测能力差"，是极易误诊的实现错误。
    fc_var = np.cumsum(fc_daily, axis=1)

    # 把 path_pos 上的预测映射回 pred_pos
    pos_to_row = {int(p): i for i, p in enumerate(path_pos)}
    rows = [pos_to_row[int(p)] for p in pred_pos]
    info = {"order": SARIMA_ORDER, "sorder": SARIMA_SORDER,
            "y_mu": y_mu, "y_sd": y_sd, "sigma2": float(res.params["sigma2"])}
    return fc_var[rows], info


# ==============================================================================
# 3. 基模型：GARCH
# ==============================================================================
def garch_predict(df: pd.DataFrame, train_pos: np.ndarray,
                  pred_pos: np.ndarray, h_max: int = H_MAX,
                  gjr: bool = False) -> tuple[np.ndarray, dict]:
    """拟合 GARCH/GJR 并对 pred_pos 的每个起点输出 h=1..h_max 的方差预测。"""
    r_pct = (df["r"] * GARCH_SCALE)
    r_train = r_pct.iloc[train_pos]
    res = fit_garch(r_train, o=1 if gjr else 0, dist="t")
    prm = extract_garch_params(res)

    # 用固定参数过滤整条序列（预测期不重估）
    r_full = np.where(np.isnan(r_pct.to_numpy()), 0.0, r_pct.to_numpy())
    sig2 = garch_filter(r_full, prm)
    eps = r_full - prm["mu"]

    fc = np.empty((len(pred_pos), h_max))
    for j, t in enumerate(pred_pos):
        # garch_multi_step 返回 σ²_{t+1}, σ²_{t+2}, …, σ²_{t+h}（**单日**方差）
        daily = garch_multi_step(sig2[t], eps[t], prm, h_max)
        # ⚠️ 必须累加！目标 rv_h = Σ_{i=1..h} r²_{t+i}，其条件期望是
        # Σ_{i=1..h} σ²_{t+i}。若只取第 h 天的 σ²_{t+h}，h 步预测会偏低约 h 倍
        # （实测：修复前 GARCH 的 h=5 QLIKE 2.54，与"预测=真实/5"的理论值
        #   5-ln5-1=2.39 吻合，这就是该 bug 的指纹）。
        fc[j] = np.cumsum(daily)
    fc = fc / (GARCH_SCALE ** 2)          # 百分数² → 小数方差

    persistence = prm["alpha"] + prm["gamma"] / 2 + prm["beta"]
    # 版本坑：arch 8 的结果对象没有 statsmodels 的 mle_retvals，
    # 收敛标记是 convergence_flag（0 = 成功）。用 getattr 兼容不同版本。
    if hasattr(res, "convergence_flag"):
        converged = bool(res.convergence_flag == 0)
    else:
        converged = bool(getattr(getattr(res, "optimization_result", None),
                                 "success", True))
    info = {"params": prm, "persistence": persistence,
            "aic": float(res.aic), "loglik": float(res.loglikelihood),
            "converged": converged}
    return fc, info


# ==============================================================================
# 4. 基模型：LSTM
# ==============================================================================
def _make_feature_matrix(df: pd.DataFrame, garch_sig2: np.ndarray) -> np.ndarray:
    """拼出 LSTM 的输入特征矩阵（原始尺度，未标准化）。

    注意 garch_sig2 是**外部传入**的数组（不是 df 的列），因为它的取值依赖
    "用哪一段训练集估的 GARCH 参数"，每折都不同，不能固化进 df。
    """
    cols = []
    for c in LSTM_FEATURES:
        if c == "garch_sig2":
            cols.append(np.asarray(garch_sig2, dtype=np.float64))
        else:
            cols.append(df[c].to_numpy(dtype=np.float64))
    return np.column_stack(cols)


def lstm_predict(df: pd.DataFrame, train_pos: np.ndarray, pred_pos: np.ndarray,
                 garch_sig2: np.ndarray, cfg: TrainConfig | None = None,
                 h_max: int = H_MAX) -> tuple[np.ndarray, dict]:
    """训练 LSTM 并对 pred_pos 输出 h=1..h_max 的方差预测。

    两步标准化严格分开：
      · 特征：Standardizer 只在 train_pos 上 fit；
      · 目标：**不标准化**，直接是方差（乘 TARGET_SCALE 做数值缩放）。
        因为 QLIKE / Gamma 偏差对尺度不变，标准化目标没有意义，
        而 log 变换会引入 Jensen 那一整套不可靠的转换（见 models_nn 说明）。
    """
    cfg = cfg or TrainConfig()
    X_raw = _make_feature_matrix(df, garch_sig2)
    assert X_raw.shape[1] == len(LSTM_FEATURES)

    # 目标：方差 × TARGET_SCALE（只为数值稳定；QLIKE 尺度不变）
    Y_var = df[[f"rv{h}" for h in HORIZONS[:h_max]]].to_numpy() * TARGET_SCALE
    # 样本末尾 h 行目标本来就是 NaN（未来不可得），这些行不会进入训练/预测
    Y_var = np.nan_to_num(Y_var, nan=1e-5, posinf=1e-5, neginf=1e-5)

    # --- 特征标准化：只在训练段 fit ---
    scaler = Standardizer().fit(X_raw[train_pos])
    X = scaler.transform(X_raw)

    # --- 构造滑动窗口样本（覆盖全样本，再按位置挑） ---
    X_seq, Y_seq, end_idx = build_sequences(X, Y_var, cfg.window)
    pos_to_row = {int(p): i for i, p in enumerate(end_idx)}

    tr_rows = np.array([pos_to_row[int(p)] for p in train_pos if int(p) in pos_to_row])
    pr_rows = np.array([pos_to_row[int(p)] for p in pred_pos if int(p) in pos_to_row])
    if len(pr_rows) != len(pred_pos):
        raise ValueError("有预测起点因窗口不足而缺样本，需检查 pred_pos 最小值")

    model, info = train_lstm(X_seq[tr_rows], Y_seq[tr_rows], cfg,
                             n_features=X_raw.shape[1])
    pred_scaled = predict_lstm(model, X_seq[pr_rows])     # 缩放后的方差预测
    fc_var = np.maximum(pred_scaled / TARGET_SCALE, 1e-12)

    # 记录内部验证集上的 QLIKE 最优比例（正规化后应≈1，作为"校准是否正常"的诊断）。
    # 因为训练目标已经是 Gamma 偏差，这个因子理论上应接近 1；明显偏离说明训练有问题。
    val_true = info["val_true"]      # 缩放后方差
    val_pred = info["val_pred"]
    calib_k = np.array([qlike_optimal_scale(val_true[:, k], val_pred[:, k])
                        for k in range(val_pred.shape[1])])

    info.update({"n_pred": len(pr_rows), "n_train_seq": len(tr_rows),
                 "calib_k_diag": calib_k})
    return fc_var, info


# ==============================================================================
# 5. 简单基准：HAR-RV / 随机游走 / 历史均值
# ==============================================================================
def har_predict(df: pd.DataFrame, train_pos: np.ndarray,
                pred_pos: np.ndarray, h_max: int = H_MAX) -> np.ndarray:
    """HAR-RV（Corsi 2009）：用日/周/月三层已实现方差线性回归预测未来 h 日 RV。

    为什么必须包含这个基准：
      HAR 只有 4 个参数，却近似刻画了波动率的长记忆。文献共识是
      "打不过 HAR 的机器学习模型没有实际价值"。原计划基准清单里漏了它，
      这是会被答辩直接击中的硬伤，所以补上。

    实现：对每个 h 单独做 OLS（直接多步法），特征为 [常数, RV_d, RV_w, RV_m]。
    """
    r2 = df["r2"].to_numpy()
    rv_d = df["rv_d"].to_numpy()
    rv_w = df["rv_w"].to_numpy()
    rv_m = df["rv_m"].to_numpy()
    X = np.column_stack([np.ones(len(df)), rv_d, rv_w, rv_m])
    out = np.empty((len(pred_pos), h_max))
    for k, h in enumerate(HORIZONS[:h_max]):
        y = df[f"rv{h}"].to_numpy()
        m = np.isfinite(y[train_pos]) & np.isfinite(X[train_pos]).all(axis=1)
        beta, *_ = np.linalg.lstsq(X[train_pos][m], y[train_pos][m], rcond=None)
        pred = X[pred_pos] @ beta
        # 线性模型可能给出负预测，用训练段最小正值兜底（防止 QLIKE 爆炸）
        floor = max(np.nanmin(y[train_pos][m]) * 0.1, 1e-10)
        out[:, k] = np.maximum(pred, floor)
    return out


def random_walk_predict(df: pd.DataFrame, pred_pos: np.ndarray,
                        h_max: int = H_MAX) -> np.ndarray:
    """随机游走（历史波动率）基准：E[RV_{h,t}] = h * rv_m_t。

    ⚠️ 为什么不用 r_t^2 当"最近方差"：
      我第一版用 h*r_t^2，结果 QLIKE 高达 3595。原因是 r_t^2 是日方差的**单点实现**，
      在收益接近 0 的日子可以低到 1e-10（实测 1% 分位 8.8e-9）。
      QLIKE 的 a/f 项在这种日子会爆炸成数百万。
      这不是模型问题，而是"随机游走"这个基准的定义不该建在最噪的代理上。
      改用 22 日已实现方差 rv_m（月度平滑口径），既保留了"用历史波动率外推"
      的朴素思想，又不会因单日噪声而崩溃。
    """
    rv_m = np.maximum(df["rv_m"].to_numpy(), 1e-10)
    base = rv_m[pred_pos]
    return np.column_stack([base * h for h in HORIZONS[:h_max]])


def hist_mean_predict(df: pd.DataFrame, train_pos: np.ndarray,
                      pred_pos: np.ndarray, h_max: int = H_MAX) -> np.ndarray:
    """历史均值基准：E[RV_{h,t}] = h * mean(r^2 over train)。"""
    mu = float(np.nanmean(df["r2"].to_numpy()[train_pos]))
    return np.full((len(pred_pos), h_max), mu) * np.array(HORIZONS[:h_max])[None, :]


# ==============================================================================
# 6. 统一入口
# ==============================================================================
def fit_predict_bases(df: pd.DataFrame, train_pos: np.ndarray,
                      pred_pos: np.ndarray,
                      lstm_cfg: TrainConfig | None = None,
                      verbose: bool = True) -> dict:
    """一次性产出所有基模型与简单基准在 pred_pos 上的 h 步方差预测。

    返回 dict：
      "sarima", "garch", "gjr", "lstm"  -> (N, H_MAX) 方差预测
      "har", "rw", "hist"               -> (N, H_MAX)
      "info"                            -> 各模型的拟合信息（参数、收敛性等）
    """
    lstm_cfg = lstm_cfg or TrainConfig()
    out: dict = {}

    # --- GARCH 先算：它的条件方差要作为 LSTM 的输入特征 ---
    fc_garch, info_g = garch_predict(df, train_pos, pred_pos, gjr=False)
    out["garch"], out["info_garch"] = fc_garch, info_g
    if verbose:
        print(f"    GARCH   : 持续性={info_g['persistence']:.4f}, "
              f"收敛={info_g['converged']}")

    # --- GJR（用于消融/对照） ---
    fc_gjr, info_gjr = garch_predict(df, train_pos, pred_pos, gjr=True)
    out["gjr"], out["info_gjr"] = fc_gjr, info_gjr
    if verbose:
        print(f"    GJR     : gamma={info_gjr['params']['gamma']:.6f}, "
              f"AIC={info_gjr['aic']:.2f}")

    # --- GARCH 条件方差作为特征（用 GARCH(1,1) 参数过滤全序列） ---
    sig2_feat = garch_sigma2_feature(df, train_pos, info_g["params"])

    # --- SARIMA ---
    fc_sarima, info_s = sarima_predict(df, train_pos, pred_pos)
    out["sarima"], out["info_sarima"] = fc_sarima, info_s
    if verbose:
        print(f"    SARIMA  : {info_s['order']}x{info_s['sorder']}, "
              f"sigma2={info_s['sigma2']:.4f}")

    # --- LSTM ---
    fc_lstm, info_l = lstm_predict(df, train_pos, pred_pos, sig2_feat, lstm_cfg)
    out["lstm"], out["info_lstm"] = fc_lstm, info_l
    if verbose:
        print(f"    LSTM    : best_epoch={info_l['best_epoch']}, "
              f"val_mse={info_l['best_val_mse']:.4f}, "
              f"早停={'是' if info_l['stopped_early'] else '否'}")

    # --- 简单基准 ---
    out["har"] = har_predict(df, train_pos, pred_pos)
    out["rw"] = random_walk_predict(df, pred_pos)
    out["hist"] = hist_mean_predict(df, train_pos, pred_pos)

    # --- 合理性检查：任何模型预测出非正/非有限值都是 bug ---
    for k, v in out.items():
        if isinstance(v, np.ndarray):
            assert np.isfinite(v).all(), f"{k} 预测含非有限值"
            assert (v > 0).all(), f"{k} 预测含非正值（QLIKE 会爆炸）"
    return out
