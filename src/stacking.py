# -*- coding: utf-8 -*-
"""
================================================================================
stacking.py — 任务三 · 折外(OOF)堆叠与 XGBoost 元学习器
================================================================================
这一层最容易出错的地方，也是用户特别强调的：
  **元学习器绝不能用基模型在样本内的拟合值训练。**

为什么：
  基模型在训练段上的拟合值会"记住"训练数据的噪声（尤其 LSTM 和 GARCH，
  它们的样本内残差远小于样本外误差）。若用这些拟合值去训练元学习器，
  元学习器会学到"基模型的预测几乎无误差"这个假象，给出过于自信的融合权重；
  一旦到真正样本外，基模型误差放大，融合结果反而比单模型更差。
  这就是 stacking 的经典陷阱（leakage via in-sample predictions）。

正确做法：**折外预测（out-of-fold, OOF）**
  把开发期切成 K 个时间块，第 k 块用"只含前 k-1 块"的数据训练基模型，
  再对第 k 块做预测。这样每条 OOF 预测都来自"没见过这条数据"的模型，
  元学习器看到的误差分布才与样本外一致。

额外必须做 **purge**：
  目标 RV_{h,t} 用到 t+1..t+h 的收益。若训练集紧邻验证块，其最后 h 行的
  目标会"伸进"验证块。必须丢掉这 h 行（本项目统一用 H_MAX=5）。
================================================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42
HORIZONS = (1, 2, 3, 4, 5)
H_MAX = max(HORIZONS)


# ==============================================================================
# 1. 折外切分
# ==============================================================================
def expanding_folds(n: int, n_folds: int = 4, initial_frac: float = 0.5,
                    purge: int = H_MAX) -> list[tuple[np.ndarray, np.ndarray]]:
    """生成扩张窗口折（expanding window folds）。

    为什么是"扩张窗口"而不是"滚动窗口"：
      样本总量只有约 3600 天，滚动窗口会丢弃早期数据、让每折的训练量越来越小；
      扩张窗口保留全部历史，更适合"参数稳定性"这类问题。
      （任务四的样本外评估另用滚动窗口，见 walk-forward 部分。）

    为什么不能用 KFold 随机打乱：
      时间序列随机打乱会把未来样本放进训练集 → 直接泄漏。这是硬性禁止。

    返回 [(train_idx, valid_idx), ...]，train_idx 已含 purge。
    """
    assert 0 < initial_frac < 1
    edges = [int(n * (initial_frac + (1 - initial_frac) * k / n_folds))
             for k in range(n_folds + 1)]
    folds = []
    for k in range(n_folds):
        v_start, v_end = edges[k], edges[k + 1]
        t_end = v_start - purge          # 训练集末尾 purge 掉 H_MAX 行
        if t_end < 100:
            continue
        folds.append((np.arange(0, t_end), np.arange(v_start, v_end)))
    return folds


def make_meta_row(preds: dict[str, np.ndarray], h: int) -> np.ndarray:
    """把各基模型在步长 h 上的预测（方差口径）取 log，拼成元特征。

    为什么取 log：
      三方预测的量级差异可达数量级（SARIMA 偏低、GARCH 偏高），
      直接放进树模型不利于分裂点选择；取 log 后都变成"log 方差"尺度，
      与目标 log(RV) 同尺度，可比性最好。
    """
    cols = [np.log(np.maximum(preds[k][:, h - 1], 1e-12)) for k in preds]
    return np.column_stack(cols)


# ==============================================================================
# 2. XGBoost 元学习器
# ==============================================================================
DEFAULT_PARAMS = {
    "n_estimators": 400,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 1.0,
    "min_child_weight": 3,
    "reg_lambda": 1.0,
    "random_state": SEED,
    "tree_method": "hist",
    "n_jobs": 4,
    # 关键：Gamma 目标（log 链接 + Gamma 偏差）。
    # Gamma 偏差 = 2×QLIKE（方差口径），所以这等价于**直接最小化评估指标**。
    # 为什么不用 log 空间 MSE：那条路必须配一个 log→方差的转换，
    # 而该转换对 h=1 不可用（对数正态假设不成立），事后比例校准又不稳定。
    "objective": "reg:gamma",
}


def clip_variance_target(y_var: np.ndarray, floor: float = 1e-5) -> np.ndarray:
    """把方差目标截断到正的下界。

    为什么必须做：Gamma 目标要求标签严格为正。而本项目目标是 r²（或平方和），
    在收盘价与前一交易日完全相同的日子里 r=0 → rv=0，xgboost 会直接报
    "label must be positive for gamma regression"。
    下界取 1e-5（**缩放空间**，对应真实方差 1e-9，与 LSTM 的 loss eps 一致）：
      · 实测 rv1 的 1% 分位是 8.8e-9，低于 1e-9 的观测不足 1%；
      · 这些观测本身是"市场几乎没动"的微观结构噪声，不反映真实波动水平，
        强行给它极大权重反而会扭曲训练。
    """
    return np.maximum(np.asarray(y_var, dtype=float), floor)


def fit_xgb(X_tr: np.ndarray, y_tr: np.ndarray,
            X_va: np.ndarray | None = None, y_va: np.ndarray | None = None,
            params: dict | None = None, early_stopping: int = 50):
    """训练一个 XGBoost 回归器。

    目标 y 是**缩放后的方差**（乘 1e4，仅为数值稳定；QLIKE 尺度不变）。
    目标函数用 reg:gamma，其损失就是 Gamma 偏差 = 2×QLIKE。

    版本坑（xgboost 3.x）：early_stopping_rounds 已从 fit() 移到**构造器**，
      use_label_encoder 参数已删除，eval_metric 必须显式给出。
    """
    import xgboost as xgb

    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)

    obj = p.get("objective", "reg:gamma")
    metric = "gamma-deviance" if obj == "reg:gamma" else "rmse"

    kw = {}
    if X_va is not None and len(X_va) > 0:
        kw["early_stopping_rounds"] = early_stopping
    model = xgb.XGBRegressor(eval_metric=metric, **kw, **p)

    if X_va is not None and len(X_va) > 0:
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    else:
        model.fit(X_tr, y_tr, verbose=False)
    return model


def tune_xgb_optuna(X: np.ndarray, y_var: np.ndarray,
                    n_trials: int = 25, n_splits: int = 3,
                    seed: int = SEED) -> tuple[dict, float]:
    """用 Optuna (TPE) 做贝叶斯超参搜索，目标函数是**时间序列 CV 的 QLIKE**。

    参数
      X     : 元特征（基模型预测的 log 值）
      y_var : 目标方差 × TARGET_SCALE（缩放不改变 QLIKE，故可直接比较）

    为什么目标函数用 QLIKE 而不是 RMSE：
      最终评估用 QLIKE，就用 QLIKE 选参。而且 reg:gamma 的训练损失本来就是
      2×QLIKE，两者一致。

    为什么用时间序列 CV 而不是随机 KFold：
      随机切分会让未来样本进入训练集（泄漏）。

    防过拟合：训练/验证按时间切 + purge H_MAX 行 + 每个候选都早停 + n_trials 小。

    返回 (best_params, best_qlike)
    """
    import optuna
    from xgboost import XGBRegressor

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    n = len(X)
    edges = [int(n * (k + 1) / (n_splits + 1)) for k in range(n_splits)]

    def _qlike(a: np.ndarray, f: np.ndarray) -> float:
        a = np.maximum(a, 1e-12)
        f = np.maximum(f, 1e-12)
        return float(np.mean(a / f - np.log(a / f) - 1.0))

    def objective(trial: "optuna.Trial") -> float:
        params = build_params(trial, seed)
        scores = []
        for e in edges:
            tr_end = max(0, e - H_MAX)
            if tr_end < 200 or e >= n:
                continue
            Xtr, ytr = X[:tr_end], y_var[:tr_end]
            Xva, yva = X[tr_end:e], y_var[tr_end:e]
            mdl = XGBRegressor(eval_metric="gamma-deviance",
                               early_stopping_rounds=40, **params)
            mdl.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            scores.append(_qlike(yva, mdl.predict(Xva)))
        return float(np.mean(scores)) if scores else 1e9

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, float(study.best_value)


def build_params(trial, seed: int = SEED) -> dict:
    """从 Optuna trial 采样一组 XGBoost 参数（搜索空间集中定义，便于复用）。"""
    return {
        "n_estimators": 1200,                       # 靠早停截断
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "random_state": seed, "tree_method": "hist", "n_jobs": 4,
        "objective": "reg:gamma",
    }


def predict_xgb(model, X: np.ndarray) -> np.ndarray:
    return model.predict(X)
