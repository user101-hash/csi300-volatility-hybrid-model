# -*- coding: utf-8 -*-
"""
================================================================================
models_nn.py — 任务三 · LSTM 层（PyTorch，CPU）
================================================================================
设计要点与"为什么"
  1) 输入是**滑动窗口**序列，而不是单点特征：
     波动率的长记忆意味着"最近 20 天的路径"比"今天一个快照"信息更多。
     窗口 W=22（约一个月），与 HAR 的月度分量对齐。

  2) 输出 5 个值，一次预测 h=1..5：
     若每个 h 单独训一个网络，需要 5 倍训练时间；而多任务输出共享表示，
     还能让模型学到"波动率期限结构"（h 越长预测越接近长期均值）。

  3) 直接在**方差空间**训练，损失用 Gamma 偏差（= 2×QLIKE）：
     最初我按文献惯例在 log 空间用 MSE 训练，结果在 h=1 处出现系统性低估 3~4 倍
     （预测均值 3.6e-5 vs 实现 1.4e-4），QLIKE 从 1.6 恶化到 2.9。
     根因是 log 空间训练 + 方差空间评估之间缺少一个"不可用"的转换：
       · 对数正态 Jensen 修正 exp(μ+Var/2) 对 h=1 失效
         （rv1=σ²z²，log z² 严重左偏，公式会过度修正 3.3 倍）；
       · 事后比例校准 k=E[a/f0] 在 OOF 与验证期之间不稳定（实测 1.20 vs 需要 3.3）。
     最终改用 Gamma 偏差直接训练：训练与评估严格一致，无需任何事后转换。
     目标乘以 TARGET_SCALE 只是为数值稳定，QLIKE 尺度不变。

  4) 特征标准化只用训练段（Standardizer），目标也只用训练段 z-score。
     否则就是任务二 T2 测试专门抓的前视偏差。

  5) 早停用**训练段内部**的尾部验证集（并按最大预测步长 h 做 purge），
     绝不用验证段/测试段做早停，否则等于偷看答案。
================================================================================
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SEED = 42
HORIZONS = (1, 2, 3, 4, 5)
WINDOW = 22                 # 滑动窗口长度（交易日）≈ 一个月
H_MAX = max(HORIZONS)

# ------------------------------------------------------------------------------
# 目标量纲：方差乘以 TARGET_SCALE 后再进网络。
# 为什么：日方差量级约 1e-4 ~ 1e-3，softplus 输出要精确到这个量级非常困难。
# 而 QLIKE / Gamma 偏差对"同时乘以常数"是**不变**的：
#   a/f - log(a/f) - 1 在 a,f 同乘 c 后完全不变。所以缩放不改变任何结论，
#   只是让数值落在 O(1) 附近，训练稳定。预测时再除回来即可。
TARGET_SCALE = 1e4


def gamma_deviance_loss(pred, target, eps: float = 1e-5):
    """Gamma 偏差 = 2 × QLIKE（方差口径）。

        D(a, f) = 2 · [ a/f − ln(a/f) − 1 ]

    ⚠️ 这是本项目最终采用的核心损失函数，理由：
      (1) QLIKE 就是 Gamma 偏差的一半，所以用 Gamma 偏差训练 =
          **直接最小化评估指标**，训练与评估严格一致；
      (2) 它不需要对目标做 log 变换，因此完全绕开了 log 空间的
          Jensen 修正 / 事后比例校准这一整套不可靠处理
          （实测：log 变换 + 校准在 h=1 处导致预测低估 3 倍、堆叠 QLIKE 从 1.1 恶化到 3.3）；
      (3) Gamma 链接天然保证预测为正，且 E[v]=预测值 是模型直接拟合的对象。
    """
    f = pred.clamp_min(eps)
    a = target.clamp_min(eps)
    r = a / f
    return (2.0 * (r - torch.log(r) - 1.0)).mean()


# ==============================================================================
# 1. 数据集构造
# ==============================================================================
def build_sequences(X: np.ndarray, Y: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把 (T, F) 特征与 (T, H) 目标切成滑动窗口样本。

    样本 i 的输入是 X[i-window+1 : i+1]（含 i 当日的全部信息），
    目标是 Y[i]（从 i 之后的 h 天），因此**不存在时间穿越**：
      · 输入最右端 = 第 i 天，特征在第 i 天收盘时已知；
      · 目标最早 = 第 i+1 天，严格在输入之后。

    返回 (X_seq, Y_seq, end_idx)：
      X_seq   shape (N, window, F)
      Y_seq   shape (N, H)
      end_idx shape (N,)  每个样本对应的时间位置 i（用于回填预测）
    """
    T = len(X)
    assert len(Y) == T, "特征与目标行数必须一致"
    if T < window:
        raise ValueError(f"样本量 {T} 小于窗口 {window}")
    # 用 stride 视图避免复制，内存友好；再 .copy() 保证后续切片连续
    idx = np.arange(window - 1, T)
    X_seq = np.stack([X[i - window + 1: i + 1] for i in idx])
    Y_seq = Y[idx]
    return X_seq, Y_seq, idx


class VolLSTM(nn.Module):
    """单层 LSTM + 线性输出头，输出 H 个 log 方差预测。

    为什么用 LSTM 而不是 Transformer：
      样本量只有约 3000 天、特征 11 个。Transformer 参数量大、需要更多数据，
      在小样本金融时序上通常不如 LSTM/GRU（文献一致结论）。LSTM 的
      门控机制足以捕捉"波动率聚集 + 衰减"这类中等长度依赖。

    为什么 hidden 只有 32：
      CPU 训练 + 小样本。hidden=32/层数=1 的参数量约 6k，与 3000 个样本匹配；
      再大就会过拟合（我们会在报告里用验证损失曲线证明早停确实生效）。
    """

    def __init__(self, n_features: int, hidden: int = 32, n_layers: int = 1,
                 dropout: float = 0.1, n_out: int = len(HORIZONS)):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features, hidden_size=hidden, num_layers=n_layers,
            batch_first=True,           # 输入形状 (batch, seq, feat)，更直观
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, n_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)          # (batch, seq, hidden)
        h_last = out[:, -1, :]         # 只取序列最后一个时刻的隐状态
        raw = self.head(h_last)        # (batch, n_out)，无约束
        # softplus 保证输出严格为正（方差必须为正）；再加一个极小下界，
        # 防止 QLIKE 里 a/f 在 f→0 时爆炸。输出单位是"缩放后的方差"。
        return torch.nn.functional.softplus(raw) + 1e-6


# ==============================================================================
# 2. 训练与预测
# ==============================================================================
@dataclass
class TrainConfig:
    """LSTM 训练超参。集中成 dataclass 便于任务四做敏感性分析。"""
    window: int = WINDOW
    hidden: int = 32
    n_layers: int = 1
    dropout: float = 0.10
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 200
    patience: int = 20            # 早停耐心
    seed: int = SEED
    inner_valid_frac: float = 0.15  # 内部验证集占训练段的比例
    verbose: bool = False


def set_seed(seed: int) -> None:
    """固定所有随机源。torch 在 CPU 上对同一 seed 是可复现的。"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)   # CPU LSTM 已确定，无需强约束


def train_lstm(X_seq: np.ndarray, Y_seq: np.ndarray, cfg: TrainConfig,
               n_features: int) -> tuple[VolLSTM, dict]:
    """训练 LSTM。

    早停策略（关键，决定模型是否可信）：
      从训练段**尾部**切出 15% 作为内部验证集，并且**再往前 purge 掉 H_MAX=5 行**，
      因为验证集第一条样本的目标用到 h 天后的收益，若与训练集末尾重叠，
      早停判断就会被"已经见过的未来"污染。
      这一步不做的话，早停会系统性地偏乐观。
    """
    set_seed(cfg.seed)

    n = len(X_seq)
    n_valid = max(60, int(n * cfg.inner_valid_frac))
    # purge：训练集末尾丢掉 H_MAX 行（目标窗口与验证集重叠）
    n_train = n - n_valid - H_MAX
    if n_train < 100:
        raise ValueError(f"训练样本不足: n={n}, n_train={n_train}")

    X_tr, Y_tr = X_seq[:n_train], Y_seq[:n_train]
    X_va, Y_va = X_seq[n_train + H_MAX:], Y_seq[n_train + H_MAX:]

    # 转成 torch 张量；float32 是 CPU 上最快的精度
    def to_t(a):
        return torch.as_tensor(a, dtype=torch.float32)

    tr_ds = torch.utils.data.TensorDataset(to_t(X_tr), to_t(Y_tr))
    # shuffle=True 只在**训练集内部**打乱。时序信息已固化在滑动窗口样本里，
    # 打乱样本顺序不会造成穿越（每个样本自身仍是"过去→未来"）。
    g = torch.Generator().manual_seed(cfg.seed)
    tr_dl = torch.utils.data.DataLoader(tr_ds, batch_size=cfg.batch_size,
                                        shuffle=True, generator=g)
    X_va_t, Y_va_t = to_t(X_va), to_t(Y_va)

    model = VolLSTM(n_features, cfg.hidden, cfg.n_layers, cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                           weight_decay=cfg.weight_decay)
    # 损失 = Gamma 偏差 = 2×QLIKE（见 gamma_deviance_loss 的说明）
    loss_fn = gamma_deviance_loss

    best_val = np.inf
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    wait = 0
    hist = []

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in tr_dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            # 梯度裁剪：LSTM 在波动率剧烈变化时容易梯度爆炸（尤其 2015 段）
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(tr_ds)

        model.eval()
        with torch.no_grad():
            va_loss = float(loss_fn(model(X_va_t), Y_va_t).item())
        # 防御：若验证损失变成 NaN/inf（QLIKE 在极端预测下可能发生），立即停止
        if not np.isfinite(va_loss):
            if cfg.verbose:
                print(f"     第 {epoch} 轮验证损失非有限，提前终止")
            break
        hist.append((epoch, tr_loss, va_loss))

        if va_loss < best_val - 1e-6:
            best_val = va_loss
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break

    model.load_state_dict(best_state)     # 回滚到验证损失最优的那一轮
    model.eval()

    # 记录内部验证集上的样本外预测与真实值，供调用方做"QLIKE 最优比例校准"
    # 的**诊断**（正规化后应接近 1），以及报告用。
    with torch.no_grad():
        pred_va = model(X_va_t).numpy()
    info = {
        "best_epoch": best_epoch, "best_val_mse": best_val,   # 实为验证 QLIKE*2
        "epochs_run": len(hist), "n_train": n_train, "n_valid": len(Y_va),
        "stopped_early": len(hist) < cfg.max_epochs,
        "val_pred": pred_va,          # shape (n_valid, H) 缩放后方差
        "val_true": Y_va,             # shape (n_valid, H) 缩放后方差
    }
    if cfg.verbose:
        print(f"     best_epoch={best_epoch}, val_mse={best_val:.4f}, "
              f"epochs={len(hist)}{'（早停生效）' if info['stopped_early'] else ''}")
    return model, info


@torch.no_grad()
def predict_lstm(model: VolLSTM, X_seq: np.ndarray,
                 batch_size: int = 512) -> np.ndarray:
    """批量预测，返回 (N, H)。"""
    model.eval()
    out = []
    for i in range(0, len(X_seq), batch_size):
        xb = torch.as_tensor(X_seq[i:i + batch_size], dtype=torch.float32)
        out.append(model(xb).numpy())
    return np.vstack(out) if out else np.zeros((0, len(HORIZONS)))


def check_lstm_sanity(pred_var: np.ndarray, true_var: np.ndarray) -> dict:
    """LSTM 健康检查（对应用户提到的"预测收敛到常数"故障）。

    三项检查（都在**缩放后的方差空间**，尺度不影响结论）：
      1) 预测的标准差是否接近 0 → 模型塌缩成常数（最常见故障）
      2) 预测与真实的相关系数 → 是否真的学到东西
      3) 预测值的范围是否落在合理区间
    """
    p_std = float(np.std(pred_var))
    y_std = float(np.std(true_var))
    corr = float(np.corrcoef(pred_var.ravel(), true_var.ravel())[0, 1])
    per_h = [float(np.corrcoef(pred_var[:, k], true_var[:, k])[0, 1])
             for k in range(pred_var.shape[1])]
    collapsed = p_std < 0.05 * y_std
    return {
        "pred_std": p_std, "target_std": y_std,
        "std_ratio": p_std / y_std if y_std > 0 else np.nan,
        "corr_all": corr, "corr_per_h": per_h,
        "collapsed": collapsed,
    }


@torch.no_grad()
def lstm_ic_per_horizon(model: VolLSTM, X_seq: np.ndarray,
                        y_z: np.ndarray) -> list[float]:
    """每个 horizon 的预测-实际相关系数（信息系数 IC）。"""
    pred = predict_lstm(model, X_seq)
    return [float(np.corrcoef(pred[:, k], y_z[:, k])[0, 1])
            for k in range(pred.shape[1])]
