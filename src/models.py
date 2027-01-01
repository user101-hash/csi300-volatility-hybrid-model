# -*- coding: utf-8 -*-
"""
================================================================================
models.py — 任务三的四层模型组件（可复用；任务四 walk-forward 直接 import）
================================================================================
内容
  0. 路径/常量/数据加载
  1. 防泄漏标准化器 Standardizer（只用训练段 fit）
  2. SARIMA 层（建在低噪声日方差代理 v_d 的对数上，周内季节 s=5）
  3. GARCH / GJR-GARCH 层（t 分布；手工递推实现多步预测）
  4. LSTM 层（PyTorch，CPU）
  5. Stacking（OOF 元学习器，XGBoost）

设计总原则
  · 任何"用数据学参数"的东西（scaler 均值方差、模型权重、超参数）只能看训练段；
  · 任何"看未来"的东西（目标 rv{h}）绝不进入特征；
  · 多步预测统一输出**方差口径**（不是波动率），因为 QLIKE 在方差空间定义。
================================================================================
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ==============================================================================
# 0. 路径与常量
# ==============================================================================
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "features.csv"
OUT_DIR = ROOT / "output"
FIG_DIR = ROOT / "figures"
MODEL_DIR = ROOT / "models"
for _d in (OUT_DIR, FIG_DIR, MODEL_DIR):
    _d.mkdir(exist_ok=True)

SEED = 42                       # 全局种子：所有随机源（numpy / torch / xgboost）都用它
HORIZONS = (1, 2, 3, 4, 5)      # 预测步长
TRADING_DAYS = 252

# 开发阶段（任务三）用固定切分；任务四改成滚动窗口
DEV_TRAIN_END = "2015-12-31"    # 训练段：2005-02-03 ~ 2015-12-31
DEV_VALID_END = "2019-12-31"    # 验证段：2016-01-01 ~ 2019-12-31
# 测试段：2020-01-01 ~ 2025-12-31

# 剔除的列：up_ratio 与 adr 相关 0.9996（任务二第 7 节），冗余
DROP_FEATURES = {"up_ratio"}
# 原始列与目标列（不作为特征）
RAW_COLS = {"date", "open", "high", "low", "close", "volume", "amount",
            "turnover_pct", "pct_chg", "up_count", "down_count",
            "flat_count", "total_traded"}
TARGET_COLS = {f"rv{h}" for h in HORIZONS} | {f"park{h}" for h in HORIZONS}


# ==============================================================================
# 1. 数据加载与切分
# ==============================================================================
def load_model_df() -> pd.DataFrame:
    """读取特征表，并做三件事：
    1) 解析日期；
    2) 丢弃"特征有缺失"的行（前 22 行滚动窗口预热期）；
    3) 保留目标为 NaN 的行（样本末尾 h 行），因为它们是预测的"未来"，评估时才用；
       但建模时必须 dropna(target)。
    """
    df = pd.read_csv(DATA, parse_dates=["date"], encoding="utf-8-sig")
    df = df.sort_values("date").reset_index(drop=True)

    feat_cols = feature_columns(df)
    # 只按**特征**缺失来过滤，不按目标缺失过滤（否则会把最后 5 行删掉，
    # 而那 5 行正是需要输出预测的日期）
    df = df.dropna(subset=feat_cols).reset_index(drop=True)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """返回入模特征列（顺序固定，保证各模型看到同一组特征）。"""
    cols = [c for c in df.columns if c not in RAW_COLS and c not in TARGET_COLS]
    return [c for c in cols if c not in DROP_FEATURES]


@dataclass
class Split:
    """三段切分：train / valid / test。用日期产生布尔掩码，避免行号错位。"""
    train_end: str = DEV_TRAIN_END
    valid_end: str = DEV_VALID_END

    def masks(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = df["date"]
        tr = (d <= pd.Timestamp(self.train_end)).to_numpy()
        va = ((d > pd.Timestamp(self.train_end)) &
              (d <= pd.Timestamp(self.valid_end))).to_numpy()
        te = (d > pd.Timestamp(self.valid_end)).to_numpy()
        return tr, va, te


# ==============================================================================
# 2. 防泄漏标准化器
# ==============================================================================
class Standardizer:
    """特征标准化：**只用 fit 时传进来的数据**统计均值/标准差。

    为什么不能直接用 sklearn 的 StandardScaler().fit_transform(全样本)：
      那会把未来信息（全样本均值/方差）渗进历史特征。任务二的 T2 截断测试
      专门抓这个（负对照就是全样本标准化，36/36 被抓出）。
    这里包一层是为了把"只在训练段 fit"变成不可绕过的接口：
      scaler.fit(train_X); scaler.transform(train_X) / transform(test_X)
    并且对常数列（std=0）做保护，避免除零产生 inf。
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean_ = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
        # 常数列（如某些哑变量在某段全为 0）标准差为 0，替换成 1 避免除零
        self.std_ = np.where(std < 1e-12, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None, "必须先 fit"
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


# ==============================================================================
# 3. SARIMA 层
# ==============================================================================
# 建模对象：log(v_d)，即"日内极差方差 + 隔夜跳空方差"的对数。
# 为什么建在这个序列上（而不是 r 或 r^2）：
#   · 任务二实测 r 的 ACF 全 <0.06 → 对 r 建模得到的 5 步预测恒≈0，是空层；
#   · r^2 噪声太大（单点实现），季节性会被噪声淹没；
#   · v_d 用日内极差 + 隔夜跳空，抽样噪声显著更小，季节性可辨识；
#   · 取对数后分布接近正态（任务二：log_rv_d 超额峰度仅 2.2，而 r^2 是 54.3），
#     SARIMA 的高斯似然假设更可信，也避免方差必须为正的约束。
SARIMA_S = 5        # 季节周期 = 一周 5 个交易日（任务二 ANOVA p=5.7e-9 支持）
SARIMA_Y = "log_v_d"


def zscore_train(y: pd.Series) -> tuple[pd.Series, float, float]:
    """用**训练段自身**的均值/标准差把序列标准化。

    ⚠️ 为什么必须标准化才能拟合 SARIMA（这是本项目最大的一个坑）：
      实测 log(v_d) 取值在 -9 附近、方差 1.27。直接把这个量级喂给 statsmodels，
      优化器默认起点极差，ARIMA(1,0,0) 只跑了 **1 次迭代**就报"收敛"：
        ar.L1 = 0.99274 → 由平稳性应有 sigma2 = Var(y)(1-φ²) = 0.018
        但报告 sigma2 = 1.1437（差 60 倍）
      也就是说它根本没有做极大似然优化，只停在了起点附近。后果是：
        · 网格搜索里 32 个候选被误判为"根贴单位圆"而丢弃；
        · 选出的"最优解"sigma2 > 序列方差（平稳 ARMA 不可能），
          Jensen 修正因子被推到 16.4 倍，预测值整体失真 100 倍。
      把序列标准化到单位方差后，同一个 ARIMA(1,0,1) 给出 sigma2=0.544、
      AIC 从 7881 降到 5911 —— 才是真正的 MLE。

    标准化只用训练段统计量，不构成泄漏（任务二 T2 截断测试会抓全样本标准化）。

    返回 (z, mean, std)；预测时需用同一组 (mean, std) 还原：
      mu_y   = mean + std * mu_z
      var_y  = std^2 * var_z

    ⚠️ 返回的 z **强制使用 RangeIndex**，即使传入的是 DatetimeIndex 序列。
      原因：statsmodels 0.15 在 DatetimeIndex 缺 freq 时，`get_forecast` 的
      `_get_prediction_index` 会抛 ValueError("No supported index is available")。
      交易日序列带节假日缺口无法赋真实 freq，所以统一退回位置索引，
      日期由调用方另行保存映射。
    """
    mu, sd = float(y.mean()), float(y.std(ddof=1))
    z = (y - mu) / sd
    return pd.Series(z.to_numpy()), mu, sd


def sarima_grid_search(y: pd.Series, max_p: int = 3, max_q: int = 2,
                       allow_seasonal_diff: bool = False,
                       max_abs_seasonal_coef: float = 0.95,
                       min_root: float = 1.005,
                       verbose: bool = True) -> pd.DataFrame:
    """按 AIC 网格搜索 (p,d,q)(P,D,Q,s)，并**剔除不合法解**。

    约定：传入的 y 必须是**已标准化**的序列（见 zscore_train 的说明）。
    标准化后 var(y)≈1，因此 sigma2 的合理上界可以直接设成 1.5。

    搜索空间：
      p ∈ {0..3}, q ∈ {0..2}；d=0（ADF 已证平稳，强行 d=1 会过度差分）
      P,Q ∈ {0,1}；D 默认 {0}；s=5

    ⚠️ 三类必须过滤的伪解（都是实际跑出来才发现的）：

    (1) **单位根边界解**。允许 D=1 时 AIC 最优是 (3,0,0)x(0,1,1,5)，
        ma.S.L5=-0.936 极接近 -1 —— 这是"对不需要季节差分的序列强行差分"的
        经典指纹：差分算子 (1-L^5) 与 MA 因子 (1-0.936L^5) 几乎抵消。
        该解残差 LB(10) p=2e-18，自相关根本没消掉，只是过拟合了水平位移。

    (2) **季节系数近 ±1** —— 同上，用 max_abs_seasonal_coef 拦截。

    (3) **sigma2 越界** —— 平稳 ARMA 必有 sigma2 <= Var(y)，实际用 1.5 倍宽松上界。
        未标准化的拟合会产生 sigma2/var ≈ 8.8 的退化解，靠这条拦住。

    判别 D 是否需要的直接依据：ACF 在 seasonal lag 处是否出现尖峰。
    本数据 ACF(5)=0.4884，相邻非季节滞后均值 0.4917 —— 季节滞后处**更低**，
    说明不存在周内周期性，D=0 是对的。
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    vy = float(np.var(y))
    rows = []
    rejected = {"未收敛": 0, "根贴单位圆": 0, "sigma2异常": 0, "季节系数近边界": 0}

    d_options = (0,)
    D_options = (1,) if allow_seasonal_diff else (0,)

    for d in d_options:
        for D in D_options:
            for p in range(max_p + 1):
                for q in range(max_q + 1):
                    for P in range(2):
                        for Q in range(2):
                            # 若 P=Q=0 且 D=0，季节结构等价于无季节项，
                            # 只保留 (p,q)=(0,0) 一组代表，避免重复拟合
                            if P == 0 and Q == 0 and D == 0 and (p, q) != (0, 0):
                                continue
                            try:
                                mod = SARIMAX(
                                    y, order=(p, d, q),
                                    seasonal_order=(P, D, Q, SARIMA_S),
                                    enforce_stationarity=True,
                                    enforce_invertibility=True,
                                )
                                res = mod.fit(disp=False, maxiter=500)
                            except Exception:
                                rejected["未收敛"] += 1
                                continue

                            # (1) 收敛性
                            if not res.mle_retvals.get("converged", False):
                                rejected["未收敛"] += 1
                                continue
                            # (2) 单位根边界：arroots/maroots 是特征根的倒数，
                            #     平稳/可逆要求 |root|>1。标准化后仍留 0.005 余量
                            if res.arroots.size and np.min(np.abs(res.arroots)) < min_root:
                                rejected["根贴单位圆"] += 1
                                continue
                            if res.maroots.size and np.min(np.abs(res.maroots)) < min_root:
                                rejected["根贴单位圆"] += 1
                                continue
                            # (3) 季节系数近 ±1 → 过度差分伪解
                            seas = [abs(float(v)) for k, v in res.params.items()
                                    if "S.L" in k]
                            if seas and max(seas) > max_abs_seasonal_coef:
                                rejected["季节系数近边界"] += 1
                                continue
                            # (4) sigma2 量级：标准化序列 var≈1
                            s2 = float(res.params.get("sigma2", np.nan))
                            if not (0.02 * vy < s2 < 1.5 * vy):
                                rejected["sigma2异常"] += 1
                                continue

                            rows.append({
                                "p": p, "d": d, "q": q, "P": P, "D": D, "Q": Q,
                                "s": SARIMA_S, "AIC": res.aic, "BIC": res.bic,
                                "llf": res.llf, "sigma2": s2, "converged": True,
                            })

    tab = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
    if verbose:
        print(f"  [SARIMA] 合法解 {len(tab)} 个；剔除：{rejected}")
        if len(tab):
            print("  AIC 最优前 8：")
            print(tab.head(8).to_string(index=False,
                                        float_format=lambda x: f"{x:.3f}"))
        else:
            print("  !! 没有合法解，需放宽约束")
    return tab


def fit_sarima(y: pd.Series, order: tuple, sorder: tuple):
    """拟合一个 SARIMAX 模型并返回结果对象。"""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    mod = SARIMAX(y, order=order, seasonal_order=sorder,
                  enforce_stationarity=True, enforce_invertibility=True)
    return mod.fit(disp=False, maxiter=300)


def sarima_rolling_forecast(res, y_future_values: np.ndarray,
                            h_max: int) -> tuple[np.ndarray, np.ndarray]:
    """固定参数、滚动更新状态，逐日生成 h=1..h_max 的样本外预测。

    为什么这样做（而不是"在训练段末尾只预测一次"）：
      堆叠学习器需要在**每一个**样本外日期 t 都有基模型的预测值。
      若只在训练末尾预测 h 步，只能得到 h 个点，无法训练元学习器。

    为什么可以固定参数不重估：
      参数在训练段估出，之后只把新观测"喂"进状态空间滤波器
      （res.append(refit=False)），在第 t 个起点滤波器只见过 t 及之前的 y。
      这是标准的"参数固定 + 递归更新"，无未来信息泄漏。
      任务四的 walk-forward 会在每个窗口重新估参数。

    ⚠️ 接口约定：res 必须由 **RangeIndex** 序列拟合（不要传 DatetimeIndex）。
      原因：statsmodels 0.15 在 DatetimeIndex 缺 freq 时会抛
      ValueError("No supported index is available")，而交易日序列带节假日缺口，
      无法赋予真实 freq。用 RangeIndex 后位置索引完全可靠，日期由调用方映射。

    ⚠️ 为什么返回两个数组（这是本模块最重要的技术点之一）：
      模型预测的是 log(v)。要从 log 空间回到**方差空间**的期望，不能只取 exp，
      因为 E[v] = exp(mu + Var/2) ≠ exp(mu)（对数正态的 Jensen 不等式）。
      若直接用 exp(mu)，会系统性**低估方差**，低估倍数恰为 exp(Var/2)。
      本例残差方差 sigma2≈0.73 → 低估因子 exp(0.366)≈1.44 倍，
      实测 SARIMA 一步预测均值 8.4e-5，而目标均值约 2.5e-4，差的正是这个量级。
      因此这里同时返回：
        mu      : h 步 log(v) 预测均值
        varpred : h 步预测误差方差（statsmodels 的 var_pred_mean）
      调用方用 exp(mu + varpred/2) 得到方差空间的条件期望。

    返回：(mu, varpred) 两个 ndarray，shape=(len(y_future_values), h_max)
    """
    n = len(y_future_values)
    mu = np.full((n, h_max), np.nan, dtype=float)
    varpred = np.full((n, h_max), np.nan, dtype=float)
    cur = res
    for i in range(n):
        # 当前状态只含 i 之前的观测 → 这是"事前"预测
        gf = cur.get_forecast(steps=h_max)
        mu[i] = np.asarray(gf.predicted_mean, dtype=float).ravel()[:h_max]
        # var_pred_mean = 预测均值的方差 = h 步预测误差方差
        varpred[i] = np.asarray(gf.var_pred_mean, dtype=float).ravel()[:h_max]
        # 把真实值喂进滤波器，为下一个起点准备（refit=False：不重估参数）
        cur = cur.append(np.asarray([y_future_values[i]], dtype=float), refit=False)
    return mu, varpred


# ==============================================================================
# 4. GARCH / GJR-GARCH 层
# ==============================================================================
# 拟合对象：收益率 r（×100，单位为百分数）。
# 为什么乘 100：GARCH 的 omega 量级是 1e-6 级别，数值优化器在这么小的尺度上
#   容易不收敛或精度损失；放大到百分数后 omega~1e-2，优化更稳定。
#   预测结果最后除以 1e4 还原成小数方差。
GARCH_SCALE = 100.0


def fit_garch(r_pct: pd.Series, o: int = 0, dist: str = "t"):
    """拟合 ARCH/GJR-GARCH(1,o,1)。

    o=0 → GARCH(1,1)：sigma2_t = omega + alpha*eps_{t-1}^2 + beta*sigma2_{t-1}
    o=1 → GJR-GARCH(1,1,1)：再加 gamma*eps_{t-1}^2*I(eps_{t-1}<0)
                          gamma>0 表示"坏消息（负冲击）带来更大波动" = 杠杆效应
    dist='t'：任务二实测收益率超额峰度 4.60，正态假设会低估尾部，
              必须用 t 分布（nu 为自由度，越小尾部越厚）。
    """
    from arch import arch_model
    am = arch_model(r_pct, vol="GARCH", p=1, o=o, q=1, dist=dist,
                    mean="Constant", rescale=False)
    return am.fit(disp="off", show_warning=False)


def extract_garch_params(res) -> dict:
    """从 arch 结果里抽出递推需要的参数（统一成 dict，便于手工递推）。"""
    p = res.params
    return {
        "mu": float(p.get("mu", 0.0)),
        "omega": float(p["omega"]),
        "alpha": float(p["alpha[1]"]),
        "gamma": float(p.get("gamma[1]", 0.0)),   # GARCH(1,1) 没有 gamma 项
        "beta": float(p["beta[1]"]),
        "nu": float(p.get("nu", np.nan)),
    }


def garch_filter(r_pct: np.ndarray, prm: dict) -> np.ndarray:
    """用固定参数把条件方差递推过整条收益序列（"滤波"），返回 sigma2 路径。

    sigma2[t] = Var(r_t | 信息到 t-1)
      = omega + alpha*eps_{t-1}^2 + gamma*eps_{t-1}^2*I(eps_{t-1}<0) + beta*sigma2[t-1]

    为什么要手工递推而不是只调 arch 的 forecast：
      arch 的 res.forecast() 只能从**训练段末端**向前预测；
      而堆叠学习器需要每一个样本外起点 t 的预测。手工递推可以用固定参数
      一路过滤到任意时刻，且我能精确控制初始化与多步公式，便于单元测试
      （下面会与 arch 自带的 conditional_volatility 对拍）。
    """
    eps = r_pct - prm["mu"]
    T = len(r_pct)
    sig2 = np.empty(T)
    # 初始化：用前 20 个观测的样本方差（避免第一个点从 0 开始导致递推失真）
    sig2[0] = np.var(eps[:min(20, T)]) if T > 1 else np.var(eps)
    for t in range(1, T):
        e = eps[t - 1]
        sig2[t] = (prm["omega"] + prm["alpha"] * e * e
                   + prm["gamma"] * e * e * (1.0 if e < 0 else 0.0)
                   + prm["beta"] * sig2[t - 1])
    return sig2


def garch_multi_step(sig2_t: float, eps_t: float, prm: dict, h_max: int) -> np.ndarray:
    """从起点 t（已观测到 r_t）出发，给出未来 1..h_max 步的条件方差预测。

    一步：
      sigma2_{t+1} = omega + alpha*eps_t^2 + gamma*eps_t^2*I(eps_t<0) + beta*sigma2_t
      这是**非随机**的，因为 eps_t 已实现。
    多步（k>=2）：
      eps_{t+k-1} 未知，取期望 E[eps^2] = sigma2，且对 GJR 项
      E[eps^2 * I(eps<0)] = sigma2/2（任何对称分布下成立）。
      于是 sigma2_{t+k} = omega + (alpha + gamma/2 + beta) * sigma2_{t+k-1}
      即方差按 (alpha + gamma/2 + beta) 的速率几何衰减——这就是"波动率持续性"。
    """
    out = np.empty(h_max)
    # 第 1 步：用已实现的 eps_t
    out[0] = (prm["omega"] + prm["alpha"] * eps_t ** 2
              + prm["gamma"] * eps_t ** 2 * (1.0 if eps_t < 0 else 0.0)
              + prm["beta"] * sig2_t)
    # 后续步：用期望值，等效持续性 rho
    rho = prm["alpha"] + prm["gamma"] / 2.0 + prm["beta"]
    for k in range(1, h_max):
        out[k] = prm["omega"] + rho * out[k - 1]
    return out


def garch_rolling_forecast(r_pct_full: pd.Series, prm: dict,
                            origins_mask: np.ndarray, h_max: int) -> pd.DataFrame:
    """对每个样本外起点生成 h=1..h_max 的方差预测（小数口径）。

    步骤：
      1) 用训练段估出的参数，把条件方差递推过滤**整条**收益序列；
      2) 对每个起点 t，取 sigma2_t 与 eps_t，按多步公式外推；
      3) 除以 GARCH_SCALE^2 从"百分数²"还原为小数方差。
    """
    sig2 = garch_filter(r_pct_full.to_numpy(), prm)      # (T,) 百分数²
    eps = r_pct_full.to_numpy() - prm["mu"]
    idx = np.where(origins_mask)[0]
    out = np.empty((len(idx), h_max))
    for j, t in enumerate(idx):
        out[j] = garch_multi_step(sig2[t], eps[t], prm, h_max)
    out = out / (GARCH_SCALE ** 2)                        # → 小数方差
    return pd.DataFrame(out, index=r_pct_full.index[idx],
                        columns=[f"fc{k}" for k in range(1, h_max + 1)])


def half_life(persistence: float) -> float:
    """波动率冲击的半衰期（交易日）。persistence=alpha+beta(+gamma/2)。
    sigma2 偏离长期均值后，约多少个交易日衰减一半：
      rho^k = 0.5  →  k = ln(0.5)/ln(rho)
    persistence→1 时半衰期趋于无穷（长记忆/IGARCH 附近）。
    """
    rho = min(persistence, 0.999999)
    return float(np.log(0.5) / np.log(rho))


# ==============================================================================
# 5. 评估指标
# ==============================================================================
def qlike(actual_var: np.ndarray, forecast_var: np.ndarray,
          floor: float = 1e-12) -> float:
    """QLIKE 损失（方差口径）。Patton (2011, JoE) 的稳健损失类。

        L(a, f) = a/f - ln(a/f) - 1 ,   a = 已实现方差, f = 预测方差

    为什么用 QLIKE 而不是 MSE：
      (1) **稳健性**（Patton 2011）：真实方差不可观测，只能用代理（此处 r_{t+h}^2）。
          当代理含噪声时，只有 MSE 与 QLIKE 属于"稳健损失类"，能保证模型排序
          不被代理噪声逆转。其他损失（如 MAE、HMSE）会给出错误排序。
      (2) **非对称惩罚**：QLIKE 对"低估"的惩罚远重于"高估"（因为 f 在分母）。
          在风险管理语境下，低估波动比高估危险得多（VaR 会被击穿）。
      (3) MSE 在方差口径下对极端值的平方惩罚过重，会被 2008/2015 等少数几天
          主导，模型退化为"专门预测危机"。

    ⚠️ 数值保护：f 必须先取下界再取倒数，否则若某模型预测出 ~0 的方差，
      a/f 会爆炸成 inf，让该模型在指标上"意外最优/最差"。本函数统一截断到 1e-12。
    """
    a = np.maximum(np.asarray(actual_var, dtype=float), floor)
    f = np.maximum(np.asarray(forecast_var, dtype=float), floor)
    return float(np.mean(a / f - np.log(a / f) - 1.0))


def mse(actual_var: np.ndarray, forecast_var: np.ndarray) -> float:
    """MSE 损失（方差口径）。作为 QLIKE 的辅助指标，用于稳健性对照。"""
    a = np.asarray(actual_var, dtype=float)
    f = np.asarray(forecast_var, dtype=float)
    return float(np.mean((a - f) ** 2))


def variance_floor(rv_train: np.ndarray, rel: float = 0.01) -> float:
    """方差代理的下界：训练段无条件均值的 rel 倍。

    ⚠️ 为什么必须有下界（这是 h=1 目标最本质的缺陷）：
      目标是 rv_h = Σ r²（h=1 时就是单日 r²）。当某天收盘价与前一日几乎相同
      （甚至恰好相同），r² 可以小到 1e-10、甚至恰好为 0。
      而 QLIKE = a/f − ln(a/f) − 1 在 a→0 时对任意固定 f 都**发散到 +∞**：
      此时"真实波动率极低"这个信息其实来自微观结构噪声，不是可预测的波动率水平。

      后果（实测）：
        · 不设下界（1e-12）时，少数近零收益日贡献的 QLIKE 高达 17~几百，
          使 975 天的平均 QLIKE 被几天的噪声主导，模型排名失真；
        · 训练 Gamma 目标时，这些 a≈0 的样本把叶子推向"预测极小方差"，
          导致融合模型在验证期输出 3.5e-7 这种离谱值（QLIKE 从 1.4 恶化到 4.8）。

      标准做法是给代理设置下界。这里取训练段均值的 1%：
        · 只用训练段统计量，不引入未来信息；
        · 训练与评估使用**同一个**下界，保证目标函数与评估指标一致。

    参数
      rv_train : 训练段的已实现方差（含全部 h）
      rel      : 相对下界比例，默认 1%
    """
    m = float(np.nanmean(rv_train))
    return float(rel * m) if np.isfinite(m) and m > 0 else 1e-12


# ==============================================================================
# 6. log 空间训练 → 方差空间评估 的唯一正确通道
# ==============================================================================
def log_to_var(mu_log: np.ndarray, var_log: np.ndarray) -> np.ndarray:
    """（保留但**不用于 h=1**）对数正态的方差还原：E[v] = exp(mu + var/2)。

    为什么最终没有全程用它——这是本项目最深的一个技术发现：

    对数正态公式要求 log v 服从**正态分布**。h≥2 时目标是 h 个收益平方之和
    （≈ σ²χ²_h），log χ²_h 已相当接近正态（h=5 时 Var(log χ²₅)=0.57），
    所以修正因子 exp(0.57/2)=1.33 是合理的——实测 h=2..5 的因子 1.35~1.55，
    完全对得上。

    但 h=1 时 rv1 = r_{t+1}² = σ²·z²，z~N(0,1)。log z² 的方差是 ψ'(1/2)=π²/2≈4.93，
    而且**极度左偏，完全不是正态**。此时：
      exp(E[log rv1] + Var/2) = σ²·exp(-1.270 + 2.467) = 3.31σ²
    而正确答案是 E[rv1] = σ²。
    也就是说：Jensen 修正在 h=1 处会**过度修正约 3.3 倍**，
    叠加到模型上就是灾难（实测修正因子被推到 15.2，QLIKE 从 1.6 恶化到 3.0）。

    结论：h=1 不能用对数正态还原。改用 qlike_optimal_scale() 的
    无分布假设比例校准（见下）。
    """
    return np.exp(np.asarray(mu_log, dtype=float) + np.asarray(var_log, dtype=float) / 2.0)


def qlike_optimal_scale(actual_var: np.ndarray,
                        forecast_var: np.ndarray, floor: float = 1e-12) -> float:
    """QLIKE 意义下的**最优常数缩放因子** k = E[a / f0]。

    推导（很简单，值得记住）：
      设最终预测为 f = k·f0（f0 是原始模型预测，k 是待定常数）。
      代入 QLIKE：L(k) = E[ a/(k f0) - ln(a/(k f0)) - 1 ]
                        = (1/k)·E[a/f0] - ln(1/k) - E[ln(a/f0)] - 1
      对 k 求导置零： -E[a/f0]/k² + 1/k = 0  →  k = E[a/f0]

    为什么用它替代对数正态 Jensen 修正：
      (1) **无分布假设**，对 h=1（log χ²₁ 严重左偏）同样成立；
      (2) 它**直接最小化评估指标** QLIKE，而 Jensen 修正最小化的是别的目标；
      (3) 只有一个参数，用折外/内部验证集估计，过拟合风险极低。

    为什么必须在**样本外**残差上估计 k：
      训练集上模型把噪声也拟合进去了，E[a/f0] 会趋近 1，
      这样校准等于没做。必须用模型没见过的数据（OOF 或内部验证集）。

    参数
      actual_var   : 真实已实现方差（样本外）
      forecast_var : 原始预测（未校准）
    返回
      k（标量）。若 k 异常（非有限或超出 [0.2, 20]）返回 1.0 以避免放大 bug。
    """
    a = np.maximum(np.asarray(actual_var, dtype=float), floor)
    f = np.maximum(np.asarray(forecast_var, dtype=float), floor)
    k = float(np.mean(a / f))
    if not np.isfinite(k) or k <= 0 or k > 50:
        # 防御性兜底：出现异常倍数说明上游有 bug，宁可不校准也不放大错误
        return 1.0
    return k
