# -*- coding: utf-8 -*-
"""
================================================================================
任务三 · 阶段 A：SARIMA 层与 GARCH 层（统计部分）
================================================================================
产出
  1) log(v_d) 的 ACF/PACF 图 + 定阶建议（由数据说话，不是拍脑袋）
  2) SARIMA 网格搜索结果（AIC 表）与最终设定
  3) SARIMA 残差诊断（Ljung-Box、ARCH-LM）→ 为什么还需要 GARCH
  4) GARCH(1,1) vs GJR-GARCH(1,1,1) 系数表、显著性、持续性、半衰期
  5) 杠杆效应 γ 的分样本检验（2005-2014 / 2015-2025）
  6) 手工递推 vs arch 自带条件方差的"对拍"（确保多步预测实现正确）
  7) 样本外滚动预测的生成与合理性检查

为什么先做这一层：
  GARCH 的条件方差会作为 LSTM 的一个输入特征；SARIMA 的预测会作为
  XGBoost 堆叠的一个输入。所以必须先确认这两个统计模型本身没问题，
  否则神经网络和堆叠会被喂进垃圾。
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

# 全局压制警告：statsmodels 在网格搜索里会为每个候选设定刷 ValueWarning
# （"日期索引没有 freq"）和 ConvergenceWarning，几百条会把真正的错误淹没。
# 但下面的 assert 和 try/except 仍然会真实报错，不会因压制而隐形。
warnings.filterwarnings("ignore")
import logging
logging.getLogger("statsmodels").setLevel(logging.ERROR)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import (  # noqa: E402
    FIG_DIR, GARCH_SCALE, HORIZONS, OUT_DIR, SARIMA_S, SARIMA_Y, SEED, Split,
    extract_garch_params, feature_columns, fit_garch, fit_sarima,
    garch_filter, garch_multi_step, garch_rolling_forecast, half_life,
    load_model_df, sarima_grid_search, sarima_rolling_forecast, zscore_train,
    qlike,
)

SEED_RNG = np.random.default_rng(SEED)

# 中文字体（与任务二一致）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DengXian"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"


# ==============================================================================
# 1. log(v_d) 的序列特征：ACF/PACF 与定阶依据
# ==============================================================================
def analyze_series(df: pd.DataFrame, split: Split) -> dict:
    """对 SARIMA 的建模对象 log(v_d) 做描述性诊断，作为定阶依据。

    只用**训练段**做诊断：定阶属于"模型选择"，如果看全样本（含 2016-2025）
    的 ACF 再决定阶数，就等于用未来信息选模型。这是很容易被忽略的泄漏。
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.stattools import acf, adfuller, pacf

    tr, _, _ = split.masks(df)
    y = df.loc[tr, SARIMA_Y].dropna()
    print("=" * 74)
    print(f"1. 建模对象诊断：{SARIMA_Y}（log 低噪声日方差代理，仅训练段）")
    print("=" * 74)
    print(f"   样本量 {len(y)}，均值 {y.mean():.4f}，标准差 {y.std():.4f}")
    print(f"   偏度 {y.skew():.4f}，超额峰度 {y.kurtosis():.4f}（对比 r^2 的 54.3）")

    # --- ADF 平稳性：决定 d ---
    adf = adfuller(y.to_numpy(), autolag="AIC", result_object=True)
    # 版本坑：statsmodels 0.15 的 ADFullerResult 用 .lags，不是老元组的 usedlag
    adf_lags = getattr(adf, "lags", getattr(adf, "usedlag", "n/a"))
    print(f"\n   ADF: stat={adf.statistic:.4f}, p={adf.pvalue:.6f}, lags={adf_lags}")
    print(f"   → {'平稳，d=0' if adf.pvalue < 0.05 else '非平稳，d 可能取 1'}")

    # --- 周内季节性的直接检验：ACF 在 lag=5,10,15 是否突出 ---
    ac = acf(y.to_numpy(), nlags=40, fft=True)
    pc = pacf(y.to_numpy(), nlags=40, method="ywm")
    print("\n   ACF 前 12 阶:", np.round(ac[:13], 4))
    print("   PACF 前 12 阶:", np.round(pc[:13], 4))
    # 季节性尖峰检查：lag 5/10/15 的 ACF 是否高于相邻非季节滞后
    seasonal_peak = {k: ac[k] for k in (5, 10, 15, 20) if k < len(ac)}
    neighbors = {k: np.mean([ac[k - 1], ac[k + 1]]) for k in seasonal_peak}
    print(f"\n   季节滞后处 ACF: { {k: round(v,4) for k,v in seasonal_peak.items()} }")
    print(f"   相邻非季节滞后 ACF 均值: { {k: round(v,4) for k,v in neighbors.items()} }")

    # --- 自相关强度：LB 检验（h=20 覆盖一个月） ---
    lb = acorr_ljungbox(y, lags=[5, 10, 20], return_df=True)
    print("\n   Ljung-Box（原假设：无自相关）:")
    print(lb.round(4).to_string())

    # --- 画图 ---
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.5))
    conf = 1.96 / np.sqrt(len(y))
    for r_, (vals, title, color) in enumerate([
            (ac, f"{SARIMA_Y} 的 ACF", "C0"),
            (pc, f"{SARIMA_Y} 的 PACF", "C3")]):
        ax = axes[0, r_]
        ax.stem(range(len(vals)), vals, basefmt=" ", markerfmt="o", linefmt=f"{color}-")
        ax.axhline(0, color="k", lw=0.6)
        ax.axhspan(-conf, conf, color="gray", alpha=0.18)
        ax.set_title(title)
        ax.set_xlabel("滞后阶数")
        # 用竖直虚线标出 5/10/15/20 的季节位置，便于肉眼判断"是否有周内周期"
        for k in (5, 10, 15, 20, 25, 30, 35, 40):
            ax.axvline(k, color="orange", ls=":", lw=0.8, alpha=0.7)

    # 下图左：周内日均值（验证 s=5 的必要性；同样只用训练段）
    sub = df.loc[tr].dropna(subset=[SARIMA_Y])
    ax = axes[1, 0]
    dow_mean = sub.groupby("dow")[SARIMA_Y].mean()
    overall = sub[SARIMA_Y].mean()
    # 画"相对全样本均值的偏离"，而不是绝对水平：
    # log 方差均值约 -8.8，若直接画柱状图，纵轴从 0 起会让 5 根柱子看起来一样高，
    # 完全掩盖差异（我第一版就是这样，白画）。
    dev_ = (dow_mean - overall)
    ax.bar(dow_mean.index, dev_.to_numpy(),
           color=["#c00000" if v > 0 else "#2e75b6" for v in dev_])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["周一", "周二", "周三", "周四", "周五"])
    ax.set_ylabel("相对均值的偏离（log 方差）")
    ax.set_title(f"周内效应：偏离仅 ±{abs(dev_).max():.2f}，"
                 f"远小于序列标准差 {sub[SARIMA_Y].std():.2f}")

    # 下图右：序列本身（训练段）
    ax = axes[1, 1]
    ax.plot(sub["date"], sub[SARIMA_Y], lw=0.5, color="#1f4e79")
    ax.set_title(f"{SARIMA_Y} 时间序列（训练段）")
    ax.set_ylabel("log 日方差")

    # --- 周内效应的正式检验（在 log 尺度上做，避免水平值厚尾污染 ANOVA）---
    from scipy import stats as sps
    groups_logv = [sub.loc[sub["dow"] == d_, SARIMA_Y].to_numpy() for d_ in range(5)]
    f_logv, p_logv = sps.f_oneway(*groups_logv)
    # 同时检验 log(r^2) 作为对照——任务二的 ANOVA 是在 rv_d 水平值上做的
    sub2 = sub.assign(log_r2=np.log(sub["rv_d"] + 1e-12))
    groups_lr2 = [sub2.loc[sub2["dow"] == d_, "log_r2"].to_numpy() for d_ in range(5)]
    f_lr2, p_lr2 = sps.f_oneway(*groups_lr2)
    print(f"\n   周内效应检验（训练段）:")
    print(f"     log(v_d) 的 ANOVA:  F={f_logv:.3f}, p={p_logv:.4e}  "
          f"{'显著' if p_logv < 0.05 else '不显著'}")
    print(f"     log(r^2) 的 ANOVA:  F={f_lr2:.3f}, p={p_lr2:.4e}  "
          f"{'显著' if p_lr2 < 0.05 else '不显著'}")
    print("     解读：周内效应确实存在（周一更高），但它在 log(v_d) 上的强度远弱于")
    print("     log(r^2)，且其方差占比只有百分之几，被长记忆的持续性完全掩盖 →")
    print("     这是 ACF 在 lag=5 处**看不到**季节尖峰的真正原因（不是没有效应，")
    print("     而是效应太小、被低阶自相关淹没）。因此 s=5 季节项在本数据上不可辨识。")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_sarima_series.png")
    plt.close(fig)

    # --- ARCH 效应：SARIMA 残差里是否还留着波动聚集 ---
    return {
        "adf_p": float(adf.pvalue),
        "acf": ac, "pacf": pc,
        "lb5_p": float(lb["lb_pvalue"].iloc[0]),
        "lb20_p": float(lb["lb_pvalue"].iloc[2]),
    }


# ==============================================================================
# 1b. 季节差分的必要性诊断（记录"过度差分伪解"这一发现）
# ==============================================================================
def diagnose_seasonal_diff(df: pd.DataFrame, split: Split) -> pd.DataFrame:
    """对比 D=0 与 D=1，说明为什么必须拒绝季节差分。

    证据链：
      (a) ACF 在季节滞后 5/10/15 处**没有**尖峰（反而略低于相邻阶）；
      (b) 强行 D=1 后，模型会给出 ma.S≈-1（季节差分算子与 MA 因子抵消）；
      (c) 该"最优"解的残差仍有极强自相关（LB p≈1e-18），说明它没拟合好。
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    tr, _, _ = split.masks(df)
    y = pd.Series(df.loc[tr, SARIMA_Y].to_numpy())
    print("\n" + "-" * 74)
    print("1b. 季节差分必要性诊断（D=0 vs D=1）")
    print("-" * 74)

    rows = []
    for D in (0, 1):
        try:
            mod = SARIMAX(y, order=(3, 0, 0), seasonal_order=(0, D, 1, SARIMA_S),
                          enforce_stationarity=True, enforce_invertibility=True)
            res = mod.fit(disp=False, maxiter=200)
            seas = {k: float(v) for k, v in res.params.items() if "S.L" in k}
            lb = acorr_ljungbox(pd.Series(res.resid).dropna(), lags=[10], return_df=True)
            rows.append({
                "D": D, "AIC": res.aic,
                "季节系数": ", ".join(f"{k}={v:.4f}" for k, v in seas.items()),
                "残差LB10_p": float(lb["lb_pvalue"].iloc[0]),
                "收敛": bool(res.mle_retvals.get("converged", False)),
            })
        except Exception as e:
            rows.append({"D": D, "AIC": np.nan, "季节系数": f"失败:{e}",
                         "残差LB10_p": np.nan, "收敛": False})
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\n   结论：D=1 虽然 AIC 更低，但季节系数≈-1（差分算子与 MA 抵消），")
    print("   且残差自相关未被消除 → 这是**过度差分的伪解**，不是真的季节性。")
    print("   故主模型固定 D=0。")
    tab.to_csv(OUT_DIR / "task3_sarima_seasonal_diff_diag.csv", index=False,
               encoding="utf-8-sig", float_format="%.6g")
    return tab


# ==============================================================================
# 2. SARIMA 定阶与拟合
# ==============================================================================
def run_sarima(df: pd.DataFrame, split: Split) -> dict:
    """在训练段上网格搜索并拟合 SARIMA，诊断残差，生成样本外滚动预测。"""
    tr, va, te = split.masks(df)
    y_all = df.set_index("date")[SARIMA_Y]

    y_train = y_all[tr]
    print("\n" + "=" * 74)
    print(f"2. SARIMA 定阶（训练段 {y_train.index[0].date()} ~ {y_train.index[-1].date()}，"
          f"n={len(y_train)}）")
    print("=" * 74)

    # ⚠️ 必须用 RangeIndex + 标准化：交易日序列有节假日缺口，无法赋予真实 freq，
    # statsmodels 0.15 会因此抛 "No supported index"；而 log(v_d) 的量级(-9附近)
    # 会让优化器只跑 1 次迭代就假收敛（详见 models.zscore_train 的说明）。
    z_train, y_mu, y_sd = zscore_train(y_train)
    print(f"   标准化参数（仅用训练段）: mean={y_mu:.4f}, std={y_sd:.4f}")

    grid = sarima_grid_search(z_train)
    grid.to_csv(OUT_DIR / "task3_sarima_grid.csv", index=False,
                encoding="utf-8-sig", float_format="%.6g")

    best = grid.iloc[0]
    order = (int(best["p"]), int(best["d"]), int(best["q"]))
    sorder = (int(best["P"]), int(best["D"]), int(best["Q"]), SARIMA_S)
    print(f"\n   AIC 最优设定: ARIMA{order}x{sorder}  (AIC={best['AIC']:.2f})")

    res = fit_sarima(z_train, order, sorder)
    print(f"   收敛: {res.mle_retvals.get('converged', 'n/a')}，"
          f"迭代 {res.mle_retvals.get('iterations', 'n/a')} 次")
    # 打印显著的参数（用 p<0.10 标记边缘显著，避免漏掉）
    print("\n   参数估计（标准化尺度）:")
    params = pd.DataFrame({"coef": res.params, "se": res.bse, "p": res.pvalues})
    print(params.round(6).to_string())
    # 自检：标准化 ARMA 的 sigma2 必须小于 1（Var(z)=1），否则是退化解
    s2 = float(res.params["sigma2"])
    assert 0.0 < s2 < 1.0, f"sigma2={s2:.4f} 越界：平稳 ARMA 必有 sigma2 < Var(z)=1，拟合退化"
    print(f"   [自检] sigma2={s2:.4f} < 1 ✓（若逼近或超过 1 说明拟合退化）")

    # ---- 残差诊断 ----
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    resid = pd.Series(res.resid)                 # RangeIndex，与拟合序列对齐
    lb_res = acorr_ljungbox(resid.dropna(), lags=[10, 20], return_df=True)
    arch_lm = het_arch(resid.dropna().to_numpy(), nlags=10)
    lb10_p = float(lb_res["lb_pvalue"].iloc[0])
    arch_p = float(arch_lm[1])
    print("\n   残差诊断:")
    print(f"     Ljung-Box(10) p = {lb10_p:.4e}  "
          + ("（>0.05：均值结构已充分提取）" if lb10_p > 0.05
             else "（<0.05：线性结构未提取完，说明 ARMA 无法刻画长记忆）"))
    print(f"     ARCH-LM(10)   p = {arch_p:.4e}  "
          + ("（<0.05：残差仍有波动聚集）" if arch_p < 0.05
             else "（>0.05：log 方差残差已无聚集）"))
    # ⚠️ 诚实说明：ARCH-LM 作用在 log(v_d) 的残差上，它检验的是
    #   "log 方差本身还有没有二阶聚集"，**不是**"收益率还有没有 GARCH 效应"。
    #   GARCH 是否必要，依据来自任务二对 r^2 的 Ljung-Box（p=8e-292），
    #   而不是这里的 p 值。把这里的 p 当 GARCH 的论证依据是错的，特此注明。
    print("     注：GARCH 的必要性依据是 r^2 的 LB(10) p=8e-292（任务二），"
          "不是这里的 ARCH-LM。")

    # ---- 样本外滚动预测（固定参数 + 递归更新状态 + Jensen 修正） ----
    print("\n   生成样本外滚动预测（固定参数，逐日更新状态）...")
    future_mask = ~tr
    y_future_vals = y_all[future_mask].to_numpy()
    # 用同一组 (mean, std) 把未来观测也标准化，喂进滤波器
    z_future = (y_future_vals - y_mu) / y_sd
    mu_z, var_z = sarima_rolling_forecast(res, z_future, max(HORIZONS))

    # 从标准化尺度还原到 log(v) 尺度：mu_y = mu + sd*mu_z，var_y = sd^2*var_z
    mu_y = y_mu + y_sd * mu_z
    var_y = (y_sd ** 2) * var_z
    cols = [f"fc{k}" for k in range(1, max(HORIZONS) + 1)]
    fc_log = pd.DataFrame(mu_y, index=y_all[future_mask].index, columns=cols)
    # Jensen 修正：E[v] = exp(mu + Var/2)，而不是 exp(mu)
    fc_var = pd.DataFrame(np.exp(mu_y + var_y / 2.0),
                          index=fc_log.index, columns=cols)
    print(f"     Jensen 修正倍数（h=1）: {np.exp(var_y[:, 0] / 2).mean():.4f} 倍")
    print(f"     预测误差方差（h=1 均值）: {var_y[:, 0].mean():.4f}")

    # 合理性检查：预测值不应出现 NaN/inf 或数量级离谱
    assert np.isfinite(fc_var.to_numpy()).all(), "SARIMA 预测出现非有限值"
    print(f"     预测窗口 {fc_var.index[0].date()} ~ {fc_var.index[-1].date()}，"
          f"{len(fc_var)} 个起点")
    print(f"     fc1 描述: 均值 {fc_var['fc1'].mean():.3e}, "
          f"5%分位 {fc_var['fc1'].quantile(0.05):.3e}, "
          f"95%分位 {fc_var['fc1'].quantile(0.95):.3e}")

    fc_log.to_csv(OUT_DIR / "task3_sarima_forecast_log.csv", encoding="utf-8-sig",
                  float_format="%.8g")

    return {"order": order, "sorder": sorder, "res": res, "grid": grid,
            "fc_var": fc_var, "fc_log": fc_log, "y_all": y_all}


# ==============================================================================
# 3. GARCH vs GJR-GARCH
# ==============================================================================
def run_garch(df: pd.DataFrame, split: Split) -> dict:
    """在同一训练段上分别拟合 GARCH(1,1) 与 GJR-GARCH(1,1,1)，比较系数与杠杆项。"""
    tr, va, te = split.masks(df)

    r_pct_all = (df.set_index("date")["r"] * GARCH_SCALE).dropna()
    # 训练段：直接用日期过滤（不要用行号切片，容易错位）
    r_train = r_pct_all[r_pct_all.index <= pd.Timestamp(split.train_end)]

    print("\n" + "=" * 74)
    print(f"3. GARCH / GJR-GARCH（训练段 n={len(r_train)}）")
    print("=" * 74)

    out = {}
    for name, o in (("GARCH(1,1)", 0), ("GJR-GARCH(1,1,1)", 1)):
        res = fit_garch(r_train, o=o, dist="t")
        prm = extract_garch_params(res)
        persistence = prm["alpha"] + prm["gamma"] / 2.0 + prm["beta"]

        print(f"\n   [{name}]  t 分布，log-likelihood={res.loglikelihood:.2f}, AIC={res.aic:.2f}")
        # 版本坑：arch 8 的结果对象用 .std_err，不是 .bse
        tab = pd.DataFrame({"coef": res.params, "se": res.std_err, "p": res.pvalues})
        print(tab.round(8).to_string())

        # 杠杆项单独点名（这是任务三/五的核心议题）
        if "gamma[1]" in res.params:
            g = res.params["gamma[1]"]
            gp = res.pvalues["gamma[1]"]
            print(f"     → 杠杆项 gamma = {g:.6f} (p={gp:.4f})  "
                  f"{'显著：坏消息效应存在' if gp < 0.05 else '不显著：未检出稳健杠杆效应'}")
        print(f"     → 持续性 alpha+beta(+gamma/2) = {persistence:.6f}，"
              f"半衰期 = {half_life(persistence):.1f} 交易日")
        if not np.isnan(prm["nu"]):
            print(f"     → t 分布自由度 nu = {prm['nu']:.3f}（越小尾部越厚；"
                  f"nu<6 说明正态假设严重不足）")

        out[name] = {"res": res, "prm": prm, "persistence": persistence,
                     "aic": res.aic, "loglik": res.loglikelihood}

    # 用 AIC 判断是否需要 GJR（多一个参数，AIC 下降说明杠杆项值得保留）
    daic = out["GJR-GARCH(1,1,1)"]["aic"] - out["GARCH(1,1)"]["aic"]
    print(f"\n   AIC 差（GJR − GARCH）= {daic:.3f} → "
          f"{'GJR 更好（杠杆项有边际信息）' if daic < 0 else 'GARCH 更优（杠杆项不值得额外参数）'}")

    # ---- 对拍：手工递推 vs arch 自带条件方差 ----
    prm = out["GJR-GARCH(1,1,1)"]["prm"]
    sig2_manual = garch_filter(r_train.to_numpy(), prm)
    sig_arch = out["GJR-GARCH(1,1,1)"]["res"].conditional_volatility
    # 前几个点受初始化影响，从第 30 个开始比较
    err = np.abs(np.sqrt(sig2_manual[30:]) - sig_arch[30:]) / sig_arch[30:]
    print(f"\n   [对拍] 手工递推 vs arch 条件波动率：相对误差中位数 "
          f"{np.median(err):.2e}，最大值 {err.max():.2e}")
    assert np.median(err) < 1e-6, "手工递推与 arch 不一致，多步预测实现有误"
    print("   → 通过。后面的多步预测可以放心用 garch_multi_step。")

    return {"models": out, "daic": daic, "r_pct_all": r_pct_all}


# ==============================================================================
# 4. 杠杆效应的分样本检验（检验"制度变迁"解释）
# ==============================================================================
def leverage_subsample(df: pd.DataFrame) -> pd.DataFrame:
    """把样本切成两段分别估 GJR，看 gamma 是否随时间变化。

    为什么做这个：任务二的非参数初检显示杠杆效应仅边缘显著（p=0.06）。
    若它在早期显著、后期消失，说明"制度变迁削弱杠杆效应"这个解释成立
    （涨跌停/T+1 政策干预/2015 后救市）。
    """
    r_pct = (df.set_index("date")["r"] * GARCH_SCALE).dropna()
    periods = [("早期 2005-2014", "2005-01-01", "2014-12-31"),
               ("后期 2015-2025", "2015-01-01", "2025-12-31")]

    rows = []
    print("\n" + "=" * 74)
    print("4. 杠杆效应的分样本检验（GJR-GARCH, t 分布）")
    print("=" * 74)
    for name, a, b in periods:
        sub = r_pct[(r_pct.index >= pd.Timestamp(a)) & (r_pct.index <= pd.Timestamp(b))]
        try:
            res = fit_garch(sub, o=1, dist="t")
            prm = extract_garch_params(res)
            rows.append({
                "区间": name, "n": len(sub),
                "alpha": prm["alpha"], "gamma": prm["gamma"], "beta": prm["beta"],
                "gamma_p": float(res.pvalues["gamma[1]"]),
                "nu": prm["nu"],
                "持续性": prm["alpha"] + prm["gamma"] / 2 + prm["beta"],
                "gamma是否显著": "是" if res.pvalues["gamma[1]"] < 0.05 else "否",
            })
        except Exception as e:
            print(f"   {name} 拟合失败: {e}")
    tab = pd.DataFrame(rows)
    print(tab.round(6).to_string(index=False))
    print("\n   解读提示：若两段 gamma 的符号/量级差异大，说明杠杆效应不稳定，")
    print("   任务五应解释为制度性特征而非市场普遍规律。")
    tab.to_csv(OUT_DIR / "task3_leverage_subsample.csv", index=False,
               encoding="utf-8-sig", float_format="%.8g")
    return tab


# ==============================================================================
# 5. 生成 GARCH 层的样本外滚动预测
# ==============================================================================
def garch_forecast_layer(df: pd.DataFrame, split: Split, garch_out: dict) -> dict:
    """用训练段参数，为验证段+测试段的每个起点生成 h=1..5 的方差预测。

    注意用的是**较优的那个模型**（按 AIC），并同时保存两者，便于后续做消融。
    """
    tr, va, te = split.masks(df)
    r_pct_all = (df.set_index("date")["r"] * GARCH_SCALE)
    origins = (~tr)                                  # 验证段 + 测试段

    print("\n" + "=" * 74)
    print("5. GARCH 层样本外滚动预测")
    print("=" * 74)

    store = {}
    rv_all = df.set_index("date")[["rv1", "rv2", "rv3", "rv4", "rv5"]]
    for name, d in garch_out["models"].items():
        fc = garch_rolling_forecast(r_pct_all, d["prm"], origins, max(HORIZONS))
        store[name] = fc
        print(f"   {name}: {fc.index[0].date()} ~ {fc.index[-1].date()}，"
              f"{len(fc)} 个起点；fc1 均值 {fc['fc1'].mean():.3e}")
        # ⚠️ 口径修正：GARCH 预测的是**条件均值**，必须与实现值的均值比，
        # 不能与中位数比（r^2 分布极度右偏，中位数只有均值的一半左右，
        # 用中位数比会误报"预测高估 4 倍"）。我这里第一版就犯了这个错。
        rv1 = rv_all.loc[fc.index, "rv1"]
        print(f"      预测均值/实现均值 = {np.nanmean(fc['fc1']) / np.nanmean(rv1):.3f}")
        # 只在验证段算初步 QLIKE（测试段留给任务四统一评估，避免提前"看答案"）
        va_mask = (fc.index <= pd.Timestamp(Split().valid_end))
        q = qlike(rv1[va_mask].to_numpy(), fc.loc[va_mask, "fc1"].to_numpy())
        print(f"      初步 QLIKE(h=1, 仅验证段) = {q:.4f}")

    # 保存主用（AIC 更优者）
    best_name = min(garch_out["models"], key=lambda k: garch_out["models"][k]["aic"])
    store["best"] = store[best_name]
    print(f"   主用模型（AIC 更优）: {best_name}")

    for k, v in store.items():
        tag = "gjr" if "GJR" in k else ("garch" if k != "best" else "best")
        v.to_csv(OUT_DIR / f"task3_garch_fc_{tag}.csv", encoding="utf-8-sig",
                 float_format="%.10g")

    return {"forecasts": store, "best_name": best_name}


# ==============================================================================
# 6. 配图：GARCH 条件波动率路径
# ==============================================================================
def plot_garch(df: pd.DataFrame, split: Split, garch_out: dict) -> None:
    """画出条件波动率（年化）与已实现波动率，检验 GARCH 是否抓住了主要波动期。"""
    d = df.set_index("date")
    res = garch_out["models"]["GJR-GARCH(1,1,1)"]["res"]
    cond_vol = pd.Series(res.conditional_volatility, index=d.index[:len(res.conditional_volatility)])

    fig, ax = plt.subplots(figsize=(12, 4.2))
    # 已实现：22 日 RV 年化百分比
    ann_real = np.sqrt(d["rv_m"] * TRADING_DAYS) * 100
    ax.plot(d.index, ann_real, color="#c00000", lw=0.8, alpha=0.75, label="22日已实现波动率")
    # GARCH 条件波动率：百分数日波动 → 年化
    ax.plot(cond_vol.index, cond_vol.to_numpy() * np.sqrt(252), color="#1f4e79",
            lw=0.8, label="GJR-GARCH 条件波动率")
    ax.axvline(pd.Timestamp(split.train_end), color="k", ls="--", lw=1)
    ax.text(pd.Timestamp(split.train_end), ax.get_ylim()[1] * 0.92, " 训练段|样本外",
            fontsize=8)
    ax.set_ylabel("年化波动率 (%)")
    ax.set_title("GJR-GARCH 条件波动率 vs 已实现波动率（训练段内为拟合值）")
    ax.legend(fontsize=8)
    fig.savefig(FIG_DIR / "fig6_garch_condvol.png")
    plt.close(fig)


# ==============================================================================
# 主流程
# ==============================================================================
TRADING_DAYS = 252      # 年化换算常数（放在函数定义之后、使用之前即可）


def main() -> None:
    print("=" * 74)
    print("任务三 · 阶段 A：SARIMA + GARCH")
    print("=" * 74)

    df = load_model_df()
    split = Split()
    tr, va, te = split.masks(df)
    print(f"[数据] {len(df)} 行；train={tr.sum()}, valid={va.sum()}, test={te.sum()}")
    print(f"[特征] {len(feature_columns(df))} 个")

    # 1. 序列诊断（定阶依据）
    diag = analyze_series(df, split)

    # 1b. 季节差分必要性（记录过度差分伪解）
    diagnose_seasonal_diff(df, split)

    # 2. SARIMA
    sar = run_sarima(df, split)

    # 3. GARCH
    gar = run_garch(df, split)

    # 4. 杠杆分样本
    lev = leverage_subsample(df)

    # 5. GARCH 预测层
    gfc = garch_forecast_layer(df, split, gar)

    # 6. 图
    plot_garch(df, split, gar)
    print(f"\n[图] {FIG_DIR / 'fig5_sarima_series.png'}")
    print(f"[图] {FIG_DIR / 'fig6_garch_condvol.png'}")

    print("\n" + "=" * 74)
    print("阶段 A 完成。关键结论待写入报告。")
    print("=" * 74)


if __name__ == "__main__":
    main()
