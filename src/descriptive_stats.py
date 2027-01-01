# -*- coding: utf-8 -*-
"""
================================================================================
任务二 · 数据工程（3/3）：描述性统计、平稳性/自相关/正态性检验与配图
================================================================================
输入  data/features.csv
输出  output/task2_descriptive_stats.csv   主描述统计表（含 JB / ADF / Ljung-Box）
      output/task2_weekday.csv             周内日效应检验
      output/task2_leverage.csv            杠杆效应初步检验
      figures/fig1_timeseries.png          价格与已实现波动率时间序列
      figures/fig2_acf_pacf.png           收益率与收益平方的 ACF/PACF
      figures/fig3_weekday.png             周内日效应
      figures/fig4_corr_heatmap.png        关键变量相关性

为什么描述统计要做这三类检验（而不是只报均值方差）：
  · JB 正态性 → 决定 GARCH 扰动项用正态还是 t 分布（波动率模型对尾部极度敏感）
  · ADF 平稳性 → 决定 d 取几（d=1 会过度差分，反而制造虚假负相关）
  · Ljung-Box  → 决定"还有多少自相关没被解释"，是 SARIMA 定阶与模型诊断的依据
================================================================================
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")                     # 无界面后端：只存文件，不弹窗（服务器/脚本必须）
import matplotlib.pyplot as plt           # noqa: E402
from scipy import stats                   # noqa: E402
from statsmodels.stats.diagnostic import acorr_ljungbox  # noqa: E402
from statsmodels.tsa.stattools import acf, adfuller, pacf  # noqa: E402

SEED = 42
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "features.csv"
OUT_DIR = ROOT / "output"
FIG_DIR = ROOT / "figures"
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------------------------
# 中文字体设置（否则图上中文全是方框）
# 为什么这样设：Windows 上 SimHei / Microsoft YaHei 必装；把它们放在
# font.sans-serif 列表最前面，matplotlib 会按顺序回退。axes.unicode_minus=False
# 解决负号显示为方块的问题。
# ------------------------------------------------------------------------------
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DengXian"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"


# ==============================================================================
# 1. 描述统计主表
# ==============================================================================
def describe_variables(df: pd.DataFrame) -> pd.DataFrame:
    """对每个变量计算：样本量/均值/标准差/偏度/峰度/JB/ADF/Ljung-Box(10)。

    参数约定：
      · JB 检验原假设 = 数据服从正态分布（小样本时检验力不足，n=5100 足够）
      · ADF 原假设 = 存在单位根（非平稳）；p<0.05 才能说"平稳"
      · Ljung-Box 原假设 = 前 10 阶自相关全为 0；p<0.05 说明仍有显著自相关
    注意：JB / LB 在样本量 5000 时几乎必然拒绝原假设（检验力过剩），
      所以解读重点不是 p 值本身，而是**统计量的量级**（差 100 倍还是 1e10 倍）。
    """
    # 变量清单：分三类，便于在报告里分组解读
    spec = [
        # (列名, 类别, 中文说明)
        ("r",            "收益",  "日对数收益率"),
        ("r2",           "收益",  "日收益平方"),
        ("abs_r",        "收益",  "绝对收益"),
        ("rv1",          "目标",  "未来1日已实现方差"),
        ("rv5",          "目标",  "未来5日已实现方差"),
        ("park1",        "目标",  "未来1日Parkinson方差"),
        ("park5",        "目标",  "未来5日Parkinson方差"),
        ("rv_d",         "特征",  "当日收益平方(HAR日)"),
        ("rv_w",         "特征",  "5日均收益平方(HAR周)"),
        ("rv_m",         "特征",  "22日均收益平方(HAR月)"),
        ("log_rv_d",     "特征",  "log当日方差"),
        ("vol_ratio",    "特征",  "当日/月度波动倍数"),
        ("vol_chg",      "特征",  "成交量变化率"),
        ("log_amount",   "特征",  "log成交额"),
        ("turnover",     "特征",  "换手率(%)"),
        ("turnover_ratio","特征", "换手率/22日均值"),
        ("amihud",       "特征",  "Amihud非流动性"),
        ("hl_range",     "特征",  "日内振幅"),
        ("gap",          "特征",  "隔夜跳空"),
        ("adr",          "特征",  "涨跌家数比"),
        ("up_ratio",     "特征",  "上涨家数占比"),
        ("ma_gap20",     "特征",  "距20日均线偏离"),
        ("mom5",         "特征",  "5日动量"),
        ("mom20",        "特征",  "20日动量"),
    ]

    rows = []
    for col, cat, cn in spec:
        s = df[col].replace([np.inf, -np.inf], np.nan).dropna()  # 去掉 inf 和 NaN
        if len(s) < 30:
            continue

        # --- 偏度/峰度：scipy 默认 bias=True（总体口径），这里用无偏修正更严谨
        skew = stats.skew(s, bias=False)
        # fisher=True 表示"超额峰度"，正态分布下应为 0（不是 3）
        kurt = stats.kurtosis(s, fisher=True, bias=False)

        # --- Jarque-Bera 正态性检验（基于偏度与峰度构造）
        jb_stat, jb_p = stats.jarque_bera(s)

        # --- ADF 单位根检验，滞后阶由 AIC 自动选
        # 版本坑：statsmodels 0.15 起 adfuller 的返回类型将改为 ADFullerResult 对象，
        # 现在直接切片 [:2] 会刷 FutureWarning。用 result_object=True 走新接口，
        # 并对老版本做 TypeError 回退，保证 0.14/0.15 都能跑。
        try:
            adf_res = adfuller(s, autolag="AIC", result_object=True)
            adf_stat, adf_p = adf_res.statistic, adf_res.pvalue
        except TypeError:                       # 老版本不支持 result_object 参数
            adf_stat, adf_p = adfuller(s, autolag="AIC")[:2]
        except Exception:
            adf_stat, adf_p = np.nan, np.nan

        # --- Ljung-Box 自相关检验，滞后 10 阶（约两周）
        try:
            lb = acorr_ljungbox(s, lags=[10], return_df=True)
            lb_stat = float(lb["lb_stat"].iloc[0])
            lb_p = float(lb["lb_pvalue"].iloc[0])
        except Exception:
            lb_stat, lb_p = np.nan, np.nan

        rows.append({
            "变量": col, "类别": cat, "说明": cn, "N": len(s),
            "均值": s.mean(), "标准差": s.std(),
            "偏度": skew, "超额峰度": kurt,
            "JB统计量": jb_stat, "JB_p": jb_p,
            "ADF统计量": adf_stat, "ADF_p": adf_p,
            "LB10统计量": lb_stat, "LB10_p": lb_p,
            # 把结论直接写成可读标记，避免报告里反复查表
            "平稳(5%)": "是" if (not np.isnan(adf_p) and adf_p < 0.05) else "否",
            "正态(5%)": "是" if jb_p > 0.05 else "否",
            "显著自相关(5%)": "是" if lb_p < 0.05 else "否",
        })
    return pd.DataFrame(rows)


# ==============================================================================
# 2. 周内日效应检验
# ==============================================================================
def weekday_effect(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """检验"星期几"对收益率与波动率的影响是否显著。

    用两个检验：
      · 单因素方差分析(ANOVA) 对 log 波动率：比较 5 组的均值是否相等
      · Kruskal-Wallis 非参数检验：不假设正态，对极端值稳健
    为什么要对数化：日波动率与 r^2 极度右偏（超额峰度可能上百），
      直接做 ANOVA 会违反正态性假设，取 log 后近似对称。
    """
    d = df.dropna(subset=["r", "rv_d"]).copy()
    d["log_rv"] = np.log(d["rv_d"] + 1e-12)     # 当日波动率的对数
    name_map = {0: "周一", 1: "周二", 2: "周三", 3: "周四", 4: "周五"}
    d["星期"] = d["dow"].map(name_map)

    # 分组汇总：均值收益、收益标准差、平均波动率
    g = d.groupby("星期").agg(
        样本数=("r", "size"),
        平均收益=("r", "mean"),
        收益标准差=("r", "std"),
        平均log波动=("log_rv", "mean"),
        平均日波动=("abs_r", "mean"),
    ).reindex(list(name_map.values()))

    # ANOVA / Kruskal 检验"5 组的 log 波动率均值是否相同"
    groups = [d.loc[d["星期"] == w, "log_rv"].to_numpy() for w in name_map.values()]
    f_stat, f_p = stats.f_oneway(*groups)
    k_stat, k_p = stats.kruskal(*groups)

    # 同样对"收益均值"做一次（检验周末效应是否体现在收益上）
    r_groups = [d.loc[d["星期"] == w, "r"].to_numpy() for w in name_map.values()]
    rf_stat, rf_p = stats.f_oneway(*r_groups)

    info = {
        "波动率ANOVA_F": f_stat, "波动率ANOVA_p": f_p,
        "波动率Kruskal_H": k_stat, "波动率Kruskal_p": k_p,
        "收益ANOVA_F": rf_stat, "收益ANOVA_p": rf_p,
    }
    return g, info


# ==============================================================================
# 3. 杠杆效应初步检验
# ==============================================================================
def leverage_preliminary(df: pd.DataFrame) -> pd.DataFrame:
    """不用 GARCH，先用最朴素的方式检验"坏消息是否带来更高波动"。

    设计：把 t 日收益按符号分成"跌"和"涨"两组，
      比较**次日**已实现方差 rv1 = r_{t+1}^2 的均值。
    为什么用 rv1 而不是 r_t^2：杠杆效应的定义是"今天的坏消息 → 明天波动更大"，
      即因果方向是从 t 到 t+1，用 rv1 才是正确的时间对齐。
      （如果用同一日的 r_t^2 与 r_t 比，那是"波动-收益同期相关"，是另一回事。）

    检验方法：对 log(rv1) 做 Welch t 检验（不假设方差相等）。
    """
    d = df.dropna(subset=["r", "rv1"]).copy()
    d = d[d["rv1"] > 0]                          # log 需要正值
    d["log_rv1"] = np.log(d["rv1"])
    down = d.loc[d["r"] < 0, "log_rv1"]          # 前一日下跌
    up = d.loc[d["r"] > 0, "log_rv1"]            # 前一日上涨

    t_stat, t_p = stats.ttest_ind(down, up, equal_var=False)

    rows = [
        {"分组": "前一日下跌(r_t<0)", "样本数": len(down),
         "log(rv1)均值": down.mean(), "rv1几何均值": np.exp(down.mean()),
         "rv1算术均值": np.exp(down).mean()},
        {"分组": "前一日上涨(r_t>0)", "样本数": len(up),
         "log(rv1)均值": up.mean(), "rv1几何均值": np.exp(up.mean()),
         "rv1算术均值": np.exp(up).mean()},
    ]
    res = pd.DataFrame(rows)
    # 杠杆幅度：下跌组次日波动比上涨组高多少（比值口径）
    ratio = np.exp(down.mean() - up.mean())
    print(f"[杠杆初检] 下跌后次日波动 / 上涨后次日波动 = {ratio:.4f} 倍")
    print(f"[杠杆初检] Welch t = {t_stat:.3f}, p = {t_p:.3e}"
          f" → {'存在显著杠杆效应' if t_p < 0.05 else '未检出显著杠杆效应'}")
    res.attrs["t_stat"] = t_stat
    res.attrs["t_p"] = t_p
    res.attrs["ratio"] = ratio
    return res


# ==============================================================================
# 4. 配图
# ==============================================================================
def plot_timeseries(df: pd.DataFrame) -> None:
    """图1：沪深300 收盘价（对数轴）+ 22 日已实现波动率（年化）。

    为什么用双轴 + 对数价格：
      指数从 1000 点涨到 5000 点，线性轴会掩盖早期波动；
      对数轴让"百分比变化"在视觉上等距，波动率的起伏才看得清。
    为什么用 22 日已实现波动率：单日 |r| 噪声太大，22 日窗口近似月度波动，
      是实务中最常用的"已实现波动率"口径。
    """
    from matplotlib import ticker as mticker
    from matplotlib.patches import Patch

    d = df.dropna(subset=["rv_m"]).copy()
    ann_vol = np.sqrt(d["rv_m"] * 252) * 100     # 年化百分比

    fig, ax1 = plt.subplots(figsize=(12.5, 5.0))
    line, = ax1.plot(d["date"], d["close"], color="#1f4e79", lw=0.9,
                     label="沪深300 收盘价（左轴，对数）")
    ax1.set_yscale("log")                        # 对数价格轴
    # 对数轴的坑：主刻度只在 10 的整数次幂处，中间刻度藏在 minor tick 里。
    # 若只改主刻度格式、清空 minor 标签，就只剩 1000 一个标签（我第一版踩过）。
    # 正确做法：在 log 轴上显式指定一组人类可读的刻度位置，并关闭 minor 刻度。
    ax1.set_yticks([1000, 1500, 2000, 3000, 4000, 5000, 6000])
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax1.yaxis.set_minor_locator(mticker.NullLocator())
    ax1.minorticks_off()
    ax1.set_ylabel("收盘价（对数轴）", color="#1f4e79", labelpad=8)
    ax1.tick_params(axis="y", labelcolor="#1f4e79")

    ax2 = ax1.twinx()
    ax2.fill_between(d["date"], ann_vol, color="#c00000", alpha=0.28,
                     label="22日已实现波动率（右轴，年化%）")
    ax2.set_ylabel("22日已实现波动率（年化 %）", color="#c00000", labelpad=8)
    ax2.tick_params(axis="y", labelcolor="#c00000")

    # 标注三次危机，便于任务四"危机期分段评估"讲同一件事。
    # 用 axes 坐标定位文字高度，不受对数轴量级影响；放底部避免与图例/标题打架。
    for start, end, label in [("2008-01-01", "2008-12-31", "2008金融危机"),
                              ("2015-06-01", "2015-09-30", "2015股灾"),
                              ("2020-01-20", "2020-04-30", "2020疫情")]:
        ax1.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="gray", alpha=0.20)
        ax1.text(pd.Timestamp(start), 0.015, label, transform=ax1.get_xaxis_transform(),
                 fontsize=7, rotation=90, va="bottom", ha="left", color="#404040")

    ax1.set_title("沪深300：价格与已实现波动率（2005–2025）", pad=10)
    # 图例放在坐标区内部左上角：该区域是 2005-2007 年，价格线在低位、波动率带在中部，
    # 左上角恰好留白，不会遮挡数据。
    ax1.legend(handles=[line, Patch(facecolor="#c00000", alpha=0.35)],
               loc="upper left", fontsize=9, framealpha=0.9)
    fig.savefig(FIG_DIR / "fig1_timeseries.png")
    plt.close(fig)


def plot_acf_pacf(df: pd.DataFrame, nlags: int = 30) -> None:
    """图2：收益率 r 与收益平方 r^2 的 ACF/PACF 四联图。

    这是判断"信息在均值还是二阶矩里"的直观依据，也是任务三 SARIMA 定阶的输入。
      · r 的 ACF 若全部接近 0 → 均值无可预测结构（d=0，p,q 接近 0）
      · r^2 的 ACF 若缓慢衰减 → 强波动聚集/长记忆（GARCH 与 HAR 存在的理由）
    阴影带是 95% 置信区间（±1.96/sqrt(n)）。
    """
    r = df["r"].dropna().to_numpy()
    r2 = df["r2"].dropna().to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))

    for row, (series, title) in enumerate([(r, "收益率 $r_t$"),
                                           (r2, "收益平方 $r_t^2$")]):
        a = acf(series, nlags=nlags, fft=True)
        p = pacf(series, nlags=nlags, method="ywm")

        ax = axes[row, 0]
        ax.stem(range(nlags + 1), a, basefmt=" ", markerfmt="o", linefmt="C0-")
        ax.axhline(0, color="k", lw=0.6)
        conf = 1.96 / np.sqrt(len(series))
        ax.axhspan(-conf, conf, color="gray", alpha=0.18)
        ax.set_title(f"{title} 的 ACF")
        ax.set_xlabel("滞后阶数")

        ax = axes[row, 1]
        ax.stem(range(nlags + 1), p, basefmt=" ", markerfmt="o", linefmt="C3-")
        ax.axhline(0, color="k", lw=0.6)
        ax.axhspan(-conf, conf, color="gray", alpha=0.18)
        ax.set_title(f"{title} 的 PACF")
        ax.set_xlabel("滞后阶数")

    fig.suptitle("自相关结构：均值维度 vs 二阶矩维度（灰色带为 95% 置信区间）", y=1.00)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_acf_pacf.png")
    plt.close(fig)


def plot_weekday(weekday_tab: pd.DataFrame) -> None:
    """图3：周内日效应（收益标准差 vs 平均日波动）。

    用双柱对比"收益的离散度"和"平均绝对收益"，两者都反映波动大小，
    相互印证，避免单一指标误导。
    """
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(weekday_tab))
    w = 0.38
    ax.bar(x - w / 2, weekday_tab["收益标准差"] * 100, w,
           label="收益标准差(%)", color="#2e75b6")
    ax.bar(x + w / 2, weekday_tab["平均日波动"] * 100, w,
           label="平均绝对收益(%)", color="#ed7d31")

    ax.set_xticks(x)
    # 样本量直接写进刻度标签（原来贴在柱底，灰色小字几乎看不见）
    ax.set_xticklabels([f"{w_}\n(n={n})" for w_, n in
                        zip(weekday_tab.index, weekday_tab["样本数"])], fontsize=9)
    ax.set_ylabel("百分比 (%)")
    ax.set_title("周内日效应：周一波动明显更高")
    ax.legend(fontsize=8)

    fig.savefig(FIG_DIR / "fig3_weekday.png")
    plt.close(fig)


def plot_corr_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """图4：关键特征 + 目标的相关性热图。返回相关矩阵供落盘与共线性筛查。

    看两点：
      (1) 哪些特征与目标 rv1 相关最高 → 候选主力特征
      (2) 特征之间是否高度共线 → LSTM/XGBoost 虽能容忍共线，但 SHAP 解释会被稀释
    """
    cols = ["rv1", "rv_d", "rv_w", "rv_m", "log_park_w", "vol_ratio", "vol_chg",
            "log_amount", "turnover", "turnover_ratio", "amihud", "hl_range",
            "gap", "adr", "up_ratio", "ma_gap20", "mom5", "mom20"]
    c = df[cols].corr(method="spearman")     # Spearman：对非线性单调关系更稳健

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=8)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols, fontsize=8)
    ax.set_title("关键变量 Spearman 相关矩阵")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    # 在格子里写数值（只写上三角，避免视觉过密）
    for i in range(len(cols)):
        for j in range(i, len(cols)):
            v = c.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.6 else "black")

    fig.savefig(FIG_DIR / "fig4_corr_heatmap.png")
    plt.close(fig)
    return c


def report_collinearity(c: pd.DataFrame, threshold: float = 0.90) -> None:
    """筛查高度共线的特征对。

    为什么要查：两个 |corr|>0.9 的特征同时进模型，不会让预测变差
    （树模型能处理），但会让特征重要性被"摊薄"——SHAP 上两个变量各占一半，
    解释时容易误判"这个特征不重要"。对要写"组件贡献"的课题，这是实质问题。
    """
    pairs = []
    cols = list(c.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = c.iloc[i, j]
            if abs(v) >= threshold:
                pairs.append({"特征A": cols[i], "特征B": cols[j], "Spearman": v})
    res = pd.DataFrame(pairs)
    if len(res):
        print(f"[共线性] |corr|>={threshold} 的特征对 {len(res)} 组：")
        print(res.round(4).to_string(index=False))
    else:
        print(f"[共线性] 没有 |corr|>={threshold} 的特征对")
    return res


# ==============================================================================
# 5. 主流程
# ==============================================================================
def main() -> None:
    print("=" * 74)
    print("任务二 · 描述性统计与检验")
    print("=" * 74)

    df = pd.read_csv(DATA, parse_dates=["date"], encoding="utf-8-sig")
    print(f"[读取] {len(df)} 行 × {len(df.columns)} 列\n")

    # ---- 描述统计 ----
    tab = describe_variables(df)
    show = ["变量", "类别", "N", "均值", "标准差", "偏度", "超额峰度",
            "JB统计量", "ADF_p", "LB10_p", "平稳(5%)", "正态(5%)", "显著自相关(5%)"]
    print("[描述统计]")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(tab[show].to_string(index=False,
                                  float_format=lambda x: f"{x:.4g}"))

    # ---- 周内日效应 ----
    print("\n[周内日效应]")
    wk_tab, wk_info = weekday_effect(df)
    print(wk_tab.round(5).to_string())
    print(f"  波动率 ANOVA: F={wk_info['波动率ANOVA_F']:.3f}, p={wk_info['波动率ANOVA_p']:.3e}")
    print(f"  波动率 Kruskal-Wallis: H={wk_info['波动率Kruskal_H']:.3f}, p={wk_info['波动率Kruskal_p']:.3e}")
    print(f"  收益均值 ANOVA: F={wk_info['收益ANOVA_F']:.3f}, p={wk_info['收益ANOVA_p']:.3f}")

    # ---- 杠杆效应 ----
    print("\n[杠杆效应初步检验]")
    lev = leverage_preliminary(df)

    # ---- 配图 ----
    print("\n[绘图]")
    plot_timeseries(df)
    plot_acf_pacf(df)
    plot_weekday(wk_tab)
    corr_mat = plot_corr_heatmap(df)
    collinear = report_collinearity(corr_mat)
    for f in sorted(FIG_DIR.glob("fig*.png")):
        print(f"  {f.name}  ({f.stat().st_size/1024:.0f} KB)")

    # ---- 落盘 ----
    tab.to_csv(OUT_DIR / "task2_descriptive_stats.csv",
               index=False, encoding="utf-8-sig", float_format="%.8g")
    wk_tab.to_csv(OUT_DIR / "task2_weekday.csv", encoding="utf-8-sig", float_format="%.8g")
    pd.DataFrame([wk_info]).to_csv(OUT_DIR / "task2_weekday_tests.csv",
                                   index=False, encoding="utf-8-sig")
    lev.to_csv(OUT_DIR / "task2_leverage.csv", index=False, encoding="utf-8-sig")
    corr_mat.to_csv(OUT_DIR / "task2_corr_spearman.csv", encoding="utf-8-sig",
                    float_format="%.6g")
    if len(collinear):
        collinear.to_csv(OUT_DIR / "task2_collinearity.csv", index=False,
                         encoding="utf-8-sig", float_format="%.6g")
    print(f"\n[输出] 表格 → {OUT_DIR}")

    # ---- 自动摘要：把关键结论打印出来，方便直接写进报告 ----
    print("\n" + "=" * 74)
    print("自动摘要（可直接引用）")
    print("=" * 74)
    r_row = tab[tab["变量"] == "r"].iloc[0]
    rv_row = tab[tab["变量"] == "rv1"].iloc[0]
    print(f"· 日收益：均值 {r_row['均值']:.2e}，标准差 {r_row['标准差']*100:.4f}%，"
          f"超额峰度 {r_row['超额峰度']:.2f}（正态为0）→ 尖峰厚尾")
    print(f"· 收益率的 ADF p={r_row['ADF_p']:.4f} → "
          f"{'平稳，d=0' if r_row['ADF_p']<0.05 else '非平稳'}")
    print(f"· 收益率 LB(10) p={r_row['LB10_p']:.4f}；"
          f"收益平方 LB(10) p={tab[tab['变量']=='r2'].iloc[0]['LB10_p']:.3e}")
    print(f"· 目标 rv1：均值 {rv_row['均值']:.6f}，超额峰度 {rv_row['超额峰度']:.1f}，"
          f"JB={rv_row['JB统计量']:.3e} → 极度右偏厚尾，必须取对数或使用稳健损失")


if __name__ == "__main__":
    main()
