# -*- coding: utf-8 -*-
"""
================================================================================
任务二 · 数据工程（1/3）：特征与预测目标构建
================================================================================
输入  data/raw/index_daily.csv   沪深300(000300) 日线，2005-01-04 ~ 2025-12-31，5101 行
      data/raw/market_breadth.csv 全市场涨跌家数，同区间 5101 行
      （若设置环境变量 INDEX_DB 指向本地 index_daily.db，则优先从 SQLite 读取；
        两种输入来源产出的特征表完全一致）
输出  data/features.csv            特征 + 目标宽表（一行 = 一个交易日 t）
      data/feature_dictionary.csv  特征字典（含"时间对齐 + 是否含未来信息"标注）

--------------------------------------------------------------------------------
三条设计原则（为什么这样写）
--------------------------------------------------------------------------------
P1  信息边界。一切以"t 日收盘后可知"为界：
    · 特征(features) 只允许使用 <= t 的信息  → 代码中特征列**不允许**出现 shift(-k)
    · 目标(targets)  只允许使用 >= t+1 的信息 → 代码中目标列必须 shift(-h)
    两者严格不重叠。这是本项目唯一不能违反的约束。

P2  目标口径。目标用"已实现方差"(realized variance)，即收益平方和：
        RV_{h,t} = sum_{i=1..h} r_{t+i}^2
    不用"未来 h 日收益的滚动标准差"，原因有三：
    (a) h=1 时单个观测的标准差在数学上无定义，会退化成 |r| 或 NaN；
    (b) std() 会减掉未来窗口内的均值，使目标与国际文献口径不可比；
    (c) 方差口径下的 QLIKE 才是 Patton(2011) 定义的稳健损失。
    开方后即为波动率，二者只差一个单调变换，报告时开方即可。

P3  不做全样本标准化。任何"用整个样本的均值/标准差做缩放"的操作
    都会把未来信息渗进历史特征（典型前视偏差）。本脚本只产出**原始尺度**
    特征，标准化一律推迟到建模阶段，且只用训练段 fit（任务三实现）。
================================================================================
"""
from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ==============================================================================
# 0. 全局配置
# ==============================================================================
SEED = 42                       # 全局随机种子；本脚本无随机过程，仅为统一口径
INDEX_CODE = "000300"           # 研究标的：沪深300
HORIZONS = (1, 2, 3, 4, 5)      # 预测步长 h = 1..5 个交易日
TRADING_DAYS_PER_YEAR = 252     # 年化换算用；中国 A 股约 242-244 天，252 为国际惯例
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"  # 仓库内置的轻量原始数据（CSV）
DB_PATH = Path(os.environ.get("INDEX_DB", RAW_DIR / "index_daily.db"))
DATA_DIR = ROOT / "data"        # 特征宽表落盘目录
DATA_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(SEED)            # numpy 侧固定种子（防御性写法，本脚本未用到随机数）


# ==============================================================================
# 1. 读库
# ==============================================================================
def load_raw(db_path: Path, index_code: str) -> pd.DataFrame:
    """读取指数日线与市场宽度，按日期内连接，返回按日期升序的 DataFrame。

    数据来源二选一（优先级从高到低）：
      1) 环境变量 INDEX_DB 或 data/raw/index_daily.db 指向的 SQLite 数据库；
      2) 仓库内置的 data/raw/index_daily.csv 与 data/raw/market_breadth.csv。
    对读者而言，默认直接读取 CSV 即可跑通全流程，不需要 2.2 GB 的原始数据库。

    为什么用内连接(inner join)而不是左连接：
      两表区间都是 5101 行、2005-01-04 ~ 2025-12-31。若某日只有指数没有宽度数据，
      该日特征会出现系统性缺失。用 inner join 可以让"对齐失败"立刻暴露为行数减少，
      而不是悄悄产生 NaN。后面会有 assert 检查行数。
    """
    db_path = Path(db_path)
    if db_path.exists():
        # 用 with 语句确保连接一定被关闭，避免 Windows 下文件句柄泄漏
        with sqlite3.connect(db_path) as con:
            # 指数日线：只取需要的列，显式 order by date 保证时序
            idx = pd.read_sql(
                f"""SELECT date, open, high, low, close, volume, amount,
                           turnover_pct, pct_chg
                    FROM index_daily
                    WHERE index_code = '{index_code}'
                    ORDER BY date""",
                con,
            )
            # 市场宽度：全市场涨跌家数
            brd = pd.read_sql(
                """SELECT date, up_count, down_count, flat_count, total_traded
                   FROM market_breadth
                   ORDER BY date""",
                con,
            )
    else:
        # CSV 兜底：与 SQLite 查询的列完全一致
        idx = pd.read_csv(
            RAW_DIR / "index_daily.csv",
            dtype={"index_code": str},
            encoding="utf-8-sig",
        )
        idx = idx[idx["index_code"] == index_code][
            ["date", "open", "high", "low", "close", "volume", "amount",
             "turnover_pct", "pct_chg"]
        ].copy()
        brd = pd.read_csv(
            RAW_DIR / "market_breadth.csv",
            encoding="utf-8-sig",
        )

    # 日期列统一转成 datetime64，后续 .dt 访问器与 shift/rolling 都依赖它
    idx["date"] = pd.to_datetime(idx["date"])
    brd["date"] = pd.to_datetime(brd["date"])

    # 内连接：只保留两表都有的交易日
    df = idx.merge(brd, on="date", how="inner", validate="one_to_one")
    # validate="one_to_one" 会在任一侧出现重复日期时直接报错，
    # 这是比事后 check 更强的约束：重复日期会让 shift/rolling 全盘错位。

    df = df.sort_values("date").reset_index(drop=True)  # 按时间升序并重建整数索引
    return df


# ==============================================================================
# 2. 基础收益序列
# ==============================================================================
def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """构造对数收益率与若干派生列。

    r_t = ln(close_t / close_{t-1})
    为什么用对数收益率而不是 pct_chg：
      (a) 对数收益率可加：h 日累计收益 = 各日对数收益之和，这正是
          "未来 h 日已实现方差 = h 个平方项之和"的定义基础；
      (b) pct_chg 是百分数口径（-1.87 表示 -1.87%），单位不统一易错；
      (c) 对数收益率对复权/分红处理更稳健。
    """
    df = df.copy()

    # 核心收益序列；shift(1) 取前一日收盘 → 第 0 行为 NaN
    df["r"] = np.log(df["close"] / df["close"].shift(1))

    # 收益平方：已实现方差的基本构件，后面所有波动率特征/目标都由它派生
    df["r2"] = df["r"] ** 2

    # 绝对收益：波动率的一个更稳健的尺度（对极端值不如平方敏感）
    df["abs_r"] = df["r"].abs()

    # ---- 数据一致性交叉验证 ----
    # 关键提醒：库里的 pct_chg 是【简单收益】口径，即 (C_t/C_{t-1}-1)*100，
    # 而我们用的是【对数收益】r_t = ln(C_t/C_{t-1})。两者在日频小幅波动时几乎相同，
    # 但在大幅波动日会系统性分离：r - pct_chg/100 ≈ -(pct_chg/100)^2 / 2。
    # 例：2007-02-27 跌 9.24%，简单收益 -9.2396%，对数收益 -9.6952%，差 0.456pp。
    # 因此校验必须用【简单收益】去比 pct_chg，否则会误判为数据错误
    # （我第一版就犯了这个错，记录在此以免重犯）。
    simple_pct = (df["close"] / df["close"].shift(1) - 1.0) * 100
    diff = (simple_pct - df["pct_chg"]).abs()
    print(f"[校验] 简单收益*100 与 pct_chg 的最大绝对偏差: {diff.max():.6f} (百分点)")
    assert diff.max() < 0.05, "pct_chg 与收盘价不自洽：检查是否复权或存在数据断点"
    # 顺便量化一下对数收益与简单收益的实际差异，供报告说明口径选择
    log_gap = (df["r"] * 100 - simple_pct).abs()
    print(f"[校验] 对数收益与简单收益的最大差异: {log_gap.max():.4f} (百分点，大波动日不可避免)")
    return df


# ==============================================================================
# 3. 预测目标：未来 h 日已实现方差
# ==============================================================================
def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """构造 h=1..5 的未来已实现方差，以及 Parkinson 高低价版本（备选目标）。

    ---------------------------------------------------------------
    核心：RV_{h,t} = r_{t+1}^2 + r_{t+2}^2 + ... + r_{t+h}^2
    ---------------------------------------------------------------
    实现技巧（这是全项目最容易写错的地方，务必看懂）：
      step1  r2.rolling(h).sum()  在第 t 行给出 r2_{t-h+1} ... r2_t   （过去 h 天之和）
      step2  .shift(-h)           把第 t+h 行的值搬到第 t 行
      step3  于是第 t 行 = r2_{t+1} + ... + r2_{t+h}                 （未来 h 天之和）✓

    为什么不能用 .shift(1).rolling(h).sum()：
      那样得到的是 r2_{t-h} ... r2_{t-1}，即"过去"的波动率，是**特征**不是目标。
      方向写反是波动率预测里最经典的前视偏差来源之一（Leakage Case #1）。
    """
    df = df.copy()
    r2 = df["r2"]

    # 日度 Parkinson 方差：PK_t = [ln(H_t/L_t)]^2 / (4*ln2)
    # 逻辑：极差(high-low)包含当日全部价格路径信息，其方差是日方差的 4ln2 倍，
    #       故除以 4ln2 得到方差的无偏尺度估计。它比 r^2 噪声更小（用到了日内信息）。
    df["park_d"] = (np.log(df["high"] / df["low"]) ** 2) / (4.0 * np.log(2.0))

    # 未来 h 日已实现方差（主目标）
    for h in HORIZONS:
        df[f"rv{h}"] = r2.rolling(h).sum().shift(-h)

    # 未来 h 日 Parkinson 已实现方差（稳健性检验用备选目标）
    for h in HORIZONS:
        df[f"park{h}"] = df["park_d"].rolling(h).sum().shift(-h)

    return df


# ==============================================================================
# 4. 特征工程（全部只用 <= t 的信息）
# ==============================================================================
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """构造特征矩阵。分组说明每个特征的经济含义与时间对齐方式。

    分组：
      G1 滞后收益      —— 收益率的短期反转/动量
      G2 波动率水平    —— HAR 三层结构（日/周/月），波动率长记忆的线性刻画
      G3 量能特征      —— 成交量变化、成交额、换手率：量是价的先导
      G4 流动性特征    —— Amihud 非流动性、日内振幅、隔夜跳空
      G5 市场宽度      —— 涨跌家数：横截面情绪，日频上比指数本身信息更早
      G6 趋势/位置     —— 距均线偏离、动量
      G7 日历特征      —— 周内日、月份：用于捕捉星期效应/月度季节性
    """
    df = df.copy()
    r, r2 = df["r"], df["r2"]

    # ---------- G1 滞后收益（只用过去，方向 shift(+k)，k>=1） ----------
    for k in range(1, 6):
        df[f"r_lag{k}"] = r.shift(k)   # shift(k) = 向未来方向"后移"，取 t-k 的值 ✓

    # ---------- G2 波动率水平：HAR 三层（Corsi 2009） ----------
    # 日：当日收益平方；周：过去 5 日平均；月：过去 22 日平均
    # 注意 rolling(h).mean() 在第 t 行含 t 本身（t-4..t），而 t 日收益在收盘时已知，
    # 所以不构成前视偏差 —— 这是"当日可知"与"未来不可知"的分界，容易被误判。
    df["rv_d"] = r2                                   # 日度分量
    df["rv_w"] = r2.rolling(5).mean()                 # 周度分量（5 日窗口）
    df["rv_m"] = r2.rolling(22).mean()                # 月度分量（22 个交易日 ≈ 1 个月）
    # 对数化：波动率水平高度右偏，取对数后分布更接近正态，利于线性模型与神经网络收敛
    df["log_rv_d"] = np.log(df["rv_d"] + 1e-12)       # +1e-12 防止 log(0) = -inf
    df["log_rv_w"] = np.log(df["rv_w"] + 1e-12)
    df["log_rv_m"] = np.log(df["rv_m"] + 1e-12)

    # Parkinson 的周/月分量，与 RV 分量并列，作为"噪声更小的波动率水平"输入
    df["park_w"] = df["park_d"].rolling(5).mean()
    df["park_m"] = df["park_d"].rolling(22).mean()
    df["log_park_w"] = np.log(df["park_w"] + 1e-12)

    # 波动率的"加速度"：当日波动相对月度水平的偏离。
    # 经济含义：短期是否处于异常放量波动状态（危机早期信号）
    df["vol_ratio"] = df["rv_d"] / (df["rv_m"] + 1e-12)

    # ---------- G3 量能特征 ----------
    # 成交量变化率：ct = V_t / V_{t-1} - 1；避免直接比较绝对成交量
    # （2005 年与 2025 年市场体量差异巨大，绝对量无跨期可比性）
    # 注意 clip：极端换手（如 2015-07 股灾）会产生巨大比值，截断到 [-0.99, 20] 防止
    # 单个点主导梯度；这是**特征侧处理**，且不依赖未来信息，安全。
    df["vol_chg"] = (df["volume"] / df["volume"].shift(1) - 1.0).clip(-0.99, 20.0)

    # 成交额取对数：成交额跨 20 年增长数十倍，水平值不适合直接进模型
    df["log_amount"] = np.log(df["amount"] + 1.0)     # +1 防 log(0)

    # 换手率：直接使用库中 turnover_pct（数据字典里注明其单位为百分数）
    df["turnover"] = df["turnover_pct"]

    # 换手率相对 22 日均值的比值：衡量"今天的交易活跃度是否异常"
    df["turnover_ratio"] = df["turnover"] / (df["turnover"].rolling(22).mean() + 1e-9)

    # ---------- G4 流动性特征 ----------
    # Amihud (2002) 非流动性：ILLIQ_t = |r_t| / 成交额(亿元)
    # 经济含义：单位成交额能推动多少价格变动。数值越大 = 流动性越差。
    # 用"亿元"做单位是为了让数值落在可读量级（约 1e-4 ~ 1e-2），避免 1e-12 级别的下溢
    df["amihud"] = df["abs_r"] / (df["amount"] / 1e8 + 1e-9)

    # 日内振幅：(high - low) / close，无量纲，衡量当日价格波动幅度
    df["hl_range"] = (df["high"] - df["low"]) / df["close"]

    # 隔夜跳空：ln(open_t / close_{t-1})，捕捉非交易时段的信息冲击
    # 全部信息在 t 日开盘时已知，收盘后当然也已知，无前视偏差
    df["gap"] = np.log(df["open"] / df["close"].shift(1))

    # ---------- G4b 低噪声日方差代理（SARIMA 层的建模对象） ----------
    # 为什么需要它：r^2 是日方差的**单点实现**，噪声极大（同一真实方差下 r^2 的
    # 抽样方差可达真值的 2 倍）。直接对 r^2 建 SARIMA，季节性会被噪声淹没。
    # 构造依据（方差分解）：
    #   日总方差 = 日内方差 + 隔夜方差
    #   · 日内：Parkinson 极差估计 park_d = [ln(H/L)]^2/(4ln2)，
    #           用到了当日全部价格路径，效率约为 close-to-close 的 5 倍；
    #   · 隔夜：gap^2 = [ln(O_t/C_{t-1})]^2。
    # 两者相加得到与 r^2 同量级、但抽样噪声显著更小的日方差代理。
    # 实测均值：park_d≈1.74e-4、gap^2≈5.3e-5，合计≈2.27e-4，与 mean(r^2)=2.54e-4
    # 同量级（略低是因为极差估计未完全覆盖盘中瞬时高点的信息损失）。
    df["v_d"] = df["park_d"] + df["gap"] ** 2
    df["log_v_d"] = np.log(df["v_d"] + 1e-12)   # 对数化：分布更接近正态，利于 SARIMA/LSTM

    # ---------- G5 市场宽度 ----------
    # 涨跌家数 ADR（Advance-Decline Ratio）：(上涨家数 - 下跌家数) / (上涨 + 下跌)
    # 取值范围 [-1, 1]。指数可能被权重股拉抬，但 ADR 反映"普涨还是普跌"
    denom = (df["up_count"] + df["down_count"]).replace(0, np.nan)  # 防 0 除
    df["adr"] = (df["up_count"] - df["down_count"]) / denom

    # 上涨家数占比：取值范围 [0,1]，与 ADR 信息重合但对极端值的敏感度不同
    df["up_ratio"] = df["up_count"] / df["total_traded"].replace(0, np.nan)

    # ADR 的一阶差分：情绪的边际变化（今天比昨天更普涨还是更普跌）
    df["adr_chg"] = df["adr"].diff()

    # ---------- G6 趋势/位置 ----------
    # 距 20 日均线偏离：close / MA20 - 1，正值表示在均线上方（趋势偏多）
    df["ma_gap20"] = df["close"] / df["close"].rolling(20).mean() - 1.0

    # 5 日 / 20 日动量：过去 k 日累计对数收益（= ln(close_t / close_{t-k})）
    df["mom5"] = np.log(df["close"] / df["close"].shift(5))
    df["mom20"] = np.log(df["close"] / df["close"].shift(20))

    # ---------- G7 日历特征 ----------
    # 星期（0=周一 ... 4=周五）：任务一已实测周一波动显著更高（0.0193 vs ~0.0150）
    df["dow"] = df["date"].dt.dayofweek.astype("int8")
    # 月份（1-12）：捕捉月度季节性（如"春季躁动"、年末资金面）
    df["month"] = df["date"].dt.month.astype("int8")

    return df


# ==============================================================================
# 5. 特征字典（既是文档，也是泄漏审计的输入）
# ==============================================================================
def build_dictionary() -> pd.DataFrame:
    """生成特征字典：每个变量一行的中文释义 + 时间对齐 + 泄漏风险等级。

    为什么单独维护这张表：
      泄漏审计不是靠"看一眼代码觉得没问题"，而是要把每个变量明确登记为
      （公式, 用到的时刻集合, 是否触碰未来）。登记表让遗漏无所遁形。
    """
    rows = [
        # (变量, 类型, 中文含义, 时间对齐, 是否用未来信息)
        ("r",        "base",   "对数收益率 ln(C_t/C_{t-1})",           "<=t",  "否"),
        ("r2",       "base",   "收益平方 r_t^2",                        "<=t",  "否"),
        ("abs_r",    "base",   "绝对收益 |r_t|",                        "<=t",  "否"),
        ("rv1..rv5", "target", "未来 h 日已实现方差 sum_{i=1..h} r_{t+i}^2", ">t", "是(目标，合法)"),
        ("park1..park5","target","未来 h 日 Parkinson 已实现方差",        ">t",  "是(目标，合法)"),
        ("park_d",   "feature","当日 Parkinson 方差 [ln(H/L)]^2/(4ln2)",  "<=t", "否"),
        ("r_lag1..5","feature","滞后 k 日收益率",                        "<=t", "否"),
        ("rv_d",     "feature","当日已实现方差 r_t^2（HAR 日分量）",      "<=t", "否"),
        ("rv_w",     "feature","过去 5 日 r^2 均值（HAR 周分量）",        "<=t", "否"),
        ("rv_m",     "feature","过去 22 日 r^2 均值（HAR 月分量）",       "<=t", "否"),
        ("log_rv_d/w/m","feature","上述三项取对数",                       "<=t", "否"),
        ("park_w/m", "feature","Parkinson 的周/月均值",                  "<=t", "否"),
        ("log_park_w","feature","park_w 取对数",                         "<=t", "否"),
        ("vol_ratio","feature","rv_d / rv_m：短期波动相对月度水平的倍数",  "<=t", "否"),
        ("vol_chg",  "feature","成交量变化率 V_t/V_{t-1}-1",              "<=t", "否"),
        ("log_amount","feature","ln(成交额)",                            "<=t", "否"),
        ("turnover", "feature","换手率 turnover_pct",                    "<=t", "否"),
        ("turnover_ratio","feature","换手率 / 22日均换手率",              "<=t", "否"),
        ("amihud",   "feature","Amihud 非流动性 |r_t|/成交额(亿元)",      "<=t", "否"),
        ("hl_range", "feature","日内振幅 (H-L)/C",                       "<=t", "否"),
        ("gap",      "feature","隔夜跳空 ln(O_t/C_{t-1})",               "<=t", "否"),
        ("v_d",      "feature","低噪声日方差代理 park_d + gap^2（SARIMA 建模对象）", "<=t", "否"),
        ("log_v_d",  "feature","v_d 取对数",                              "<=t", "否"),
        ("adr",      "feature","涨跌家数比 (U-D)/(U+D)",                  "<=t", "否"),
        ("up_ratio", "feature","上涨家数占比 U/total",                    "<=t", "否"),
        ("adr_chg",  "feature","ADR 一阶差分",                            "<=t", "否"),
        ("ma_gap20", "feature","距 20 日均线偏离 C/MA20-1",               "<=t", "否"),
        ("mom5/20",  "feature","5/20 日动量",                             "<=t", "否"),
        ("dow",      "feature","星期（0=周一）",                          "<=t", "否"),
        ("month",    "feature","月份 1-12",                               "<=t", "否"),
    ]
    return pd.DataFrame(rows, columns=["变量", "类型", "中文含义", "时间对齐", "是否用未来信息"])


# ==============================================================================
# 6. 自检（fail-fast）
# ==============================================================================
def validate(df: pd.DataFrame) -> None:
    """构建完成后立即做断言检查。任何一条失败就中止，绝不带着错误数据往下走。

    为什么要 assert 而不是 warning：
      数据泄漏是"静默错误"——它不报错，只会让模型表现异常好。只有断言能拦住它。
    """
    # 6.1 行数与日期完整性
    assert len(df) == 5101, f"期望 5101 行，实际 {len(df)} 行（对齐可能失败）"
    assert df["date"].is_monotonic_increasing, "日期未严格递增"
    assert df["date"].dt.year.min() == 2005 and df["date"].dt.year.max() == 2025

    # 6.2 目标列必须存在 h 个尾部 NaN（因为未来 h 天不可得）
    #     这是"目标确实指向未来"最简单有力的证据
    for h in HORIZONS:
        tail_nan = df[f"rv{h}"].tail(h).isna().sum()
        assert tail_nan == h, f"rv{h} 末尾应有 {h} 个 NaN，实际 {tail_nan}"

    # 6.3 特征列不允许出现尾部 NaN（特征只用过去信息，不该在样本末尾缺失）
    #     注意：不能用 startswith 排除，因为 rv_d/rv_w/rv_m、park_d/park_w/park_m
    #     也以 "rv"/"park" 开头，会把真正的特征误排除。必须显式列出目标列名。
    target_cols = {f"rv{h}" for h in HORIZONS} | {f"park{h}" for h in HORIZONS}
    raw_cols = {"date", "open", "high", "low", "close", "volume", "amount",
                "turnover_pct", "pct_chg", "up_count", "down_count",
                "flat_count", "total_traded"}
    feat_cols = [c for c in df.columns if c not in target_cols and c not in raw_cols]
    tail_feat_nan = df[feat_cols].tail(5).isna().sum()
    bad = tail_feat_nan[tail_feat_nan > 0]
    assert bad.empty, f"特征列在样本末尾存在 NaN（说明用到了未来数据）：{bad.to_dict()}"

    # 6.4 无 ±inf
    num = df.select_dtypes(include=[np.number])
    inf_cnt = int(np.isinf(num.to_numpy()).sum())
    assert inf_cnt == 0, f"存在 {inf_cnt} 个 inf"

    print(f"[自检] 通过：{len(df)} 行，{len(df.columns)} 列，目标尾部 NaN 符合预期，无 inf")

    # 6.5 覆盖率报告（用于决定建模时的有效样本起点）
    first_valid = df[feat_cols].notna().all(axis=1).idxmax()
    print(f"[自检] 全部特征首个有效日期: {df.loc[first_valid, 'date'].date()} "
          f"(因 22 日滚动窗口需要预热)")


# ==============================================================================
# 7. 主流程
# ==============================================================================
def main() -> None:
    print("=" * 70)
    print("任务二 · 特征与目标构建")
    print("=" * 70)

    raw = load_raw(DB_PATH, INDEX_CODE)             # 1) 读库+对齐
    print(f"[读取] 对齐后 {len(raw)} 行: {raw['date'].min().date()} ~ {raw['date'].max().date()}")

    df = add_returns(raw)                           # 2) 收益率
    df = add_targets(df)                            # 3) 目标（含 shift(-h)）
    df = add_features(df)                           # 4) 特征（只用过去）

    validate(df)                                    # 5) 断言自检

    # 6) 落盘
    out = DATA_DIR / "features.csv"
    # float_format="%.10g"：保留 10 位有效数字，足够建模精度且文件可读
    df.to_csv(out, index=False, encoding="utf-8-sig", float_format="%.10g")
    print(f"[输出] {out}  ({out.stat().st_size/1024:.0f} KB)")

    dict_df = build_dictionary()
    dict_out = DATA_DIR / "feature_dictionary.csv"
    dict_df.to_csv(dict_out, index=False, encoding="utf-8-sig")
    print(f"[输出] {dict_out}  ({len(dict_df)} 条变量定义)")

    # 7) 控制台摘要：让每次运行都能一眼看出关键统计量
    print("\n" + "-" * 70)
    print("关键变量摘要（前 5 个有效观测）")
    print("-" * 70)
    cols = ["date", "close", "r", "rv1", "rv5", "park_d", "amihud", "adr"]
    print(df[cols].dropna().head().to_string(index=False))

    print("\n目标变量描述（方差口径）:")
    print(df[[f"rv{h}" for h in HORIZONS]].describe().round(8).to_string())

    print("\n[提示] 目标为方差口径；日波动率(开方)均值约 "
          f"{np.sqrt(df['rv1'].mean()):.6f}，年化约 "
          f"{np.sqrt(df['rv1'].mean()*TRADING_DAYS_PER_YEAR)*100:.2f}%")


if __name__ == "__main__":
    main()
