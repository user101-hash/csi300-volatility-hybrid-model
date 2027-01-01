# 沪深 300 波动率混合预测：SARIMA-GARCH-LSTM-XGBoost 的严格检验

> **Can a SARIMA-GARCH-LSTM-XGBoost hybrid forecast CSI 300 realized volatility better than a single GARCH model?**
> 一个可复现的实证研究项目：从数据泄漏审计、滚动走步验证，到 Diebold-Mariano 检验、消融实验与 SHAP 解释。

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#环境与依赖)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Data](https://img.shields.io/badge/Sample-2005--2025-lightgrey)](#数据说明)

---

## 0. 一句话结论（先看这个）

在沪深 300 指数 2016–2025 年的 2430 个样本外交易日上：

| 对比 | 结果 |
|---|---|
| 线性堆叠混合 vs 单一 GARCH(1,1) | QLIKE 改善 **1.3%–3.0%**（h=1..5），但 **DM 检验不显著**（Holm 校正后 p=0.48–0.68） |
| 线性堆叠混合 vs 随机游走 RV22 | QLIKE 改善 **4.6%–12.8%**，**全部步长显著**（p=0.0006–0.0027） |
| 优势来源 | 集中在 **2016–2019**（h=5 相对 GARCH 改善 9.8%）；**2020–2025 与 GARCH 基本打平** |
| 最重要的负面结果 | **LSTM 层在消融中无正贡献**（移除后 QLIKE 反而略好，差异 <0.5%）；**XGBoost 元学习器被明确否决**（验证期 h=1 QLIKE 2.445 vs 线性堆叠 1.214） |
| 融合层的真实作用 | 主要来自 SARIMA + GARCH 的线性组合；“越复杂越好”在点预测意义下不成立 |

> **这不是一个“深度学习打败 GARCH”的标题党项目。** 它是一份“澄清性”研究：混合模型有边际改善，但统计上无法与 GARCH 区分；真正稳健的优势相对朴素波动率基准；复杂组件（LSTM、XGBoost 元学习器）的边际收益接近于零甚至为负。报告与代码都按这个口径写，所有负面结果主动披露。

---

## 1. 研究问题与设计

### 1.1 研究问题

能否用 **SARIMA-GARCH-LSTM-XGBoost** 混合模型，比单一 GARCH 模型更准确地预测沪深 300 指数未来 1–5 日的实现波动率？

- 标的：沪深 300（`000300`）
- 样本：2005-01-04 ～ 2025-12-31，5101 个交易日
- 样本外评估：2016–2025，20 个半年走步窗口，2430 个交易日（DM 有效配对数 2425–2429）
- 目标：未来 h 日**已实现方差** `RV_{h,t} = Σ_{i=1..h} r_{t+i}²`，开方即波动率

### 1.2 研究问题的可证伪改写

> 若混合模型相对 GARCH 的样本外 QLIKE 优势在 DM-HAC 检验下不显著，则“混合模型优于 GARCH”不能作为已证实结论——只能报告为“点估计更优但统计上不可区分”。

这个判定规则在建模前就写进了研究协议，避免“看到结果再找说法”。

### 1.3 研究贡献与边界

- **方法边界**：把“SARIMA 线性结构 + GARCH 条件方差 + LSTM 非线性 + XGBoost 元学习”的完整链条放在同一个防泄漏脚手架上，尤其是 D2 的 walk-forward 与 OOF 堆叠。
- **负面结果的诚实呈现**：XGBoost 元学习器在验证期崩溃、LSTM 消融无贡献、杠杆效应在主指数量级上不显著——这些都保留在结果表里，而不是只挑有利指标。
- **可复现**：数据 → 特征 → 模型 → 走步验证 → 检验 → 图表，一条命令链可复跑；核心结果自带校验脚本。

---

## 2. 仓库资源地图

```text
csi300-volatility-hybrid-model/
├── README.md                     ← 你正在读的总说明（研究结论 + 资源清单 + 跟做流程）
├── LICENSE                       ← MIT
├── requirements.txt              ← 依赖
├── report/
│   └── research_report_csi300_volatility.pdf   ← 19 页图文整合版研究报告（建议先看这个）
├── data/
│   ├── features.csv              ← 特征 + 目标宽表（5101 行，30 个建模特征 + rv1..5 / park1..5）
│   ├── feature_dictionary.csv    ← 变量定义、时间对齐、是否使用未来信息
│   ├── raw/index_daily.csv       ← 10 只宽基指数日线（2005–2025，45458 行）
│   └── raw/market_breadth.csv    ← 全市场涨跌家数（2005–2025，5101 行）
├── src/                          ← 19 个 Python 脚本（18 个研究脚本 + 1 个结果校验脚本）
├── output/                       ← 45 个结果 CSV + task4_wf_state.npz
├── figures/                      ← 16 张核心论文图（PNG，300 dpi 左右）
└── docs/
    ├── REPRODUCE.md              ← 逐步跟做 / 复现指南（含每步命令、产出与耗时）
    └── RESULTS_INDEX.md          ← 结果表、图与研究结论的索引
```

### 2.1 按“你想做什么”选文件

| 目的 | 直接看 |
|---|---|
| 5 分钟看结论 | 本 README 第 0 节 + 报告 PDF 第 1–2 页 |
| 完整阅读研究报告 | [`report/research_report_csi300_volatility.pdf`](report/research_report_csi300_volatility.pdf)（19 页、16 图） |
| 看主结果表 | [`output/task4_oos_qlike_pivot.csv`](output/task4_oos_qlike_pivot.csv) + [`output/task4_dm_tests.csv`](output/task4_dm_tests.csv) |
| 看防泄漏审计 | [`src/leak_audit.py`](src/leak_audit.py) + [`output/leak_audit_summary.csv`](output/leak_audit_summary.csv) |
| 看模型实现 | [`src/models.py`](src/models.py)（SARIMA/GARCH/QLIKE/切分）、[`src/models_nn.py`](src/models_nn.py)（LSTM）、[`src/stacking.py`](src/stacking.py)（OOF + XGBoost 元学习器） |
| 跟做 / 重跑 | [`docs/REPRODUCE.md`](docs/REPRODUCE.md) |
| 查结果与图的对应 | [`docs/RESULTS_INDEX.md`](docs/RESULTS_INDEX.md) |

### 2.2 数据文件说明

| 文件 | 行数 | 说明 |
|---|---:|---|
| `data/raw/index_daily.csv` | 45,458 | 10 只宽基指数（上证 50、沪深 300、中证 500、中证 1000、创业板指等）的日线：`date, open, high, low, close, volume, amount, turnover_pct, chg, pct_chg, index_code, index_name` |
| `data/raw/market_breadth.csv` | 5,101 | 全市场涨跌家数：`date, up_count, down_count, flat_count, total_traded` |
| `data/features.csv` | 5,101 | 研究用特征+目标宽表；前 21 行为滚动窗口预热期，之后特征有效 |
| `data/feature_dictionary.csv` | 30 条 | 每个建模特征的中文含义、时间对齐（`<=t` / `>t`）、是否使用未来信息 |

> 原始 SQLite 数据库约 2.2 GB（含全 A 股个股日线 1476 万行），体积超过 GitHub 单文件限制，**不纳入仓库**。本仓库只保留复现本研究所必需的轻量 CSV；`build_features.py` 同时支持从本地 SQLite（环境变量 `INDEX_DB`）读取，方便你换用完整数据库。
> 个股日线表 `stock_daily` 仅作为备选扩展，**未进入主模型**，与报告一致。

---

## 3. 环境与依赖

- Python ≥ 3.10（开发环境：Python 3.13.5）
- 主要依赖：`numpy pandas scipy statsmodels arch torch xgboost optuna shap matplotlib`
- 测试版本（开发环境）：pandas 3.0.3、numpy 2.1.3、statsmodels 0.15.0、scipy 1.17.1、arch 8.0.0、torch 2.14.1+cpu、xgboost 3.4.1、optuna 5.0.0、shap 0.54.1、matplotlib 3.10.9
- 随机种子：全局固定 **42**

```bash
# 1) 克隆并进入项目
git clone https://github.com/<your-account>/csi300-volatility-hybrid-model.git
cd csi300-volatility-hybrid-model

# 2) 创建虚拟环境（推荐）
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

# 3) 安装依赖
pip install -r requirements.txt

# 4) 快速自检：不重训模型，只校验已附带的结果表
python src/verify_outputs.py
```

> `akshare` 仅在你想重新抓取行情时用到，已列为可选依赖；本仓库自带 `data/raw/*.csv`，离线即可完成除重新抓数之外的全部步骤。

---

## 4. 快速开始（最短路径）

```bash
# 第一步：重建特征表（从仓库内置 CSV，约 2 秒）
python src/build_features.py

# 第二步：校验仓库结果与报告口径（秒级）
python src/verify_outputs.py

# 第三步（可选）：跑描述性统计、泄漏审计
python src/descriptive_stats.py
python src/leak_audit.py
```

预期：`build_features.py` 输出的 `data/features.csv` 与仓库版本逐字节一致（已实测 SHA256 相同：`a68b49db…`）。`verify_outputs.py` 会打印并通过若干关键断言（QLIKE 主表、DM 的 Holm p 值、VaR 击穿率等）。

完整重跑见 [`docs/REPRODUCE.md`](docs/REPRODUCE.md)（约 20–40 分钟，取决于 CPU）。

---

## 5. 数据、特征与泄漏审计

### 5.1 目标定义

- 收益率：`r_t = ln(close_t / close_{t-1})`
- 未来 h 日已实现方差：`RV_{h,t} = Σ_{i=1..h} r_{t+i}²`（目标只用 `t+1..t+h` 的信息）
- 备选稳健性目标：Parkinson 方差，`park_d = [ln(H/L)]² / (4 ln 2)`，未来 h 日求和
- **为什么用方差而非“未来 h 日滚动标准差”**：
  1. h=1 时单观测标准差无定义；
  2. `std()` 会减掉未来窗口均值，口径与国际文献不一致；
  3. 方差口径下 QLIKE 才是 Patton (2011) 的稳健损失函数。

### 5.2 特征分组（共 30 个）

- 收益与波动：`r, r2, abs_r, r_lag1..5, rv_d/w/m, log_rv_*, v_d, log_v_d`
- 高低价信息：`park_d, park_w, park_m, log_park_w, hl_range`
- 量价与流动性：`vol_ratio, vol_chg, log_amount, turnover, turnover_ratio, amihud`
- 市场宽度：`adr, up_ratio, adr_chg`
- 状态与日历：`ma_gap20, mom5, mom20, dow, month`

完整字段含义见 [`data/feature_dictionary.csv`](data/feature_dictionary.csv)。

### 5.3 泄漏审计（为什么必须做、怎么做）

| 测试 | 做法 | 结果 |
|---|---|---|
| T1 目标对齐 | 手工重算 RV，与写入表逐元素比对 | PASS，最大误差 4.34e-18 |
| T2 截断不变性 | 只用 ≤T 的数据重建特征，检查 t≤T 的特征是否变化 | PASS，4 个截断点全部无变化 |
| T3 未来收益污染扫描 | 特征与 `r_{t+1}` 的相关性异常扫描 | PASS，最大 \|corr\|=0.0686 |
| T4 Purge 切分 | 训练/测试边界按 h 步目标 purge | 训练集末尾 purge 5 行 |
| N1 负对照 | 故意做全样本标准化，验证测试能抓到 | PASS（成功检出） |

关键防泄漏设计：
- 特征只使用 `<= t` 信息；目标只用 `t+1..t+h`；两类变量严格不重叠；
- 标准化器、目标 z-score 只在训练段 `fit`，测试段只 `transform`；
- 走步验证与 OOF 每折使用独立 scaler；训练末尾 purge `H_MAX=5` 行；
- 时间序列不打乱；LSTM 早停使用验证集而非测试集。

---

## 6. 模型架构

| 层 | 实现 | 作用 | 关键设定 |
|---|---|---|---|
| SARIMA | statsmodels SARIMAX | 线性自相关结构（周内项不显著） | 在 `log_v_d` 上选阶：`ARIMA(3,0,1)×(1,0,0,5)`；季节项 p=0.576 **不显著**，报告如实说明 |
| GARCH / GJR | `arch` 库 | 波动聚集 + 杠杆效应 | GARCH(1,1)-t；GJR-GARCH(1,1,1)；主指数上 γ 不显著（p=0.73） |
| LSTM | PyTorch | 非线性长期依赖 | 滑动窗口；训练段 scaler；早停；seed=42；Gamma deviance 训练（与 QLIKE 同族） |
| XGBoost（单模型） | XGBoost + Optuna | 强树基准 | 35 特征；3 折时间序列 CV + purge；目标 QLIKE |
| 元学习器（XGBoost） | Optuna + OOF | 堆叠融合（候选中被否决） | 输入只有 SARIMA/GARCH/LSTM 的 OOF 预测；验证期 h=1 QLIKE 2.445 |
| 线性堆叠 | 对数空间权重 + 在线估计 | 最终融合层 | 权重只用“此前已实现的样本外预测”估计；第一窗口等权 |
| 等权融合 | 三基模型等权 | 对照 | 与线性堆叠几乎打平 |

> 为什么必须用 out-of-fold：基模型样本内拟合值会让元学习器学到“基模型几乎无误差”的假象；本项目用开发期内 4 折扩张窗口 OOF，并 purge 5 行重叠目标，杜绝样本内拟合值进入元学习器。

---

## 7. 主结果

### 7.1 样本外 QLIKE（2016–2025，越小越好）

| 模型 | h=1 | h=2 | h=3 | h=4 | h=5 |
|---|---:|---:|---:|---:|---:|
| **等权融合** | **1.2387** | **0.7954** | **0.6114** | **0.5088** | **0.4500** |
| 线性堆叠 | 1.2391 | 0.7950 | 0.6102 | 0.5116 | 0.4530 |
| GARCH(1,1) | 1.2550 | 0.8093 | 0.6236 | 0.5234 | 0.4669 |
| GJR-GARCH | 1.2561 | 0.8108 | 0.6251 | 0.5248 | 0.4680 |
| SARIMA | 1.2656 | 0.8180 | 0.6331 | 0.5321 | 0.4716 |
| 单 XGBoost | 1.2771 | 0.8355 | 0.6686 | 0.5462 | 0.4859 |
| 单 LSTM | 1.2894 | 0.8444 | 0.6499 | 0.5412 | 0.4797 |
| HAR-RV | 1.2936 | 0.8459 | 0.6572 | 0.5542 | 0.4958 |
| 随机游走(RV22) | 1.2983 | 0.8553 | 0.6723 | 0.5727 | 0.5196 |
| 历史均值 | 1.6344 | 1.1776 | 0.9809 | 0.8684 | 0.7984 |

- 线性堆叠相对 GARCH 的 QLIKE 改善：h=1 **1.27%**、h=2 **1.76%**、h=3 **2.14%**、h=4 **2.24%**、h=5 **2.96%**；
- 线性堆叠相对 RV22 的改善：**4.57%–12.82%**；
- 等权融合与线性堆叠几乎打平（差距 <0.7%），说明融合收益主要来自基模型组合，而非复杂元学习器。

### 7.2 Diebold-Mariano 检验（HAC 滞后 `max(h-1, 5)`，Holm 校正）

| 对比 | h=1 | h=2 | h=3 | h=4 | h=5 |
|---|---|---|---|---|---|
| 线性堆叠 vs GARCH(1,1) | 0.562 | 0.502 | 0.483 | 0.684 | 0.585 |
| 线性堆叠 vs 单 LSTM | 0.109 | **0.031** | **0.015** | 0.182 | 0.194 |
| 线性堆叠 vs RV22 | **0.002** | **0.0007** | **0.0006** | **0.0017** | **0.0027** |
| 线性堆叠 vs 历史均值 | **<1e-4** | **<1e-4** | **<1e-4** | **<1e-4** | **<1e-4** |

> 结论：相对 GARCH **不显著**；相对 RV22 **全部步长显著**。这是本项目的核心口径，不要写成“显著优于 GARCH”。

### 7.3 分时段表现

| 时段 | 线性堆叠 h=1/h=5 | GARCH h=1/h=5 | RV22 h=1/h=5 | 相对 GARCH |
|---|---|---|---|---|
| 2016–2019（验证期，n=975） | 1.1996 / 0.3541 | 1.2351 / 0.3927 | 1.2616 / 0.4078 | −2.9% / −9.8% |
| 2020–2025（n=1455） | 1.2655 / 0.5196 | 1.2683 / 0.5167 | 1.3229 / 0.5948 | −0.2% / +0.6% |
| 全样本（n=2430） | 1.2391 / 0.4530 | 1.2550 / 0.4669 | 1.2983 / 0.5196 | −1.3% / −3.0% |

### 7.4 消融与稳健性（详见 `output/task4_ablation_stack.csv` 等）

- 移除 GARCH 层：h=5 QLIKE 0.4679（略差于完整 0.4530）
- **移除 LSTM 层：h=5 QLIKE 0.4527（反而略好于完整 0.4530）** → LSTM 无正贡献
- 移除 SARIMA 层：h=5 0.4582（略差）
- 换 Parkinson 代理：线性堆叠在两种代理下均优于 GARCH（改善 13%–21%）
- 换方差下界 0.1%/1%/5%：排序稳定，QLIKE 绝对水平随下界变化
- 窗口长度（仅 GARCH）：扩张/滚动 5 年/滚动 8 年差异 <1%
- 牛熊震荡：优势集中在牛市（h=5 线性堆叠 vs GARCH +5.12%），震荡市 h=1 为 −0.65%
- 危机期（危机前训练）：2008 GARCH 最优；2015/2020 RV22 或 LSTM 更优 → 混合模型没有“危机必胜”的证据

### 7.5 解释与风险含义

- **SHAP（单 XGBoost，验证期）**：`park_m`（Parkinson 月均波动）平均 |SHAP| 在 h=1 为 0.392（第二名 0.110 的 3.6 倍）；h=5 为 0.524。预测波动率靠“估水平”，而非“测冲击”。
- **杠杆效应**：GJR 的 γ 在沪深 300 上不显著（0.0034，p=0.748）；横截面半方差不对称比从 1.022（上证 50）到 1.393（中证 1000）单调上升，创业板为 1.103——只能作为描述性线索，不能写成因果结论。
- **VaR 回测**：95% 置信度下线性堆叠击穿率 4.57%（Kupiec p=0.32，通过），GARCH 3.58%（过度保守，p=0.0007）；99% 下所有模型击穿率偏高，正态分位数无法刻画厚尾。

---

## 8. 图表索引（16 张核心图）

| 图 | 文件 | 内容 |
|---|---|---|
| 图 1 | `figures/fig1_timeseries.png` | 价格与已实现波动率（2005–2025，含三次危机阴影） |
| 图 2 | `figures/fig2_acf_pacf.png` | 收益率与收益平方的 ACF/PACF |
| 图 3 | `figures/fig3_weekday.png` | 周内日效应 |
| 图 4 | `figures/fig4_corr_heatmap.png` | 关键变量 Spearman 相关矩阵 |
| 图 5 | `figures/fig5_sarima_series.png` | `log_v_d` 的 ACF/PACF、周内均值与时间序列 |
| 图 6 | `figures/fig6_garch_condvol.png` | GJR-GARCH 条件波动率 vs 已实现波动率 |
| 图 7 | `figures/fig7_oos_linear_h1_h5.png` | 验证期样本外预测 vs 实现（h=1/5） |
| 图 8 | `figures/fig8_qlike_comparison.png` | 验证期 QLIKE 对比（h=1/5） |
| 图 9 | `figures/fig9_oos_qlike.png` | 样本外 QLIKE 对比（h=1/5） |
| 图 10 | `figures/fig10_stack_weights.png` | 线性堆叠融合权重随窗口演化 |
| 图 11 | `figures/fig11_cumulative_loss_diff.png` | 累计 QLIKE 损失差（h=1/5） |
| 图 12 | `figures/fig12_shap_single_xgb.png` | 单 XGBoost SHAP 特征重要性 |
| 图 13 | `figures/fig13_shap_dependence.png` | SHAP 依赖图 |
| 图 14 | `figures/fig14_meta_shap_vs_weights.png` | 元学习器 SHAP vs 线性权重 |
| 图 15 | `figures/fig15_leverage_crosssection.png` | 杠杆项系数与半方差不对称比横截面 |
| 图 16 | `figures/fig16_var_backtest.png` | 95%/99% VaR 击穿率 |

---

## 9. 代码结构与运行顺序

> 完整说明与耗时见 [`docs/REPRODUCE.md`](docs/REPRODUCE.md)。所有脚本在仓库根目录执行；路径解析基于脚本自身位置，无需改绝对路径。

| 顺序 | 脚本 | 作用 | 主要产出 |
|---:|---|---|---|
| 1 | `src/build_features.py` | 读原始数据、构造特征与目标、自检 | `data/features.csv` 等 |
| 2 | `src/descriptive_stats.py` | 描述统计、JB/ADF/LB、周内效应、相关性 | `output/task2_*`、`figures/fig1–4` |
| 3 | `src/leak_audit.py` | T1–T4 + 负对照泄漏审计 | `output/leak_audit_*` |
| 4 | `src/run_task3a.py` | SARIMA 定阶与拟合、GARCH/GJR 估计、杠杆分样本 | `output/task3_sarima_*`、`task3_garch_*` |
| 5 | `src/run_task3b.py` | 验证期 OOF 堆叠（LSTM + XGBoost 元学习器） | `output/task3_valid_*` |
| 6 | `src/run_task4.py` | 20 窗 walk-forward、QLIKE/MSE、DM 检验、分段 | `output/task4_oos_*`、`task4_dm_tests.csv` |
| 7 | `src/run_task4b.py` | 消融、换代理/下界、危机期、堆叠权重 | `output/task4_ablation_*` 等 |
| 8 | `src/run_task4c.py` | GARCH 窗口长度敏感性 | `output/task4_window_sensitivity.csv` |
| 9 | `src/run_task5.py` | SHAP、牛熊解释、杠杆横截面、VaR 回测 | `output/task5_*`、`figures/fig12–16` |
| 10 | `src/verify_outputs.py` | 对关键结果做自动校验 | 控制台 PASS/FAIL |

辅助文件：
- `src/models.py`：数据加载、切分、SARIMA/GARCH 拟合与预测、QLIKE/MSE、标准化器、方差下界
- `src/models_nn.py`：LSTM（PyTorch）、序列构造、早停、种子固定
- `src/pipeline.py`：基模型统一入口 `fit_predict_bases(...)`
- `src/stacking.py`：OOF 与 XGBoost 元学习器、Optuna
- `src/diag_*.py`、`src/redraw_figs.py`：诊断与重绘脚本（非主流程必需）
- `output/task4_wf_state.npz`：walk-forward 中间状态（供 `run_task4b.py` / `run_task4c.py` 复用）

---

## 10. 已知局限与诚实披露

1. **相对 GARCH 不显著**：点估计更优，但 DM-Holm p=0.48–0.68；不能宣称“显著优于 GARCH”。
2. **优势期依赖**：2016–2019 较明显，2020–2025 基本打平；且 2016–2019 是任务三的验证期，存在“验证期调参”的乐观偏差。
3. **未做 MCS 检验、未做 LSTM 5 种子重复**：这两项在原计划里，但因时间/成本未完成；单一种子结果可能受随机初始化影响。
4. **LSTM 无正贡献**：消融显示移除 LSTM 略好；说明当前数据/特征下，LSTM 没有提供增量信息。
5. **XGBoost 元学习器失败**：验证期 h=1 QLIKE 2.445，远差于线性堆叠 1.214；树模型在高度共线输入（基模型预测相关性 0.80–0.92）上不稳定。
6. **杠杆效应证据弱**：GJR γ 在沪深 300 不显著；横截面半方差比只是描述性证据，且创业板/不同指数样本期不一致（创业板从 2010 年起）。
7. **危机期样本少**：2008 危机前只有约 3 年数据；危机期结果只作参考，不作强结论。
8. **目标定义敏感性**：换 Parkinson 代理后 QLIKE 绝对水平变化；换方差下界排序稳定但水平敏感；报告以 RV 方差口径为主。
9. **数据对齐口径**：`index_daily` 里部分指数（如中证 1000）的早期数据可能是回溯填充，样本量相同不代表当时真实可交易；本主模型只用沪深 300。
10. **过拟合风险**：超参数与模型选择在 2016–2019 验证期做过较多比较；2020–2025 才是相对干净的检验期，而那里优势消失，必须如实说明。

---

## 11. 引用与数据来源

**方法文献**（建议阅读）：
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*.
- Glosten, L. R., Jagannathan, R., & Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance*.
- Hansen, P. R., & Lunde, A. (2005). A forecast comparison of volatility models: does anything beat a GARCH(1,1)? *Journal of Applied Econometrics*.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*.
- Breiman, L. (1996). Stacked regressions. *Machine Learning*.
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *Journal of Business*.
- Amihud, Y. (2002). Illiquidity and stock returns: cross-section and time-series effects. *Journal of Financial Markets*.

**数据来源**：
- 指数日线：本地 SQLite `index_daily` 表（2005-01-04 ～ 2025-12-31）；若需重新抓取，可用 `akshare.index_zh_a_hist(symbol="000300", period="daily", start_date="20050101", end_date="20251231")` 作为兜底。本仓库 `data/raw/index_daily.csv` 已内置整理后的 10 只指数日线。
- 市场宽度：本地 `market_breadth` 表（全市场涨跌家数），已内置为 `data/raw/market_breadth.csv`。
- 数据仅用于研究与教学复现；不构成任何投资建议。市场数据版权归原始数据提供方所有，公开再分发请自行确认合规性。

---

## 12. 致谢与许可

本项目为个人量化金融研究学习项目，代码与文档以 [MIT License](LICENSE) 开源。欢迎 issue / PR 讨论研究设计、泄漏审计与统计检验口径；如果发现结果表与报告不一致，请附上文件名与行号，方便复核。

> 复现遇到问题时，先跑 `python src/verify_outputs.py`，再对照 [`docs/REPRODUCE.md`](docs/REPRODUCE.md) 的“常见问题”一节。
