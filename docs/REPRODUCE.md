# 复现与跟做指南（REPRODUCE）

本指南面向两类读者：

1. **只想验证结果**：直接跑 `python src/verify_outputs.py`（约 2 秒），不需要 GPU、不需要原始数据库。
2. **想从头跟做**：按下面的步骤 0→10 执行，约 20–40 分钟（CPU）；所有命令都在仓库根目录运行。

> 所有随机过程固定种子 `SEED=42`；时间序列不打乱；标准化、早停、超参选择都只在训练/验证段完成。
> 本仓库已附带全部结果 CSV、图表、特征表；重跑会覆盖 `output/` 与 `figures/` 下的同名文件，建议先 `git branch` 或复制一份再实验。

---

## 0. 环境准备

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Windows Git Bash:  source .venv/Scripts/activate
# macOS/Linux:      source .venv/bin/activate
pip install -r requirements.txt
```

检查：

```bash
python -c "import pandas, numpy, statsmodels, arch, torch, xgboost, optuna, shap; print('OK')"
```

- 开发环境：Python 3.13.5，CPU 即可；有 NVIDIA GPU 时 PyTorch 会自动用 CUDA（不强制）。
- 中文字体：脚本尝试 `Microsoft YaHei / SimHei / SimSun / DengXian`。Linux 无中文字体时，安装 `fonts-noto-cjk` 并把 `plt.rcParams["font.sans-serif"]` 改成 `Noto Sans CJK SC`（`src/*.py` 中已有 `Microsoft YaHei` 等字体序列，可自行追加）。否则图里的中文会是方框。
- 如果只跑 `verify_outputs.py`，只需要 `pandas`。

---

## 1. 数据从哪来

### 方案 A：直接用仓库自带数据（推荐）

仓库自带：

- `data/raw/index_daily.csv`：10 只宽基指数日线，45458 行，2005-01-04 ~ 2025-12-31
- `data/raw/market_breadth.csv`：全市场涨跌家数，5101 行
- `data/features.csv`：已构造好的特征+目标宽表

`build_features.py` 会优先检查 `data/raw/index_daily.db`（或环境变量 `INDEX_DB`），不存在则自动读 CSV。这样**不需要 2.2 GB 原始数据库**也能完整重跑。

### 方案 B：使用你自己的 SQLite 数据库

若你手上有完整库（含 `index_daily`、`market_breadth`、`stock_daily`）：

```bash
export INDEX_DB=/path/to/index_daily.db     # Windows PowerShell: $env:INDEX_DB="D:\path\index_daily.db"
python src/build_features.py
```

数据库需要至少这两张表（字段名一致）：

```sql
-- index_daily: date, open, high, low, close, volume, amount, turnover_pct, pct_chg, index_code
SELECT date, open, high, low, close, volume, amount, turnover_pct, pct_chg
FROM index_daily WHERE index_code = '000300' ORDER BY date;

-- market_breadth: date, up_count, down_count, flat_count, total_traded
SELECT date, up_count, down_count, flat_count, total_traded
FROM market_breadth ORDER BY date;
```

`stock_daily`（全 A 股个股日线）**不参与主模型**，仅在原始项目中作为扩展特征备选，复现本仓库不需要它。

### 方案 C：重新抓取指数日线（仅兜底）

若没有历史 CSV，可用 akshare 重抓沪深 300（需要联网，且接口未来可能变化）：

```python
import akshare as ak, pandas as pd
df = ak.index_zh_a_hist(symbol="000300", period="daily",
                        start_date="20050101", end_date="20251231")
df.to_csv("data/raw/index_daily_000300_raw.csv", index=False, encoding="utf-8-sig")
```

注意：这只能补指数日线，**市场宽度（涨跌家数）没有稳定的公开历史接口**，需要你从其他数据源补齐，否则 `build_features.py` 无法构造 `adr/up_ratio/adr_chg`。因此本仓库直接内置了整理好的两份 CSV，避免你卡在数据获取上。

---

## 2. 跟做步骤（按顺序）

### Step 1：构造特征与目标

```bash
python src/build_features.py
```

- 输入：`data/raw/index_daily.csv` + `data/raw/market_breadth.csv`
- 输出：`data/features.csv`（5101 行）、`data/feature_dictionary.csv`（30 条）
- 预期：跑完打印“全部特征首个有效日期 2005-02-02 附近”“日波动率(开方)均值约 0.0159，年化约 25.29%”
- 耗时：约 2 秒
- 自检：脚本内部 `validate(df)` 会断言目标列与特征列不重叠；`data/features.csv` 与仓库版本应逐字节一致（参考 SHA256 `a68b49dbb8cdb153be9a0ff3f9596453c1250d253659826dcdc6e61fe06828b6`）。

> 若你的 pandas 版本不同导致浮点格式末位差异，哈希可能不同；只要行数、关键列与 `verify_outputs.py` 通过即可。

### Step 2：描述性统计与图 1–4

```bash
python src/descriptive_stats.py
```

- 输入：`data/features.csv`
- 输出：`output/task2_descriptive_stats.csv`、`task2_weekday*.csv`、`task2_leverage.csv`、`task2_corr_spearman.csv`、`task2_collinearity.csv`
- 图：`figures/fig1_timeseries.png`、`fig2_acf_pacf.png`、`fig3_weekday.png`、`fig4_corr_heatmap.png`
- 耗时：约 10–30 秒
- 看点：JB 拒绝正态 → GARCH 用 t 分布；ADF 平稳 → d=0；`r²` 的 ACF 缓慢衰减 → 波动聚集/长记忆；`log_amount` 与 `turnover` 高度相关（0.955）→ 树模型/线性模型需注意共线。

### Step 3：泄漏审计（最关键的一步）

```bash
python src/leak_audit.py
```

- 输入：`data/raw`（或 `INDEX_DB`）重建原始序列
- 输出：`output/leak_audit_summary.csv`、`leak_audit_truncation.csv`、`leak_audit_future_corr.csv`、`leak_audit_purge.csv`
- 耗时：约 10–30 秒
- 预期：T1 PASS（最大误差 4.34e-18）、T2 PASS（4 个截断点不变）、T3 PASS（最大 |corr| 0.0686）、T4 已演示、N1 PASS（负对照被抓出）。
- 如果 T2 失败：先检查是否全样本标准化/全样本填充/rolling 没有 `shift(1)`。

### Step 4：SARIMA 定阶与 GARCH / GJR 估计（任务三阶段 A）

```bash
python src/run_task3a.py
```

- 输入：`data/features.csv`
- 输出：`output/task3_sarima_grid.csv`、`task3_sarima_forecast_log.csv`、`task3_sarima_seasonal_diff_diag.csv`、`task3_garch_fc_*.csv`、`task3_leverage_subsample.csv`
- 图：`figures/fig5_sarima_series.png`、`fig6_garch_condvol.png`
- 耗时：约 1–3 分钟
- 看点：
  - `log_v_d` 的 ACF 缓慢衰减、PACF 前几阶截断，一阶差分会过度差分 → 选 `ARIMA(3,0,1)×(1,0,0,5)`；
  - 季节项 `ar.S.L5` 系数 −0.0122，p=0.576 → **不显著**，SARIMA 实际退化为 ARIMA(3,0,1)；报告不把它讲成“处理了周内效应”；
  - GARCH(1,1)-t：α+β≈0.995，持续性极高，半衰期约 137.5 天；
  - GJR 杠杆项 γ=0.00468，p=0.730 → 沪深 300 上不能确认杠杆效应；
  - 手工递推与 `arch` 条件方差“对拍”，确保多步预测实现正确。

### Step 5：LSTM + OOF 堆叠（任务三阶段 B）

```bash
python src/run_task3b.py
```

- 输入：`data/features.csv`
- 输出：`output/task3_valid_predictions.csv`、`task3_valid_evaluation.csv`、`task3_valid_qlike_pivot.csv`、`task3_stack_params.csv`
- 图：`run_task3b.py` 会输出多张 `fig7_oos_<模型>_h*.png` 与 `fig8_qlike_comparison.png`；仓库最终版 `fig7_oos_linear_h1_h5.png` 由 `python src/redraw_figs.py` 生成（重跑后可再执行一次以恢复版式）
- 耗时：约 5–10 分钟（4 折 × 5 步长 × LSTM 训练，CPU 慢一些）
- 看点：
  - 开发期 2005–2015 内做 4 折扩张窗口 OOF；验证期 2016–2019 完全不参与训练；
  - 元学习器 XGBoost 用 Optuna + 3 折时间序列 CV + purge=5 + 早停；
  - **验证期结果**：线性堆叠 h=1 QLIKE 1.214，XGBoost 元学习器 2.445 → 树元学习器被否决；单 LSTM h=1 1.315 不如 GARCH 1.255；
  - 验证期线性堆叠相对 GARCH 改善约 3.2%–10.6%（按 h），但注意这是验证期，不是最终样本外。

### Step 6：Walk-forward 正式评估（任务四）

```bash
python src/run_task4.py
```

- 输入：`data/features.csv`
- 输出：
  - `output/task4_oos_predictions.csv`（全部模型、全部窗口、h=1..5 的预测）
  - `output/task4_oos_evaluation.csv`、`task4_oos_qlike_pivot.csv`
  - `output/task4_dm_tests.csv`
  - `output/task4_by_year.csv`、`task4_by_regime.csv`
  - `output/task4_wf_state.npz`（中间状态，供 4b/4c 使用）
- 耗时：约 10–15 分钟（原记录约 604 秒，视 CPU/线程而定）
- 设计：初始训练窗 2005–2015，之后每半年重估一次，共 20 个窗口，样本外 2016–2025（2430 天）；训练末尾 purge 5 行；线性堆叠权重只用此前已实现的样本外预测（在线权重），第一窗口等权。
- 预期关键数：
  - 线性堆叠 QLIKE：1.23906 / 0.79497 / 0.61019 / 0.51163 / 0.45303（h=1..5）
  - GARCH(1,1)：1.25496 / 0.80934 / 0.62356 / 0.52336 / 0.46686
  - DM-Holm vs GARCH：0.562 / 0.502 / 0.483 / 0.684 / 0.585（不显著）
  - DM-Holm vs RV22：0.0021 / 0.0007 / 0.0006 / 0.0017 / 0.0027（显著）

### Step 7：消融 / 稳健性 / 危机期（任务四补充）

```bash
python src/run_task4b.py
```

- 输入：`data/features.csv` + `output/task4_wf_state.npz` + `task4_oos_predictions.csv`
- 输出：`task4_ablation_stack.csv`、`task4_ablation_lstm_features.csv`、`task4_robust_proxy.csv`、`task4_robust_floor.csv`、`task4_robust_subsample.csv`、`task4_crisis.csv`、`task4_stack_weights.csv`
- 耗时：约 5–10 分钟（会重训 LSTM 做特征消融；只读已有结果的 A1/B 部分很快）
- 看点：
  - 移除 LSTM 后 QLIKE 略好 → LSTM 无正贡献；
  - 移除 GARCH 特征后单 LSTM 反而变好 → 存在信息冗余/过拟合；
  - 换 Parkinson 代理：线性堆叠仍优于 GARCH（改善 13%–21%）；
  - 危机期需危机前重新训练：2008 GARCH 最优，2015 RV22 更优，2020 单 LSTM 更优。

### Step 8：窗口长度敏感性（只对 GARCH）

```bash
python src/run_task4c.py
```

- 输出：`output/task4_window_sensitivity.csv`、`task4_garch_longrun_drift.csv`
- 耗时：约 1–2 分钟
- 结论：扩张窗/滚动 5 年/滚动 8 年 QLIKE 差异 <1%；GARCH 的长期方差估计确有漂移，但对结论影响很小。

### Step 9：SHAP、杠杆横截面、VaR（任务五）

```bash
python src/run_task5.py
```

- 输入：`data/features.csv`、`output/task4_*`、`output/task3_*`（部分）
- 输出：
  - `task5_shap_single_xgb.csv`、`task5_meta_shap_importance.csv`、`task5_meta_shap_by_regime.csv`
  - `task5_linear_weights.csv`、`task5_regime_background.csv`、`task5_regime_improvement.csv`
  - `task5_leverage_crosssection.csv`、`task5_var_backtest.csv`
- 图：`figures/fig12_shap_single_xgb.png`、`fig13_shap_dependence.png`、`fig14_meta_shap_vs_weights.png`、`fig15_leverage_crosssection.png`、`fig16_var_backtest.png`
- 耗时：约 3–8 分钟（SHAP + 5 只指数 GJR 拟合）
- 看点：`park_m` SHAP 0.392（h=1）压倒性重要；杠杆横截面半方差比 1.022→1.393（仅描述性）；95% VaR 线性堆叠通过 Kupiec，GARCH 过度保守。

### Step 10：最终校验

```bash
python src/verify_outputs.py
```

预期全部 PASS（17 项）。任一项失败，先看 `docs/RESULTS_INDEX.md` 的对应 CSV 是否被覆盖或改动。

---

## 3. 耗时与资源清单

| 步骤 | 脚本 | 典型耗时（CPU） | 是否重训 |
|---|---|---:|---|
| 1 | `build_features.py` | ~2 s | 否 |
| 2 | `descriptive_stats.py` | 10–30 s | 否 |
| 3 | `leak_audit.py` | 10–30 s | 否 |
| 4 | `run_task3a.py` | 1–3 min | 是（SARIMA/GARCH） |
| 5 | `run_task3b.py` | 5–10 min | 是（LSTM × 4 折） |
| 6 | `run_task4.py` | 10–15 min | 是（20 窗 LSTM） |
| 7 | `run_task4b.py` | 5–10 min | 部分（LSTM 特征消融） |
| 8 | `run_task4c.py` | 1–2 min | 是（仅 GARCH 扫窗） |
| 9 | `run_task5.py` | 3–8 min | 是（XGBoost + SHAP + GJR 横截面） |
| 10 | `verify_outputs.py` | ~2 s | 否 |

> 若只是学习/展示，**不需要全部重跑**：直接读 `report/`、`output/`、`figures/`，再跑 `verify_outputs.py` 即可。

---

## 4. 你可以怎样“跟做”改造（练习建议）

1. **换标的**：把 `src/build_features.py` 的 `INDEX_CODE` 改成 `000905`（中证 500）或 `000852`（中证 1000），重跑 Step 1–9。注意市场宽度表是全市场的，不随标的变。
2. **换目标**：在 `data/features.csv` 上把 `rv{h}` 换成 `park{h}`，重算 QLIKE（`output/task4_robust_proxy.csv` 已有示例）。你会看到 Parkinson 代理下绝对 QLIKE 下降、线性堆叠优势更明显——但不要据此声称“模型更好”，因为代理噪声更小。
3. **换窗长/重估频率**：修改 `run_task4.py` 的窗口参数（初始训练期、半年滚动）；或只对 GARCH 做 `run_task4c.py` 的快速试验。
4. **加特征**：在 `build_features.py` 中新增列时，必须同时更新 `feature_dictionary.csv`，并在 `validate()` 中断言新特征只含 `<=t` 信息；然后重跑泄漏审计。
5. **换元学习器**：试试 Ridge / 等权 / 简单平均，和线性堆叠比较；不要用样本内拟合值训练元学习器，务必保留 OOF + purge。

---

## 5. 常见问题（FAQ）

**Q1：`ModuleNotFoundError: No module named 'arch'` / `torch`？**
先确认虚拟环境已激活（`which python`），再 `pip install -r requirements.txt`。torch 体积大，装 CPU 版即可。

**Q2：图里中文是方框？**
安装中文字体（Windows 自带微软雅黑；Linux 装 `fonts-noto-cjk`），在 `src/*.py` 的 `plt.rcParams["font.sans-serif"]` 列表里追加 `"Noto Sans CJK SC"`。

**Q3：GARCH 报 `ConvergenceWarning` / 不收敛？**
`arch` 在极端窗口可能提示 optimizer 未完全收敛；本项目在 `fit_garch` 中用固定初值/多初值兜底并在日志中报告。若偶发，重跑该窗口或检查数据是否有异常跳变（先用 `src/diag_pctchg.py` 诊断）。

**Q4：LSTM 预测塌缩成常数？**
本项目已通过“训练段标准化 + 目标 z-score + 早停 + Gamma deviance”避免；若你自己改网络后出现，先检查：输入是否用了全样本 scaler、学习率是否过大、输出层是否用了错误激活、损失是否为 log 空间 MSE 而评估在方差空间（Jensen 偏差）。

**Q5：重跑后 `features.csv` 哈希不同？**
不同 pandas/numpy 版本的浮点格式可能末位不同；只要 `verify_outputs.py` 通过、行数/关键列一致即可。若差异很大，检查是否把 `market_breadth` 的日期 dtype 或 `index_code` 前导零读错。

**Q6：`run_task4b.py` 说找不到 `task4_wf_state.npz`？**
先跑 `run_task4.py`，它会生成该文件；仓库已附带一份，可直接跑 4b。

**Q7：数据/结论能直接用于实盘吗？**
不能。本项目是研究/教学复现：样本外仅 10 年、单市场、单标的；相对 GARCH 不显著；2020–2025 优势消失；无交易成本/滑点/仓位约束。任何投资决策请自行独立判断。

---

## 6. 复现边界（没有包含什么）

- 2.2 GB 的原始 SQLite（含全 A 股 `stock_daily` 1476 万行）：不入库；主模型也不用它。
- PPT、演讲稿、审阅报告、答辩问答清单：属于课程汇报材料，**不纳入本公开仓库**；仓库只保留一份研究报告。
- MCS 检验、LSTM 5 种子重复实验：原研究计划中列出但未完成，报告已披露。
- 模型权重文件：未保存（`models/` 为空）；重跑脚本会重新训练。
