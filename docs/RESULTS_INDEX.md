# 结果索引（RESULTS INDEX）

本文件把 `report/research_report_csi300_volatility.pdf`、README、`figures/` 与 `output/` 里的 45 个 CSV 一一对应起来，方便查数、复核和引用。所有 CSV 均为 UTF-8 with BOM，可直接用 Excel / pandas 打开。

> 统一口径：QLIKE 越小越好；**线性堆叠 vs GARCH 不显著**（DM-Holm p=0.48–0.68）；**vs RV22 显著**（p=0.0006–0.0027）；优势集中在 2016–2019，2020–2025 打平。

---

## 1. 主结果（报告 §4）

### 1.1 样本外 QLIKE 主表：`output/task4_oos_qlike_pivot.csv`

| 模型 | h=1 | h=2 | h=3 | h=4 | h=5 |
|---|---:|---:|---:|---:|---:|
| 等权融合 | 1.23869 | 0.795399 | 0.611418 | 0.508779 | 0.449988 |
| 线性堆叠 | 1.23906 | 0.794972 | 0.610188 | 0.511634 | 0.453031 |
| GARCH(1,1) | 1.25496 | 0.809336 | 0.623555 | 0.523357 | 0.466857 |
| GJR-GARCH | 1.25613 | 0.810807 | 0.625080 | 0.524837 | 0.467971 |
| SARIMA | 1.26559 | 0.817996 | 0.633088 | 0.532094 | 0.471649 |
| 单XGBoost | 1.27706 | 0.835479 | 0.668629 | 0.546244 | 0.485906 |
| 单LSTM | 1.28943 | 0.844387 | 0.649902 | 0.541245 | 0.479687 |
| HAR-RV | 1.29358 | 0.845878 | 0.657157 | 0.554182 | 0.495780 |
| 随机游走(RV22) | 1.29830 | 0.855252 | 0.672330 | 0.572668 | 0.519641 |
| 历史均值 | 1.63437 | 1.177600 | 0.980851 | 0.868387 | 0.798413 |

对应详细评价表：`task4_oos_evaluation.csv`（含 MSE、QLIKE、按模型与步长、样本数）；逐日预测：`task4_oos_predictions.csv`。

### 1.2 DM 检验：`output/task4_dm_tests.csv`

- 方法：Diebold-Mariano，Newey-West HAC，滞后 `max(h-1, 5)`；对 8 个基准做 Holm 校正。
- 列：`h, 对比, DM, p_raw, lag, n, p_holm, 显著(5%,Holm)`。
- 关键值（线性堆叠作为被比较模型时）：

| 对比 | h=1 | h=2 | h=3 | h=4 | h=5 |
|---|---|---|---|---|---|
| vs GARCH(1,1)，p_holm | 0.56187 | 0.501958 | 0.482789 | 0.684148 | 0.585015 |
| vs RV22，p_holm | 0.0020699 | 0.0006816 | 0.0005803 | 0.0016890 | 0.0026815 |
| vs 单LSTM，p_holm | 0.108914 | 0.0306704 | 0.0146336 | 0.1816 | 0.1943 |
| vs 历史均值，p_holm | 1.78e-15 | 2.13e-14 | 2.74e-13 | 3.55e-11 | 1.67e-9 |

- 注意：h=2、h=3 时线性堆叠相对单 LSTM 显著（Holm p=0.031 / 0.015）；这是“堆叠优于单 LSTM”而非“优于 GARCH”。
- 有效配对数 n：2429（h=1）至 2425（h=5）。

### 1.3 分时段与逐年

| 文件 | 内容 |
|---|---|
| `task4_robust_subsample.csv` | 2016–2019（验证期）vs 2020–2025 的 QLIKE 汇总 |
| `task4_by_year.csv` | 逐年 QLIKE，用于看优势是否集中在某几年 |
| `task4_by_regime.csv` | 牛市 / 熊市 / 震荡市分段 QLIKE |
| `task4_crisis.csv` | 2008 / 2015 / 2020 危机期（各自用危机前数据训练） |

**分时段主结论**（`task4_robust_subsample.csv`）：

| 时段 | 线性堆叠 h=1/h=5 | GARCH h=1/h=5 | RV22 h=1/h=5 | 相对 GARCH |
|---|---|---|---|---|
| 2016–2019（n=975） | 1.1996 / 0.3541 | 1.2351 / 0.3927 | 1.2616 / 0.4078 | −2.9% / −9.8% |
| 2020–2025（n=1455） | 1.2655 / 0.5196 | 1.2683 / 0.5167 | 1.3229 / 0.5948 | −0.2% / +0.6% |

---

## 2. 消融与稳健性：`task4_ablation_*`、`task4_robust_*`、`task4_window_*`

| 文件 | 用途 | 关键结论 |
|---|---|---|
| `task4_ablation_stack.csv` | 移除 SARIMA / GARCH / LSTM 后的 QLIKE | 移除 LSTM 反而略好（h=5 0.4527 vs 完整 0.4530）；移除 GARCH 变差（0.4679） |
| `task4_ablation_lstm_features.csv` | 移除 LSTM 输入中的 GARCH 条件方差 / 量价特征 | 去掉 GARCH 输入后单 LSTM 反而更好 → 冗余/过拟合 |
| `task4_robust_proxy.csv` | 用 Parkinson 代替 RV 作为代理重算 QLIKE | 线性堆叠仍优于 GARCH（改善 13%–21%），绝对水平下降 |
| `task4_robust_floor.csv` | 方差下界 0.1% / 1% / 5% | 排序稳定，绝对 QLIKE 随下界变化约 70% |
| `task4_robust_subsample.csv` | 2016–2019 vs 2020–2025 | 优势集中在 2016–2019；2020–2025 与 GARCH 打平 |
| `task4_window_sensitivity.csv` | GARCH 扩张窗 / 滚动 5 年 / 滚动 8 年 | 差异 <1%；GARCH 长期方差确有漂移 |
| `task4_garch_longrun_drift.csv` | 每窗口 GARCH 长期方差 / 样本外实现均值 | 机制诊断：扩张窗长期方差被 2005–2015 高波动拖高 |
| `task4_stack_weights.csv` | 线性堆叠在线权重（每窗口、每 h） | h=1 平均 SARIMA 0.570 / GARCH 0.384 / LSTM 0.046；LSTM 权重随 h 仅 3%–6% |

---

## 3. 任务三（验证期：2016–2019）

| 文件 | 内容 |
|---|---|
| `task3_sarima_grid.csv` | SARIMA 网格搜索 AIC 表与定阶依据 |
| `task3_sarima_forecast_log.csv` | SARIMA 预测日志 / 拟合信息 |
| `task3_sarima_seasonal_diff_diag.csv` | 季节差分诊断（为何 D=0） |
| `task3_garch_fc_garch.csv` / `task3_garch_fc_gjr.csv` / `task3_garch_fc_best.csv` | GARCH / GJR 条件方差与样本外预测序列 |
| `task3_leverage_subsample.csv` | 杠杆项 γ 分样本（2005–2014 vs 2015–2025） |
| `task3_qlike_diagnostic.csv` | QLIKE 诊断（预测分布、极端值等） |
| `task3_stack_params.csv` | XGBoost 元学习器 / 线性堆叠参数 |
| `task3_valid_predictions.csv` | 验证期逐日预测（所有模型、h=1..5） |
| `task3_valid_evaluation.csv` | 验证期 QLIKE / MSE 评价表 |
| `task3_valid_qlike_pivot.csv` | 验证期 QLIKE 汇总（模型 × h） |

验证期关键数（`task3_valid_qlike_pivot.csv`）：

| 模型 | h=1 | h=2 | h=3 | h=4 | h=5 |
|---|---:|---:|---:|---:|---:|
| SARIMA | 1.2113 | 0.7562 | 0.5484 | 0.4287 | 0.3576 |
| 线性堆叠 | 1.2143 | 0.7616 | 0.5522 | 0.4404 | 0.3695 |
| 等权融合 | 1.2249 | 0.7695 | 0.5560 | 0.4436 | 0.3658 |
| GARCH(1,1) | 1.2547 | 0.8042 | 0.5939 | 0.4816 | 0.4134 |
| 单LSTM | 1.3154 | 0.8426 | 0.6083 | 0.5000 | 0.4025 |
| 混合堆叠（XGBoost 元学习器） | **2.4451** | 1.4087 | 0.6419 | 0.6338 | 0.5666 |

> 验证期是调参/模型选择期；正式样本外结论以 task4 为准。注意 XGBoost 元学习器在 h=1 的崩溃（2.445）是“融合层失败”的直接证据。

---

## 4. SHAP、杠杆横截面与 VaR（报告 §4.7–4.8）

| 文件 | 内容 | 关键结论 |
|---|---|---|
| `task5_shap_single_xgb.csv` | 单 XGBoost（35 特征）SHAP 平均 | 重要性 | `park_m` h=1 0.392（第二名 park_d 0.110 的 3.6 倍）；h=5 0.524 |
| `task5_meta_shap_importance.csv` | XGBoost 元学习器对各基模型的依赖 | 偏信 SARIMA / LSTM，与线性权重方向不一致 → 解释了元学习器失败 |
| `task5_meta_shap_by_regime.csv` | 不同波动状态下的元学习器 SHAP | 低/中/高波动状态下权重变化 |
| `task5_linear_weights.csv` | 单次切分（开发 2005–2015 / 验证 2016–2019）的线性堆叠权重 | h=5 GARCH 权重最高（约 0.61），与在线权重表（`task4_stack_weights.csv`）口径不同，勿混用 |
| `task5_regime_background.csv` | 牛/熊/震荡背景统计 | 震荡段累计收益 −33.8%，是“下跌中继”而非横盘 |
| `task5_regime_improvement.csv` | 各状态相对 GARCH / RV22 / 单LSTM 的改善 | 牛市 h=5 相对 GARCH +5.12%，震荡 h=1 −0.65% |
| `task5_leverage_crosssection.csv` | 5 只指数 GJR γ、p 值、半方差不对称比 | 比值 1.022→1.393 单调上升；γ 均不显著；创业板 −0.00081（p=0.948） |
| `task5_var_backtest.csv` | 95% / 99% VaR 击穿率、Kupiec 检验 | 95% 线性堆叠 4.57%（p=0.32，通过）；GARCH 3.58%（p=0.0007，过度保守）；99% 普遍失败 |

---

## 5. 任务二：描述统计与泄漏审计

| 文件 | 内容 |
|---|---|
| `task2_descriptive_stats.csv` | 均值、标准差、偏度、峰度、JB、ADF、Ljung-Box 等（含 `r`、`r2`、`rv1..5`、特征） |
| `task2_weekday.csv` / `task2_weekday_tests.csv` | 周内日效应（周一波动最高，但控制滞后结构后不显著） |
| `task2_leverage.csv` | 杠杆效应初步检验 |
| `task2_corr_spearman.csv` | 关键变量 Spearman 相关矩阵 |
| `task2_collinearity.csv` | 高共线特征对（`log_amount`–`turnover` 0.955） |
| `leak_audit_summary.csv` | T1–T4 + N1 总览：全部 PASS；T1 最大误差 4.34e-18；最大 |corr| 0.0686 |
| `leak_audit_truncation.csv` | 截断不变性逐截断点结果 |
| `leak_audit_future_corr.csv` | 特征与未来收益相关性明细 |
| `leak_audit_purge.csv` | Purge=5 行切分演示 |

---

## 6. 图表索引（`figures/`）

| 图 | 文件 | 对应报告位置 / 内容 |
|---|---|---|
| 图 1 | `fig1_timeseries.png` | §2.1 价格与已实现波动率（2005–2025，三次危机阴影） |
| 图 2 | `fig2_acf_pacf.png` | §2.2 收益率与收益平方 ACF/PACF（r 无自相关；r² 长记忆） |
| 图 3 | `fig3_weekday.png` | §2.3 周内日效应 |
| 图 4 | `fig4_corr_heatmap.png` | §2.4 关键变量 Spearman 相关矩阵 |
| 图 5 | `fig5_sarima_series.png` | §3.2 `log_v_d` 的 ACF/PACF、周内均值、时序 |
| 图 6 | `fig6_garch_condvol.png` | §3.3 GJR-GARCH 条件波动率 vs 已实现波动率 |
| 图 7 | `fig7_oos_linear_h1_h5.png` | §3.4 验证期样本外预测 vs 实现（h=1/5） |
| 图 8 | `fig8_qlike_comparison.png` | §3.5 验证期 QLIKE 对比（h=1/5） |
| 图 9 | `fig9_oos_qlike.png` | §4.1 样本外 QLIKE 对比（h=1/5） |
| 图 10 | `fig10_stack_weights.png` | §4.5 线性堆叠权重随窗口演化（h=1..5） |
| 图 11 | `fig11_cumulative_loss_diff.png` | §4.2 累计 QLIKE 损失差（vs GARCH / vs 单LSTM） |
| 图 12 | `fig12_shap_single_xgb.png` | §4.7 单 XGBoost SHAP 特征重要性 |
| 图 13 | `fig13_shap_dependence.png` | §4.7 SHAP 依赖图（park_m 等） |
| 图 14 | `fig14_meta_shap_vs_weights.png` | §4.5 元学习器 SHAP vs 线性权重 |
| 图 15 | `fig15_leverage_crosssection.png` | §4.8 杠杆项 γ 与半方差不对称比横截面 |
| 图 16 | `fig16_var_backtest.png` | §4.8 95%/99% VaR 击穿率 |

---

## 7. 图表复现脚本对照

| 图 | 生成脚本 | 备注 |
|---|---|---|
| fig1–fig4 | `src/descriptive_stats.py` | 描述统计主流程 |
| fig5–fig6 | `src/run_task3a.py` | SARIMA/GARCH 诊断 |
| fig7、fig8 | `src/run_task3b.py`（会输出多个 `fig7_oos_<模型>_h*.png`）；最终版 `fig7_oos_linear_h1_h5.png` 由 `src/redraw_figs.py` 生成 | 若重跑后想恢复仓库里的 16 图版式，跑 `python src/redraw_figs.py` |
| fig9–fig11 | `src/run_task4b.py` | 样本外 QLIKE、权重、累计损失差 |
| fig12–fig16 | `src/run_task5.py` | SHAP、杠杆横截面、VaR |

---

## 8. 快速复核命令

```bash
python src/verify_outputs.py
```

脚本会断言：QLIKE 主表的关键改善区间、DM-Holm 的“vs GARCH 不显著 / vs RV22 显著”、移除 LSTM 不劣化、95% VaR 的 Kupiec 通过情况、以及 45 个 CSV + 16 张图是否齐全。

> 报告 PDF 的 19 页里，表与图都来自本索引对应的 CSV / PNG；若你修改了输出表，请同步更新 README、`docs/RESULTS_INDEX.md` 与报告，避免“报告旧、结果新”。
