# -*- coding: utf-8 -*-
"""
================================================================================
任务二 · 数据工程（2/3）：前视偏差 / 数据泄漏审计
================================================================================
目的  不是"我看了代码觉得没问题"，而是用可执行测试把泄漏抓出来。
       泄漏(snooping / look-ahead bias)的特点是**静默**：它不报错，
       只会让模型在样本外表现异常好、或在样本内好得不像话。

本脚本四组测试，从弱到强：
  T1  目标对齐断言         —— 手工重算 RV，逐元素比对（抓 shift 方向写反）
  T2  截断不变性测试(最强) —— 用"只到 T 日为止的数据"重建特征，
                              若 t<=T 的特征值发生任何变化，说明该特征用到了 >T 的信息
  T3  未来收益污染扫描     —— 每个特征与 r_{t+1} 的符号相关性是否异常
  T4  Purge 切分演示       —— h 步重叠目标如何污染训练/测试边界，以及如何切干净
  N1  负对照(证明测试有效) —— 故意做一个全样本标准化，看 T2 能不能抓到

输出  output/leak_audit.csv      审计明细
      控制台 PASS/FAIL 报告
================================================================================
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# 把 src/ 加入 import 路径，以便复用 build_features 里的构特征函数
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_features import (  # noqa: E402  延迟导入（必须在 sys.path 修改之后）
    DB_PATH, HORIZONS, INDEX_CODE,
    add_features, add_returns, add_targets, load_raw,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 与建模完全一致的特征列清单（顺序固定，供审计与后续模型共用）
RAW_COLS = {"date", "open", "high", "low", "close", "volume", "amount",
            "turnover_pct", "pct_chg", "up_count", "down_count",
            "flat_count", "total_traded"}
TARGET_COLS = {f"rv{h}" for h in HORIZONS} | {f"park{h}" for h in HORIZONS}


def feature_columns(df: pd.DataFrame) -> list[str]:
    """返回特征列名：排除原始列与目标列，剩下的就是要进模型的特征。"""
    return [c for c in df.columns if c not in RAW_COLS and c not in TARGET_COLS]


def pipeline(raw: pd.DataFrame) -> pd.DataFrame:
    """把原始表跑一遍完整构特征流程（不打印，供截断测试反复调用）。"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):   # 吞掉内部的 print，避免刷屏
        d = add_returns(raw)
        d = add_targets(d)
        d = add_features(d)
    return d


# ==============================================================================
# T1  目标对齐断言
# ==============================================================================
def test_target_alignment(df: pd.DataFrame) -> tuple[bool, str]:
    """手工重算 RV_{h,t}，与向量化实现逐元素比对。

    为什么要有这个测试：
      RV 的向量化写法（rolling(h).sum().shift(-h)）极易写成
      rolling(h).sum().shift(1) 或 shift(-(h-1))，差一行就变成"用过去预测过去"。
      手工重算是最直接的证伪方式。
    """
    r2 = (df["r"] ** 2).to_numpy()          # 收益平方数组
    n = len(df)
    rng = np.random.default_rng(42)          # 固定种子，测试可复现
    # 随机抽 200 个起点做逐元素比对（含样本尾部边界）
    idxs = np.concatenate([rng.integers(0, n - 6, 200), np.arange(n - 6, n - 1)])

    max_err = 0.0
    for h in HORIZONS:
        for t in idxs:
            if t + h >= n:                   # 越界跳过
                continue
            manual = r2[t + 1: t + h + 1].sum()   # 手工：r2_{t+1} .. r2_{t+h}
            vec = df[f"rv{h}"].iloc[t]           # 向量化结果
            if pd.isna(vec):
                continue
            max_err = max(max_err, abs(manual - vec))

    ok = max_err < 1e-14
    return ok, f"逐元素最大误差 {max_err:.2e}（阈值 1e-14）→ {'PASS' if ok else 'FAIL'}"
    # 说明：浮点求和顺序不同会带来 1e-18 量级差异，1e-14 是安全的严格阈值


# ==============================================================================
# T2  截断不变性测试（核心测试）
# ==============================================================================
def test_truncation_invariance(raw: pd.DataFrame, full: pd.DataFrame,
                               cutoffs: list[str]) -> tuple[bool, pd.DataFrame]:
    """对若干截断日 T，只用 date<=T 的数据重建特征，比对 t<=T 的特征值。

    逻辑：合法特征在 t 时刻只依赖 <=t 的数据。若我们把数据集截断在 T，
    对任意 t<=T，该特征必须算出**完全相同**的值。
    一旦用了未来信息（全样本标准化、全样本分位数、未来信息填充等），
    截断后数值必然变化 → 测试 FAIL。

    为什么这是最强的测试：
      它不关心代码长什么样，只检验"信息是否守恒"。任何形式的前视偏差
      最终都会违反截断不变性。
    """
    feat_cols = feature_columns(full)
    rows = []
    all_ok = True

    for cut in cutoffs:
        cut_ts = pd.Timestamp(cut)
        trunc_raw = raw[raw["date"] <= cut_ts].copy()
        trunc = pipeline(trunc_raw)
        trunc.index = trunc["date"]        # 用日期对齐，避免行号错位
        full_idx = full.set_index("date")

        # 只比较两边都有值的单元格
        common_idx = trunc.index
        diffs = {}
        for c in feat_cols:
            a = full_idx.loc[common_idx, c].to_numpy(dtype=float)
            b = trunc[c].to_numpy(dtype=float)
            mask = ~(np.isnan(a) | np.isnan(b))
            if mask.sum() == 0:
                continue
            # 相对误差 + 绝对误差双判据（避免极小值处相对误差爆炸）
            abs_err = np.abs(a[mask] - b[mask])
            rel_err = abs_err / np.maximum(np.abs(a[mask]), 1e-12)
            diffs[c] = (float(abs_err.max()), float(rel_err.max()))

        # 判定：绝对误差 > 1e-10 且 相对误差 > 1e-8 视为发生变化
        bad = {c: v for c, v in diffs.items() if v[0] > 1e-10 and v[1] > 1e-8}
        status = "PASS" if not bad else "FAIL"
        all_ok &= not bad
        rows.append({
            "截断日": cut, "比较行数": len(common_idx),
            "比较特征数": len(diffs), "异常特征数": len(bad),
            "异常特征": ",".join(list(bad)[:8]) if bad else "",
            "结果": status,
        })
        print(f"  [T2] 截断至 {cut}: {len(common_idx)} 行 × {len(diffs)} 特征 → {status}"
              + (f" | 异常: {list(bad)[:5]}" if bad else ""))

    return all_ok, pd.DataFrame(rows)


# ==============================================================================
# T3  未来收益污染扫描
# ==============================================================================
def test_future_return_contamination(df: pd.DataFrame,
                                     threshold: float = 0.15) -> tuple[bool, pd.DataFrame]:
    """计算每个特征与【次日带符号收益 r_{t+1}】的相关系数。

    为什么用带符号收益而不是 |r|：
      波动率特征与 |r_{t+1}| 高度相关是**应该的**（那就是它要预测的东西）；
      但带符号收益 r_{t+1} 的方向在 t 时刻不可预知，任何特征与它的相关系数
      显著非零，都可能意味着未来收益信息被泄漏进了特征。

    局限（必须诚实说明）：
      这是弱测试。即使 |corr| 很小也不能证明无泄漏（例如泄漏的方式是
      "只泄漏极端日的符号"，线性相关依然接近 0）。它的价值在于抓低级错误。
    """
    fwd_r = df["r"].shift(-1)                  # r_{t+1}，在 t 时刻不可知
    rows = []
    for c in feature_columns(df):
        sub = pd.concat([df[c], fwd_r], axis=1).dropna()
        if len(sub) < 100:
            continue
        corr = float(np.corrcoef(sub.iloc[:, 0], sub.iloc[:, 1])[0, 1])
        rows.append({"特征": c, "corr_with_r_next": corr, "abs_corr": abs(corr)})

    res = pd.DataFrame(rows).sort_values("abs_corr", ascending=False)
    bad = res[res["abs_corr"] > threshold]
    ok = len(bad) == 0
    print(f"  [T3] 特征与 r_(t+1) 的符号相关：最大 |corr| = {res['abs_corr'].max():.4f}"
          f"（阈值 {threshold}）→ {'PASS' if ok else 'FAIL: ' + str(bad['特征'].tolist()[:5])}")
    return ok, res


# ==============================================================================
# T4  Purge 切分演示：h 步重叠目标的边界污染
# ==============================================================================
def test_purge_split(df: pd.DataFrame, split_date: str = "2020-12-31") -> pd.DataFrame:
    """演示"目标重叠"如何污染训练/测试边界，并给出正确切法。

    问题：RV_{h,t} = sum_{i=1..h} r_{t+i}^2。
      若训练集止于 2020-12-31，则训练集最后 h 行的目标分别用到了
      2021-01-04 起的收益，而这些收益同时构成测试集的特征。
      → 训练集的标签里含有测试期的信息，等价于"提前看过答案"。
      这就是金融时序里著名的 purged split 问题（López de Prado）。

    正确切法：
      · purge：训练集末尾丢掉 h 行（对 h=max(HORIZONS)=5 统一丢 5 行最省事）
      · embargo（可选）：测试集开头再空出若干行，防止特征窗口重叠造成的残余相关
    """
    split_ts = pd.Timestamp(split_date)
    train = df[df["date"] <= split_ts]
    test = df[df["date"] > split_ts]

    rows = []
    for h in HORIZONS:
        # 训练集最后 h 行：其目标窗口越过切分点
        contaminated = train.tail(h)
        spill_end = train["date"].iloc[-1] + pd.offsets.BDay(h)  # 粗略估计溢出终点
        rows.append({
            "h": h,
            "训练集行数": len(train),
            "测试集行数": len(test),
            "被污染的训练行数": h,
            "purge 后训练行数": len(train) - h,
            "溢出的目标最远到达": str(spill_end.date()),
            "是否越过切分日": "是",
        })
    res = pd.DataFrame(rows)
    print("  [T4] h 步目标的边界污染（split = %s）:" % split_date)
    print(res.to_string(index=False))
    print(f"  [T4] 结论：训练集必须 purge 掉最后 {max(HORIZONS)} 行"
          f"（按最大 h 统一处理）。本项目的切分函数会用这个规则。")
    return res


# ==============================================================================
# N1  负对照：故意做一次全样本标准化，验证 T2 能抓到
# ==============================================================================
def negative_control(raw: pd.DataFrame, cut: str = "2015-12-31") -> bool:
    """故意制造一个典型泄漏（全样本 z-score），看 T2 的机制是否能识别。

    这是"测试的测试"：如果负对照都抓不到，说明审计脚本本身失效，
    前面所有 PASS 都不可信。
    """
    cut_ts = pd.Timestamp(cut)
    full = pipeline(raw)
    feat_cols = feature_columns(full)

    # ---- 泄漏做法：用整个样本的均值/标准差标准化 ----
    leaky_full = full.copy()
    leaky_full[feat_cols] = (leaky_full[feat_cols] - leaky_full[feat_cols].mean()) \
        / leaky_full[feat_cols].std().replace(0, np.nan)

    # ---- 截断后再用"当时可见样本"标准化 ----
    trunc = pipeline(raw[raw["date"] <= cut_ts]).set_index("date")
    trunc[feat_cols] = (trunc[feat_cols] - trunc[feat_cols].mean()) \
        / trunc[feat_cols].std().replace(0, np.nan)

    leaky_full_idx = leaky_full.set_index("date")
    common = trunc.index
    changed = 0
    for c in feat_cols:
        a = leaky_full_idx.loc[common, c].to_numpy(dtype=float)
        b = trunc[c].to_numpy(dtype=float)
        mask = ~(np.isnan(a) | np.isnan(b))
        if mask.sum() == 0:
            continue
        if np.abs(a[mask] - b[mask]).max() > 1e-8:
            changed += 1

    detected = changed > 0
    print(f"  [N1] 负对照（全样本标准化）：{changed}/{len(feat_cols)} 个特征"
          f"被 T2 判定为发生变化 → {'成功检出泄漏 ✓' if detected else '未能检出 ✗（审计失效）'}")
    return detected


# ==============================================================================
# 主流程
# ==============================================================================
def main() -> None:
    print("=" * 74)
    print("任务二 · 泄漏审计")
    print("=" * 74)

    raw = load_raw(DB_PATH, INDEX_CODE)
    df = pipeline(raw)
    print(f"[准备] 数据 {len(df)} 行 × {len(df.columns)} 列，"
          f"特征 {len(feature_columns(df))} 个\n")

    results = []

    print("[T1] 目标对齐断言（抓 shift 方向错误）")
    ok1, msg1 = test_target_alignment(df)
    print(f"  [T1] {msg1}\n")
    results.append({"测试": "T1 目标对齐", "结果": "PASS" if ok1 else "FAIL", "说明": msg1})

    print("[T2] 截断不变性测试（最强，抓任何形式的前视偏差）")
    ok2, det2 = test_truncation_invariance(
        raw, df, ["2010-06-30", "2015-12-31", "2020-06-30", "2023-12-29"])
    print()
    results.append({"测试": "T2 截断不变性", "结果": "PASS" if ok2 else "FAIL",
                    "说明": f"{len(det2)} 个截断点全部无变化" if ok2 else "存在异常特征"})

    print("[T3] 未来收益污染扫描（弱测试，抓低级错误）")
    ok3, det3 = test_future_return_contamination(df)
    print()
    results.append({"测试": "T3 未来收益污染", "结果": "PASS" if ok3 else "FAIL",
                    "说明": f"最大 |corr| = {det3['abs_corr'].max():.4f}"})

    print("[T4] Purge 切分边界污染演示")
    det4 = test_purge_split(df)
    print()
    results.append({"测试": "T4 Purge 切分", "结果": "已演示",
                    "说明": f"训练集需 purge 最后 {max(HORIZONS)} 行"})

    print("[N1] 负对照：验证审计脚本本身有效")
    ok_n1 = negative_control(raw)
    results.append({"测试": "N1 负对照", "结果": "PASS" if ok_n1 else "FAIL",
                    "说明": "全样本标准化被成功检出" if ok_n1 else "审计失效"})
    print()

    # ---- 汇总 ----
    summary = pd.DataFrame(results)
    print("=" * 74)
    print("审计汇总")
    print("=" * 74)
    print(summary.to_string(index=False))

    all_pass = ok1 and ok2 and ok3 and ok_n1
    print("\n最终判定:", "全部通过 ✓ —— 特征与目标的时间对齐可安全进入建模"
          if all_pass else "存在 FAIL —— 必须先修复再建模")

    # ---- 落盘 ----
    summary.to_csv(OUT_DIR / "leak_audit_summary.csv", index=False, encoding="utf-8-sig")
    det2.to_csv(OUT_DIR / "leak_audit_truncation.csv", index=False, encoding="utf-8-sig")
    det3.to_csv(OUT_DIR / "leak_audit_future_corr.csv", index=False, encoding="utf-8-sig")
    det4.to_csv(OUT_DIR / "leak_audit_purge.csv", index=False, encoding="utf-8-sig")
    print(f"[输出] 审计明细已写入 {OUT_DIR}")


if __name__ == "__main__":
    main()
