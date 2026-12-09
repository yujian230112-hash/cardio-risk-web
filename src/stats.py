# -*- coding: utf-8 -*-
"""
stats.py —— 统计显著性检验

包含：
  1) 类别变量 × 是否患病：卡方检验 + Cramér's V 效应量；
  2) 连续变量组间比较：Mann-Whitney U 检验（不要求正态分布）；
  3) 分组患病率与 Wilson 95% 置信区间。
结果写入 data/processed/stats_results.json，供报告引用。
"""

import json                       # 结果落盘
import numpy as np                # 数值计算
import pandas as pd               # 表格处理

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src import config


def cramers_v(chi2: float, n: int, r: int, c: int) -> float:
    """
    计算 Cramér's V 效应量：在 0~1 之间衡量关联强度，
    比单纯看 p 值更能反映变量关联的强弱。
    """
    # 自由度校正：phi² / min(r-1, c-1)
    phi2 = chi2 / n
    v = np.sqrt(phi2 / min(r - 1, c - 1)) if min(r - 1, c - 1) > 0 else 0.0
    return round(float(v), 4)


def chi_square_table(df: pd.DataFrame) -> list[dict]:
    """对每个类别变量做卡方检验，返回结果列表。"""
    from scipy import stats

    rows: list[dict] = []
    for col in config.CAT_COLS:
        # 构造列联表：行=变量取值，列=是否患病
        contingency = pd.crosstab(df[col], df[config.TARGET])
        # 卡方检验（不使用 Yates 连续性校正，样本量充足）
        chi2, p, dof, _ = stats.chi2_contingency(contingency, correction=False)
        # 效应量 Cramér's V
        v = cramers_v(chi2, len(df), *contingency.shape)
        # 两组患病率（用于报告里写方向）
        rate = df.groupby(col)[config.TARGET].mean().round(4).to_dict()
        rows.append({
            "feature": col,
            "chi2": round(float(chi2), 3),
            "p_value": float(p),
            "cramers_v": v,
            "group_prevalence": {str(k): round(float(val), 4) for k, val in rate.items()},
        })
    # 按 p 值升序（越显著越靠前）
    rows.sort(key=lambda x: x["p_value"])
    return rows


def mannwhitney_table(df: pd.DataFrame) -> list[dict]:
    """对每个连续变量做患病组 vs 未患病组的 Mann-Whitney U 检验。"""
    from scipy import stats

    rows: list[dict] = []
    group0 = df[df[config.TARGET] == 0]
    group1 = df[df[config.TARGET] == 1]
    for col in config.NUM_COLS:
        # 两组样本
        x0 = group0[col].dropna().values
        x1 = group1[col].dropna().values
        # Mann-Whitney U：非参数检验，不要求正态分布
        u, p = stats.mannwhitneyu(x0, x1, alternative="two-sided")
        rows.append({
            "feature": col,
            "median_0": round(float(np.median(x0)), 3),
            "median_1": round(float(np.median(x1)), 3),
            "u_statistic": round(float(u), 3),
            "p_value": float(p),
        })
    rows.sort(key=lambda x: x["p_value"])
    return rows


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 二项比例置信区间，样本量不大时比正态近似更稳。"""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    margin = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)


def prevalence_by(df: pd.DataFrame, col: str) -> list[dict]:
    """按指定分组变量统计患病率、样本量与 Wilson 95% 置信区间。"""
    rows: list[dict] = []
    for key, sub in df.groupby(col, dropna=False):
        n = len(sub)
        k = int(sub[config.TARGET].sum())
        lo, hi = wilson_ci(k, n)
        rows.append({
            "group": str(key),
            "n": n,
            "cases": k,
            "prevalence": round(k / n, 4) if n else 0.0,
            "ci_low": lo,
            "ci_high": hi,
        })
    return rows


def run_stats(df: pd.DataFrame) -> dict:
    """汇总全部统计结果并落盘 JSON。"""
    result = {
        "chi_square": chi_square_table(df),
        "mannwhitney": mannwhitney_table(df),
        "prevalence": {
            "bp_category": prevalence_by(df, "bp_category"),
            "bmi_level": prevalence_by(df, "bmi_level"),
            "age_group": prevalence_by(df, "age_group"),
            "cholesterol": prevalence_by(df, "cholesterol"),
            "gluc": prevalence_by(df, "gluc"),
        },
    }
    # 写入 processed 目录，编码保留中文
    config.CLEAN_LOG_FILE.parent.joinpath("stats_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    # 直接运行时：读取清洗后数据并跑一遍统计
    clean = pd.read_parquet(config.CLEAN_FILE)
    res = run_stats(clean)
    print("卡方检验显著变量：", [r["feature"] for r in res["chi_square"][:3]])
    print("Mann-Whitney 显著变量：", [r["feature"] for r in res["mannwhitney"][:3]])
