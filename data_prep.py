# -*- coding: utf-8 -*-
"""
data_prep.py —— 数据清洗与特征工程

流程：
  1. 读取原始 cardio_train.csv（分号分隔）；
  2. 自动判别 age 单位（天 / 岁），换算为年龄（岁）；
  3. 按生理区间过滤异常血压、身高、体重；
  4. 去除完全重复记录；
  5. 构造衍生指标：BMI、脉压差、平均动脉压、血压分级、BMI 分级、年龄段；
  6. 保存清洗后 parquet 与清洗日志 JSON。

可独立运行：python scripts/01_clean.py
"""

import json                       # 写清洗日志
import numpy as np                # 数值运算
import pandas as pd               # 表格处理

import sys
sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from src import config            # 导入全局配置


def load_raw() -> pd.DataFrame:
    """读取原始数据集，分号分隔。"""
    # 数据集表头为 id, age, gender, ... cardio
    df = pd.read_csv(config.RAW_FILE, sep=";")
    return df


def detect_and_convert_age(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    判别 age 的单位并换算为岁。
    原始数据中 age 以“天”记录（取值约 10798~23713）；
    若最大值 > 100，判定为“天”，除以 365.25 后四舍五入为整岁；否则视为已是岁。
    返回处理后的 DataFrame 与单位说明字符串。
    """
    if df["age"].max() > 100:
        # 单位为天：1 年按 365.25 天换算
        df["age_years"] = (df["age"] / 365.25).round().astype(int)
        unit_note = "原始 age 单位为天，已按 365.25 天/年换算为岁"
    else:
        # 单位已是岁，直接复制
        df["age_years"] = df["age"].round().astype(int)
        unit_note = "原始 age 单位为岁，未做换算"
    return df, unit_note


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """构造衍生指标与分级标签。"""
    # BMI = 体重(kg) / 身高(m) 的平方
    df["bmi"] = df["weight"] / ((df["height"] / 100.0) ** 2)

    # 脉压差 = 收缩压 - 舒张压，反映动脉硬化程度
    df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]

    # 平均动脉压 MAP = 舒张压 + 1/3 × 脉压差
    df["map"] = df["ap_lo"] + (df["ap_hi"] - df["ap_lo"]) / 3.0

    # 血压分级（依据《中国高血压防治指南》口径，取收缩压/舒张压中较高一档）
    df["bp_category"] = [classify_bp(sys_bp, dia_bp) for sys_bp, dia_bp in zip(df["ap_hi"], df["ap_lo"])]

    # BMI 分级（中国成人标准：偏瘦 <18.5；正常 18.5~23.9；超重 24~27.9；肥胖 ≥28）
    df["bmi_level"] = pd.cut(
        df["bmi"],
        bins=[-np.inf, 18.5, 24.0, 28.0, np.inf],
        labels=["偏瘦", "正常", "超重", "肥胖"],
        right=False,  # 区间左闭右开，24.0 归入超重
    )

    # 年龄段分组，便于可视化与统计
    df["age_group"] = pd.cut(
        df["age_years"],
        bins=[-np.inf, 39, 49, 59, np.inf],
        labels=["40 岁以下", "40-49 岁", "50-59 岁", "60 岁及以上"],
        right=True,
    )
    return df


def classify_bp(sys_bp: float, dia_bp: float) -> str:
    """按收缩压与舒张压判定成人诊室血压分级，取较高一档。"""
    # 3 级高血压：收缩压 ≥180 或 舒张压 ≥110
    if sys_bp >= 180 or dia_bp >= 110:
        return "3 级高血压"
    # 2 级高血压：160~179 或 100~109
    if sys_bp >= 160 or dia_bp >= 100:
        return "2 级高血压"
    # 1 级高血压：140~159 或 90~99
    if sys_bp >= 140 or dia_bp >= 90:
        return "1 级高血压"
    # 正常高值：120~139 或 80~89
    if sys_bp >= 120 or dia_bp >= 80:
        return "正常高值"
    # 其余为正常血压
    return "正常血压"


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    执行清洗，返回清洗后 DataFrame 与清洗日志。
    日志记录每一步剔除的行数，便于报告中写“清洗前后对比”。
    """
    log: dict = {"raw_rows": len(df)}          # 原始行数
    reasons: dict[str, int] = {}               # 各规则剔除计数

    # 1) 年龄单位换算
    df, age_note = detect_and_convert_age(df)
    log["age_unit_note"] = age_note

    # 2) 血压生理区间过滤：收缩压 90~250，舒张压 40~150，且收缩压 > 舒张压
    mask_bp = (
        df["ap_hi"].between(90, 250)
        & df["ap_lo"].between(40, 150)
        & (df["ap_hi"] > df["ap_lo"])
    )
    reasons["血压异常（区间越界或舒张压≥收缩压）"] = int((~mask_bp).sum())
    df = df[mask_bp].copy()

    # 3) 身高 120~220 cm，体重 30~200 kg
    mask_hw = df["height"].between(120, 220) & df["weight"].between(30, 200)
    reasons["身高/体重越界"] = int((~mask_hw).sum())
    df = df[mask_hw].copy()

    # 4) 去除除 id 外完全重复的记录
    dup_cols = [c for c in df.columns if c != "id"]
    before = len(df)
    df = df.drop_duplicates(subset=dup_cols, keep="first").copy()
    reasons["完全重复记录"] = before - len(df)

    # 5) 构造衍生特征
    df = derive_features(df)

    # 类型规整：分级标签转为字符串，避免分类问题
    df["bmi_level"] = df["bmi_level"].astype(str)
    df["age_group"] = df["age_group"].astype(str)

    log["cleaned_rows"] = len(df)
    log["dropped_rows"] = log["raw_rows"] - len(df)
    log["drop_reasons"] = reasons
    log["target_distribution"] = df["cardio"].value_counts().to_dict()
    log["derived_features"] = ["bmi", "pulse_pressure", "map", "bp_category", "bmi_level", "age_group"]
    return df, log


def main() -> None:
    """主流程：读取 → 清洗 → 保存 parquet 与日志。"""
    raw = load_raw()
    cleaned, log = clean(raw)

    # 保存清洗后数据（parquet 体积小、读写快、保留类型）
    cleaned.to_parquet(config.CLEAN_FILE, index=False)
    # 保存清洗日志（JSON，供报告与系统“关于”页引用）
    config.CLEAN_LOG_FILE.write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 控制台打印关键信息，便于核对
    print(f"原始行数：{log['raw_rows']}")
    print(f"清洗后行数：{log['cleaned_rows']}（剔除 {log['dropped_rows']} 行）")
    print(f"年龄说明：{log['age_unit_note']}")
    print(f"标签分布：{log['target_distribution']}")
    print(f"清洗后字段：{list(cleaned.columns)}")


if __name__ == "__main__":
    main()
