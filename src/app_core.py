# -*- coding: utf-8 -*-
"""
app_core.py —— Streamlit 共享加载器与预测辅助函数

用 st.cache_resource / st.cache_data 缓存模型、数据与指标，
避免页面每次交互都重新读文件、重新训练。
"""

from __future__ import annotations

import json
import streamlit as st

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src import config


@st.cache_resource
def load_model():
    """加载校准后的主模型（LightGBM + Isotonic）。"""
    import joblib

    return joblib.load(config.MODEL_FILE)


@st.cache_data
def load_clean() -> pd.DataFrame:
    """加载清洗后的数据集。"""
    import pandas as pd

    return pd.read_parquet(config.CLEAN_FILE)


@st.cache_data
def load_test() -> pd.DataFrame:
    """加载测试集快照（含预测概率）。"""
    import pandas as pd

    return pd.read_parquet(config.TEST_FILE, columns=["cardio", "prob"])


@st.cache_data
def load_cleaned_count() -> int:
    return json.loads(config.CLEAN_LOG_FILE.read_text(encoding="utf-8"))["cleaned_rows"]


@st.cache_data
def guideline_count() -> int:
    return sum(bool(line.strip()) for line in (config.KB_DIR / "guidelines.jsonl").read_text(
        encoding="utf-8").splitlines())


@st.cache_data
def load_metrics() -> dict:
    """加载模型指标表 JSON。"""
    return json.loads(config.METRICS_FILE.read_text(encoding="utf-8"))


@st.cache_data
def load_shap_importance() -> dict:
    """加载平均绝对 SHAP 贡献排序。"""
    f = config.MODEL_DIR / "shap_importance.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return {}


@st.cache_data
def data_summary() -> dict:
    """缓存入模特征的队列中位数与标准差，供个体偏离度对照复用。"""
    df = load_clean()
    feats = config.MODEL_FEATURES
    return {
        "medians": df[feats].median().to_dict(),
        "stds": df[feats].std().to_dict(),
    }


def build_input_row(values: dict) -> pd.DataFrame:
    """
    根据界面录入值构造模型输入行（严格按 MODEL_FEATURES 顺序）。
    values 包含界面原始录入字段，派生指标在此计算。
    """
    import pandas as pd

    bmi = values["weight"] / ((values["height"] / 100.0) ** 2)
    pulse_pressure = values["ap_hi"] - values["ap_lo"]
    map_bp = values["ap_lo"] + (values["ap_hi"] - values["ap_lo"]) / 3.0
    row = {
        "age_years": values["age"],
        "gender": values["gender"],
        "height": values["height"],
        "weight": values["weight"],
        "ap_hi": values["ap_hi"],
        "ap_lo": values["ap_lo"],
        "cholesterol": values["cholesterol"],
        "gluc": values["gluc"],
        "smoke": values["smoke"],
        "alco": values["alco"],
        "active": values["active"],
        "bmi": bmi,
        "pulse_pressure": pulse_pressure,
        "map": map_bp,
    }
    return pd.DataFrame([row])[config.MODEL_FEATURES]


def predict_prob(model, row: pd.DataFrame) -> float:
    """输出患病概率（0~1）。"""
    return float(model.predict_proba(row)[0, 1])


def risk_level(prob: float) -> str:
    """按展示阈值返回概率区间。"""
    for label, th in zip(reversed(config.RISK_LABELS), reversed(config.RISK_THRESHOLDS)):
        if prob >= th:
            return label
    return config.RISK_LABELS[0]


# 字段中文释义（“关于”页字段字典用）
FIELD_DICT = [
    ("age_years", "年龄（岁）", "由原始 age（单位：天）÷ 365.25 换算"),
    ("gender", "性别", "1 女 / 2 男"),
    ("height", "身高", "cm"),
    ("weight", "体重", "kg"),
    ("ap_hi", "收缩压", "mmHg"),
    ("ap_lo", "舒张压", "mmHg"),
    ("cholesterol", "胆固醇", "1 正常 / 2 偏高 / 3 很高"),
    ("gluc", "血糖", "1 正常 / 2 偏高 / 3 很高"),
    ("smoke", "吸烟", "0 否 / 1 是"),
    ("alco", "饮酒", "0 否 / 1 是"),
    ("active", "规律活动", "0 否 / 1 是"),
    ("bmi", "体质指数（派生）", "体重 kg / 身高 m²"),
    ("pulse_pressure", "脉压差（派生）", "收缩压 − 舒张压"),
    ("map", "平均动脉压（派生）", "舒张压 + 1/3 脉压差"),
]
