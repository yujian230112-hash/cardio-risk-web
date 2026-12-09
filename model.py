# -*- coding: utf-8 -*-
"""
model.py —— 模型训练、交叉验证、阈值选择与概率校准

流程：
  1. 读取清洗后数据，划分训练集 / 验证集 / 测试集（分层抽样）；
  2. 四个模型对照：逻辑回归、随机森林、XGBoost、LightGBM，5 折交叉验证；
  3. 主模型 LightGBM 做 isotonic 概率校准；
  4. 验证集上按 F2 分数选择分类阈值（优先保证召回，漏诊成本更高）；
  5. 测试集评估并保存模型对象、指标表、测试集快照；
  6. 生成 ROC/PR、混淆矩阵、校准曲线、模型对比雷达图。
"""

import json                       # 指标落盘
import joblib                     # 模型序列化
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    roc_auc_score, average_precision_score, fbeta_score, recall_score,
    precision_score, f1_score, brier_score_loss, confusion_matrix,
    roc_curve, precision_recall_curve,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src import config
from src.plot_style import std_layout


# ----------------------------------------------------------------------------
# 模型工厂：返回 {模型名: 未拟合估计器}
# ----------------------------------------------------------------------------
def build_models() -> dict:
    """构造四个对照模型（基线 + 三个提升/集成模型）。"""
    return {
        "逻辑回归": Pipeline([
            ("scaler", StandardScaler()),                       # 逻辑回归对量纲敏感，先标准化
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "随机森林": RandomForestClassifier(n_estimators=300, n_jobs=2, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            objective="binary:logistic", eval_metric="logloss",
            n_jobs=2, random_state=42,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=500, learning_rate=0.05, num_leaves=31,
            n_jobs=2, random_state=42, verbose=-1,
        ),
    }


def cross_validate_models(X: pd.DataFrame, y: pd.Series) -> dict:
    """对每个模型做 5 折分层交叉验证，返回各指标均值与标准差。"""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # 评估指标：AUC、F1、召回率、精确率、Brier（越低越好）
    scoring = {
        "auc": "roc_auc",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "brier": "neg_brier_score",   # sklearn 取负值，后面再转正
    }
    cv_result: dict = {}
    for name, model in build_models().items():
        scores = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=1)
        cv_result[name] = {
            metric: {
                "mean": round(float(np.mean(scores[f"test_{metric}"])) * (-1 if metric == "brier" else 1), 4),
                "std": round(float(np.std(scores[f"test_{metric}"])), 4),
            }
            for metric in scoring
        }
        cv_result[name]["fit_seconds"] = {
            "mean": round(float(np.mean(scores["fit_time"])), 3),
            "std": round(float(np.std(scores["fit_time"])), 3),
        }
    return cv_result


def choose_threshold(y_val: np.ndarray, prob_val: np.ndarray) -> tuple[float, dict]:
    """
    在验证集上扫描阈值，选择 F2 最大的点（beta=2，更看重召回，降低漏诊）；
    若所有点召回都 <0.80，则退回 F1 最大点。返回阈值与对应指标。
    """
    candidates = []
    for step in range(10, 90, 2):
        threshold = step / 100
        pred = prob_val >= threshold
        candidates.append({
            "threshold": threshold,
            "recall": recall_score(y_val, pred, zero_division=0),
            "precision": precision_score(y_val, pred, zero_division=0),
            "f1": f1_score(y_val, pred, zero_division=0),
            "f2": fbeta_score(y_val, pred, beta=2, zero_division=0),
        })
    eligible = [point for point in candidates if point["recall"] >= 0.80]
    metric = "f2" if eligible else "f1"
    best = max(eligible or candidates, key=lambda point: point[metric])
    return best["threshold"], {key: round(float(value), 4) for key, value in best.items()}


# ----------------------------------------------------------------------------
# 模型评估配图
# ----------------------------------------------------------------------------
def plot_roc_pr(X_test, y_test, models_fitted: dict) -> go.Figure:
    """ROC 曲线 + PR 曲线双面板，叠加四个模型。"""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("ROC 曲线", "PR 曲线"))
    for name, model in models_fitted.items():
        prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        prec, rec, _ = precision_recall_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        ap = average_precision_score(y_test, prob)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} AUC={auc:.3f}", mode="lines",
                                 line=dict(width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=rec, y=prec, name=f"{name} AP={ap:.3f}", mode="lines",
                                 line=dict(width=2)), row=1, col=2)
    fig.update_xaxes(title_text="假阳性率", row=1, col=1)
    fig.update_yaxes(title_text="真阳性率", row=1, col=1)
    fig.update_xaxes(title_text="召回率", row=1, col=2)
    fig.update_yaxes(title_text="精确率", row=1, col=2)
    std_layout(fig, "模型 ROC / PR 对比")
    return fig


def plot_confusion(y_test: np.ndarray, pred: np.ndarray) -> go.Figure:
    """混淆矩阵热力图。"""
    cm = confusion_matrix(y_test, pred)
    fig = go.Figure(go.Heatmap(
        z=cm, text=cm, texttemplate="%{text}",
        x=["预测未患病", "预测患病"], y=["实际未患病", "实际患病"],
        colorscale="Blues", colorbar=dict(title="人数"),
    ))
    std_layout(fig, "混淆矩阵（测试集）")
    return fig


def plot_reliability(y_test: np.ndarray, prob: np.ndarray, raw_prob=None) -> go.Figure:
    """在同一测试集上比较校准前后，各点为非空概率区间。"""
    fig = go.Figure()
    series = [("校准后", prob)]
    if raw_prob is not None:
        series.insert(0, ("校准前", raw_prob))
    for name, probabilities in series:
        actual, predicted = calibration_curve(y_test, probabilities, n_bins=10)
        brier = brier_score_loss(y_test, probabilities)
        fig.add_scatter(x=predicted, y=actual, mode="lines+markers", name=f"{name} · Brier {brier:.4f}")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="理想对角线",
                    line=dict(color="gray", dash="dash", width=1.2))
    std_layout(fig, "测试集 · 校准前后可靠性", "箱内平均模型概率", "箱内标签阳性比例")
    return fig


def uncalibrated_probability(model, X: pd.DataFrame) -> np.ndarray:
    """使用同一批底层估计器的平均概率，避免把模型差异混入校准比较。"""
    return np.mean([fold.estimator.predict_proba(X)[:, 1]
                    for fold in model.calibrated_classifiers_], axis=0)


def main() -> None:
    # 1) 读取清洗后数据
    df = pd.read_parquet(config.CLEAN_FILE)
    X = df[config.MODEL_FEATURES]
    y = df[config.TARGET]

    # 2) 划分：先分出 20% 测试集，再从训练集分出 20% 验证集做阈值选择
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=42)

    # 3) 交叉验证对照（在完整训练集上跑 5 折）
    cv_result = cross_validate_models(X_train, y_train)

    # 4) 主模型：LightGBM + isotonic 概率校准，在训练子集上拟合
    base_lgbm = LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=31,
        n_jobs=2, random_state=42, verbose=-1,
    )
    calibrated = CalibratedClassifierCV(base_lgbm, method="isotonic", cv=3)
    calibrated.fit(X_tr, y_tr)

    # 5) 验证集选阈值（F2，优先召回）
    prob_val = calibrated.predict_proba(X_val)[:, 1]
    threshold, thr_metrics = choose_threshold(y_val.values, prob_val)

    # 6) 测试集评估
    prob_test = calibrated.predict_proba(X_test)[:, 1]
    pred_test = (prob_test >= threshold).astype(int)
    final_metrics = {
        "model": "LightGBM + Isotonic 校准",
        "threshold": threshold,
        "auc": round(float(roc_auc_score(y_test, prob_test)), 4),
        "ap": round(float(average_precision_score(y_test, prob_test)), 4),
        "f1": round(float(f1_score(y_test, pred_test)), 4),
        "recall": round(float(recall_score(y_test, pred_test)), 4),
        "precision": round(float(precision_score(y_test, pred_test)), 4),
        "brier": round(float(brier_score_loss(y_test, prob_test)), 4),
        "confusion": confusion_matrix(y_test, pred_test).tolist(),
        "threshold_metrics": thr_metrics,
    }

    # 7) 特征重要性（用校准前底层 LGBM 的 gain）
    # CalibratedClassifierCV 内含多个克隆模型，取第一个估计器的重要性做展示
    inner = calibrated.calibrated_classifiers_[0].estimator
    importance = dict(zip(config.MODEL_FEATURES, inner.feature_importances_.tolist()))

    # 8) 保存模型、指标、测试集快照
    joblib.dump(calibrated, config.MODEL_FILE)
    metrics = {
        "n_development": int(len(X_train)), "n_train": int(len(X_tr)), "n_val": int(len(X_val)), "n_test": int(len(X_test)),
        "cv": cv_result, "final": final_metrics, "feature_importance": importance,
    }
    config.METRICS_FILE.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    test_snapshot = X_test.copy()
    test_snapshot["cardio"] = y_test.values
    test_snapshot["prob"] = prob_test
    test_snapshot["prob_raw"] = uncalibrated_probability(calibrated, X_test)
    test_snapshot.to_parquet(config.TEST_FILE, index=False)

    # 9) 控制台输出关键指标
    print("交叉验证 AUC：", {k: v["auc"]["mean"] for k, v in cv_result.items()})
    print("测试集指标：", json.dumps(final_metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
