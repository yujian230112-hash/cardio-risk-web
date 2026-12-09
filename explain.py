# -*- coding: utf-8 -*-
"""
explain.py —— SHAP 可解释性分析

内容：
  1) 全局归因：SHAP 蜂群图、特征平均绝对贡献条形图、收缩压依赖图；
  2) 个体归因：对一个高风险样本生成瀑布图；
  3) 输出平均绝对 SHAP 值 JSON，供报告与系统展示。
说明：校准器只做概率映射，归因在其底层 LightGBM 估计器上计算。
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src import config

# 中文字体与负号显示设置（避免 SHAP 图中文乱码、负号变方块）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
# 标题与坐标轴文字加粗、字号规范，保证静态图清晰
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.linewidth"] = 1.2


def _load_model():
    """加载已保存的校准模型对象，并取出底层 LightGBM 估计器。"""
    model = joblib.load(config.MODEL_FILE)
    # CalibratedClassifierCV 内含多个克隆模型，取第一个拟合好的估计器
    estimator = model.calibrated_classifiers_[0].estimator
    return model, estimator


def global_shap(estimator, X_sample: pd.DataFrame):
    """计算全局 SHAP 值，返回 explainer、shap_values、样本。"""
    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(X_sample)
    # 兼容二分类返回二维数组的情况，取正类一列
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    return explainer, shap_values


def plot_beeswarm(X_sample: pd.DataFrame, shap_values: np.ndarray) -> plt.Figure:
    """SHAP 蜂群图：每点一个样本，颜色为特征取值，横轴为对单个底层估计器原始分数的归因。"""
    plt.figure()
    shap.summary_plot(shap_values, X_sample, plot_type="beeswarm", plot_size=(8, 5.8), show=False)
    fig = plt.gcf()
    fig.tight_layout()
    return fig


def plot_dependence(X_sample: pd.DataFrame, shap_values: np.ndarray, feature: str) -> plt.Figure:
    """特征依赖图：展示某特征取值变化时 SHAP 贡献的趋势。"""
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    shap.dependence_plot(feature, shap_values, X_sample, show=False, ax=ax)
    fig.tight_layout()
    return fig


def waterfall_for_sample(explainer, row: pd.Series, features: list[str]) -> plt.Figure:
    """单样本 SHAP 瀑布图：逐项列出各特征把预测推向高风险/低风险的幅度。"""
    row_df = row[features].to_frame().T
    shap_val = explainer.shap_values(row_df)
    base_value = np.asarray(explainer.expected_value).ravel()[-1]
    if isinstance(shap_val, list):
        shap_val = shap_val[1]
    elif shap_val.ndim == 3:
        shap_val = shap_val[:, :, 1]
    plt.figure()
    shap.plots.waterfall(
        shap.Explanation(values=shap_val[0], base_values=base_value,
                         data=row_df.iloc[0].to_numpy(), feature_names=features),
        show=False,
    )
    fig = plt.gcf()
    fig.tight_layout()
    return fig


def main() -> None:
    # 1) 读取测试集快照（含模型概率），抽样 2000 条做全局归因
    test = pd.read_parquet(config.TEST_FILE)
    sample = test.sample(n=min(2000, len(test)), random_state=42)
    X_sample = sample[config.MODEL_FEATURES]

    # 2) 加载模型并计算 SHAP
    _, estimator = _load_model()
    explainer, shap_values = global_shap(estimator, X_sample)

    # 3) 全局图
    beeswarm = plot_beeswarm(X_sample, shap_values)
    dependence = plot_dependence(X_sample, shap_values, "ap_hi")


    # 4) 选一个高风险样本做瀑布图（概率最高的一条）
    high_risk = test.sort_values("prob", ascending=False).iloc[0]
    waterfall = waterfall_for_sample(explainer, high_risk, config.MODEL_FEATURES)

    # 5) 保存静态图到 assets/figures
    beeswarm.savefig(config.FIG_DIR / "shap_beeswarm.png", dpi=160, bbox_inches="tight")
    dependence.savefig(config.FIG_DIR / "shap_dependence_apsys.png", dpi=160, bbox_inches="tight")
    waterfall.savefig(config.FIG_DIR / "shap_waterfall.png", dpi=160, bbox_inches="tight")
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)
    importance_fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.barh([config.MODEL_FEATURES[i] for i in order], mean_abs[order], color="#0F4C75")
    ax.set_xlabel("Mean absolute SHAP value (raw margin)")
    importance_fig.tight_layout()
    importance_fig.savefig(config.FIG_DIR / "shap_importance_bar.png", dpi=160)
    plt.close("all")

    # 6) 平均绝对 SHAP 值落盘（报告与系统复用）
    importance = {f: round(float(v), 4) for f, v in zip(config.MODEL_FEATURES, mean_abs)}
    (config.MODEL_DIR / "shap_importance.json").write_text(
        json.dumps(importance, ensure_ascii=False, indent=2), encoding="utf-8")

    print("SHAP 分析完成，特征贡献排序：")
    for f, v in sorted(importance.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {f}: {v}")


if __name__ == "__main__":
    main()
