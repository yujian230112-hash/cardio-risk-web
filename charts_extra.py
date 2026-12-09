# -*- coding: utf-8 -*-
"""
charts_extra.py —— 创新补充图表

  1) 风险分层金字塔：测试人群四级风险人数分布（漏斗式金字塔）；
  2) 个体偏离度对照：录入指标相对全量队列中位数的标准化偏离方向。
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src import config
from src.theme import PALETTE, RISK_COLORS, FEATURE_CN


def _std_layout(fig: go.Figure, title: str, x_label: str = "", y_label: str = "") -> go.Figure:
    """统一图表布局：黑体加粗标题、规范字号、均匀网格与坐标线。"""
    fig.update_layout(
        template=config.CHART_TEMPLATE,
        title=dict(text=title, font=dict(family=config.CHART_FONT, size=15,
                                         color=PALETTE["ink"], weight="bold")),
        xaxis_title=x_label,
        yaxis_title=y_label,
        font=dict(family=config.CHART_FONT, size=12, color=PALETTE["ink"]),
        xaxis=dict(gridcolor=PALETTE["line"], gridwidth=1, linecolor="#90A4AE",
                   linewidth=1.2, zeroline=False),
        yaxis=dict(gridcolor=PALETTE["line"], gridwidth=1, linecolor="#90A4AE",
                   linewidth=1.2, zeroline=False),
    )
    return fig


def risk_pyramid(test_df: pd.DataFrame) -> go.Figure:
    """按模型概率把测试人群分为四级，横向条形图展示人数与占比。"""
    levels = pd.cut(
        test_df["prob"], bins=[-np.inf, *config.RISK_THRESHOLDS, np.inf],
        labels=config.RISK_LABELS, right=False,
    )
    counts = levels.value_counts().reindex(config.RISK_LABELS)
    total = int(counts.sum())
    # 从上到下：极高 → 低风险
    order = list(reversed(config.RISK_LABELS))
    counts = counts.reindex(order)

    fig = go.Figure(go.Bar(
        x=counts.values,
        y=counts.index,
        orientation="h",
        marker_color=[RISK_COLORS[l] for l in counts.index],
        marker_line=dict(width=1, color="white"),
        text=[f"{n} 人 · {n / total:.1%}" for n in counts.values],
        textposition="outside",
        hovertemplate="%{y}<br>人数：%{x}<extra></extra>",
    ))
    _std_layout(fig, "固定测试集的模型概率分布", "人数")
    fig.update_layout(margin=dict(l=90, r=120, t=60, b=40))
    return fig


def probability_gauge(probability: float, level: str) -> go.Figure:
    bounds = [0, *(round(x * 100) for x in config.RISK_THRESHOLDS), 100]
    steps = [
        {"range": [low, high], "color": tint}
        for low, high, tint in zip(bounds, bounds[1:], ("#E8F5E9", "#FFF8E1", "#FFF3E0", "#FFEBEE"))
    ]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=probability * 100,
        number={"suffix": "%", "valueformat": ".1f", "font": {"size": 38}},
        gauge={"axis": {"range": [0, 100], "tickmode": "array", "tickvals": [0, 25, 50, 75, 100],
                        "tickfont": {"size": 13}},
               "bar": {"color": RISK_COLORS[level]}, "steps": steps},
    ))
    fig.update_layout(height=315, margin=dict(l=38, r=38, t=38, b=24),
                      font=dict(family=config.CHART_FONT, color=PALETTE["ink"]))
    return fig


# 参与偏离度对照的连续特征（剔除二值/类别字段）
_DEVIATION_FEATURES = ["age_years", "height", "weight", "ap_hi", "ap_lo",
                       "bmi", "pulse_pressure", "map"]


def deviation_chart(row: pd.DataFrame, medians: pd.Series, stds: pd.Series) -> go.Figure:
    """
    个体指标相对队列中位数的标准化偏离（z 分数）。
    正值：高于队列中位数（橙色）；负值：低于中位数（青绿色）。
    """
    feats = [f for f in _DEVIATION_FEATURES if f in row.columns]
    labels = [FEATURE_CN[f] for f in feats]
    z = []
    for f in feats:
        std = stds[f] if stds[f] > 0 else 1.0
        z.append((float(row[f].iloc[0]) - float(medians[f])) / std)
    z = np.array(z)

    colors = [PALETTE["teal"] if v < 0 else "#EF6C00" for v in z]
    fig = go.Figure(go.Bar(
        x=z, y=labels, orientation="h", marker_color=colors,
        marker_line=dict(width=1, color="white"),
        text=np.round(z, 2), textposition="outside",
    ))
    _std_layout(fig, "个人指标相对全量样本中位数的偏离", "偏离标准差倍数")
    fig.update_layout(margin=dict(l=90, r=60, t=60, b=40))
    fig.add_vline(x=0, line=dict(color=PALETTE["grid"], dash="dash", width=1.2))
    return fig


def threshold_tradeoff(points: pd.DataFrame, selected: float) -> go.Figure:
    """展示固定测试集的 101 个阈值工作点：召回、精确率、误报与标记量。

    灰点线是「全员标阳性」的基线阳性率：精确率贴近它，说明该阈值几乎不提供信息。
    18% 是验证集按 F2（召回优先）选出的阈值，50% 是更平衡的工作点。
    """
    fig = go.Figure()
    for metric, label, color, dash, width in (
        ("recall", "召回率", "#06766E", "solid", 2.6),
        ("precision", "精确率", "#6A1B9A", "solid", 2.6),
        ("fpr", "误报率", "#B34F26", "solid", 2.6),
        ("marked_share", "判阳性比例", "#235A93", "dash", 1.8),
    ):
        fig.add_scatter(x=points.threshold, y=points[metric], name=label, mode="lines",
                        line=dict(color=color, width=width, dash=dash),
                        hovertemplate="%{y:.1%}<extra>" + label + "</extra>")

    first = points.iloc[0]
    total = int(first["tp"] + first["fp"] + first["tn"] + first["fn"])
    prevalence = (first["tp"] + first["fn"]) / total
    fig.add_hline(y=prevalence, line=dict(color="#90A4AE", width=1.3, dash="dot"))
    fig.add_annotation(x=1.0, y=prevalence + 0.035, text=f"基线 {prevalence:.1%}：相当于全员标阳性",
                       showarrow=False, xanchor="right", font=dict(size=11, color="#78909C"))
    for threshold, label, color in ((0.18, "18% 召回优先", "#C62828"),
                                    (0.50, "50% 平衡点", "#0F4C75")):
        fig.add_vline(x=threshold, line=dict(color=color, width=1.1, dash="dash"))
        fig.add_annotation(x=threshold + 0.012, y=0.05, text=label, showarrow=False,
                           xanchor="left", yanchor="bottom", font=dict(size=11, color=color))

    # 当前阈值：竖线 + 各曲线上的圆点，不悬停也能读数
    row = points.iloc[max(0, min(100, int(round(selected * 100))))]
    for metric, color in (("recall", "#06766E"), ("precision", "#6A1B9A"), ("fpr", "#B34F26")):
        fig.add_scatter(x=[selected], y=[row[metric]], mode="markers", showlegend=False,
                        marker=dict(size=9, color=color, line=dict(width=1.5, color="white")),
                        hovertemplate=f"{row[metric]:.1%}<extra></extra>")
    fig.add_vline(x=selected, line=dict(color="#26384D", width=1))

    _std_layout(fig, "阈值怎么选：召回、精确率、误报与标记量", "二分类阈值", "测试集比例")
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    fig.update_yaxes(tickformat=".0%", range=[0, 1.04])
    # 图例放图下方（与其它多系列图一致），标题独享顶部，任何字号下都不重叠
    fig.update_layout(hovermode="x unified",
                      margin=dict(t=86, b=140),
                      legend=dict(orientation="h", x=0.5, y=-0.30, xanchor="center",
                                  yanchor="top", xref="paper", yref="paper"))
    return fig
