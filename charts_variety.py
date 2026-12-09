# -*- coding: utf-8 -*-
"""当前筛选样本的分布散点图和组间雷达图。"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src import config
from src.theme import PALETTE, FEATURE_CN
from src.plot_style import std_layout


def bp_bmi_scatter(df: pd.DataFrame, sample_n: int = 2000, seed: int = 42) -> go.Figure:
    """散点图：收缩压 × BMI，颜色区分是否患病。

    收缩压以 5 mmHg 为步长取值，直接画会堆成十几根竖条，因此横向抖动 ±2 mmHg；
    每组的线性趋势线说明 BMI 随收缩压的变化方向，两条参考线标出高血压与肥胖界值。
    两组除颜色外再用形状区分（圆形 / 菱形），色觉异常的用户也能分辨。
    """
    d = df.sample(min(sample_n, len(df)), random_state=seed)
    rng = np.random.default_rng(seed)

    fig = go.Figure()
    for label, color, symbol, mask in [
        ("未患病", PALETTE["teal"], "circle", d["cardio"] == 0),
        ("患病", "#C62828", "diamond", d["cardio"] == 1),
    ]:
        sub = d[mask]
        if sub.empty:
            continue
        # 抖动只影响显示，悬浮提示仍给出原始收缩压与年龄
        x = sub["ap_hi"].to_numpy(dtype=float) + rng.uniform(-2.0, 2.0, len(sub))
        fig.add_trace(go.Scatter(
            x=x, y=sub["bmi"], mode="markers", name=label,
            customdata=np.stack([sub["ap_hi"].to_numpy(dtype=float),
                                 sub["age_years"].to_numpy(dtype=float)], axis=1),
            marker=dict(color=color, size=np.interp(sub["age_years"], [30, 65], [7, 10]),
                        symbol=symbol, opacity=0.55),
            hovertemplate=("收缩压 %{customdata[0]:.0f} mmHg<br>BMI %{y:.1f}"
                           "<br>年龄 %{customdata[1]:.0f} 岁<extra>%{fullData.name}</extra>"),
        ))
        # 分组线性趋势；斜率换算成「收缩压每高 10 mmHg 的 BMI 变化」
        beta, intercept = np.polyfit(sub["ap_hi"].to_numpy(dtype=float),
                                     sub["bmi"].to_numpy(dtype=float), 1)
        xs = np.linspace(sub["ap_hi"].min(), sub["ap_hi"].max(), 50)
        fig.add_trace(go.Scatter(
            x=xs, y=intercept + beta * xs, mode="lines", name=f"{label}趋势",
            line=dict(color=color, width=3),
            hovertemplate=f"{label}趋势：收缩压每高 10 mmHg，BMI {beta * 10:+.2f}<extra></extra>",
        ))

    std_layout(fig, "收缩压 × BMI 散点分布（颜色区分是否患病）", "收缩压（mmHg）", "BMI")
    fig.add_vline(x=140, line=dict(color="#C62828", width=1, dash="dash"))
    fig.add_hline(y=28, line=dict(color="#EF6C00", width=1, dash="dot"))
    fig.add_annotation(x=138, y=16, text="140 高血压界值", showarrow=False, xanchor="right",
                       font=dict(size=11, color="#C62828"))
    fig.add_annotation(x=92, y=28.4, text="BMI 28 肥胖界值", showarrow=False, xanchor="left",
                       yanchor="bottom", font=dict(size=11, color="#EF6C00"))
    fig.update_layout(legend_title="", margin=dict(l=60, r=30, t=60, b=40))
    return fig


def group_feature_radar(df: pd.DataFrame) -> go.Figure:
    """对比雷达图：患病 / 未患病两组关键指标的标准化均值（Z 分数）叠加对比。"""
    feats = ["age_years", "ap_hi", "ap_lo", "bmi", "cholesterol",
             "gluc", "pulse_pressure", "map"]
    labels = [FEATURE_CN[f] for f in feats]
    mu = df[feats].mean()
    sd = df[feats].std().replace(0, 1.0)
    z = (df[feats] - mu) / sd

    g0 = z[df["cardio"] == 0].mean().values
    g1 = z[df["cardio"] == 1].mean().values
    # 闭合雷达图
    g0 = np.concatenate([g0, g0[:1]])
    g1 = np.concatenate([g1, g1[:1]])
    theta = labels + labels[:1]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=g0, theta=theta, name="未患病", fill="toself",
        line=dict(color=PALETTE["teal"], width=2),
        fillcolor="rgba(42,157,143,0.18)",
    ))
    fig.add_trace(go.Scatterpolar(
        r=g1, theta=theta, name="患病", fill="toself",
        line=dict(color="#C62828", width=2),
        fillcolor="rgba(198,40,40,0.18)",
    ))
    fig.update_layout(
        title=dict(text="两组关键指标标准化均值对比（雷达图）",
                   font=dict(family=config.CHART_FONT, size=15,
                             color=PALETTE["ink"], weight="bold")),
        font=dict(family=config.CHART_FONT, size=12, color=PALETTE["ink"]),
        polar=dict(radialaxis=dict(range=[-1.2, 1.2], gridcolor=PALETTE["line"]),
                   angularaxis=dict(gridcolor=PALETTE["line"])),
        legend_title="",
        margin=dict(l=40, r=40, t=60, b=30),
    )
    return fig
