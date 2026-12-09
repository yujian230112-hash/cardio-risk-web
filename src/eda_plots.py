# -*- coding: utf-8 -*-
"""
eda_plots.py —— 探索性分析图表（年龄性别分布、分组患病率、相关矩阵、热力图、小提琴图等）

每个函数返回一个 Plotly Figure，既在 Streamlit 页面中交互展示，
也可由导出脚本转成静态 PNG 写入 assets/figures。
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src import config
from src.theme import PALETTE, FEATURE_CN

# 性别编码说明：1 女，2 男（数据集口径，身高均值可佐证男性更高）
GENDER_MAP = {1: "女", 2: "男"}


def _apply_layout(fig: go.Figure, title: str, x_label: str = "", y_label: str = "") -> go.Figure:
    """统一图表布局：白底、黑体加粗标题、规范字号、均匀网格与坐标线。"""
    fig.update_layout(
        template=config.CHART_TEMPLATE,
        title=dict(text=title, font=dict(family=config.CHART_FONT, size=15,
                                         color=PALETTE["ink"], weight="bold")),
        xaxis_title=x_label,
        yaxis_title=y_label,
        legend_title="",
        margin=dict(l=60, r=30, t=60, b=50),
        font=dict(family=config.CHART_FONT, size=12, color=PALETTE["ink"]),
        xaxis=dict(gridcolor=PALETTE["line"], gridwidth=1, linecolor="#90A4AE",
                   linewidth=1.2, zeroline=False),
        yaxis=dict(gridcolor=PALETTE["line"], gridwidth=1, linecolor="#90A4AE",
                   linewidth=1.2, zeroline=False),
    )
    return fig


def fig1_age_gender_dist(df: pd.DataFrame, cap: int | None = None) -> go.Figure:
    """按整岁与性别在服务端汇总，浏览器只需要接收各年龄的人数。"""
    d = df.sample(cap, random_state=42) if cap and len(df) > cap else df
    counts = d.groupby(["gender", "age_years"], observed=True).size()
    fig = go.Figure()
    colors = {1: "#EC407A", 2: "#0F4C75"}
    for gender in counts.index.get_level_values("gender").unique():
        series = counts.loc[gender]
        fig.add_bar(x=series.index, y=series.values, name=GENDER_MAP[gender],
                    marker_color=colors[gender], marker_line_width=1, marker_line_color="white")
    fig.update_layout(barmode="stack")
    return _apply_layout(fig, "样本年龄与性别分布", "年龄（岁）", "人数")


def fig2_prevalence_by_age(df: pd.DataFrame) -> go.Figure:
    """各年龄段患病率（柱）+ 样本量（折线，双轴）。"""
    order = ["40 岁以下", "40-49 岁", "50-59 岁", "60 岁及以上"]
    g = df.groupby("age_group").agg(
        n=("cardio", "size"),
        rate=("cardio", "mean"),
    ).reindex(order).reset_index()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    # 患病率柱状图（左轴），柱条颜色随患病率由绿到红分级
    fig.add_trace(
        go.Bar(x=g["age_group"], y=g["rate"], name="标签阳性比例",
               marker_color=[config.prevalence_color(r) for r in g["rate"]],
               marker_line=dict(width=1, color="white"),
               texttemplate="%{y:.1%}", textposition="outside"),
        secondary_y=False,
    )
    # 样本量折线（右轴）
    fig.add_trace(
        go.Scatter(x=g["age_group"], y=g["n"], name="样本量",
                   mode="lines+markers", line=dict(color=config.SECONDARY_COLOR, dash="dash", width=2),
                   marker=dict(size=7)),
        secondary_y=True,
    )
    fig.update_yaxes(secondary_y=False, tickformat=".0%")
    fig.update_yaxes(title_text="样本量（人）", secondary_y=True, range=[0, None])
    return _apply_layout(fig, "各年龄段的标签阳性比例", "年龄段", "标签阳性比例")


def fig3_correlation_heatmap(df: pd.DataFrame, *, show_values: bool = True) -> go.Figure:
    """数值特征 Spearman 秩相关热力图。"""
    cols = ["age_years", "height", "weight", "ap_hi", "ap_lo", "cholesterol",
            "gluc", "smoke", "alco", "active", "bmi", "pulse_pressure", "map", "cardio"]
    corr = df[cols].corr(method="spearman").round(3)
    cn = {**FEATURE_CN, "cardio": "是否患病"}
    labels = [cn.get(c, c) for c in cols]
    fig = go.Figure(go.Heatmap(
        z=corr.to_numpy(), x=labels, y=labels, colorscale="RdBu_r", zmin=-1, zmax=1,
        texttemplate="%{z:.2f}" if show_values else None, textfont=dict(size=10), hoverongaps=False,
        colorbar=dict(title="Spearman", thickness=12),
        hovertemplate="%{y} × %{x}<br>Spearman %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(height=540)
    fig.update_xaxes(tickangle=-40, automargin=True)
    fig.update_yaxes(automargin=True, autorange="reversed")
    return _apply_layout(fig, "数值特征 Spearman 相关热力图")


def _rate_heatmap(data, rows, columns, row_order, col_order, row_labels, col_labels):
    counts = data.pivot_table(index=rows, columns=columns, values="cardio", aggfunc="size",
                              observed=True).reindex(index=row_order, columns=col_order).fillna(0)
    cases = data.pivot_table(index=rows, columns=columns, values="cardio", aggfunc="sum",
                             observed=True).reindex(index=row_order, columns=col_order).fillna(0)
    rates = (cases / counts.where(counts >= 20)).to_numpy()
    return go.Heatmap(
        z=rates, x=col_labels, y=row_labels, coloraxis="coloraxis",
        customdata=np.stack([cases.to_numpy(), counts.to_numpy()], axis=-1),
        hoverongaps=False,
        hovertemplate="%{y} · %{x}<br>标签阳性比例 %{z:.1%}<br>阳性 %{customdata[0]:.0f} / "
                      "总样本 %{customdata[1]:.0f}<extra></extra>",
    )


def fig4_bp_bmi_heatmap(df: pd.DataFrame) -> go.Figure:
    """收缩压和 BMI 二维分箱，首尾箱覆盖清洗后的全部样本。"""
    d = df.assign(bp_bin=pd.cut(df["ap_hi"], [0, 110, 120, 130, 140, 150, 160, 180, np.inf],
                                right=False),
                  bmi_bin=pd.cut(df["bmi"], [0, 18.5, 21, 24, 28, 32, 36, np.inf], right=False))
    trace = _rate_heatmap(
        d, "bmi_bin", "bp_bin", d["bmi_bin"].cat.categories, d["bp_bin"].cat.categories,
        ["<18.5", "18.5–<21", "21–<24", "24–<28", "28–<32", "32–<36", "≥36"],
        ["<110", "110–<120", "120–<130", "130–<140", "140–<150",
         "150–<160", "160–<180", "≥180"],
    )
    fig = go.Figure(trace)
    fig.update_layout(coloraxis=dict(colorscale="Reds", cmin=0, cmax=1, colorbar=dict(tickformat=".0%")))
    return _apply_layout(fig, "收缩压 × BMI · 标签阳性比例", "收缩压（mmHg）", "BMI")


def fig5_violin(df: pd.DataFrame, cap: int | None = None) -> go.Figure:
    """在三行分别显示年龄、BMI、收缩压的两组分布，共用一个图例。"""
    metrics = {"age_years": "年龄（岁）", "bmi": "BMI", "ap_hi": "收缩压（mmHg）"}
    fig = make_subplots(rows=3, cols=1, subplot_titles=list(metrics.values()),
                        vertical_spacing=0.16)
    for status, label, color in ((0, "未患病", "#2E7D32"), (1, "患病", "#C62828")):
        group = df.loc[df["cardio"] == status, list(metrics)]
        if cap and len(group) > cap:
            group = group.sample(cap, random_state=42)
        for row, (column, unit) in enumerate(metrics.items(), start=1):
            fig.add_trace(
                go.Violin(x=group[column].dropna(), y0=label, orientation="h",
                          name=label, legendgroup=label, showlegend=row == 1,
                          line_color=color, meanline_visible=True, points=False,
                          hovertemplate="%{fullData.name}<br>" + unit + "：%{x:.1f}<extra></extra>"),
                row=row, col=1,
            )
    _apply_layout(fig, "两组人群关键指标分布对比")
    fig.update_layout(
        height=590, margin=dict(l=42, r=35, t=86, b=86), violinmode="overlay",
        legend=dict(orientation="h", x=0.5, y=-0.095, xanchor="center", yanchor="top",
                    font=dict(size=13)),
    )
    fig.update_xaxes(automargin=True, nticks=7, gridcolor=PALETTE["line"])
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=["患病", "未患病"],
                     range=[-0.75, 1.75], showticklabels=False, showgrid=False, zeroline=False)
    fig.update_annotations(font_size=14)
    return fig


def fig6_lifestyle_heatmap(df: pd.DataFrame) -> go.Figure:
    """在同一张 2×4 热力图中展示吸烟、饮酒与活动的八种组合。"""
    d = df.assign(activity_alcohol=df["active"] * 2 + df["alco"])
    columns = ["不活跃<br>不饮酒", "不活跃<br>饮酒", "规律活动<br>不饮酒", "规律活动<br>饮酒"]
    trace = _rate_heatmap(d, "smoke", "activity_alcohol", [0, 1], [0, 1, 2, 3],
                          ["不吸烟", "吸烟"], columns)
    trace.update(
        text=[[f"{value:.1%}" if np.isfinite(value) else "" for value in row] for row in trace.z],
        texttemplate="%{text}", textfont=dict(size=12), xgap=3, ygap=3,
    )
    fig = go.Figure(trace)
    _apply_layout(fig, "生活方式组合 · 标签阳性比例")
    fig.update_layout(
        height=345, margin=dict(l=68, r=68, t=78, b=78),
        coloraxis=dict(colorscale="Oranges", cmin=0, cmax=1,
                       colorbar=dict(tickformat=".0%", tickvals=[0, 0.25, 0.5, 0.75, 1],
                                     thickness=10, tickfont=dict(size=11))),
    )
    fig.update_xaxes(tickangle=0, automargin=True, tickfont=dict(size=11), showgrid=False)
    fig.update_yaxes(automargin=True, showgrid=False)
    return fig


def fig7_category_bars(df: pd.DataFrame) -> go.Figure:
    """血压分级、BMI 分级患病率柱状图（含 95% 置信区间误差棒）。"""
    from src.stats import prevalence_by  # 复用患病率与 Wilson 区间

    fig = make_subplots(rows=1, cols=2, subplot_titles=("按血压分级", "按 BMI 分级"))
    bp = pd.DataFrame(prevalence_by(df, "bp_category"))
    bmi = pd.DataFrame(prevalence_by(df, "bmi_level"))

    bp_order = ["正常血压", "正常高值", "1 级高血压", "2 级高血压", "3 级高血压"]
    bmi_order = ["偏瘦", "正常", "超重", "肥胖"]
    bp = bp.set_index("group").reindex(bp_order).reset_index()
    bmi = bmi.set_index("group").reindex(bmi_order).reset_index()

    fig.add_trace(go.Bar(
        x=bp["group"], y=bp["prevalence"], name="血压分级",
        marker_color=[config.prevalence_color(r) for r in bp["prevalence"]],
        marker_line=dict(width=1, color="white"),
        error_y=dict(type="data", array=(bp["ci_high"] - bp["prevalence"]).round(4),
                      arrayminus=(bp["prevalence"] - bp["ci_low"]).round(4)),
        texttemplate="%{y:.1%}", textposition="outside",
        customdata=bp[["cases", "n", "ci_low", "ci_high"]],
        hovertemplate="%{x}<br>%{y:.1%} · %{customdata[0]:.0f} / %{customdata[1]:.0f} 条"
                      "<br>95% CI %{customdata[2]:.1%}–%{customdata[3]:.1%}<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=bmi["group"], y=bmi["prevalence"], name="BMI 分级",
        marker_color=[config.prevalence_color(r) for r in bmi["prevalence"]],
        marker_line=dict(width=1, color="white"),
        error_y=dict(type="data", array=(bmi["ci_high"] - bmi["prevalence"]).round(4),
                      arrayminus=(bmi["prevalence"] - bmi["ci_low"]).round(4)),
        texttemplate="%{y:.1%}", textposition="outside",
        customdata=bmi[["cases", "n", "ci_low", "ci_high"]],
        hovertemplate="%{x}<br>%{y:.1%} · %{customdata[0]:.0f} / %{customdata[1]:.0f} 条"
                      "<br>95% CI %{customdata[2]:.1%}–%{customdata[3]:.1%}<extra></extra>",
    ), row=1, col=2)
    fig.update_yaxes(title_text="患病率", tickformat=".0%")
    _apply_layout(fig, "分级人群患病率（误差棒为 95% 置信区间）")
    fig.update_layout(showlegend=False)
    return fig


def build_all_figures(df: pd.DataFrame, cap: int | None = None) -> dict[str, go.Figure]:
    """汇总生成全部 EDA 图表，返回 {图名: Figure} 字典。cap 可限制直方图和小提琴图的展示样本。"""
    return {
        "fig1_age_gender": fig1_age_gender_dist(df, cap=cap),
        "fig2_age_prevalence": fig2_prevalence_by_age(df),
        "fig3_corr": fig3_correlation_heatmap(df),
        "fig4_bp_bmi": fig4_bp_bmi_heatmap(df),
        "fig5_violin": fig5_violin(df, cap=cap),
        "fig6_lifestyle": fig6_lifestyle_heatmap(df),
        "fig7_category": fig7_category_bars(df),
    }
