# -*- coding: utf-8 -*-
"""
plot_style.py —— Plotly 图表统一视觉规范

集中控制字体（黑体）、标题加粗、字号、网格线与坐标线粗细，
保证系统内所有图表观感一致、清晰明了。
"""

import plotly.graph_objects as go

from src import config
from src.theme import PALETTE

# 图表统一字号规范（老年版会在此基础上等比放大）
FONT_SIZES = {
    "title": 15,      # 图表标题
    "body": 12,       # 正文 / 坐标轴标题
    "tick": 12,       # 刻度标签
    "legend": 12,     # 图例
    "note": 13,       # 子图标题一类注释
    "cell": 11,       # 热力图格内数值
    "colorbar": 11,   # 色条刻度与标题
}


def normalize_fonts(fig: go.Figure) -> go.Figure:
    """把一张图的标题、轴、刻度、图例、子图标题、色条与格内文字统一到同一套字号。

    只调整字体，不动数据与布局，因此在渲染和导出两个环节都能安全调用。
    """
    layout = fig.layout
    layout.font.update(family=config.CHART_FONT, size=FONT_SIZES["body"], color=PALETTE["ink"])
    if layout.title.text:
        layout.title.font.update(family=config.CHART_FONT, size=FONT_SIZES["title"],
                                 color=PALETTE["ink"], weight="bold")
    layout.legend.font.update(family=config.CHART_FONT, size=FONT_SIZES["legend"])

    # 标题统一左对齐并预留左侧边距；顶部有图例时按「标题 + 图例」高度自动加足上边距
    if layout.title.text:
        layout.title.update(x=0.02, xanchor="left")
    legend_y = layout.legend.y if layout.legend.y is not None else 1.0
    if layout.legend.orientation == "h" and float(legend_y) >= 0.95:
        need_title = (FONT_SIZES["title"] + 22) if layout.title.text else 14
        need_legend = FONT_SIZES["legend"] * 2 + 14
        layout.margin.t = max(layout.margin.t or 0, round(need_title + need_legend))

    for key in layout.to_plotly_json():
        if key.startswith(("xaxis", "yaxis")):
            axis = getattr(layout, key)
            axis.tickfont.update(family=config.CHART_FONT, size=FONT_SIZES["tick"])
            axis.title.font.update(family=config.CHART_FONT, size=FONT_SIZES["body"])

    polar = layout.polar
    if polar is not None:
        for axis in (polar.radialaxis, polar.angularaxis):
            axis.tickfont.update(family=config.CHART_FONT, size=FONT_SIZES["tick"])

    # 子图标题一类注释（paper / domain 坐标）统一字号；数据坐标上的标注保持原样
    for annotation in layout.annotations:
        ref = f"{annotation.xref or ''}{annotation.yref or ''}"
        if "domain" in ref or "paper" in ref:
            annotation.font.update(family=config.CHART_FONT, size=FONT_SIZES["note"])

    for trace in fig.data:
        textfont = getattr(trace, "textfont", None)
        if textfont is not None and textfont.size:
            textfont.update(family=config.CHART_FONT, size=FONT_SIZES["cell"])
        colorbar = getattr(trace, "colorbar", None)
        if colorbar is not None:
            colorbar.tickfont.update(family=config.CHART_FONT, size=FONT_SIZES["colorbar"])
            colorbar.title.font.update(family=config.CHART_FONT, size=FONT_SIZES["colorbar"])

    shared = layout.coloraxis
    if (shared is not None and shared.colorbar is not None
            and any(getattr(trace, "coloraxis", None) for trace in fig.data)):
        shared.colorbar.tickfont.update(family=config.CHART_FONT, size=FONT_SIZES["colorbar"])
        shared.colorbar.title.font.update(family=config.CHART_FONT, size=FONT_SIZES["colorbar"])
    return fig


def scale_fonts(fig: go.Figure, factor: float) -> go.Figure:
    """按倍数放大图内文字，并把坐标轴改成 automargin：字号变大时边距自动加宽，标签不被裁。

    梯度不同：标题、轴标题、图例放大到 factor；刻度、注释、色条、格内文字只放大 0.9×factor，
    避免密集的旋转刻度标签互相压在一起。
    """
    if factor <= 1.0:
        return fig
    base = fig.layout.font.size or 12
    fig.update_layout(font=dict(size=round(base * factor)))

    def grow(font, ratio: float = 1.0) -> None:
        font.size = max(1, round((font.size or base) * factor * ratio))

    grow(fig.layout.title.font)
    grow(fig.layout.legend.font, 0.95)

    for key in fig.layout.to_plotly_json():
        if key.startswith(("xaxis", "yaxis")):
            axis = getattr(fig.layout, key)
            grow(axis.title.font)
            grow(axis.tickfont, 0.9)
            axis.automargin = True

    polar = fig.layout.polar
    if polar is not None:
        for axis in (polar.radialaxis, polar.angularaxis):
            grow(axis.tickfont, 0.9)

    for annotation in fig.layout.annotations:
        grow(annotation.font, 0.9)

    for trace in fig.data:
        textfont = getattr(trace, "textfont", None)
        if textfont is not None and textfont.size:
            grow(textfont, 0.9)
        # 仪表盘：大数字与刻度字号写在 Indicator 内部，需要单独放大
        number = getattr(trace, "number", None)
        if number is not None and number.font is not None:
            grow(number.font)
        gauge = getattr(trace, "gauge", None)
        if gauge is not None and gauge.axis is not None and gauge.axis.tickfont is not None:
            grow(gauge.axis.tickfont, 0.9)
        colorbar = getattr(trace, "colorbar", None)
        if colorbar is not None:
            grow(colorbar.tickfont, 0.9)
            grow(colorbar.title.font, 0.9)

    shared = fig.layout.coloraxis
    if shared is not None and shared.colorbar is not None and any(
            getattr(trace, "coloraxis", None) for trace in fig.data):
        grow(shared.colorbar.tickfont, 0.9)
        grow(shared.colorbar.title.font, 0.9)

    # 放大后自适应：按放大后的标题 + 顶部图例实际字号重新留足上边距，避免放大后重叠
    layout = fig.layout
    title_size = layout.title.font.size or base
    legend_size = layout.legend.font.size or base
    legend_y = layout.legend.y if layout.legend.y is not None else 1.0
    if layout.legend.orientation == "h" and float(legend_y) >= 0.95:
        need = (title_size + 22) + (legend_size * 2 + 14)
        layout.margin.t = max(layout.margin.t or 0, round(need))
    elif layout.legend.orientation == "h" and float(legend_y) < 0:
        layout.margin.b = max(layout.margin.b or 0, round(legend_size * 1.6 + 108))
    return fig


def std_layout(fig: go.Figure, title: str, x_label: str = "", y_label: str = "") -> go.Figure:
    """统一图表布局：白底、黑体加粗标题、规范字号、均匀网格与坐标线。"""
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
