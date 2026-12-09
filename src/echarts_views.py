# -*- coding: utf-8 -*-
"""
echarts_views.py —— Pyecharts（ECharts）高级图：人群分层旭日图

只在展示层使用 Pyecharts（render_embed 生成 HTML），并把 ECharts JS 内联到页面，
离线也能正常渲染（不依赖 CDN）。其余图表仍由 Plotly 承担，两者互不影响。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from pyecharts import options as opts
from pyecharts.charts import Sunburst
from pyecharts.commons.utils import JsCode

from src.theme import PALETTE

# 本地 ECharts 运行时（随项目打包，避免答辩现场断网白屏）
_ECHARTS_DIR = Path(__file__).resolve().parent.parent / "assets" / "echarts"
_ECHARTS_JS = _ECHARTS_DIR / "echarts.min.js"
_ECHARTS_GL_JS = _ECHARTS_DIR / "echarts-gl.min.js"


def _inline(js_file: Path) -> str:
    """读取本地 JS 并转义 </script>，返回可内联的 <script> 标签内容。"""
    try:
        js = js_file.read_text(encoding="utf-8")
    except OSError:
        return ""
    return js.replace("</script>", "<\\/script>").replace("<!--", "<\\!--")


def render_offline(chart, height: int = 620) -> str:
    """把 Pyecharts 图表渲染成完整 HTML，并将 ECharts JS 内联（离线可用）。

    只有图表用到三维系列时才额外内联 echarts-gl，避免普通图白白多加载 0.6 MB。
    """
    html = chart.render_embed()
    needs_gl = "scatter3D" in html or "grid3D" in html
    scripts = f"<script>{_inline(_ECHARTS_JS)}</script>"
    if needs_gl:
        scripts += f"\n<script>{_inline(_ECHARTS_GL_JS)}</script>"

    lines = []
    for line in html.splitlines(keepends=True):
        if "echarts" in line and ("src=" in line or "assets.pyecharts.org" in line):
            lines.append(scripts + "\n")
        else:
            lines.append(line)
    return "".join(lines)


# ----------------------------------------------------------------------------
# 旭日图 —— 年龄段 → 血压分级 → BMI 分级 → 患病 / 未患病
# ----------------------------------------------------------------------------
def population_sunburst(df: pd.DataFrame, *, factor: float = 1.0) -> Sunburst:
    """人群分层旭日图：每层按样本量加权的患病率着色，逐层下钻。

    - 标题/副标题固定在左上角并留有边距，与图形不重叠；
    - 画布宽度跟随容器（100%），高度按版本放大，圆更大更清晰；
    - 最内层「患病 / 未患病」不显示文字（数量多会挤在一起），悬停可见。
    """
    title_size = max(10, round(15 * factor))
    label_size = max(9, round(12 * factor))
    font_family = "Microsoft YaHei, PingFang SC, sans-serif"
    height = max(560, round(680 * factor))

    def node(name: str, value: int, children: list | None = None,
             rate: float | None = None) -> dict:
        item = {"name": name, "value": int(value)}
        if rate is not None:
            item["itemStyle"] = {"color": _rate_color(rate)}
        if children:
            item["children"] = children
        return item

    tree = []
    for age_group, age_sub in df.groupby("age_group", observed=True, sort=False):
        age_children = []
        for bp, bp_sub in age_sub.groupby("bp_category", observed=True, sort=False):
            bp_children = []
            for bmi, bmi_sub in bp_sub.groupby("bmi_level", observed=True, sort=False):
                sick = int(bmi_sub["cardio"].sum())
                healthy = int((1 - bmi_sub["cardio"]).sum())
                bp_children.append(node(
                    str(bmi), len(bmi_sub),
                    children=[
                        node("患病", sick, rate=1.0),
                        node("未患病", healthy, rate=0.0),
                    ],
                    rate=bmi_sub["cardio"].mean()))
            age_children.append(node(str(bp), int(len(bp_sub)), children=bp_children,
                                     rate=bp_sub["cardio"].mean()))
        tree.append(node(str(age_group), int(len(age_sub)), children=age_children,
                         rate=age_sub["cardio"].mean()))

    chart = Sunburst(init_opts=opts.InitOpts(
        width="100%",
        height=f"{height}px",
        animation_opts=opts.AnimationOpts(animation=False),
    ))
    chart.add(
        series_name="人群分层",
        data_pair=tree,
        radius=["12%", "80%"],
        center=["50%", "56%"],
        # 层级：0 根、1 年龄段、2 血压分级、3 BMI 分级、4 患病/未患病（不显示文字）
        levels=[
            {},
            {},
            {},
            {},
            {"label": {"show": False}},
        ],
        label_opts=opts.LabelOpts(formatter="{b}", font_size=label_size),
        itemstyle_opts={"borderWidth": 1.5, "borderColor": "#FFFFFF"},
        emphasis_opts=opts.EmphasisOpts(focus="ancestor"),
        tooltip_opts=opts.TooltipOpts(
            formatter=JsCode(
                "function(p){return p.name + '<br/>样本量 ' + p.value + ' 人';}"),
        ),
    )
    chart.set_global_opts(
        title_opts=opts.TitleOpts(
            title="人群分层：年龄段 → 血压分级 → BMI 分级 → 患病 / 未患病",
            subtitle="颜色越深患病率越高；点击任意扇区可逐层下钻、返回上一级",
            pos_left="1%",
            pos_top="0.6%",
            title_textstyle_opts=opts.TextStyleOpts(
                font_size=title_size, font_family=font_family),
            subtitle_textstyle_opts=opts.TextStyleOpts(
                font_size=round(label_size * 1.05), font_family=font_family),
        ),
        tooltip_opts=opts.TooltipOpts(trigger="item"),
    )
    return chart


def _rate_color(rate: float) -> str:
    """患病率 → 颜色（复用项目风险梯度配色，与其它图一致）。"""
    if rate is None:
        return PALETTE["line"]
    if rate < 0.30:
        return "#2E7D32"
    if rate < 0.45:
        return "#F9A825"
    if rate < 0.60:
        return "#EF6C00"
    return "#C62828"
