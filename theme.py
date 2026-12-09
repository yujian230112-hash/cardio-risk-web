# -*- coding: utf-8 -*-
"""
theme.py —— 全局视觉主题

集中管理配色、自定义 CSS 与通用版式组件，保证四个页面风格统一、成品化。
"""

import re

import streamlit as st

from src.config import RISK_COLORS, RISK_LABELS

# ----------------------------------------------------------------------------
# 配色体系（医疗蓝绿主色 + 风险梯度）
# ----------------------------------------------------------------------------
PALETTE = {
    "ink": "#1A2B3C",        # 主文字色（深墨蓝）
    "body": "#3D5163",       # 正文次级色
    "bg": "#F4F8FB",         # 页面底色
    "card": "#FFFFFF",       # 卡片底色
    "primary": "#0F4C75",    # 主色：深医疗蓝
    "secondary": "#2D7DA6",   # 次色：湖蓝
    "teal": "#2A9D8F",       # 点缀：青绿
    "accent": "#E8F3F9",     # 浅蓝底
    "line": "#E3EDF3",       # 分隔线
    "grid": "#D8E6EE",
}

RISK_TINTS = dict(zip(RISK_LABELS, ["#E8F5E9", "#FFF8E1", "#FFF3E0", "#FFEBEE"]))


def normalize_ranges(text: str) -> str:
    """用连接号显示数字区间，避免 Markdown 把波浪号解释为删除线。"""
    return re.sub(r"(?<=[0-9])[ \t]*[~～][ \t]*(?=[0-9])", "–", text)


def markdown_literal(text: str) -> str:
    """在 Markdown 段落和列表项中显示资料中的标点原文。"""
    return re.sub(r"([\\`*_{}\[\]<>~])", r"\\\1", normalize_ranges(text))


def risk_badge(level: str, prob: float) -> str:
    """生成按概率展示档着色的徽章 HTML：绿/黄/橙/红对应低/中/高/极高。"""
    color = RISK_COLORS[level]
    tint = RISK_TINTS[level]
    return (
        f'<div class="risk-badge" style="display:inline-block;background:{tint};color:{color};'
        f'border:1px solid {color};border-radius:12px;padding:10px 18px;'
        f'font-size:18px;font-weight:700;letter-spacing:0.5px;">'
        f'{level}　估计概率 {prob:.1%}</div>'
    )


def band_label(rate: float) -> str:
    """按患病率返回区间描述，配合 prevalence_color 使用。"""
    if rate < 0.30:
        return "偏低"
    if rate < 0.45:
        return "关注"
    if rate < 0.60:
        return "偏高"
    return "高"

# 特征中文名（图表与对照展示用）
FEATURE_CN = {
    "age_years": "年龄",
    "gender": "性别",
    "height": "身高",
    "weight": "体重",
    "ap_hi": "收缩压",
    "ap_lo": "舒张压",
    "cholesterol": "胆固醇",
    "gluc": "血糖",
    "smoke": "吸烟",
    "alco": "饮酒",
    "active": "规律活动",
    "bmi": "BMI",
    "pulse_pressure": "脉压差",
    "map": "平均动脉压",
}


def apply_theme() -> None:
    """注入全局 CSS：页面底色、侧边栏、卡片、指标、按钮、标题样式。"""
    st.markdown(        f"""
        <style>
        /* 全局字体：黑体类，标题与数字加粗 */
        .stApp, .stApp * {{
            font-family: "Microsoft YaHei", "SimHei", "PingFang SC", sans-serif;
        }}
        /* 页面整体底色 */
        .stApp {{
            background: linear-gradient(180deg, {PALETTE['bg']} 0%, #EEF4F8 100%);
        }}
        /* 侧边栏渐变 */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {PALETTE['primary']} 0%, #1B638F 100%);
            border-right: none;
        }}
        section[data-testid="stSidebar"] * {{
            color: #EAF3F9 !important;
        }}
        section[data-testid="stSidebar"] .stRadio label {{
            font-weight: 600;
            padding: 4px 0;
        }}
        section[data-testid="stSidebar"] .stRadio label p {{
            font-size: 1.0625rem;
            line-height: 1.4;
        }}
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
            font-size: 1rem;
            line-height: 1.45;
        }}
        section[data-testid="stSidebar"] .stRadio input {{
            accent-color: {PALETTE['teal']};
        }}
        /* 侧边栏标题：单行不换行，避免折成两行 */
        section[data-testid="stSidebar"] h1 {{
            font-size: 24px !important;
            white-space: nowrap !important;
            margin: 0 0 12px 0 !important;
        }}
        /* 下拉选项浮层提高层级，避免被相邻卡片遮挡导致点不到 */
        [data-testid="stSelectbox"] [role="listbox"],
        [data-testid="stSelectbox"] ul {{
            z-index: 9999 !important;
        }}
        /* 首页入口卡片：字号走独立类，便于老年 / 青少年版整体覆盖 */
        .entry-icon {{ font-size: 32px; }}
        .entry-name {{ font-size: 19px; font-weight: 800; color: {PALETTE['primary']}; margin: 12px 0 8px; }}
        .entry-desc {{ font-size: 14px; color: {PALETTE['body']}; line-height: 1.7; }}
        /* 多模态卡片：标题 / 标签 / 正文独立类 */
        .mm-title {{ font-size: 16px; font-weight: 800; color: {PALETTE['ink']}; }}
        .mm-tag {{ font-size: 12px; font-weight: 700; }}
        .mm-body {{ font-size: 13px; color: {PALETTE['body']}; line-height: 1.8; }}
        .mm-note {{ font-size: 12px; }}
        /* 首页入口卡片：整列作为白色卡片，内容在上、按钮贴卡片底部，三卡按钮同一水平线 */
        [data-testid="stColumn"]:has(.entry-card) {{
            background: {PALETTE['card']};
            border: 1px solid {PALETTE['line']};
            border-radius: 18px;
            padding: 22px;
            display: flex;
            flex-direction: column;
            box-shadow: 0 2px 10px rgba(15, 76, 117, 0.08);
        }}
        [data-testid="stColumn"]:has(.entry-card) .stVerticalBlock {{
            display: flex;
            flex-direction: column;
            height: 100%;
        }}
        [data-testid="stColumn"]:has(.entry-card) .entry-card {{
            flex: 1 1 auto;
        }}
        [data-testid="stColumn"]:has(.entry-card) .stElementContainer:has(.stButton) {{
            margin-top: auto !important;
        }}
        /* 标题颜色与加粗 */
        h1, h2, h3 {{
            color: {PALETTE['primary']} !important;
            font-weight: 800 !important;
            letter-spacing: 0.5px;
        }}
        /* 卡片式容器：白底 + 圆角 + 轻阴影 */
        [data-testid="stBlockContainer"], [data-testid="stMetricValue"] {{
            background: {PALETTE['card']};
            border-radius: 14px;
        }}
        /* 指标卡片 */
        [data-testid="stMetric"] {{
            container-type: inline-size;
            background: {PALETTE['card']};
            border: 1px solid {PALETTE['line']};
            border-radius: 14px;
            padding: 14px 16px;
            box-shadow: 0 2px 8px rgba(15, 76, 117, 0.08);
        }}
        [data-testid="stMetricLabel"] {{
            color: {PALETTE['body']};
            font-size: 13px;
        }}
        [data-testid="stMetricValue"] {{
            color: {PALETTE['primary']};
            font-weight: 700;
            font-size: clamp(1.125rem, 16cqi, 2.25rem);
            border: none;
            box-shadow: none;
        }}
        [data-testid="stMetricValue"] > div {{
            white-space: normal;
            overflow-wrap: anywhere;
            text-overflow: clip;
        }}
        /* 局部更新期间保持已经显示的内容可读。 */
        .st-key-insight_dashboard [data-stale="true"],
        .st-key-question_panel [data-stale="true"] {{
            opacity: 1;
        }}
        /* 清除 Streamlit 导航外层的负边距，给每行保留独立空间。 */
        .st-key-site_nav > [data-testid="stElementContainer"] {{
            margin-block: 0;
        }}
        .st-key-site_nav [data-testid="stPageLink-NavLink"] {{
            box-sizing: border-box;
            display: flex;
            align-items: center;
            min-height: 2.875rem;
            margin: 0;
            padding: 0.375rem 0.65rem;
            border-radius: 8px;
        }}
        .st-key-site_nav [data-testid="stPageLink-NavLink"] p {{
            font-size: 1.125rem;
            margin: 0;
            line-height: 1.4;
        }}
        .st-key-site_nav [data-testid="stPageLink-NavLink"]:hover {{
            background: rgba(255,255,255,0.15);
        }}
        /* 主按钮 */
        .stButton > button {{
            background: {PALETTE['primary']};
            color: #FFFFFF;
            border: none;
            border-radius: 10px;
            padding: 8px 18px;
            font-weight: 600;
        }}
        .stButton > button:hover {{
            background: {PALETTE['secondary']};
        }}
        /* 表单提交按钮强调 */
        .stFormSubmitButton > button {{
            width: 100%;
            background: {PALETTE['teal']};
        }}
        /* 展开面板圆角 */
        .streamlit-expanderHeader {{
            background: {PALETTE['accent']};
            border-radius: 10px;
        }}
        /* 图表容器留白 */
        .stPlotlyChart {{
            background: {PALETTE['card']};
            border: 1px solid {PALETTE['line']};
            border-radius: 14px;
            padding: 8px;
        }}
        .st-key-insight_charts {{
            width: min(100%, 56.25rem) !important;
            margin-inline: auto;
            container-type: inline-size;
        }}
        .st-key-insight_charts [data-testid="stElementContainer"]:has(> [data-testid="stFullScreenFrame"] > .stPlotlyChart) {{
            height: max(26rem, calc(100cqi / 1.5)) !important;
            flex: 0 0 auto;
        }}
        .st-key-insight_charts [data-testid="stFullScreenFrame"]:has(> .stPlotlyChart) {{
            height: 100%;
        }}
        .st-key-insight_charts .stPlotlyChart {{
            height: 100%;
            border: 0;
            padding: 0;
            overflow: clip;
        }}
        .st-key-insight_charts [data-testid="stImage"] img {{
            width: 100%;
            height: auto;
            aspect-ratio: 3 / 2;
            object-fit: contain;
            background: {PALETTE['card']};
            border-radius: 14px;
        }}
        /* 仪表盘标题使用网页标题样式，随容器宽度调整。 */
        .st-key-assessment_gauge h3 {{
            text-align: center;
            font-size: clamp(21px, 2.5vw, 30px) !important;
            line-height: 1.25;
        }}
        .st-key-assessment_gauge .stPlotlyChart {{
            border: 0;
            padding: 0;
        }}
        /* 隐藏页脚 */
        footer {{visibility: hidden;}}
        /* 隐藏右上角自带的 Deploy 部署按钮（框架英文弹窗，课程演示用不到） */
        [data-testid="stBaseButton-header"] {{
            display: none !important;
        }}
        /* 隐藏右上角三点主菜单（Rerun / Clear cache 等框架自带项，非项目设置） */
        [data-testid="stMainMenuButton"] {{
            display: none !important;
        }}
        /* 保留 Streamlit 图标字体，避免图标以英文名称文字露出 */
        [data-testid="stIconMaterial"] {{
            font-family: "Material Symbols Outlined", "Material Symbols Rounded", sans-serif !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_mode_theme(mode: str) -> None:
    """在全局主题之上，按人群版本注入差异化样式：老年版放大字号，青少年版友好圆角。"""
    apply_theme()
    if mode == "elderly":
        # 老年版：在成人版样式上整体放大。根字号 + 组件字号双层处理，
        # 且关键元素用固定 px（不随容器宽度缩小），保证永远大于成人版。
        st.markdown(
            """
            <style>
            /* 根字号放大：所有用 rem 计量的组件（选项卡、提示框、输入框等）同步变大 */
            html { font-size: 18px; }
            .stApp { font-size: 1.2rem; line-height: 1.85; color: #1A2B3C; }
            /* 标题 */
            .stApp h1 { font-size: 36px !important; }
            .stApp h2 { font-size: 32px !important; }
            .stApp h3 { font-size: 34px !important; }
            .stApp h4 { font-size: 24px !important; }
            .st-key-assessment_gauge h3 { font-size: 32px !important; }
            section[data-testid="stSidebar"] h1 { font-size: 28px !important; }
            /* 指标卡：数字加大加粗。同时命中容器与内部所有子节点（含 testid 变体），
               避免 Streamlit 把数字放在内层元素里、外层规则管不到。 */
            .stApp [data-testid="stMetricValue"],
            .stApp [data-testid*="MetricValue"],
            .stApp [data-testid="stMetricValue"] *,
            .stApp [data-testid*="MetricValue"] * {
                font-size: 40px !important;
                font-weight: 800 !important;
                line-height: 1.2 !important;
            }
            .stApp [data-testid="stMetricLabel"],
            .stApp [data-testid*="MetricLabel"],
            .stApp [data-testid="stMetricLabel"] *,
            .stApp [data-testid*="MetricLabel"] * {
                font-size: 19px !important;
                font-weight: 600 !important;
            }
            .stApp [data-testid="stMetric"] { padding: 16px 18px; }
            /* 正文与说明文字 */
            main [data-testid="stMarkdownContainer"] p,
            main [data-testid="stMarkdownContainer"] li,
            .stApp [data-testid="stMarkdownContainer"] p,
            .stApp [data-testid="stMarkdownContainer"] li { font-size: 18px !important; }
            .stApp [data-testid="stCaptionContainer"],
            .stApp [data-testid="stCaptionContainer"] p { font-size: 17px !important; }
            /* 控件标签、输入内容、下拉选项 */
            .stApp [data-testid="stWidgetLabel"] p { font-size: 17px !important; }
            .stApp [data-baseweb="input"] input,
            .stApp [data-baseweb="base-input"] input,
            .stApp textarea,
            .stApp [data-baseweb="select"] span,
            .stApp [data-baseweb="select"] div,
            .stApp [data-baseweb="popover"] li,
            .stApp [role="option"] { font-size: 17px !important; }
            /* 多选标签（性别 / 年龄段 / BMI 分级的小胶囊） */
            .stApp [data-baseweb="tag"] { font-size: 16px !important; padding: 2px 8px !important; }
            .stApp [data-baseweb="tag"] span { font-size: 16px !important; line-height: 1.5; }
            /* 单选 / 复选 / 选项卡 */
            .stApp .stRadio label p, .stApp .stCheckbox label p { font-size: 18px !important; }
            .stApp [data-baseweb="tab"], .stApp [role="tab"] p { font-size: 17px !important; }
            /* 侧边栏 */
            section[data-testid="stSidebar"] .stRadio label p { font-size: 1.25rem !important; }
            section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
            section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
                font-size: 1.0625rem !important;
            }
            .st-key-site_nav [data-testid="stPageLink-NavLink"] p { font-size: 1.3rem !important; }
            /* 按钮 */
            .stButton > button, .stFormSubmitButton > button {
                font-size: 19px !important; padding: 12px 24px !important; border-radius: 12px;
            }
            /* 滑块 / 下拉 / 折叠面板 / 提示框 */
            .stSlider label, .stSelectbox label { font-size: 17px !important; }
            .stApp [data-testid="stExpander"] summary p,
            .stApp [data-testid="stExpander"] p { font-size: 17px !important; }
            .stApp [data-testid="stAlert"] p { font-size: 17px !important; }
            .stApp [data-testid="stNotification"] p { font-size: 17px !important; }
            /* 代码块与表格 */
            .stApp pre, .stApp code { font-size: 16px !important; }
            .stApp [data-testid="stTable"] td, .stApp [data-testid="stTable"] th {
                font-size: 16px !important;
            }
            /* 风险徽章（内联字号，用 !important 覆盖） */
            .risk-badge { font-size: 21px !important; padding: 12px 20px !important; }
            /* 自定义指标卡：不依赖 Streamlit 组件内部结构，字号由类名直接钉死 */
            .stat-card {
                background: #FFFFFF;
                border: 1px solid #E3EDF3;
                border-radius: 14px;
                padding: 14px 16px;
                box-shadow: 0 2px 8px rgba(15, 76, 117, 0.08);
                container-type: inline-size;   /* 供 cqi 按卡片宽度缩放字号 */
            }
            /* 标签与首页入口卡片的说明文字（18px、常规字重、同色）完全一致 */
            .stat-label { color: #3D5163; font-size: 18px; font-weight: 400; line-height: 1.6; }
            .stat-value {
                color: #0F4C75;
                font-size: 40px;                        /* 回退值 */
                font-size: clamp(26px, 2.75vw, 52px);   /* 随窗口宽度缩放 */
                font-size: clamp(24px, 17cqi, 52px);    /* 优先随卡片宽度缩放，始终比成人版大 6% */
                font-weight: 800;
                line-height: 1.2;
                margin-top: 2px;
                white-space: nowrap;
                letter-spacing: -0.5px;
            }
            /* 首页入口卡片与多模态卡片（覆盖内联字号） */
            .entry-icon { font-size: 40px !important; }
            .entry-name { font-size: 24px !important; }
            .entry-desc { font-size: 18px !important; line-height: 1.8 !important; }
            .mm-title { font-size: 20px !important; }
            .mm-tag { font-size: 14px !important; }
            .mm-body { font-size: 17px !important; line-height: 1.85 !important; }
            .mm-note { font-size: 15px !important; }
            /* 首页横幅标题 / 副标题放大 */
            .hero-title { font-size: 36px !important; }
            .hero-sub { font-size: 18px !important; }
            </style>
            """,
            unsafe_allow_html=True,
        )
    elif mode == "youth":
        # 青少年版：柔和圆角、青绿主调、科普卡片更宽松
        st.markdown(
            """
            <style>
            .stApp { font-size: 1.08rem; line-height: 1.7; }
            [data-testid="stMetric"], [data-testid="stBlockContainer"] { border-radius: 18px; }
            .stButton > button, .stFormSubmitButton > button { border-radius: 14px; }
            </style>
            """,
            unsafe_allow_html=True,
        )


def hero(title: str, subtitle: str) -> None:
    """落地页头部横幅：大标题 + 副标题 + 分隔装饰。"""
    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, {PALETTE['primary']} 0%, {PALETTE['secondary']} 100%);
            border-radius: 20px; padding: 32px 36px; color: #FFFFFF; margin-bottom: 24px;">
            <div class="hero-title" style="font-size: 30px; font-weight: 800; letter-spacing: 1px;">{title}</div>
            <div class="hero-sub" style="font-size: 15px; margin-top: 10px; color: #DCEEF7;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, desc: str = "") -> None:
    """统一小节标题。"""
    st.markdown(f"### {title}")
    if desc:
        st.caption(desc)


def audience_banner(mode: str) -> None:
    """人群模式横幅：版本标签 + 徽章 + 适用范围与版式说明，三档配色/字号可区分。"""
    from src import audience
    info = audience.mode_info(mode)
    if info["usable"]:
        status = f"适用人群：{info['range']} ｜ 可体验模型表单"
        bar = info["accent"]
    else:
        status = "本模型训练样本为 30 岁及以上体检人群，不含未成年样本，青少年模式仅提供健康科普，不启用患病预测"
        bar = PALETTE["teal"]

    # 横幅字号跟随人群版本倍数（成人 18/13/12，老年 ×1.3，青少年 ×1.08）
    scale = info.get("font_scale", 1.0)
    title_size = round(18 * scale)
    body_size = round(13 * scale)
    hint_size = round(12 * scale)

    st.markdown(
        f"""
        <div style="border-left:6px solid {bar};background:{PALETTE['card']};
            border:1px solid {PALETTE['line']};border-left-width:6px;border-radius:16px;
            padding:18px 22px;margin-bottom:18px;">
            <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
                <span style="font-size:{title_size}px;font-weight:800;color:{info['accent']};">{info['label']}</span>
                <span style="background:{info['accent']}1A;color:{info['accent']};border:1px solid {info['accent']};
                    border-radius:12px;padding:4px 12px;font-size:13px;font-weight:700;">{info['badge']}</span>
            </div>
            <div style="font-size:{body_size}px;color:{PALETTE['body']};margin-top:8px;line-height:1.7;">{status}</div>
            <div style="font-size:{hint_size}px;color:{PALETTE['body']};margin-top:4px;opacity:0.85;">{info['hint']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def youth_tip_card(tip: dict) -> str:
    """青少年科普卡片：纯中文标题与正文，青绿圆角风格。"""
    return (
        f'<div style="background:{PALETTE["card"]};border:1px solid {PALETTE["line"]};'
        f'border-left:4px solid {PALETTE["teal"]};border-radius:16px;padding:16px 18px;margin-bottom:12px;">'
        f'<div style="font-weight:800;color:{PALETTE["primary"]};font-size:16px;">'
        f'{tip["title"]}</div>'
        f'<div style="font-size:14px;color:{PALETTE["body"]};margin-top:6px;line-height:1.7;">{tip["text"]}</div>'
        f"</div>"
    )


def multimodal_card(title: str, tag: str, tag_color: str, body_html: str, accent: str) -> str:
    """生成多模态融合卡片 HTML：标题 + 状态标签 + 正文占位/说明。"""
    return (
        f'<div class="multimodal-card" style="background:{PALETTE["card"]};border:1px solid {PALETTE["line"]};'
        f'border-top:4px solid {accent};border-radius:16px;padding:18px;height:100%;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">'
        f'<span class="mm-title">{title}</span>'
        f'<span class="mm-tag" style="background:{tag_color}1A;color:{tag_color};border:1px solid {tag_color};'
        f'border-radius:10px;padding:3px 10px;">{tag}</span>'
        f"</div>"
        f'{body_html}</div>'
    )
