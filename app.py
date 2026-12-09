# -*- coding: utf-8 -*-
"""
app.py —— Streamlit 主程序（首页 + 群体洞察 / 个体演示 / 智能问答 / 关于与说明）

运行方式（项目根目录）：
  python -m streamlit run app.py
"""

from __future__ import annotations

from copy import deepcopy

import streamlit as st

from src import app_core, audience, config, theme
from src.plot_style import normalize_fonts, scale_fonts

# ----------------------------------------------------------------------------
# 页面基础配置
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="心筛 · 心血管体检数据分析",
    page_icon="❤️",
    layout="wide",
)

PAGE_PATHS = {
    "首页": "", "群体洞察": "insights", "个体演示": "assessment",
    "指标与指南": "guide", "智能问答": "questions", "关于与说明": "about",
}


INSIGHT_VIEWS = ("样本概览", "指标关系", "分布与生活方式", "固定测试集")
SCATTER_SAMPLE_CAP = 500
VIOLIN_SAMPLE_CAP = 600


@st.cache_data(max_entries=24, show_spinner=False)
def get_insight_figures(mode: str, filters: tuple, view: str) -> tuple:
    """只生成当前分类的图。回到同一组筛选时复用结果。"""
    from src import charts_variety, eda_plots

    df = get_cohort(mode, filters)
    if view == "样本概览":
        return (eda_plots.fig1_age_gender_dist(df), eda_plots.fig2_prevalence_by_age(df),
                eda_plots.fig7_category_bars(df))
    if view == "指标关系":
        scatter = charts_variety.bp_bmi_scatter(df, sample_n=SCATTER_SAMPLE_CAP)
        scatter.update_layout(
            margin=dict(t=94, b=64),
            title_text="收缩压与 BMI 的散点分布",
            legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom"),
        )
        correlation = eda_plots.fig3_correlation_heatmap(df, show_values=False)
        correlation.update_layout(margin=dict(t=76, b=88))
        rate = eda_plots.fig4_bp_bmi_heatmap(df)
        rate.update_layout(margin=dict(t=76, b=85))
        rate.update_xaxes(tickangle=-30, automargin=True)
        return scatter, correlation, rate
    radar = charts_variety.group_feature_radar(df)
    radar.update_layout(
        margin=dict(l=68, r=68, t=94, b=55),
        legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom"),
    )
    return (eda_plots.fig5_violin(df, cap=VIOLIN_SAMPLE_CAP),
            eda_plots.fig6_lifestyle_heatmap(df), radar)


@st.cache_data
def get_test_evaluation():
    import pandas as pd

    from src import charts_extra
    from src.evaluation import threshold_summary

    test = app_core.load_test()
    points = pd.DataFrame(threshold_summary(test, step / 100) for step in range(101))
    return len(test), charts_extra.risk_pyramid(test), points


@st.cache_resource
def get_shap_figure():
    import pandas as pd
    import plotly.graph_objects as go

    imp = pd.Series(app_core.load_shap_importance()).sort_values()
    labels = [theme.FEATURE_CN.get(k, k) for k in imp.index]
    fig = go.Figure(go.Bar(x=imp.values, y=labels, orientation="h",
                           marker_color=theme.PALETTE["primary"]))
    fig.update_layout(xaxis_title="平均 |SHAP 值|", template=config.CHART_TEMPLATE)
    return fig


# ----------------------------------------------------------------------------
# 首页落地页
# ----------------------------------------------------------------------------
def page_home(metrics: dict, mode: str, pages: dict) -> None:
    theme.hero(
        "心筛 · 心血管体检数据分析",
        "探索体检样本的分组差异、分类阈值的取舍，以及示例指标的模型输出。",
    )
    theme.audience_banner(mode)

    # 三个核心需求入口：用户一进来就能直接选择要做什么
    st.markdown("### 我想先做什么")
    entries = [
        ("🩺", "查看个体演示", "录入示例体检指标，查看模型概率与全量样本对照。", "个体演示", theme.PALETTE["primary"], "开始评估"),
        ("📊", "了解人群规律", "查看年龄、血压和 BMI 分组的样本内标签比例。", "群体洞察", theme.PALETTE["teal"], "查看图表"),
        ("💬", "咨询健康问题", "基于心血管指南知识库问答，回答标注出处，资料不足时建议就医。", "智能问答", theme.PALETTE["secondary"], "去提问"),
    ]
    cols = st.columns(3)
    for col, (icon, name, desc, target, color, btn) in zip(cols, entries):
        with col:
            st.markdown(
                f"""
                <div class="entry-card" style="flex:1 1 auto;">
                    <div class="entry-bar" style="height:4px;background:{color};border-radius:4px;margin-bottom:16px;"></div>
                    <div class="entry-icon">{icon}</div>
                    <div class="entry-name">{name}</div>
                    <div class="entry-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(btn, key=f"go_{target}", width="stretch"):
                st.switch_page(pages[target])

    # 次要指标条：弱展示，不抢占主入口
    f = metrics["final"]
    metric_cards([
        ("建模样本", f"{app_core.load_cleaned_count() / 10000:.2f} 万人"),
        ("模型 AUC", f"{f['auc']:.3f}"),
        ("指南知识卡", f"{app_core.guideline_count()} 条"),
        ("概率展示", "4 档"),
    ])

    st.caption("数据来源、字段字典与模型性能见「关于与说明」。")


# ----------------------------------------------------------------------------
# 页面一：群体洞察
# ----------------------------------------------------------------------------
def page_insight(mode: str = "adult") -> None:
    theme.section("📊 群体洞察", "按性别、年龄段和 BMI 分级查看样本图表。")
    theme.audience_banner(mode)

    # 青少年模式无对应样本，不展示成人统计图表
    if not audience.is_usable(mode):
        st.info("当前为青少年版：数据年龄覆盖 30–65 岁，青少年版提供科普内容，"
                "请切换到成人版或老年版查看群体洞察。")
        return

    with st.container(key="insight_dashboard"):
        show_insight_dashboard(mode)


@st.cache_data(max_entries=12, show_spinner=False)
def get_cohort(mode: str, filters: tuple):
    genders, ages, bmi = filters
    df = audience.filter_by_mode(app_core.load_clean(), mode)
    return df.loc[df["gender"].isin(genders) & df["age_group"].isin(ages)
                  & df["bmi_level"].isin(bmi)]


@st.cache_data(max_entries=36, show_spinner=False)
def get_cohort_summary(mode: str, filters: tuple) -> tuple:
    df = get_cohort(mode, filters)
    return len(df), df["cardio"].mean(), df["age_years"].mean(), df["bmi"].mean()


@st.fragment
def show_insight_dashboard(mode: str) -> None:
    gender_map = {"女": 1, "男": 2}
    controls = {
        f"{mode}_gender": ("性别", list(gender_map)),
        f"{mode}_age": ("年龄段", audience.mode_info(mode)["age_groups"]),
        f"{mode}_bmi": ("BMI 分级", ["偏瘦", "正常", "超重", "肥胖"]),
    }

    def reset_filters():
        for key, (_, options) in controls.items():
            st.session_state[key] = list(options)

    st.button("重置筛选", key=f"{mode}_reset", on_click=reset_filters)
    chosen = []
    for col, (key, (label, options)) in zip(st.columns(3), controls.items()):
        if key not in st.session_state:
            st.session_state[key] = list(options)
        chosen.append(col.multiselect(label, options, key=key, persist_state="session"))

    genders, ages, bmi = chosen
    filters = (tuple(sorted(gender_map[g] for g in genders)), tuple(sorted(ages)), tuple(sorted(bmi)))
    count, prevalence, age, bmi_mean = get_cohort_summary(mode, filters)
    st.subheader("当前筛选样本")
    if not count:
        st.info("当前条件无样本。请增加筛选选项，或点击「重置筛选」。")
    else:
        metric_cards([
            ("样本量", f"{count:,} 条"),
            ("标签阳性比例", f"{prevalence:.1%}"),
            ("平均年龄", f"{age:.0f} 岁"),
            ("平均 BMI", f"{bmi_mean:.1f}"),
        ])

    view = st.radio("图表分类", INSIGHT_VIEWS, horizontal=True, key="insight_view", persist_state="session")
    if not count and view != "固定测试集":
        return
    with st.container(key="insight_charts", gap="medium"):
        if view == "固定测试集":
            show_test_evaluation()
            panel = st.expander("模型解释示例（SHAP）", key="test_shap", on_change="rerun")
            if panel.open:
                with panel:
                    st.caption("SHAP 图使用固定测试样本，解释一个底层 LightGBM 模型的原始分数。")
                    for filename, caption in (
                        ("shap_beeswarm.png", "SHAP 蜂群图（全局归因）"),
                        ("shap_dependence_apsys.png", "收缩压依赖图"),
                    ):
                        image = config.FIG_DIR / filename
                        if image.exists():
                            st.image(str(image), caption=caption, width="stretch")
            return
        if view == "指标关系":
            st.caption(f"散点图展示 {min(count, SCATTER_SAMPLE_CAP):,} 条筛选样本，两张热力图使用全部筛选样本。"
                       "收缩压以 5 mmHg 为步长记录，散点横向抖动 2 mmHg 以内以便看清重叠点；"
                       "常量指标的相关系数和少于 20 条样本的比例留白。")
        elif view == "分布与生活方式":
            st.caption(f"小提琴图每组最多展示 {VIOLIN_SAMPLE_CAP:,} 条样本。"
                       "生活方式热力图使用全部筛选样本，少于 20 条的格子留白。")
        elif view == "样本概览":
            st.caption("以下图表均使用当前筛选样本：年龄与性别构成、各年龄段标签阳性比例、"
                       "血压 / BMI 分级患病率（含 95% 置信区间），以及人群分层旭日图。")
        for number, figure in enumerate(get_insight_figures(mode, filters, view)):
            show_insight_chart(figure, key=f"insight_{view}_{number}")
        if view == "样本概览":
            show_pyecharts_chart("样本概览", mode, filters)


def chart_scale() -> float:
    """当前人群版本的图内字号倍数：成人 1.0、老年 1.3、青少年 1.08。"""
    return config.AUDIENCE_MODES[st.session_state.get("site_mode", "adult")]["font_scale"]


def metric_cards(items: list[tuple[str, str]]) -> None:
    """指标卡：老年版用自定义 HTML（字号 44px/19px 由样式类固定），其余版本沿用 st.metric。"""
    if chart_scale() < 1.3:
        for column, (label, value) in zip(st.columns(len(items)), items):
            column.metric(label, value)
        return
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.markdown(
            f'<div class="stat-card"><div class="stat-label">{label}</div>'
            f'<div class="stat-value">{value}</div></div>',
            unsafe_allow_html=True,
        )


def show_chart(figure, *, height: int | None = None, modebar: bool = True) -> None:
    """单图统一渲染：先统一字体，再按版本放大；固定高度的图按同倍数加高。"""
    factor = chart_scale()
    figure = normalize_fonts(deepcopy(figure))
    if factor > 1.0:
        scale_fonts(figure, factor)
    options = {"width": "stretch", "theme": None, "config": {"displayModeBar": modebar}}
    if height is not None:
        figure.update_layout(height=round(height * factor))
        options["height"] = round(height * factor)
    st.plotly_chart(figure, **options)


@st.cache_data(show_spinner=False)
def get_pyecharts_html(mode: str, filters: tuple, factor: float) -> str:
    """构建并渲染人群分层旭日图（含本地内联 ECharts JS），按人群版本决定字号。"""
    from src import echarts_views

    cohort = get_cohort(mode, filters)
    return echarts_views.render_offline(echarts_views.population_sunburst(cohort, factor=factor))


def show_pyecharts_chart(view: str, mode: str, filters: tuple) -> None:
    """把人群视图中的 Pyecharts 高级图（旭日图）渲染到页面，画布更大避免拥挤。"""
    import streamlit.components.v1 as components

    factor = chart_scale()
    html = get_pyecharts_html(mode, filters, factor)
    components.html(html, height=round(680 * factor), scrolling=True)


def show_insight_chart(figure, *, key: str) -> None:
    """使图表填充仪表板统一的画布：先统一字体，老年版再放大并加高画布。"""
    factor = chart_scale()
    figure = normalize_fonts(deepcopy(figure))
    if factor > 1.0:
        scale_fonts(figure, factor)
        figure.update_layout(height=600 + round(200 * (factor - 1.0)))
    else:
        figure.update_layout(height=600)
    st.plotly_chart(figure, width="stretch", height="stretch", theme=None, key=key,
                    config={"scrollZoom": False})


@st.fragment
def show_test_evaluation() -> None:
    from src import charts_extra

    count, distribution, points = get_test_evaluation()
    default = app_core.load_metrics()["final"]["threshold"]
    st.subheader(f"固定测试集（{count:,} 条）")
    st.caption("下方两图使用完整测试集，独立于上方人群筛选。10%、30%、50% 是图表展示分档，分类阈值单独设置。")
    show_insight_chart(distribution, key="test_distribution")
    selected = st.slider("二分类阈值", 0, 100, 50, format="%d%%",
                         key="test_threshold", persist_state="session")
    current = points.iloc[selected]
    show_insight_chart(charts_extra.threshold_tradeoff(points, selected / 100), key="test_tradeoff")
    metric_cards([
        ("召回率", f"{current['recall']:.2%}"),
        ("精确率", f"{current['precision']:.2%}"),
        ("误报率", f"{current['fpr']:.2%}"),
        ("判阳性人数", f"{int(current['marked']):,}"),
    ])
    balanced, recall_first = points.iloc[50], points.iloc[int(round(default * 100))]
    prevalence = (recall_first["tp"] + recall_first["fn"]) / count
    st.caption(
        f"默认停在 50% 平衡点：召回 {balanced['recall']:.1%}、精确率 {balanced['precision']:.1%}。"
        f"验证集选出的 {default:.0%} 属召回优先：召回 {recall_first['recall']:.1%}，"
        f"但精确率仅 {recall_first['precision']:.1%}，与 {prevalence:.1%} 的基线阳性率接近"
        f"（相当于全员标阳性）。当前阈值漏报 {int(current['fn']):,} 人、误报 {int(current['fp']):,} 人。"
    )


# ----------------------------------------------------------------------------
# 页面二：个体演示
# ----------------------------------------------------------------------------
def _gender_label(x: int) -> str:
    return "女" if x == 1 else "男"


def _level_label(x: int) -> str:
    return {1: "正常", 2: "偏高", 3: "很高"}[x]


def _yn_label(x: int) -> str:
    return "否" if x == 0 else "是"


def page_predict(mode: str = "adult") -> None:
    theme.section("🩺 个体演示与解读", "录入示例指标，查看体检患病标签的模型估计概率和指标对照。")
    theme.audience_banner(mode)

    # 青少年模式：模型不适用，只展示健康科普，不启用预测表单
    if not audience.is_usable(mode):
        st.warning("本项目模型使用 30–65 岁的体检数据。青少年版展示科普资料。")
        st.markdown("### 青少年心血管健康提示")
        tips = audience.youth_tips()
        cols = st.columns(2)
        for i, tip in enumerate(tips):
            with cols[i % 2]:
                st.markdown(theme.youth_tip_card(tip), unsafe_allow_html=True)
        return

    st.caption("课程演示使用公开体检数据中的现患标签，结果仅用于理解模型。")
    age_min, age_max = audience.mode_info(mode)["prediction_age"]
    with st.form(f"input_form_{mode}"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.slider("年龄（岁）", age_min, age_max, (age_min + age_max) // 2, key=f"prediction_age_{mode}")
            gender = st.selectbox("性别", [1, 2], format_func=_gender_label)
            height = st.slider("身高（cm）", 140, 200, 170)
            weight = st.slider("体重（kg）", 35, 150, 75)
        with c2:
            ap_hi = st.slider("收缩压（mmHg）", 90, 220, 145)
            ap_lo = st.slider("舒张压（mmHg）", 60, 140, 92)
            cholesterol = st.selectbox("胆固醇", [1, 2, 3], format_func=_level_label)
            gluc = st.selectbox("血糖", [1, 2, 3], format_func=_level_label)
        with c3:
            smoke = st.selectbox("吸烟", [0, 1], format_func=_yn_label)
            alco = st.selectbox("饮酒", [0, 1], format_func=_yn_label)
            active = st.selectbox("规律活动", [0, 1], format_func=_yn_label)
        submitted = st.form_submit_button("开始评估")

    result_key = f"prediction_result_{mode}"
    if submitted:
        if ap_hi <= ap_lo:
            st.session_state.pop(result_key, None)
            st.warning("收缩压应高于舒张压，请重新录入。")
            return

        from src import rag

        values = dict(age=age, gender=gender, height=height, weight=weight,
                      ap_hi=ap_hi, ap_lo=ap_lo, cholesterol=cholesterol, gluc=gluc,
                      smoke=smoke, alco=alco, active=active)
        with st.spinner("正在计算评估结果…"):
            row = app_core.build_input_row(values)
            prob = app_core.predict_prob(app_core.load_model(), row)
            cards = rag.retrieve(f"血压 {ap_hi}/{ap_lo} BMI {row['bmi'].iloc[0]:.1f} 胆固醇 {cholesterol}",
                                 top_k=3)
        st.session_state[result_key] = values, row, prob, cards

    result = st.session_state.get(result_key)
    if result is not None:
        show_prediction(*result)

    if app_core.load_shap_importance():
        panel = st.expander("📌 全局特征贡献排序（SHAP）", on_change="rerun", key="personal_shap")
        if panel.open:
            with panel:
                show_chart(get_shap_figure())


def show_prediction(values, row, prob: float, cards: list) -> None:
    import pandas as pd

    from src import charts_extra, report

    level = app_core.risk_level(prob)
    with st.container(border=True, key="assessment_gauge"):
        st.markdown("### 患病标签的模型估计概率")
        show_chart(charts_extra.probability_gauge(prob, level), height=315, modebar=False)
    st.markdown(theme.risk_badge(level, prob), unsafe_allow_html=True)
    st.caption("概率展示分档为 <10%、10%–<30%、30%–<50%、≥50%。这些区间用于阅读图表。")

    summary = app_core.data_summary()
    st.caption("下图参考全量清洗样本的中位数和标准差。")
    show_chart(charts_extra.deviation_chart(row, pd.Series(summary["medians"]),
                                           pd.Series(summary["stds"])))

    flags = report.high_risk_flags(values)
    if flags:
        st.subheader("按预设规则提示的指标")
        severe_keys = ("很高", "肥胖", "高血压")
        for flag in flags:
            dot = "#C62828" if any(key in flag for key in severe_keys) else "#EF6C00"
            st.markdown(
                f'<span style="color:{dot};font-weight:700;">●</span> '
                f'<span style="color:{theme.PALETTE["ink"]};">{flag}</span>',
                unsafe_allow_html=True,
            )

    st.subheader("指标解读与参考资料")
    st.markdown(report.fallback_report(values, prob, level, cards))
    with st.expander("展开参考资料"):
        for card in cards:
            show_reference(card)


# ----------------------------------------------------------------------------
# 页面：指标与指南
# ----------------------------------------------------------------------------
def show_reference(card: dict) -> None:
    st.markdown(theme.markdown_literal(f"[{card['id']}] {card['topic']} · {card['text']}"))
    if card["url"].startswith("https://"):
        st.markdown(f"[{theme.markdown_literal(card['source'])}](<{card['url']}>)"
                    f" · {theme.markdown_literal(card['section'])}")
    else:
        st.caption(f"{card['source']} · {card['section']}")


def page_multimodal(mode: str = "adult") -> None:
    from src import rag

    theme.section("体检指标与指南辅助解读", "体检指标用于模型打分，指南资料用于浏览和科普解读。")
    theme.audience_banner(mode)
    topic = st.selectbox("浏览资料主题", ["血压", "BMI", "胆固醇", "血糖", "运动", "膳食"])
    for card in rag.retrieve(topic):
        show_reference(card)


# ----------------------------------------------------------------------------
# 页面三：智能问答（RAG）
# ----------------------------------------------------------------------------
def page_qa(mode: str) -> None:
    theme.section("💬 指南问答", "可输入带数字的 BMI、身高体重、血压或心率问题，也可以查阅健康科普资料。")
    with st.container(key="question_panel"):
        show_chat(mode)


@st.fragment
def show_chat(mode: str) -> None:
    use_online = False
    if config.load_api_key():
        # 探测校园接口可达性（最多 25 秒缓存一次；只请求模型列表，不消耗对话额度）
        import time as _time

        net_status = st.session_state.get("qa_net_status")
        now = _time.monotonic()
        if net_status is None or now - net_status[0] > 25:
            from src import llm as _llm

            net_status = (now, _llm.ping())
            st.session_state["qa_net_status"] = net_status
        reason = net_status[1]
        if reason:
            st.info(f"当前网络无法访问校园大模型：{reason}。"
                    "校园联网问答仅在校园网/校内 VPN 内可用，已自动使用本地指南问答。")
            st.checkbox("使用校园大模型联网问答（当前不可用）", key="qa_use_online",
                        persist_state="session", disabled=True)
            if st.button("重新检测网络", key="qa_reping"):
                st.session_state.pop("qa_net_status", None)
                st.rerun()
        else:
            use_online = st.checkbox("使用校园大模型联网问答", key="qa_use_online",
                                     persist_state="session")
            if use_online:
                st.caption("DeepSeek-V4-Pro 会联网查找公开健康资料，并在回答中提供原文链接。"
                           "体检指标在本地计算，外部检索使用通用科普关键词。请勿输入身份信息或个人病历。")
    else:
        st.caption("未配置校园模型密钥，当前使用本地指南问答。")
    history = st.session_state.setdefault("history", [])
    quick = ["血压 150/95 属于几级高血压？", "BMI 27 属于什么范围？",
             "每天食盐摄入量建议不超过多少？", "出现胸痛胸闷应该怎么办？"]
    columns = st.columns(2)
    selected = None
    for index, question in enumerate(quick):
        if columns[index % len(columns)].button(question, width="stretch"):
            selected = question
    if history:
        clear_column, _ = st.columns([1, 4])
        if clear_column.button("清空对话", key="qa_clear"):
            st.session_state["history"] = []
            st.rerun()

    messages = st.container(height=440, autoscroll=True, border=False, key="qa_messages")
    typed = st.chat_input("请输入健康科普问题", max_chars=300, key="qa_input")
    question = (selected or typed or "").strip()
    with messages:
        if not history and not question:
            st.caption("选择上方示例，或在下方输入想了解的问题。")
        for item in history:
            show_chat_exchange(item)
    if not question:
        return

    from src import campus_qa, health_web, llm, qa_numbers, rag, report

    with messages:
        with st.chat_message("user"):
            st.markdown(theme.markdown_literal(question))
        # 同一问题在同一模式下重复提问时直接复用上次回答
        cache = st.session_state.setdefault("qa_cache", {})
        cache_key = (mode, use_online, question)
        if cache_key in cache:
            item = dict(cache[cache_key])
            history.append(item)
            show_chat_answer(item)
            return
        numeric_answer = qa_numbers.interpret(question, youth_mode=mode == "youth")
        prompt_question = question
        local_cards = []
        fallback_cards = []
        if numeric_answer:
            cards_by_id = {card["id"]: card for card in rag.load_cards()}
            local_cards = [cards_by_id[ref] for ref in numeric_answer.references]
            fallback_cards = [cards_by_id[ref] for ref in numeric_answer.lifestyle_references]
            topics = "、".join(dict.fromkeys(card["topic"] for card in (fallback_cards or local_cards)))
            prompt_question = f"请解释以下科普主题，并给出相应的日常注意事项：{topics}。" if topics else ""

        detail = ""
        failure = ""
        result = None
        if use_online and campus_qa.has_personal_details(prompt_question):
            detail = "这条问题包含个人身份或就诊信息，已留在本地处理。"
        elif use_online and prompt_question and not (numeric_answer and numeric_answer.urgent_symptoms):
            with st.spinner("校园模型正在联网查资料并整理回答…"):
                try:
                    result = campus_qa.answer(prompt_question)
                    if result is None:
                        detail = "未检索到足够相关的公开在线资料。"
                except llm.LLMUnavailable as error:
                    failure = "校园服务暂不可用"
                    detail = str(error)
                except health_web.WebSearchUnavailable as error:
                    failure = "联网检索暂不可用"
                    detail = str(error)

        if result:
            answer, cards = result
            source = "校园大模型 DeepSeek-V4-Pro · 联网资料"
        else:
            if numeric_answer:
                cards = fallback_cards
            elif rag.is_in_domain(question):
                cards = rag.retrieve(question, top_k=3, min_relative_score=0.30)
            else:
                cards = []
            answer = report.local_rag_answer(prompt_question, cards)
            source = "本地资料检索" if cards else "知识库未覆盖"
        if numeric_answer:
            if cards:
                heading = "饮食与生活" if fallback_cards else "资料补充"
                answer = f"{numeric_answer.text}\n\n**{heading}**\n\n{answer}"
                source = f"本地指标解读 · {source}"
            else:
                answer, source = numeric_answer.text, "本地指标解读"
        if failure:
            source += f"（{failure}）"
        cited_cards = {card["id"]: card for card in local_cards + cards}
        item = {"q": question, "answer": answer, "cards": list(cited_cards.values()), "source": source,
                "detail": detail}
        cache[cache_key] = item
        history.append(item)
        show_chat_answer(item)


def show_chat_exchange(item: dict) -> None:
    with st.chat_message("user"):
        st.markdown(theme.markdown_literal(item["q"]))
    show_chat_answer(item)


def show_chat_answer(item: dict) -> None:
    with st.chat_message("assistant"):
        st.caption(f"回答来源：{item['source']}")
        if item.get("detail"):
            st.caption(item["detail"])
        st.markdown(theme.normalize_ranges(item["answer"]))
        if item["cards"]:
            with st.expander("引用资料"):
                for card in item["cards"]:
                    show_reference(card)


# ----------------------------------------------------------------------------
# 页面四：关于与说明
# ----------------------------------------------------------------------------
def page_about(metrics: dict) -> None:
    import pandas as pd
    import plotly.graph_objects as go

    st.header("ℹ️ 关于本系统")
    st.markdown(
        "**心筛 · 心血管体检数据分析** 是《数据可视化技术》课程项目，"
        "基于公开体检数据完成风险建模、可解释性分析、可视化系统与指南知识库问答。"
    )

    st.subheader("数据来源")
    st.markdown(f"[原始 CSV 下载]({config.DATA_URL}) · [字段与标签说明]({config.DATA_DOC_URL})")
    st.caption("本地快照名为 cardio_train.csv，70,000 条，13 个字段。")
    st.caption(f"SHA-256：{metrics.get('data_sha256', '见项目报告')}")
    st.write("指南知识卡的具体版本和章节见「指标与指南」。")

    st.subheader("模型性能（测试集）")
    f = metrics["final"]
    metric_cards([
        ("AUC", f"{f['auc']:.3f}"),
        ("AP", f"{f['ap']:.3f}"),
        ("召回率", f"{f['recall']:.3f}"),
        ("精确率", f"{f['precision']:.3f}"),
        ("Brier", f"{f['brier']:.3f}"),
    ])
    st.write(f"主模型：{f['model']}；分类阈值：{f['threshold']}（验证集选择，课程演示）")

    if "calibration" in metrics:
        before, after = (metrics["calibration"][key] for key in ("before", "after"))
        st.write(f"同一测试集 Brier · 校准前 {before['brier']:.4f} · 校准后 {after['brier']:.4f}")
        calibration_fig = go.Figure()
        for label, values in (("校准前", before), ("校准后", after)):
            calibration_fig.add_scatter(x=values["predicted"], y=values["observed"],
                                        mode="lines+markers", name=label)
        calibration_fig.add_scatter(x=[0, 1], y=[0, 1], name="理想对角线", line=dict(dash="dash", color="gray"))
        calibration_fig.update_layout(xaxis_title="箱内平均模型概率", yaxis_title="箱内实测阳性比例")
        show_chart(calibration_fig)

    st.subheader("字段字典")
    st.dataframe(pd.DataFrame(app_core.FIELD_DICT, columns=["字段", "含义", "取值/单位"]),
                 width="stretch", hide_index=True)

    st.subheader("技术栈")
    st.write("Python · pandas · LightGBM · XGBoost · scikit-learn · SHAP · Plotly · Streamlit · jieba · BM25 · BGE 重排序 · 校园大模型 API")

    st.subheader("免责声明")
    st.warning("本系统用于课程演示。概率描述模型对体检标签的估计，"
               "不构成医疗诊断；\n\n"
               "如有不适请及时就医，以临床检查结论为准。")


# ----------------------------------------------------------------------------
# 主入口
# ----------------------------------------------------------------------------
def main() -> None:
    # 初始化兼容旧链接。切换页面时由 Streamlit 管理地址和滚动位置。
    if "site_mode" not in st.session_state:
        requested_mode = st.query_params.get("mode", st.session_state.get("audience"))
        st.session_state["site_mode"] = requested_mode if requested_mode in config.AUDIENCE_MODES else "adult"

    def home():
        page_home(app_core.load_metrics(), mode, pages)

    actions = (home, lambda: page_insight(mode), lambda: page_predict(mode),
               lambda: page_multimodal(mode), lambda: page_qa(mode), lambda: page_about(app_core.load_metrics()))
    pages = {name: st.Page(action, title=name, url_path=path, default=not path)
             for (name, path), action in zip(PAGE_PATHS.items(), actions)}
    current = st.navigation(list(pages.values()), position="hidden")

    aliases = {"风险预测": "个体演示", "多模态融合": "指标与指南"}
    requested = st.query_params.get("page")
    requested = aliases.get(requested, requested)
    if requested in pages:
        if requested != current.title:
            st.switch_page(pages[requested])
        del st.query_params["page"]

    with st.sidebar:
        st.title("⚙️ 功能设置")
        mode = st.radio("使用版本", list(config.AUDIENCE_MODES),
                        format_func=lambda value: config.AUDIENCE_MODES[value]["label"], key="site_mode")
        st.caption("功能页面")
        with st.container(key="site_nav", gap="xxsmall"):
            for page in pages.values():
                st.page_link(page, label=page.title, width="stretch")
        st.caption("数据可视化技术 · 课程项目")

    theme.apply_mode_theme(mode)
    current.run()

if __name__ == "__main__":
    main()
