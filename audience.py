# -*- coding: utf-8 -*-
"""
audience.py —— 人群分层适配

按使用人群分三档：成人版、老年版、青少年版。
- 成人 / 老年：基于真实体检样本，可进入风险评估；
- 青少年：本模型训练样本均为 30 岁及以上，不含未成年样本，
  因此青少年模式只展示健康科普，不启用患病预测（避免把成人统计模型套用到未成年人）。
"""

from __future__ import annotations

from src import config


def mode_info(mode: str) -> dict:
    """读取某一档人群的配置，未知模式回退到成人版。"""
    return config.AUDIENCE_MODES.get(mode, config.AUDIENCE_MODES["adult"])


def filter_by_mode(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """按人群模式在群体洞察页筛选对应年龄段样本；青少年模式无对应样本，返回空表。"""
    info = mode_info(mode)
    if not info["age_groups"]:
        return df.iloc[0:0]
    return df[df["age_group"].isin(info["age_groups"])]


def is_usable(mode: str) -> bool:
    """该人群是否可启用模型风险评估。"""
    return mode_info(mode)["usable"]


def elderly_emphasis() -> list[str]:
    """老年版专属解读侧重：随访、用药与血压血脂管理提示。"""
    return [
        "老年人群血管弹性下降，血压波动与体位性低血压更常见，建议居家规律测量并记录。",
        "重点关注收缩压、胆固醇与血糖指标，异常时按医嘱复查，不自行停药或加药。",
        "运动以快走、太极等温和项目为主，避免晨起剧烈运动，注意防跌倒。",
    ]


def youth_tips() -> list[dict]:
    """青少年健康科普条目（模型不适用，仅作生活方式引导），纯中文展示。"""
    return [
        {"title": "规律作息",
         "text": "保证 8 小时左右睡眠，减少熬夜，避免长时间久坐与屏幕疲劳。"},
        {"title": "均衡饮食",
         "text": "少高油高盐高糖零食，多蔬菜、水果与优质蛋白，控制含糖饮料。"},
        {"title": "适量运动",
         "text": "每周累计 150 分钟中等强度运动，结合有氧与力量练习，循序渐进。"},
        {"title": "远离烟酒",
         "text": "不吸烟、不饮酒，避免二手烟环境，保护心血管与发育。"},
        {"title": "定期体检",
         "text": "在校体检关注血压、身高体重与视力指标，有家族史可向校医咨询。"},
    ]


def audience_advice(mode: str) -> list[str]:
    """按人群返回额外的建议侧重；成人版返回空列表（用通用建议即可）。"""
    if mode == "elderly":
        return elderly_emphasis()
    return []
