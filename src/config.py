# -*- coding: utf-8 -*-
"""
config.py —— 项目全局配置
集中管理：目录路径、字段清单、风险分级阈值、配色、大模型接口信息。
其他模块统一从这里取常量，避免散落在各脚本里。
"""

import os                       # 读取环境变量
from pathlib import Path         # 跨平台路径对象

# ----------------------------------------------------------------------------
# 1. 目录路径
# ----------------------------------------------------------------------------
# ROOT 为项目根目录（src 的上一级），__file__ 是当前文件 src/config.py
ROOT = Path(__file__).resolve().parent.parent

# 原始数据目录（天池心血管数据集 cardio_train.csv，分号分隔）
RAW_DIR = ROOT / "data" / "raw"
# 清洗后数据目录（parquet）
PROCESSED_DIR = ROOT / "data" / "processed"
# 知识库语料目录（指南知识卡 jsonl）
KB_DIR = ROOT / "data" / "kb"
# 大模型返回结果缓存目录（离线演示兜底）
LLM_CACHE_DIR = ROOT / "data" / "llm_cache"
# 训练好的模型对象目录
MODEL_DIR = ROOT / "models"
# 报告用静态图目录
FIG_DIR = ROOT / "assets" / "figures"

# 原始数据文件名
DATA_URL = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/mlbootcamp5_train.csv"
DATA_DOC_URL = "https://mlcourse.ai/book/topic02/assignment02_analyzing_cardiovascular_desease_data_solution.html"
RAW_FILE = RAW_DIR / "cardio_train.csv"
# 清洗后数据文件名
CLEAN_FILE = PROCESSED_DIR / "cardio_clean.parquet"
# 清洗日志（行数、剔除原因、衍生字段）
CLEAN_LOG_FILE = PROCESSED_DIR / "cleaning_log.json"
# 模型指标表
METRICS_FILE = MODEL_DIR / "metrics.json"
# 保存的主模型（LightGBM + 概率校准）
MODEL_FILE = MODEL_DIR / "lgbm_calibrated.pkl"
# 测试集快照（含模型预测概率，供解释性分析与系统演示复用）
TEST_FILE = PROCESSED_DIR / "test_snapshot.parquet"

# 确保上述目录存在（首次运行时自动创建）
for _d in (RAW_DIR, PROCESSED_DIR, KB_DIR, LLM_CACHE_DIR, MODEL_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 2. 字段定义
# ----------------------------------------------------------------------------
# 原始字段（与数据集表头一一对应）
RAW_COLUMNS = [
    "id", "age", "gender", "height", "weight", "ap_hi", "ap_lo",
    "cholesterol", "gluc", "smoke", "alco", "active", "cardio",
]

# 入模特征（数值型，LightGBM 可直接使用）
MODEL_FEATURES = [
    "age_years",        # 年龄（岁，由原始 age 换算）
    "gender",           # 性别：1 女 / 2 男
    "height",           # 身高 cm
    "weight",           # 体重 kg
    "ap_hi",            # 收缩压 mmHg
    "ap_lo",            # 舒张压 mmHg
    "cholesterol",      # 胆固醇：1 正常 / 2 偏高 / 3 很高
    "gluc",             # 血糖：1 正常 / 2 偏高 / 3 很高
    "smoke",            # 吸烟：0 否 / 1 是
    "alco",             # 饮酒：0 否 / 1 是
    "active",           # 体力活动：0 不活跃 / 1 活跃
    "bmi",              # 体质指数（衍生）
    "pulse_pressure",   # 脉压差（衍生）
    "map",              # 平均动脉压（衍生）
]

# 目标变量名
TARGET = "cardio"

# 分组展示用的类别字段（不直接入模，用于可视化与统计检验）
GROUP_COLS = ["bp_category", "bmi_level", "age_group"]

# 类别字段与二值字段（卡方检验用）
CAT_COLS = ["gender", "smoke", "alco", "active", "cholesterol", "gluc"]
# 连续字段（Mann-Whitney U 检验用）
NUM_COLS = ["age_years", "height", "weight", "ap_hi", "ap_lo", "bmi", "pulse_pressure", "map"]

# ----------------------------------------------------------------------------
# 3. 风险分级阈值（模型输出概率 → 风险等级）
# ----------------------------------------------------------------------------
RISK_THRESHOLDS = [0.10, 0.30, 0.50]          # 低 / 中 / 高 / 极高 的分界
RISK_LABELS = ["低于 10%", "10%–<30%", "30%–<50%", "50% 及以上"]

# 风险梯度配色（绿 → 黄 → 橙 → 红）
RISK_COLORS = {
    "低于 10%": "#2E7D32",
    "10%–<30%": "#F9A825",
    "30%–<50%": "#EF6C00",
    "50% 及以上": "#C62828",
}

# 患病率分级配色（与风险梯度同一套语义色）：低绿、中黄、偏高橙、高红
PREVALENCE_BANDS = [
    (0.30, "#2E7D32"),   # <30%：偏低，健康绿
    (0.45, "#F9A825"),   # 30%~45%：关注，黄
    (0.60, "#EF6C00"),   # 45%~60%：偏高，橙
    (1.01, "#C62828"),   # ≥60%：高，红
]


def prevalence_color(rate: float) -> str:
    """按患病率返回语义色：<30% 绿，30%~45% 黄，45%~60% 橙，≥60% 红。"""
    for upper, color in PREVALENCE_BANDS:
        if rate < upper:
            return color
    return PREVALENCE_BANDS[-1][1]

# ----------------------------------------------------------------------------
# 3.1 人群适配模式
# ----------------------------------------------------------------------------
# 说明：本数据集清洗后年龄为 30~65 岁，不含未成年样本，因此青少年模式
# 仅做健康科普、不启用患病预测；成人与老年模式可基于真实样本做评估。
# age_groups 对应数据集中的 age_group 取值，用于群体洞察页按人群筛选。
AUDIENCE_MODES = {
    "adult": {
        "label": "成人版",
        "short": "成人",
        "range": "30–59 岁",
        "prediction_age": (30, 59),
        "usable": True,
        "age_groups": ["40 岁以下", "40-49 岁", "50-59 岁"],
        "accent": "#0F4C75",
        "badge": "标准版",
        "font_scale": 1.0,
        "hint": "默认字号与版式，面向成年体检人群。",
    },
    "elderly": {
        "label": "老年版",
        "short": "老年",
        "range": "60–65 岁",
        "prediction_age": (60, 65),
        "usable": True,
        "age_groups": ["60 岁及以上"],
        "accent": "#6A1B9A",
        "badge": "大字版 · 老年友好",
        "font_scale": 1.3,
        "hint": "全局放大字号、图表字号与按钮，加大指标字号，提高文字对比度，便于阅读。",
    },
    "youth": {
        "label": "青少年版",
        "short": "青少年",
        "range": "18 岁以下",
        "usable": False,
        "age_groups": [],
        "accent": "#2A9D8F",
        "badge": "科普版 · 青少年友好",
        "font_scale": 1.08,
        "hint": "圆角友好卡片，纯中文科普，只做生活方式引导、不做患病预测。",
    },
}

# 全局图表配色（Plotly 模板统一）
CHART_TEMPLATE = "plotly_white"
PRIMARY_COLOR = "#1565C0"
SECONDARY_COLOR = "#7E57C2"

# 图表统一字体（黑体类，标题与数字加粗由布局层控制）
CHART_FONT = "Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"

# 高对比分类色板（用于类别分组，保证深浅区分清晰）
CAT_PALETTE = ["#0F4C75", "#EC407A", "#2A9D8F", "#F9A825",
               "#7E57C2", "#EF6C00", "#2E7D32", "#455A64"]

# ----------------------------------------------------------------------------
# 4. 校园大模型 API 配置（依据《DeepSeek-V4-Pro API 接口文档 v1.0》）
# ----------------------------------------------------------------------------
# 统一聊天补全入口
CHAT_URL = "https://apiai.sztu.edu.cn/v1/chat/completions"
# 向量（嵌入）入口（文档中模型名为 bge-reranker-v2-m3，返回向量）
EMBED_URL = "https://apiai.sztu.edu.cn/v1/embeddings"
# 文档重排序入口
RERANK_URL = "https://apiai.sztu.edu.cn/v1/rerank"

# 默认对话模型
CHAT_MODEL = "deepseek-v4-pro"
# 嵌入 / 重排序模型
EMBED_MODEL = "bge-reranker-v2-m3"

# 连接超时（秒）：连接 60s，读取 600s，与文档一致
REQUEST_TIMEOUT = (60, 600)


def _normalize_api_key(raw: str) -> str:
    """清洗 Key：去除首尾空白、引号，以及误带的「api key：/api key:」前缀。"""
    key = raw.strip().strip('"').strip("'").strip()
    # 兼容把说明文字一起粘进来的情况，如 “api key：xxxx”“API Key: xxxx”
    for prefix in ("api key：", "api key:", "API Key：", "API Key:", "apikey：", "apikey:"):
        if key.lower().startswith(prefix.lower()):
            key = key[len(prefix):].strip().strip('"').strip("'").strip()
    return key if all(33 <= ord(char) <= 126 for char in key) else ""


def load_api_key() -> str | None:
    """读取环境变量或本机 .env，支持引用独立存放的密钥文本。"""
    local_settings = {}
    try:
        for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() in ("CARDIO_API_KEY", "CARDIO_API_KEY_FILE"):
                local_settings[name.strip()] = value
    except (OSError, UnicodeError):
        pass

    for settings in (os.environ, local_settings):
        key = _normalize_api_key(settings.get("CARDIO_API_KEY", ""))
        if key:
            return key
        key_file = settings.get("CARDIO_API_KEY_FILE", "").strip().strip('"').strip("'")
        if key_file:
            try:
                key = _normalize_api_key((ROOT / Path(key_file).expanduser()).read_text(encoding="utf-8-sig"))
            except (OSError, RuntimeError, UnicodeError, ValueError):
                continue
            if key:
                return key
    return None
