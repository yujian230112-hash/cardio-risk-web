# -*- coding: utf-8 -*-
"""
rag.py —— 指南知识库检索（BM25 关键词检索 + BGE 重排序）

流程：
  1) 读取 guidelines.jsonl 知识卡；
  2) jieba 中文分词，构建 BM25 本地索引（离线可用）；
  3) 检索时先取 BM25 前 10 个候选，再调用 /v1/rerank 重排序取 top_k；
     重排序接口不可用时，自动回退为 BM25 顺序；
  4) 内置 15 道评测题，统计命中率@3、召回率@3 与平均倒数排名 MRR。
"""

import json                       # 评测结果落盘
from functools import lru_cache
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src import config
from src import llm


# 中文停用词（仅保留有区分度的词）：除虚词外，收进常见代词与提问套话，
# 避免「我不开心」这类问句靠“我/不”命中无关知识卡。
STOPWORDS = {"的", "了", "和", "是", "在", "与", "及", "或", "等", "为", "对",
             "什么", "怎么", "怎样", "如何", "哪些", "为什么", "是否", "多少",
             "可以", "建议", "应该", "属于", "以及",
             "我", "我们", "你", "你们", "他", "她", "它", "他们", "这", "那",
             "这个", "那个", "不", "没", "没有", "会", "能", "要", "想", "请", "问",
             "一下", "有点", "总是", "经常", "最近", "出现", "感觉", "觉得", "怎么办"}

# 健康领域词表：问句里至少要出现一个，才认为落在知识库范围内
HEALTH_TERMS = (
    "血压", "收缩压", "舒张压", "高血压", "低血压", "降压", "血压计",
    "心率", "心跳", "脉搏", "心慌", "心悸", "胸闷", "胸痛", "头晕", "头痛",
    "心梗", "心肌", "冠心病", "卒中", "中风", "心血管", "心脏", "血管", "动脉",
    "血脂", "胆固醇", "甘油三酯", "血糖", "糖尿", "胰岛素",
    "肥胖", "超重", "体重", "减重", "腰围", "BMI", "bmi",
    "盐", "钠", "钾", "膳食", "饮食", "营养", "运动", "锻炼", "久坐",
    "吸烟", "戒烟", "二手烟", "饮酒", "喝酒", "咖啡", "睡眠", "失眠", "睡不着",
    "压力", "焦虑", "抑郁", "情绪", "心情",
    "体检", "就医", "医生", "急救", "120", "药物", "吃药", "代谢", "脂肪", "热量",
)


def is_in_domain(text: str) -> bool:
    """问句是否包含健康相关词；不含时按知识库未覆盖处理，避免用无关资料硬答。"""
    return any(term in text for term in HEALTH_TERMS)

# 自定义领域词典，避免术语被切碎
DOMAIN_TERMS = ["收缩压", "舒张压", "高血压", "胆固醇", "血糖", "血脂", "脉压差",
                "平均动脉压", "肥胖", "超重", "戒烟", "二手烟", "腰围", "LDL-C",
                "动脉硬化", "代谢综合征", "正常高值", "患病率", "风险分层"]


def _tokenize(text: str) -> list[str]:
    """jieba 分词 + 去停用词，返回词列表。"""
    for term in DOMAIN_TERMS:
        jieba.add_word(term)
    tokens = [w.strip() for w in jieba.lcut(text) if w.strip() and w not in STOPWORDS
              and any(ch.isalpha() for ch in w)]
    return tokens


def load_cards() -> list[dict]:
    """读取知识卡 jsonl，每行一个 JSON 对象。"""
    cards: list[dict] = []
    for line in (config.KB_DIR / "guidelines.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cards.append(json.loads(line))
    return cards


@lru_cache(maxsize=1)
def build_index() -> dict:
    """由当前知识卡构建并缓存本地 BM25 索引。"""
    cards = load_cards()
    # 每张卡的检索文本 = 主题 + 正文
    corpus = [f"{c['topic']} {c['text']}" for c in cards]
    tokens = [_tokenize(t) for t in corpus]
    bm25 = BM25Okapi(tokens)
    index = {"cards": cards, "tokens": tokens, "bm25": bm25}
    return index


# 重排序结果会话内缓存：同一查询 + 同一批候选文档不重复请求重排序接口
_rerank_cache: dict[tuple, list[tuple[int, float]]] = {}


def retrieve(query: str, top_k: int = 3, *, use_online: bool = False,
             min_relative_score: float = 0.0) -> list[dict]:
    """
    检索 top_k 张知识卡。
    返回 [{id, topic, text, source, score, rank}]；重排序不可用时回退 BM25。
    """
    index = build_index()
    cards, bm25 = index["cards"], index["bm25"]
    q_tokens = _tokenize(query)

    # 1) BM25 取前 10 个候选
    scores = bm25.get_scores(q_tokens)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    cutoff = scores[ranked[0]] * min_relative_score
    cand_idx = [i for i in ranked if scores[i] > 0 and scores[i] >= cutoff][:10]
    if not cand_idx:
        return []
    ordered = [(i, float(scores[i])) for i in cand_idx[:top_k]]
    source = "bm25"
    if use_online:
        docs = [cards[i]["text"] for i in cand_idx]
        cache_key = (query, tuple(docs), top_k)
        try:
            if cache_key not in _rerank_cache:
                _rerank_cache[cache_key] = llm.rerank(query, docs, top_k=min(top_k, len(docs)))
            reordered = [(cand_idx[pos], score) for pos, score in _rerank_cache[cache_key]
                         if 0 <= pos < len(cand_idx)]
            if reordered:
                ordered, source = reordered[:top_k], "rerank"
        except llm.LLMUnavailable:
            pass

    result = []
    for rank, (idx, score) in enumerate(ordered, start=1):
        card = cards[idx]
        result.append({
            "id": card["id"], "topic": card["topic"], "text": card["text"],
            "source": card["source"], "url": card["url"], "section": card["section"], "score": round(score, 4), "rank": rank,
            "retriever": source,
        })
    return result


# ----------------------------------------------------------------------------
# 评测集：问题 → 应命中的知识卡 id
# ----------------------------------------------------------------------------
EVAL_QA = [
    {"q": "血压 150/95 属于几级高血压？", "expected": [3, 4, 6]},
    {"q": "BMI 27 属于什么范围？", "expected": [11, 13]},
    {"q": "数据集里胆固醇 3 代表什么？", "expected": [17]},
    {"q": "每天食盐摄入量建议不超过多少？", "expected": [8]},
    {"q": "每周建议运动多长时间？", "expected": [9]},
    {"q": "戒烟对心血管有什么好处？", "expected": [10, 36]},
    {"q": "血脂检查一般包含哪些项目？", "expected": [18]},
    {"q": "血糖偏高意味着什么？", "expected": [23, 24]},
    {"q": "正常血压的范围是多少？", "expected": [1]},
    {"q": "哪些心血管危险因素是不可改变的？", "expected": [29]},
    {"q": "血压正常高值需要干预吗？", "expected": [2, 30]},
    {"q": "超重的人减重如何管理体重？", "expected": [13]},
    {"q": "出现胸痛胸闷应该怎么办？", "expected": [32]},
    {"q": "系统给出的风险概率能不能代替医生诊断？", "expected": [33]},
    {"q": "男性和女性腰围建议分别不超过多少？", "expected": [14]},
]


def evaluate() -> dict:
    """跑评测集，计算 Hit@3、Recall@3、MRR 并落盘 JSON。"""
    hits, recalls, rr = [], [], []
    per_question = []
    for item in EVAL_QA:
        top = retrieve(item["q"], top_k=3)
        got_ids = [c["id"] for c in top]
        expected = set(item["expected"])
        hit = 1 if expected.intersection(got_ids) else 0
        recall = len(expected.intersection(got_ids)) / len(expected)
        # MRR：第一个命中结果的排名倒数
        first_rank = next((c["rank"] for c in top if c["id"] in expected), None)
        reciprocal = 1 / first_rank if first_rank else 0.0
        hits.append(hit)
        recalls.append(recall)
        rr.append(reciprocal)
        per_question.append({"q": item["q"], "expected": item["expected"],
                            "got": got_ids, "hit": hit, "recall": round(recall, 3)})

    summary = {
        "n_questions": len(EVAL_QA),
        "hit_at_3": round(sum(hits) / len(hits), 4),
        "recall_at_3": round(sum(recalls) / len(recalls), 4),
        "mrr": round(sum(rr) / len(rr), 4),
        "per_question": per_question,
        "out_of_scope": {q: not retrieve(q) for q in ("量子纠缠怎么计算？", "怎样编译 Rust？", "火星有几颗卫星？")},
    }
    (config.KB_DIR / "rag_eval.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    build_index()
    summary = evaluate()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
