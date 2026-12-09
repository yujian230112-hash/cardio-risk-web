"""校园模型主动检索在线健康资料，再生成带原文链接的回答。"""

from concurrent.futures import ThreadPoolExecutor
import json
import re

from src import health_web, llm, report


SEARCH_HEALTH_WEB = {
    "type": "function",
    "function": {
        "name": "search_health_web",
        "description": "联网搜索公开的健康主题、医学研究摘要和权威机构页面。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "一个主题的简短英文医学关键词"},
                "query_zh": {"type": "string", "description": "对应的中文关键词，适用于中文权威站点"},
            },
            "required": ["query"],
        },
    },
}

# 资料已检索完成后的作答提示：明确禁止再调用工具，避免模型把工具调用标记写进正文
ANSWER_SYSTEM = (
    "你是心血管健康科普助手。资料已经检索完成，请直接依据提供的资料用简体中文回答，"
    "不要再调用任何检索工具，也不要输出工具调用标记、XML 或代码块。"
    "先给结论，再逐一解释用户关心的方面，给出有依据的日常建议和必要的就医提示。"
    "资料分两类：公开在线资料用 W 编号，本地中文指南用数字编号（如 [8]）。"
    "涉及中国的饮食、限盐、运动建议时优先引用本地中文指南；国际共识可引在线资料。"
    "健康结论后标出对应的资料编号，只使用资料中出现过的编号，链接由页面生成；"
    "每个要点都要标注编号，多个编号之间用空格分开，不要连写成 W1W2。"
    "遇到因地区而异的建议或数值，确认资料适用地区。资料不足时说明缺少的依据。"
    "避免疾病诊断、个人用药建议和无依据的推断。全文控制在 700 字以内。"
)

# 引用编号：在线资料 W1…，本地中文指南用原编号（如 [8]）
_CITATION = re.compile(r"\[((?:W[1-9]\d{0,2})|\d{1,2})\](?:\([^\n)]*\))?")
_PERSONAL_DETAILS = re.compile(
    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?<!\d)(?:1[3-9]\d{9}|\d{17}[\dX])(?!\d)"
    r"|(?:姓名|住院号|病历号|就诊号|身份证号)\s*[:：=]\s*\S"
    r"|(?:我叫|本人姓名是)[\u4e00-\u9fff]{2,}"
    r"|(?:我|本人)(?:曾经|刚刚|最近|已经|正在|目前)?(?:确诊|被诊断|正在服用|住院)",
    re.I,
)


def has_personal_details(text: str) -> bool:
    """拦截明显的身份和个人就诊信息，避免发送到校外检索或校园模型。"""
    return bool(_PERSONAL_DETAILS.search(text))


def _local_cards(question: str, top_k: int = 2) -> list[dict]:
    """取本地中文指南卡作为国内口径依据；问题超出健康范围或检索依赖缺失时返回空列表。"""
    try:
        from src import rag
        if not rag.is_in_domain(question):
            return []
        return rag.retrieve(question, top_k=top_k, min_relative_score=0.30)
    except Exception:  # noqa: BLE001
        return []


def answer(question: str) -> tuple[str, list[dict]] | None:
    messages = report.build_chat_messages(question)
    tools = [SEARCH_HEALTH_WEB]
    plan, _ = llm.chat_completion(messages, max_tokens=360, tools=tools, tool_choice="required")
    calls = plan["message"].get("tool_calls")
    if not isinstance(calls, list) or not 1 <= len(calls) <= 3:
        raise llm.LLMUnavailable("校园模型未返回有效的联网检索请求。")

    queries = {}
    for call in calls:
        try:
            function = call["function"]
            arguments = json.loads(function["arguments"])
            query, query_zh = arguments["query"], arguments.get("query_zh", "")
            call_id = call["id"]
            if (function["name"] != "search_health_web" or not isinstance(call_id, str)
                    or not call_id or call_id in queries or not isinstance(query, str)
                    or not isinstance(query_zh, str) or not re.search(r"[a-zA-Z]{2,}", query)
                    or re.search(r"@|https?://|\d{6,}", query + " " + query_zh, re.I)):
                raise ValueError
        except (KeyError, TypeError, ValueError) as error:
            raise llm.LLMUnavailable("校园模型返回的检索参数无效。") from error
        queries[call_id] = (query.strip()[:180], query_zh.strip()[:180])

    cards_by_url = {}
    completed = 0
    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        pending = {call_id: pool.submit(health_web.search, *query) for call_id, query in queries.items()}
        for future in pending.values():
            try:
                sources = future.result()
            except health_web.WebSearchUnavailable:
                continue
            completed += 1
            for source in sources:
                cards_by_url.setdefault(source["url"], {**source, "id": f"W{len(cards_by_url) + 1}"})

    if not completed:
        raise health_web.WebSearchUnavailable("公开医学资料检索暂不可用。")
    if not cards_by_url:
        return None

    # 本地中文指南作为国内口径补充（不含在线资料时也可用）
    local_cards = _local_cards(question)
    web_cards = list(cards_by_url.values())
    evidence = report.guideline_context(web_cards)
    if local_cards:
        evidence += "\n\n【本地中文指南】\n" + report.guideline_context(local_cards)

    # 检索结果作为普通资料文本随问题提交：若仍带 tools，该模型会把调用标记写进正文
    result, _ = llm.chat_completion(
        [{"role": "system", "content": ANSWER_SYSTEM},
         {"role": "user", "content": f"{question}\n\n【已检索到的资料】\n{evidence}"}],
        max_tokens=1350)
    content = result["message"].get("content")
    if not isinstance(content, str) or not content.strip() or result.get("finish_reason") == "length":
        raise llm.LLMUnavailable("校园模型未返回完整的回答。")
    if "｜DSML｜" in content or "tool_calls>" in content:
        raise llm.LLMUnavailable("校园模型未按已检索资料作答。")
    cards_by_id = {str(card["id"]): card for card in web_cards + local_cards}
    cited = [card_id for card_id in dict.fromkeys(_CITATION.findall(content))
             if card_id in cards_by_id]
    if not cited:
        raise llm.LLMUnavailable("校园模型返回的引用无法与资料对应。")

    def link(match: re.Match) -> str:
        # 显示成 [W1] 这样的方括号标记，连续两条引用也能分开；只有在线资料带链接
        card_id = match[1]
        card = cards_by_id.get(card_id)
        if card is None:
            return match.group(0)
        url = card.get("url", "")
        if not isinstance(url, str) or not url.startswith("https://"):
            return f"[{card_id}]"
        return f"[\\[{card_id}\\]](<{url}>)"

    return _CITATION.sub(link, content.strip()), [cards_by_id[card_id] for card_id in cited]
