"""通过公开接口检索医学科普页面与研究摘要。"""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from html import unescape
import os
import re
from threading import Lock
from time import monotonic, sleep
from urllib.parse import urlsplit
from xml.etree import ElementTree

import requests


class WebSearchUnavailable(Exception):
    """没有任何可访问的在线检索服务。"""


BRAVE_HEALTH_DOMAINS = (
    "who.int", "nhc.gov.cn", "chinacdc.cn", "cdc.gov", "nih.gov",
    "nhs.uk", "heart.org", "mayoclinic.org",
)
_TIMEOUT = (4, 8)
_PMC_TIMEOUT = (4, 12)
_nlm_lock = Lock()
_last_nlm_request = 0.0


def _text(value: str | None, limit: int = 1050) -> str:
    plain = re.sub(r"<[^>]*>", " ", unescape(value or ""))
    return " ".join(plain.split())[:limit]


def _safe_url(url: str, domains: tuple[str, ...]) -> str:
    if not url or re.search(r"[\s<>]", url):
        return ""
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if parsed.scheme == "https" and not parsed.username and any(
        host == domain or host.endswith("." + domain) for domain in domains
    ):
        return url
    return ""


def _nlm_search(term: str) -> list[dict]:
    """向 MedlinePlus 查询单个检索词。网络异常照常抛出，便于上层判定服务不可用。"""
    # 同一公开检索词在当前缓存窗口内复用，跨会话请求间隔至少一秒。
    global _last_nlm_request
    with _nlm_lock:
        sleep(max(0, 1 - (monotonic() - _last_nlm_request)))
        _last_nlm_request = monotonic()
    response = requests.get("https://wsearch.nlm.nih.gov/ws/query", params={
        "db": "healthTopics", "term": term, "retmax": 3, "rettype": "brief", "tool": "cardio-risk-qa",
    }, timeout=_TIMEOUT)
    response.raise_for_status()
    root = ElementTree.fromstring(response.content)
    if root.tag != "nlmSearchResult" or root.find("error") is not None:
        raise ValueError("MedlinePlus 返回异常")
    results = []
    for record in root.findall("./list/document")[:3]:
        title = _text(record.findtext("content[@name='title']"), 180)
        summary = record.findtext("content[@name='full-summary']") or record.findtext("content[@name='snippet']")
        text = _text(summary)
        url = _safe_url(record.get("url", ""), ("medlineplus.gov",))
        if title and text and url:
            results.append({"topic": title, "text": text, "source": "MedlinePlus.gov",
                            "url": url, "section": "美国国家医学图书馆健康主题"})
    return results


def _nlm_terms(query: str) -> list[str]:
    """NLM 的多词查询要求全部命中，常直接返回 0 条；返回「原词 → 首词 → 最长词」的逐级重试顺序。"""
    words = [word for word in re.split(r"[^A-Za-z]+", query) if len(word) > 2]
    candidates = [query]
    if words:
        candidates += [words[0], max(words, key=len)]
    return list(dict.fromkeys(candidates))


@lru_cache(maxsize=192)
def _medlineplus(query: str, cache_window: int) -> list[dict]:
    """原词无结果时改用关键单词重试；网络异常不重试，直接抛出交给上层降级。"""
    for term in _nlm_terms(query):
        results = _nlm_search(term)
        if results:
            return results
    return []


def _europe_pmc(query: str) -> list[dict]:
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {"query": f"{query} AND HAS_ABSTRACT:Y AND SRC:MED",
              "resultType": "core", "format": "json", "pageSize": 2}
    try:
        response = requests.get(url, params=params, timeout=_PMC_TIMEOUT)
    except requests.exceptions.Timeout:
        # 组合查询超时时，按核心术语在标题和摘要中重查一次。
        common = {"adult", "adults", "heart", "health", "dietary", "treatment", "guideline", "guidelines"}
        terms = re.findall(r"[a-zA-Z][a-zA-Z-]{2,}", query.lower())
        core = max((term for term in terms if term not in common), key=len, default="")
        if not core:
            raise
        fallback_query = f"TITLE_ABS:{core} AND HAS_ABSTRACT:Y AND SRC:MED"
        response = requests.get(url, params={**params, "query": fallback_query}, timeout=_PMC_TIMEOUT)
    response.raise_for_status()
    results = []
    for record in response.json()["resultList"]["result"][:3]:
        types = record.get("pubTypeList", {}).get("pubType", [])
        if any("retract" in publication_type.lower() for publication_type in types):
            continue
        pmid = str(record.get("pmid", ""))
        title = _text(record.get("title"), 180)
        text = _text(record.get("abstractText"))
        if pmid.isdecimal() and title and text:
            journal = _text(record.get("journalTitle"), 120) or "Europe PMC"
            year = _text(record.get("pubYear"), 4)
            results.append({"topic": title, "text": text, "source": journal,
                            "url": f"https://europepmc.org/article/MED/{pmid}",
                            "section": f"Europe PMC · PubMed 收录摘要 {year}".strip()})
    return results


def _brave(query: str, key: str) -> list[dict]:
    sites = " OR ".join(f"site:{domain}" for domain in BRAVE_HEALTH_DOMAINS)
    response = requests.get("https://api.search.brave.com/res/v1/web/search",
                            headers={"X-Subscription-Token": key},
                            params={"q": f"{query} ({sites})", "count": 6},
                            timeout=_TIMEOUT, allow_redirects=False)
    if response.is_redirect:
        raise ValueError("搜索接口重定向")
    response.raise_for_status()
    results = []
    for record in response.json().get("web", {}).get("results", []):
        url = _safe_url(record.get("url", ""), BRAVE_HEALTH_DOMAINS)
        title, text = _text(record.get("title"), 180), _text(record.get("description"))
        if url and title and text:
            results.append({"topic": title, "text": text, "source": urlsplit(url).hostname,
                            "url": url, "section": "权威健康机构网站 · 搜索摘要"})
    return results[:3]


def search(query: str, query_zh: str = "") -> list[dict]:
    """合并同一主题的在线结果。某一服务失败时保留其他服务的结果。"""
    jobs = [(_medlineplus, (query, int(monotonic() // 43200))), (_europe_pmc, (query,))]
    key = os.environ.get("BRAVE_SEARCH_API_KEY", "").strip()
    if key:
        jobs.append((_brave, (query_zh or query, key)))

    results = {}
    completed = 0
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        pending = [pool.submit(provider, *args) for provider, args in jobs]
        for future in pending:
            try:
                records = future.result()
            except (requests.RequestException, ElementTree.ParseError, ValueError, KeyError, TypeError):
                continue
            completed += 1
            for record in records:
                results.setdefault(record["url"], record)
    if not completed:
        raise WebSearchUnavailable("公开医学资料检索暂不可用。")
    return list(results.values())
