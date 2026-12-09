# -*- coding: utf-8 -*-
"""
llm.py —— 校园大模型 API 封装（对话 / 嵌入 / 重排序）

设计原则：
  1) Key 只从环境变量或本地 .env 读取，不在代码、日志、前端中回显；
  2) 对话缓存可选，网页问答仅在当前会话中保留回答；
  3) 网络不可用、401/403/5xx 等异常统一抛 LLMUnavailable，由上层走本地模板降级；
  4) 服务出错时短暂停止调用该接口，恢复后允许再次尝试；
  5) 连接和读取均设置超时，服务无响应时尽快回退。
"""

import sys                      # 判断标准输入是否可交互
import json                     # 缓存序列化
import time                     # 请求失败后的冷却
import hashlib                  # 缓存键哈希
import getpass                  # 无 Key 时交互式输入（仅内存保存）
from math import ceil
from pathlib import Path

import requests

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src import config


class LLMUnavailable(Exception):
    """大模型服务不可用（无 Key、网络错误、限流或服务端错误）时抛出。"""


# 校园接口是内网服务，走系统代理（Clash/V2Ray 等）会被拦截；
# 这里统一用不读环境代理的会话，保证直连。
def _session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    return session


# 模块级缓存：交互式输入的 Key 只在本次进程内存中保留一次
_key_cache: str | None = None

# 各接口独立冷却，重排序失败时本地检索结果仍可用于对话。
_retry_after: dict[str, float] = {}

# 嵌入和重排序使用独立的短超时。
_TIMEOUT = (3, 8)


def _get_key() -> str:
    """获取 API Key：环境变量 / .env；无 Key 且为交互式终端时才提示输入，否则直接抛异常。"""
    global _key_cache
    key = config.load_api_key()
    if key:
        return key
    if _key_cache:
        return _key_cache
    if not key:
        # 仅在终端可交互时才提示输入；脚本/后台运行时不阻塞，直接走降级
        if sys.stdin and sys.stdin.isatty():
            key = getpass.getpass("请粘贴老师提供的 API Key（输入不显示）：").strip()
        else:
            raise LLMUnavailable("未配置 API Key（非交互环境，跳过大模型调用）")
    if not key:
        raise LLMUnavailable("未获取到 API Key")
    _key_cache = key
    return key


def _mark_offline(url: str) -> None:
    _retry_after[url] = time.monotonic() + 30


def _check_available(url: str) -> None:
    remaining = ceil(_retry_after.get(url, 0.0) - time.monotonic())
    if remaining > 0:
        raise LLMUnavailable(f"上一次校园请求未完成，约 {remaining} 秒后可重试。")


def _cache_path(messages: list[dict], extra: str) -> Path:
    """根据模型、消息列表与附加参数生成缓存文件路径。"""
    raw = json.dumps({"model": config.CHAT_MODEL, "messages": messages, "extra": extra},
                     ensure_ascii=False, sort_keys=True)
    h = hashlib.md5(raw.encode("utf-8")).hexdigest()
    return config.LLM_CACHE_DIR / f"{h}.json"


def chat(messages: list[dict], max_tokens: int = 512, temperature: float = 0.2,
         use_cache: bool = True) -> str:
    """
    调用对话模型，返回正文文本。

    参数：
      messages    : OpenAI 格式消息列表 [{"role": ..., "content": ...}]
      max_tokens  : 最大生成 token；报告类文本建议 800~1200
      temperature : 采样温度，科普/报告场景取低温度保证稳定
      use_cache   : 是否读写本地缓存（预热问答默认 True）
    """
    # 1) 先查缓存（离线演示兜底）
    cache_file = _cache_path(messages, f"{max_tokens}|{temperature}")
    if use_cache:
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))["content"]
            if isinstance(cached, str) and cached.strip():
                return cached
        except (OSError, ValueError, KeyError, TypeError):
            pass

    choice, usage = chat_completion(messages, max_tokens=max_tokens, temperature=temperature)
    content = choice["message"].get("content")
    if not isinstance(content, str) or not content.strip():
        raise LLMUnavailable("模型返回正文为空")
    if use_cache:
        try:
            cache_file.write_text(json.dumps({"content": content, "usage": usage},
                                             ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass
    return content


def chat_completion(messages: list[dict], *, max_tokens: int, temperature: float = 0.2,
                    tools: list[dict] | None = None, tool_choice: str = "auto") -> tuple[dict, dict]:
    """请求一轮校园对话，返回包含正文或工具调用的原始选项。"""
    _check_available(config.CHAT_URL)

    # 3) 构造请求体（thinking=false 关闭推理，降低延迟与 token 消耗）
    body = {
        "model": config.CHAT_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"thinking": False},
    }
    if tools:
        body.update(tools=tools, tool_choice=tool_choice)
    headers = {
        "Authorization": f"Bearer {_get_key()}",
        "Content-Type": "application/json",
    }

    try:
        resp = _session().post(config.CHAT_URL, headers=headers, json=body,
                               timeout=config.REQUEST_TIMEOUT, allow_redirects=False)
        if resp.status_code == 429:
            _mark_offline(config.CHAT_URL)
            raise LLMUnavailable("校园接口请求限流（HTTP 429），请稍后再试。")
        if not 200 <= resp.status_code < 300:
            if resp.status_code in (401, 403) or resp.status_code >= 500:
                _mark_offline(config.CHAT_URL)
            raise LLMUnavailable(f"接口返回 HTTP {resp.status_code}")
        data = resp.json()
        choice = data["choices"][0]
        if not isinstance(choice["message"], dict):
            raise TypeError("校园接口消息格式异常")
        return choice, data.get("usage", {})
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as error:
        _mark_offline(config.CHAT_URL)
        if isinstance(error, requests.exceptions.SSLError):
            reason = "校园接口的 HTTPS 证书校验失败。"
        elif isinstance(error, requests.exceptions.Timeout):
            reason = "校园接口在等待时间内未返回回答。"
        elif isinstance(error, requests.exceptions.ConnectionError):
            reason = "本机无法连接校园接口。"
        else:
            reason = "校园接口返回的数据无法读取。"
        raise LLMUnavailable(reason) from None


def ping() -> str:
    """轻量探测校园接口可达性：返回空字符串表示可用，否则返回简短原因（不消耗对话额度）。"""
    try:
        key = _get_key()
    except LLMUnavailable as error:
        return str(error)
    url = config.CHAT_URL.replace("/chat/completions", "/models")
    try:
        resp = _session().get(url, headers={"Authorization": f"Bearer {key}"},
                              timeout=(4, 8))
    except requests.exceptions.SSLError:
        return "HTTPS 证书校验失败"
    except requests.exceptions.Timeout:
        return "连接超时"
    except requests.exceptions.RequestException:
        return "无法连接校园接口"
    if resp.status_code in (200, 400, 404, 405):
        return ""          # 能收到网关响应即视为校园网可达
    if resp.status_code in (401, 403):
        return f"接口返回 HTTP {resp.status_code}（请核对 Key 权限）"
    return f"接口返回 HTTP {resp.status_code}"


def embed(texts: list[str]) -> list[list[float]]:
    """
    调用嵌入接口，返回与输入等长的向量列表。
    文档中接口路径 /v1/embeddings，模型 bge-reranker-v2-m3。
    """
    _check_available(config.EMBED_URL)
    body = {"input": texts, "model": config.EMBED_MODEL}
    headers = {"Authorization": f"Bearer {_get_key()}", "Content-Type": "application/json"}
    try:
        resp = _session().post(config.EMBED_URL, headers=headers, json=body,
                               timeout=_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        return [item["embedding"] for item in data["data"]]
    except (requests.exceptions.RequestException, KeyError, TypeError, ValueError) as e:
        _mark_offline(config.EMBED_URL)
        raise LLMUnavailable(f"嵌入调用失败：{e}")


def rerank(query: str, documents: list[str], top_k: int = 5) -> list[tuple[int, float]]:
    """
    调用重排序接口，返回 [(原始索引, 相关度分数), ...]，按分数降序。
    接口路径 /v1/rerank。服务不可用时抛 LLMUnavailable，上层回退 BM25 顺序。
    """
    _check_available(config.RERANK_URL)
    body = {"model": config.EMBED_MODEL, "query": query, "documents": documents,
            "top_k": top_k, "return_documents": False}
    headers = {"Authorization": f"Bearer {_get_key()}", "Content-Type": "application/json"}
    try:
        resp = _session().post(config.RERANK_URL, headers=headers, json=body,
                               timeout=_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        return [(int(item["index"]), float(item["relevance_score"])) for item in data["results"]]
    except (requests.exceptions.RequestException, KeyError, TypeError, ValueError) as e:
        _mark_offline(config.RERANK_URL)
        raise LLMUnavailable(f"重排序调用失败：{e}")
