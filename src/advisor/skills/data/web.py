"""联网搜索与安全抓取适配层：支持 Bocha（博查）、Tavily、定制 DeepSeek 网关及无 Key 降级。

结果仍须经过黑名单、as_of 时点截断、去转载聚类、原文清洗与 A/B/C 分级后才成为证据。
"""
import html as html_lib
import ipaddress
import re
import socket
from datetime import date, datetime, timedelta
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from pydantic import BaseModel, Field

from advisor.contracts import SearchHit
from advisor.contracts.skill import Skill, SkillSpec
from advisor.harness.errors import SkillFailed
from advisor.harness.ratelimit import TokenBucket
from advisor.storage import Repository

MAX_QUERY = 128
_QUERY_OPERATOR = re.compile(r"\s+(?:after:\S+|before:\S+|-site:\S+)")
_SCRIPT_STYLE = re.compile(r"<(?:script|style|noscript)\b[^>]*>[\s\S]*?</(?:script|style|noscript)>", re.IGNORECASE)
_SPACE = re.compile(r"\s+")


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs):
        if tag.lower() == "title":
            self._in_title = True

    def handle_endtag(self, tag: str):
        if tag.lower() == "title":
            self._in_title = False

    def handle_data(self, data: str):
        if self._in_title:
            self.title_parts.append(data)
        self.text_parts.append(data)


def _html_to_text(raw_html: str, max_chars: int = 30_000) -> tuple[str, str]:
    stripped = _SCRIPT_STYLE.sub(" ", raw_html or "")
    parser = _TextExtractor()
    parser.feed(stripped)
    parser.close()
    title = _SPACE.sub(" ", html_lib.unescape("".join(parser.title_parts))).strip()
    text = _SPACE.sub(" ", html_lib.unescape(" ".join(parser.text_parts))).strip()
    return title[:200], text[:max_chars]


def _check_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address, host: str) -> None:
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        raise SkillFailed(f"出域安全拦截：禁止访问内网或保留地址 ({host} -> {ip_obj})", retryable=False)


def _assert_public_host(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise SkillFailed(f"非法抓取 URL：{url}", retryable=False)
    host = parsed.hostname.strip().lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        raise SkillFailed(f"出域安全拦截：禁止访问本地主机 ({host})", retryable=False)
    try:
        ip_obj = ipaddress.ip_address(host)
        _check_ip(ip_obj, host)
        return
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError as e:
        raise SkillFailed(f"域名解析失败 ({host}): {e}", retryable=True) from e
    for _, _, _, _, sockaddr in infos:
        try:
            _check_ip(ipaddress.ip_address(sockaddr[0]), host)
        except ValueError:
            continue


def safe_http_fetch(url: str, timeout: float = 20.0, max_bytes: int = 2_000_000) -> dict[str, Any]:
    """带 Anti-SSRF（含重定向逐跳校验）与字节上限保护的公开网页抓取。"""
    current = url
    headers = {"User-Agent": "Mozilla/5.0 (compatible; AlphaTraceBot/2.0; +https://github.com/alphatrace)"}
    with httpx.Client(timeout=timeout, follow_redirects=False, headers=headers) as client:
        for _ in range(4):
            _assert_public_host(current)
            try:
                with client.stream("GET", current) as resp:
                    if resp.is_redirect and (loc := resp.headers.get("location")):
                        current = urljoin(current, loc)
                        continue
                    if resp.status_code >= 400:
                        retryable = resp.status_code in (408, 429) or resp.status_code >= 500
                        raise SkillFailed(f"网页抓取 HTTP {resp.status_code}", retryable=retryable)
                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_bytes():
                        chunks.append(chunk)
                        total += len(chunk)
                        if total >= max_bytes:
                            break
                    raw_bytes = b"".join(chunks)
                    encoding = resp.encoding or "utf-8"
                    text_body = raw_bytes.decode(encoding, errors="replace")
                    ctype = (resp.headers.get("content-type") or "").lower()
                    if "html" in ctype or "<html" in text_body[:500].lower():
                        title, content = _html_to_text(text_body)
                    else:
                        title, content = "", _SPACE.sub(" ", text_body).strip()[:30_000]
                    return {"title": title, "content": content}
            except httpx.TransportError as e:
                raise SkillFailed(f"网页抓取网络错误: {e}", retryable=True) from e
    raise SkillFailed("网页抓取重定向次数过多", retryable=False)


def _clean_query_for_api(query: str) -> str:
    return _QUERY_OPERATOR.sub("", f" {query}").strip() or query


class DeepSeekTools:
    """Search 与 Fetch 各自账号级 5 QPS，这里各留余量（适用于定制 DeepSeek Search 网关）。"""

    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com", qps: float = 4, timeout: float = 30):
        self._http = httpx.Client(base_url=base_url, timeout=timeout,
                                  headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
        self._search_bucket = TokenBucket(qps)
        self._fetch_bucket = TokenBucket(qps)

    def _post(self, path: str, payload: dict, bucket: TokenBucket) -> dict[str, Any]:
        bucket.acquire()
        try:
            resp = self._http.post(path, json=payload)
        except httpx.TransportError as e:
            raise SkillFailed(f"网络错误: {e}", retryable=True) from e
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 402:
            raise SkillFailed("DeepSeek 余额不足（402），请充值后重试", retryable=False)
        retryable = resp.status_code in (408, 429) or resp.status_code >= 500
        raise SkillFailed(f"{path} HTTP {resp.status_code}: {resp.text[:200]}", retryable=retryable)

    def search(self, query: str, count: int) -> list[dict[str, Any]]:
        return self._post("/v1/tools/search", {"query": query, "count": count}, self._search_bucket).get("results", [])

    def fetch(self, url: str) -> dict[str, Any]:
        return self._post("/v1/tools/fetch", {"url": url}, self._fetch_bucket)


class BochaWebTools:
    """博查 Web Search API 适配器（国内服务器直连、适合中文财经公告与新闻搜索）+ 安全 HTTP 抓取。"""

    def __init__(self, api_key: str, allow_domains: tuple[str, ...] = (), qps: float = 4, timeout: float = 30):
        self.allow_domains = allow_domains
        self._http = httpx.Client(
            base_url="https://api.bochaai.com",
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        self._search_bucket = TokenBucket(qps)
        self._fetch_bucket = TokenBucket(qps)

    def search(self, query: str, count: int) -> list[dict[str, Any]]:
        self._search_bucket.acquire()
        clean_q = _clean_query_for_api(query)
        try:
            resp = self._http.post(
                "/v1/web-search",
                json={"query": clean_q, "freshness": "oneYear", "summary": True, "count": min(max(count, 1), 20)},
            )
        except httpx.TransportError as e:
            raise SkillFailed(f"博查搜索网络错误: {e}", retryable=True) from e
        if resp.status_code == 401 or resp.status_code == 403:
            raise SkillFailed("博查 API Key 无效或未授权，请检查 BOCHA_API_KEY", retryable=False)
        if resp.status_code == 402:
            raise SkillFailed("博查账户余额不足（402）", retryable=False)
        if resp.status_code != 200:
            retryable = resp.status_code in (408, 429) or resp.status_code >= 500
            raise SkillFailed(f"博查搜索 HTTP {resp.status_code}: {resp.text[:200]}", retryable=retryable)
        payload = resp.json()
        pages = ((payload.get("data") or {}).get("webPages") or {}).get("value") or []
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(pages):
            url = item.get("url") or ""
            in_allow = bool(url and self.allow_domains and host_matches(url, self.allow_domains))
            out.append({
                "title": item.get("name") or item.get("title") or "",
                "url": url,
                "site_name": item.get("siteName") or item.get("site_name") or urlparse(url).netloc,
                "date": item.get("datePublished") or item.get("dateLastCrawled") or item.get("date"),
                "authority": 4 if in_allow else 2,
                "rerank_score": round(max(3.5 - 0.15 * idx, 1.6), 3),
                "summary": item.get("summary") or item.get("snippet") or "",
                "snippet": item.get("snippet") or item.get("summary") or "",
            })
        return out

    def fetch(self, url: str) -> dict[str, Any]:
        self._fetch_bucket.acquire()
        return safe_http_fetch(url)


class TavilyWebTools:
    """Tavily Search API 适配器 + 安全 HTTP 抓取。"""

    def __init__(self, api_key: str, allow_domains: tuple[str, ...] = (), qps: float = 4, timeout: float = 30):
        self.api_key = api_key
        self.allow_domains = allow_domains
        self._http = httpx.Client(
            base_url="https://api.tavily.com",
            timeout=timeout,
            headers={"Content-Type": "application/json"},
        )
        self._search_bucket = TokenBucket(qps)
        self._fetch_bucket = TokenBucket(qps)

    def search(self, query: str, count: int) -> list[dict[str, Any]]:
        self._search_bucket.acquire()
        clean_q = _clean_query_for_api(query)
        try:
            resp = self._http.post(
                "/search",
                json={"api_key": self.api_key, "query": clean_q, "max_results": min(max(count, 1), 20), "search_depth": "basic"},
            )
        except httpx.TransportError as e:
            raise SkillFailed(f"Tavily 搜索网络错误: {e}", retryable=True) from e
        if resp.status_code in (401, 403):
            raise SkillFailed("Tavily API Key 无效或未授权，请检查 TAVILY_API_KEY", retryable=False)
        if resp.status_code != 200:
            retryable = resp.status_code in (408, 429) or resp.status_code >= 500
            raise SkillFailed(f"Tavily 搜索 HTTP {resp.status_code}: {resp.text[:200]}", retryable=retryable)
        results = resp.json().get("results") or []
        out: list[dict[str, Any]] = []
        for item in results:
            url = item.get("url") or ""
            in_allow = bool(url and self.allow_domains and host_matches(url, self.allow_domains))
            score = float(item.get("score") or 0.5)
            out.append({
                "title": item.get("title") or "",
                "url": url,
                "site_name": urlparse(url).netloc,
                "date": item.get("published_date"),
                "authority": 4 if in_allow else 2,
                "rerank_score": round(max(score * 4.0, 1.6), 3),
                "summary": item.get("content") or "",
                "snippet": (item.get("content") or "")[:400],
            })
        return out

    def fetch(self, url: str) -> dict[str, Any]:
        self._fetch_bucket.acquire()
        return safe_http_fetch(url)


class DisabledWebTools:
    """未配置任何联网搜索后端时的优雅降级实现：触发研究记录进 unknowns，不影响财报/行情/公告主流程。"""

    def search(self, query: str, count: int) -> list[dict[str, Any]]:
        raise SkillFailed("未配置联网搜索 API（请在 .env 设置 BOCHA_API_KEY 或 TAVILY_API_KEY），本次仅使用官方财报/行情/公告", retryable=False)

    def fetch(self, url: str) -> dict[str, Any]:
        raise SkillFailed("未配置联网搜索 API，跳过网页原文抓取", retryable=False)


def build_web_tools(settings, policy):
    """按 SEARCH_PROVIDER 与已填 API Key 自动装配联网搜索后端。"""
    qps = float(policy.search.get("qps", 4))
    provider = (getattr(settings, "search_provider", "auto") or "auto").strip().lower()
    allow = policy.fetch_allow
    bocha_key = (getattr(settings, "bocha_api_key", "") or "").strip()
    tavily_key = (getattr(settings, "tavily_api_key", "") or "").strip()
    ds_key = (getattr(settings, "deepseek_api_key", "") or "").strip()
    ds_base = (getattr(settings, "deepseek_base_url", "https://api.deepseek.com") or "https://api.deepseek.com").rstrip("/")

    if provider == "none":
        return DisabledWebTools()
    if provider == "bocha":
        return BochaWebTools(bocha_key, allow_domains=allow, qps=qps) if bocha_key else DisabledWebTools()
    if provider == "tavily":
        return TavilyWebTools(tavily_key, allow_domains=allow, qps=qps) if tavily_key else DisabledWebTools()
    if provider == "deepseek":
        return DeepSeekTools(ds_key, ds_base, qps=qps)
    # auto 模式：优先国内博查 -> Tavily -> 非公开官方域名的定制 DeepSeek 网关 -> 优雅降级
    if bocha_key:
        return BochaWebTools(bocha_key, allow_domains=allow, qps=qps)
    if tavily_key:
        return TavilyWebTools(tavily_key, allow_domains=allow, qps=qps)
    if ds_key and ds_base != "https://api.deepseek.com":
        return DeepSeekTools(ds_key, ds_base, qps=qps)
    return DisabledWebTools()


def host_matches(url: str, domains: tuple[str, ...]) -> bool:
    host = urlparse(url).netloc.lower().split(":")[0]
    return any(host == d or host.endswith("." + d) for d in domains)


def fetch_allowlist(policy, params: dict) -> tuple[str, ...]:
    """抓取白名单 = sites.yaml + RSI 检索模板里经人工批准追加的站点（只能追加，不能删减黑名单）。"""
    extra = tuple(d for d in params.get("fetch_allow_add", []) if d not in policy.block_sites)
    return policy.fetch_allow + extra


class SearchIn(BaseModel):
    query: str = Field(min_length=2, max_length=80)
    as_of: date
    count: int = Field(default=10, ge=1, le=20)
    lookback_days: int = Field(default=120, ge=1, le=730)


class SearchOut(BaseModel):
    final_query: str
    hits: list[SearchHit]
    dropped: dict[str, int]


class FetchIn(BaseModel):
    url: str = Field(max_length=2000, pattern=r"^https?://")


class FetchOut(BaseModel):
    url: str
    title: str
    content: str


def build_query(query: str, as_of: date, lookback_days: int, block: tuple[str, ...]) -> str:
    """强制时点：after/before 包住 as_of；黑名单在长度允许时用 -site: 排除（结果侧还会再过滤）。"""
    q = f"{query} after:{as_of - timedelta(days=lookback_days)} before:{as_of + timedelta(days=1)}"
    for site in block:
        extra = f" -site:{site}"
        if len(q) + len(extra) > MAX_QUERY:
            break
        q += extra
    return q


def _parse_date(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def build_web_skills(tools: Any, repo: Repository | None, policy, params=None) -> list[Skill]:
    params = params or (lambda: policy.search)      # RSI 检索模板：运行时读取在用版本
    ttl = float(policy.search.get("cache_ttl_hours", 24))

    def search(inp: SearchIn) -> SearchOut:
        rerank_min = float(params().get("rerank_min", 1.5))
        final_query = build_query(inp.query, inp.as_of, inp.lookback_days, policy.block_sites)
        key = f"ds:search:{inp.as_of}:{inp.count}:{final_query}"
        raw = repo.cache_get(key) if repo else None
        if raw is None:
            raw = tools.search(final_query, inp.count)
            if repo:
                repo.cache_set(key, raw, ttl)
        hits, dropped = [], {"blocked_site": 0, "after_as_of": 0, "low_relevance": 0}
        for r in raw:
            hit = SearchHit(
                title=r.get("title") or "", url=r.get("url") or "", site_name=r.get("site_name"),
                date=_parse_date(r.get("date")), authority=int(r["authority"]) if r.get("authority") is not None else -1,
                rerank_score=float(r.get("rerank_score") or 0), summary=r.get("summary") or "",
                snippet=r.get("snippet") or "", query=inp.query,
            )
            if not hit.url or host_matches(hit.url, policy.block_sites):
                dropped["blocked_site"] += 1
            elif hit.date and hit.date.date() > inp.as_of:
                dropped["after_as_of"] += 1
            elif hit.rerank_score < rerank_min:
                dropped["low_relevance"] += 1
            else:
                hits.append(hit)
        return SearchOut(final_query=final_query, hits=hits, dropped=dropped)

    def fetch(inp: FetchIn) -> FetchOut:
        if not host_matches(inp.url, fetch_allowlist(policy, params())):
            raise SkillFailed(f"域名不在抓取白名单: {urlparse(inp.url).netloc}")
        data = tools.fetch(inp.url)
        return FetchOut(url=inp.url, title=data.get("title") or "", content=data.get("content") or "")

    return [
        Skill(spec=SkillSpec(name="web.search", version="1.0.0", category="data", permission="read",
                             description="全网财经搜索（强制 as_of 时点约束、站点黑名单、相关度过滤）",
                             input_model=SearchIn, output_model=SearchOut, timeout_s=40, egress_fields=("query",),
                             budget_kind="search_calls"), run=search),
        Skill(spec=SkillSpec(name="web.fetch", version="1.0.0", category="data", permission="read",
                             description="权威网页抓取（仅白名单域名 + Anti-SSRF）", input_model=FetchIn, output_model=FetchOut,
                             timeout_s=40, budget_kind="fetch_calls"), run=fetch),
    ]
