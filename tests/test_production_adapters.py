"""生产上线适配器单测：DeepSeek 官方接口/推理模型兼容、Bocha/Tavily 搜索、Anti-SSRF 抓取与工厂选择。"""
from datetime import date
from types import SimpleNamespace

import httpx
import pytest
import respx
from pydantic import BaseModel

from advisor.harness import SkillFailed
from advisor.llm.client import DeepSeekClient, _extract_json
from advisor.settings import Settings
from advisor.skills.data.web import (
    BochaWebTools,
    DeepSeekTools,
    DisabledWebTools,
    TavilyWebTools,
    build_web_skills,
    build_web_tools,
    safe_http_fetch,
)


class _DummyOut(BaseModel):
    answer: str
    score: int


def test_extract_json_strips_fences_and_prose():
    raw = "思考过程说明：\n```json\n{\"answer\": \"ok\", \"score\": 95}\n```\n补充解释"
    assert _extract_json(raw) == '{"answer": "ok", "score": 95}'


def test_deepseek_client_official_chat_and_reasoner(monkeypatch):
    calls: list[dict] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            content = '```json\n{"answer": "pass", "score": 88}\n```'
            return SimpleNamespace(
                usage=SimpleNamespace(total_tokens=123),
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            )

    # 1. 默认 deepseek-chat：不传 reasoning_effort，保留 response_format
    s_chat = Settings(deepseek_api_key="sk-test", _env_file=None)
    client_chat = DeepSeekClient(s_chat)
    monkeypatch.setattr(client_chat._client.chat, "completions", _FakeCompletions())
    out, tok = client_chat.json("reason", "sys", "usr", _DummyOut)
    assert out.answer == "pass" and out.score == 88 and tok == 123
    assert "extra_body" not in calls[-1]
    assert calls[-1]["model"] == "deepseek-chat"
    assert calls[-1]["response_format"] == {"type": "json_object"}

    # 2. 通过 LLM_MODEL_REASON=deepseek-reasoner 覆盖：不传 response_format 且成功解析围栏 JSON
    s_reasoner = Settings(deepseek_api_key="sk-test", llm_model_reason="deepseek-reasoner", _env_file=None)
    client_reasoner = DeepSeekClient(s_reasoner)
    monkeypatch.setattr(client_reasoner._client.chat, "completions", _FakeCompletions())
    out2, _ = client_reasoner.json("reason", "sys", "usr", _DummyOut)
    assert out2.score == 88
    assert calls[-1]["model"] == "deepseek-reasoner"
    assert "response_format" not in calls[-1]


@respx.mock
def test_bocha_and_tavily_search_integrate_with_web_skills(policy, repo):
    as_of = date(2026, 10, 18)

    # 1. Bocha mock
    bocha_req = respx.post("https://api.bochaai.com/v1/web-search").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": {
                    "webPages": {
                        "value": [
                            {
                                "name": "茅台三季报点评",
                                "url": "https://www.stcn.com/article/100.html",
                                "siteName": "证券时报",
                                "datePublished": "2026-10-10T08:00:00Z",
                                "summary": "主营增长稳健",
                                "snippet": "主营增长稳健",
                            },
                            {
                                "name": "股吧水帖",
                                "url": "https://guba.eastmoney.com/bad",
                                "datePublished": "2026-10-10T08:00:00Z",
                                "snippet": "噪音",
                            },
                            {
                                "name": "未来时间文章",
                                "url": "https://www.cls.cn/future",
                                "datePublished": "2026-10-25T08:00:00Z",
                                "snippet": "超期",
                            },
                        ]
                    }
                }
            },
        )
    )
    bocha = BochaWebTools("bk-1", allow_domains=policy.fetch_allow, qps=100)
    search_skill = {s.spec.name: s for s in build_web_skills(bocha, repo, policy)}["web.search"]
    out = search_skill.run(search_skill.spec.input_model(query="贵州茅台 业绩", as_of=as_of))
    sent_json = bocha_req.calls[0].request.read().decode("utf-8")
    assert "after:" not in sent_json and "-site:" not in sent_json
    assert len(out.hits) == 1
    assert out.hits[0].url == "https://www.stcn.com/article/100.html"
    assert out.hits[0].authority == 4
    assert out.dropped == {"blocked_site": 1, "after_as_of": 1, "low_relevance": 0}

    # 2. Tavily mock
    respx.post("https://api.tavily.com/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "财联社快讯",
                        "url": "https://www.cls.cn/detail/1",
                        "published_date": "2026-10-12",
                        "score": 0.85,
                        "content": "公司发布最新业绩公告",
                    }
                ]
            },
        )
    )
    tavily = TavilyWebTools("tvly-1", allow_domains=policy.fetch_allow, qps=100)
    res_t = tavily.search("贵州茅台 after:2026-06-01 before:2026-10-19", 5)
    assert len(res_t) == 1 and res_t[0]["authority"] == 4 and res_t[0]["rerank_score"] >= 3.0


@respx.mock
def test_safe_http_fetch_ssrf_guard_and_html_extract(monkeypatch):
    # 直接拦截本地回环与云厂商元数据 SSRF 地址
    for bad_url in [
        "http://127.0.0.1:8000/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/admin",
        "http://localhost:27017/",
    ]:
        with pytest.raises(SkillFailed, match="安全拦截"):
            safe_http_fetch(bad_url)

    # 域名解析为公网 IP 时正常提取标题与纯文本
    monkeypatch.setattr(
        "advisor.skills.data.web.socket.getaddrinfo",
        lambda host, port, type=0: [(2, 1, 6, "", ("93.184.216.34", port))],
    )
    respx.get("https://www.stcn.com/news/1.html").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text="<html><head><title>公告速递</title><script>alert(1)</script></head><body><h1>营收增长</h1><p>现金流稳定</p></body></html>",
        )
    )
    fetched = safe_http_fetch("https://www.stcn.com/news/1.html")
    assert fetched["title"] == "公告速递"
    assert "营收增长" in fetched["content"] and "alert(1)" not in fetched["content"]


def test_build_web_tools_provider_selection(policy):
    assert isinstance(
        build_web_tools(Settings(deepseek_api_key="sk-1", _env_file=None), policy),
        DisabledWebTools,
    )
    assert isinstance(
        build_web_tools(Settings(deepseek_api_key="sk-1", bocha_api_key="bk", _env_file=None), policy),
        BochaWebTools,
    )
    assert isinstance(
        build_web_tools(Settings(deepseek_api_key="sk-1", tavily_api_key="tv", _env_file=None), policy),
        TavilyWebTools,
    )
    assert isinstance(
        build_web_tools(Settings(deepseek_api_key="sk-1", bocha_api_key="bk", search_provider="none", _env_file=None), policy),
        DisabledWebTools,
    )
    assert isinstance(
        build_web_tools(Settings(deepseek_api_key="sk-1", deepseek_base_url="https://custom.gw/v1", _env_file=None), policy),
        DeepSeekTools,
    )
