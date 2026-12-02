"""DeepSeek / OpenAI 兼容大模型客户端。支持环境变量按角色覆盖模型、兼容推理模型与 JSON 提取。"""
import json
import re
from typing import Any

from openai import BadRequestError, OpenAI
from pydantic import BaseModel, ValidationError

from advisor.settings import Settings, load_yaml

_CODE_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


class LLMOutputError(Exception):
    pass


class LLMNotConfigured(RuntimeError):
    """没有配置大模型 Key：服务可以启动、浏览已有数据，但不能发起新研究。"""


def _extract_json(text: str) -> str:
    """从模型返回中剥离 Markdown 围栏与额外解释，定位最外层平衡 JSON 对象。"""
    raw = (text or "").strip()
    if not raw:
        return raw
    if m := _CODE_FENCE.search(raw):
        raw = m.group(1).strip()
    start = raw.find("{")
    if start == -1:
        return raw
    depth = 0
    in_str = False
    escaped = False
    for idx in range(start, len(raw)):
        ch = raw[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return raw[start : idx + 1]
    return raw[start:]


class DeepSeekClient:
    def __init__(self, settings: Settings, roles: dict[str, Any] | None = None):
        self.settings = settings
        self.roles = roles or load_yaml("models.yaml", settings.config_dir)["roles"]
        # 没配 Key 也允许服务启动（可以浏览已有档案、RSI 账本和评测结果）；真正调用模型时才报错
        self._client = OpenAI(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            timeout=300,
            max_retries=2,
        ) if settings.deepseek_api_key else None

    @property
    def configured(self) -> bool:
        return self._client is not None

    def _resolve_role(self, role: str) -> tuple[str, str | None]:
        cfg = self.roles[role]
        override = getattr(self.settings, f"llm_model_{role}", "") or ""
        model = override.strip() or cfg["model"]
        effort = cfg.get("effort")
        return model, effort

    def _call_chat(self, model: str, messages: list[dict[str, str]], effort: str | None, use_json_mode: bool):
        kwargs: dict[str, Any] = {"model": model, "messages": messages}
        if use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if effort:
            kwargs["extra_body"] = {"reasoning_effort": effort}
        try:
            return self._client.chat.completions.create(**kwargs)
        except BadRequestError as e:
            if use_json_mode and "response_format" in str(e).lower():
                kwargs.pop("response_format", None)
                return self._client.chat.completions.create(**kwargs)
            raise

    def json(self, role: str, system: str, user: str, schema: type[BaseModel]) -> tuple[BaseModel, int]:
        if self._client is None:
            raise LLMNotConfigured("未配置 DEEPSEEK_API_KEY：请在 .env 中填写后重启服务")
        model, effort = self._resolve_role(role)
        use_json_mode = "reasoner" not in model.lower()
        schema_hint = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        messages = [
            {"role": "system", "content": f"{system}\n\n只输出一个 JSON 对象，符合以下 JSON Schema：\n{schema_hint}"},
            {"role": "user", "content": user},
        ]
        tokens = 0
        for attempt in range(2):  # 一次修复重试
            resp = self._call_chat(model, messages, effort, use_json_mode)
            tokens += resp.usage.total_tokens if resp.usage else 0
            content = resp.choices[0].message.content or ""
            cleaned = _extract_json(content)
            try:
                return schema.model_validate_json(cleaned), tokens
            except ValidationError as e:
                if attempt == 1:
                    raise LLMOutputError(f"模型输出不符合 Schema: {e.errors()[:2]}") from e
                messages += [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": f"上面的 JSON 不符合 Schema：{e.errors()[:3]}。请修正后只输出合法 JSON 对象。"},
                ]
        raise LLMOutputError("unreachable")
