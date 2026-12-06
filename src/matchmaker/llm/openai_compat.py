"""用 openai SDK 的 OpenAI 兼容接口连接模型（只改 base_url）。

接入任何一家具体的模型之前，先查它当前的官方文档，确认 OpenAI 兼容地址、模型名和是否支持 json_object。
"""

from __future__ import annotations

import os
from typing import Any

from matchmaker.llm.base import ChatMessage


class MissingAPIKeyError(RuntimeError):
    """配置里指定的密钥环境变量没有设置。"""


def _api_key(env_name: str) -> str:
    value = os.environ.get(env_name)
    if not value:
        raise MissingAPIKeyError(f"环境变量 {env_name} 没有设置，无法连接模型；密钥只从环境变量读取")
    return value


def _make_client(base_url: str, api_key: str) -> Any:
    from openai import OpenAI   # 延迟导入：只有真正连接模型时才需要
    return OpenAI(api_key=api_key, base_url=base_url)


class OpenAICompatChatModel:
    def __init__(self, *, name: str, base_url: str, model: str, api_key_env: str, client: Any | None = None,
                 allow_profile_data: bool = False):
        self.name = name
        self.model = model
        self.allow_profile_data = allow_profile_data
        # 先检查密钥，缺失时在构造阶段就报错，不会发出任何请求
        api_key = _api_key(api_key_env)
        self.client = client if client is not None else _make_client(base_url, api_key)

    def chat(self, messages: list[ChatMessage], *, json_mode: bool = False, temperature: float = 0.0) -> str:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": temperature}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""


class OpenAICompatEmbeddingModel:
    def __init__(self, *, name: str, base_url: str, model: str, api_key_env: str, client: Any | None = None):
        self.name = name
        self.model = model
        api_key = _api_key(api_key_env)
        self.client = client if client is not None else _make_client(base_url, api_key)

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [list(item.embedding) for item in response.data]
