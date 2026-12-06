"""模型接入层的协议（PRD 15.1）：统一的"对话"和"向量"两个接口。"""

from __future__ import annotations

import json
from typing import Literal, Protocol, TypedDict


class ChatMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatModel(Protocol):
    name: str
    allow_profile_data: bool

    def chat(self, messages: list[ChatMessage], *, json_mode: bool = False, temperature: float = 0.0) -> str: ...


class EmbeddingModel(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class LLMOutputError(Exception):
    """模型多次返回的都不是合法的 JSON 对象。"""


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        first_newline = s.find("\n")
        s = s[first_newline + 1:] if first_newline != -1 else ""
    if s.rstrip().endswith("```"):
        s = s.rstrip()[:-3]
    return s.strip()


def parse_json_object(text: str) -> dict:
    """去掉首尾的 Markdown 代码围栏，截取第一个 { 到最后一个 }，解析成 dict。失败抛 ValueError。"""
    s = _strip_fences(text)
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end < start:
        raise ValueError("回复里没有 JSON 对象")
    obj = json.loads(s[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("回复的 JSON 不是对象")
    return obj


def chat_json(model: ChatModel, messages: list[ChatMessage], *, retries: int = 2) -> dict:
    """以 json_mode 调用模型并解析出 JSON 对象；解析失败最多重试 retries 次，仍失败抛 LLMOutputError。"""
    last_error: Exception | None = None
    for _ in range(retries + 1):
        reply = model.chat(messages, json_mode=True)
        try:
            return parse_json_object(reply)
        except ValueError as e:          # json.JSONDecodeError 是 ValueError 的子类
            last_error = e
    raise LLMOutputError(f"模型 {model.name} 连续 {retries + 1} 次没有返回合法的 JSON 对象：{last_error}")
