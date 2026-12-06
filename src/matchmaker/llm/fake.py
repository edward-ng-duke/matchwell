"""测试用的假模型，不联网，结果确定。"""

from __future__ import annotations

import hashlib
import math
import struct
from typing import Callable

from matchmaker.llm.base import ChatMessage


class FakeChatModel:
    """按顺序返回预先给定的回复，或者用一个函数根据消息生成回复。"""

    def __init__(self, responses: list[str] | Callable[[list[ChatMessage]], str], name="fake",
                 *, allow_profile_data: bool = False):
        self.name = name
        self.allow_profile_data = allow_profile_data
        self._responses = responses if callable(responses) else list(responses)
        self._index = 0
        self.calls: list[dict] = []

    def chat(self, messages: list[ChatMessage], *, json_mode: bool = False, temperature: float = 0.0) -> str:
        self.calls.append({"messages": messages, "json_mode": json_mode, "temperature": temperature})
        if callable(self._responses):
            return self._responses(messages)
        if self._index >= len(self._responses):
            raise RuntimeError(f"FakeChatModel {self.name} 的预设回复已经用完")
        reply = self._responses[self._index]
        self._index += 1
        return reply


class FakeEmbeddingModel:
    """由文本哈希得到的确定性单位向量。"""

    def __init__(self, dim: int = 16, name="fake-embed"):
        if dim < 1:
            raise ValueError("dim 必须至少为 1")
        self.dim = dim
        self.name = name

    def _vector(self, text: str) -> list[float]:
        raw: list[float] = []
        counter = 0
        while len(raw) < self.dim:
            digest = hashlib.sha256(f"{counter}:{text}".encode("utf-8")).digest()
            for i in range(0, len(digest), 4):
                (n,) = struct.unpack(">I", digest[i:i + 4])
                raw.append(n / 0xFFFFFFFF * 2 - 1)
            counter += 1
        vec = raw[:self.dim]
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]
