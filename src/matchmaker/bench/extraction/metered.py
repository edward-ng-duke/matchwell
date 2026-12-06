"""记录调用次数、字数、耗时的模型包装（多模型对比时比较成本和速度）。"""

from __future__ import annotations

import time

from matchmaker.llm import ChatMessage, ChatModel, parse_json_object


class MeteredChatModel:
    """包在任意 ChatModel 外面；调用失败也计入次数和耗时，异常照常抛出。"""

    def __init__(self, inner: ChatModel):
        self.inner = inner
        self.name = inner.name
        self.calls = 0
        self.errors = 0
        self.prompt_chars = 0
        self.completion_chars = 0
        self.seconds = 0.0

    def chat(self, messages: list[ChatMessage], *, json_mode: bool = False, temperature: float = 0.0) -> str:
        self.calls += 1
        self.prompt_chars += sum(len(m["content"]) for m in messages)
        start = time.perf_counter()
        try:
            reply = self.inner.chat(messages, json_mode=json_mode, temperature=temperature)
        except Exception:
            self.errors += 1
            raise
        finally:
            self.seconds += time.perf_counter() - start
        self.completion_chars += len(reply or "")
        if json_mode:
            try:
                parse_json_object(reply or "")
            except ValueError:
                self.errors += 1     # chat_json 仍负责重试
        return reply

    def usage(self) -> dict[str, float]:
        return {"calls": self.calls, "errors": self.errors, "prompt_chars": self.prompt_chars,
                "completion_chars": self.completion_chars, "seconds": round(self.seconds, 3)}
