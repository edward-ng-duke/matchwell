"""Extractor 协议和三个实现：标准答案回显、永远为空、基线 LLM 提取。"""

from __future__ import annotations

from datetime import date
from typing import Protocol

from matchmaker.bench.extraction.cases import Case, Turn
from matchmaker.dictionary import FieldDictionary, FieldType
from matchmaker.llm import ChatMessage, ChatModel, chat_json
from matchmaker.paths import PROMPTS_DIR
from matchmaker.profile import Profile

BASELINE_PROMPT_PATH = PROMPTS_DIR / "baseline_extract.md"


class Extractor(Protocol):
    name: str

    def extract(self, transcript: list[Turn], dictionary: FieldDictionary, as_of: date) -> Profile: ...


def _transcript_key(transcript: list[Turn]) -> tuple:
    return tuple((t.role, t.content) for t in transcript)


class GoldEchoExtractor:
    """按对话内容找到对应用例，返回它的标准答案。用来验证评分工具本身（应得满分）。"""
    name = "gold"

    def __init__(self, cases: list[Case]):
        self._by_transcript: dict[tuple, Profile] = {}
        for case in cases:
            self._by_transcript.setdefault(_transcript_key(case.transcript), case.gold)

    def extract(self, transcript: list[Turn], dictionary: FieldDictionary, as_of: date) -> Profile:
        gold = self._by_transcript.get(_transcript_key(transcript))
        if gold is None:
            raise KeyError("没有与这段对话对应的用例")
        return gold.model_copy(deep=True)


class EmptyExtractor:
    """永远返回空档案。"""
    name = "empty"

    def extract(self, transcript: list[Turn], dictionary: FieldDictionary, as_of: date) -> Profile:
        return Profile(user_id="extracted")


def describe_dictionary(dictionary: FieldDictionary) -> str:
    """把字段字典写成给模型看的文字，每个字段一行。"""
    lines = []
    for key, fd in dictionary.fields.items():
        parts = [f"- `{key}`（{fd.label}，{fd.type.value}）"]
        if fd.derived_from:
            parts.append(f"由 {fd.derived_from} 派生，只能用于对对方的偏好，不能作为事实")
        if fd.options:
            labels = fd.option_labels or {}
            opts = "、".join(f"{o}={labels[o]}" if o in labels else o for o in fd.options)
            parts.append(("有序选项（由低到高）：" if fd.type is FieldType.ORDERED_ENUM else "选项：") + opts)
        if fd.min is not None or fd.max is not None:
            lo = "不限" if fd.min is None else f"{fd.min:.12g}"
            hi = "不限" if fd.max is None else f"{fd.max:.12g}"
            parts.append(f"范围 {lo} 到 {hi}")
        if fd.type is FieldType.TEXT:
            parts.append("只能作为事实")
        lines.append("，".join(parts))
    return "\n".join(lines)


def render_transcript(transcript: list[Turn]) -> str:
    names = {"agent": "agent", "user": "用户"}
    return "\n".join(f"{names[t.role]}：{t.content}" for t in transcript)


class BaselineLLMExtractor:
    """一次调用：把字段字典和整段对话交给模型，要求输出 PRD 7.4 形状的 JSON。偏好和规则一律设为已确认。"""

    def __init__(self, model: ChatModel):
        self.model = model
        self.name = f"baseline:{model.name}"
        self._template = BASELINE_PROMPT_PATH.read_text(encoding="utf-8")

    def messages(self, transcript: list[Turn], dictionary: FieldDictionary, as_of: date) -> list[ChatMessage]:
        system = self._template.format(dictionary=describe_dictionary(dictionary),
                                       as_of=as_of.isoformat(), as_of_year=as_of.year)
        user = "下面是对话记录：\n\n" + render_transcript(transcript)
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def extract(self, transcript: list[Turn], dictionary: FieldDictionary, as_of: date) -> Profile:
        data = chat_json(self.model, self.messages(transcript, dictionary, as_of))
        data.setdefault("user_id", "extracted")
        profile = Profile.model_validate(data)     # 形状不对时抛 ValidationError，由 run 记为提取失败
        for item in [*profile.preferences, *profile.rules]:
            item.confirmed = True
        return profile
