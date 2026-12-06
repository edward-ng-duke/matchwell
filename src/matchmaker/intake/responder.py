"""Responder：把 Goal 说成自然的话；起草两段文字描述。

回复模型的输出只作为发给用户的文字，不被解析成任何状态变化。Goal 带有确定性文字（content）时，
模型只写开头的一两句过渡语，content 由代码原样接在后面，所以确定性文字不会被改写。
"""

from __future__ import annotations

import logging
import re

from matchmaker.dictionary import FieldDictionary, FieldType, Visibility
from matchmaker.intake.extractor import render_turns
from matchmaker.intake.patch import normalized_text
from matchmaker.intake.state import Goal, IntakeState, clean_text
from matchmaker.intake.texts import fallback_text
from matchmaker.llm import ChatMessage, ChatModel, chat_json
from matchmaker.paths import PROMPTS_DIR

RESPOND_PROMPT_PATH = PROMPTS_DIR / "intake_respond.md"
TEXTS_PROMPT_PATH = PROMPTS_DIR / "intake_texts.md"
MAX_REPLY_CHARS = 300
TEXT_MIN_CHARS, TEXT_MAX_CHARS = 20, 150     # 负责人决定 F：下限 20
RECENT_TURNS = 6
_FIXED_QUESTIONS = {"confirm_items", "confirm_texts", "confirm_visibility", "readback", "readback_which",
                    "visibility_notice", "explain_decline", "ask_change", "ask_birthday", "clarify_birth_year"}
_SENTENCE_BOUNDARY = re.compile(r"(?<=[。！？!?])|(?<=\.)(?=\s)")
_VISIBILITY_WORDS = re.compile(
    r"(?:别|不能|不要|请勿|不许|可以|允许).{0,12}(?:告诉|说|公开|透露|披露|让.{0,6}知道|给.{0,6}看)"
    r"|(?:只|仅)(?:用[于来]|做).{0,4}匹配|(?:先问我|先征求|保密|私密|可以说|不能说)"
)
_MONTH_DAY = r"[\d一二三四五六七八九十]{1,3}月[\d一二三四五六七八九十]{1,3}[日号]?"
_BIRTHDAY_WORDS = re.compile(rf"(?:生日|出生|生于).{{0,16}}{_MONTH_DAY}|{_MONTH_DAY}.{{0,6}}(?:生日|出生)")
_SAFE_INTRO = ("希望有机会认识你，聊一聊彼此的生活。", "期待相识，有机会的话可以聊聊。", "很高兴认识你。")
logger = logging.getLogger(__name__)


def _public_fact(item) -> bool:
    return item.confirmed and item.visibility == Visibility.SAYABLE


def _contains(text: str, fragments: list[str]) -> bool:
    return any(fragment in text for fragment in fragments)


def _fragments(values) -> list[str]:
    return sorted({normalized_text(v) for v in values if isinstance(v, str) and normalized_text(v)})


def private_text_fragments(state: IntakeState, dictionary: FieldDictionary) -> list[str]:
    profile = state.profile
    public, private = [], []
    for key, fact in profile.facts.items():
        if key in dictionary and dictionary.get(key).type is FieldType.TEXT and fact.status == "known":
            (public if _public_fact(fact) else private).append(fact.value)
    for fact in profile.extra_facts:
        (public if _public_fact(fact) else private).append(fact.answer)
    return sorted((set(_fragments(state.private_text_values)) - set(_fragments(public))) | set(_fragments(private)))


def unsafe_self_description(text: str, state: IntakeState, dictionary: FieldDictionary) -> bool:
    normalized = normalized_text(text)
    return (_contains(normalized, private_text_fragments(state, dictionary))
            or _contains(normalized, _fragments(state.birthday_quotes))
            or _BIRTHDAY_WORDS.search(normalized) is not None)


class Responder:
    def __init__(self, model: ChatModel, dictionary: FieldDictionary):
        self.model = model
        self.dictionary = dictionary
        self._respond = RESPOND_PROMPT_PATH.read_text(encoding="utf-8")
        self._texts = TEXTS_PROMPT_PATH.read_text(encoding="utf-8")
        self.failures = 0

    # ---------------------------------------------------------------- 说话

    def _nickname(self, state: IntakeState) -> str:
        fact = state.profile.facts.get("nickname")
        return str(fact.value) if fact is not None and fact.status == "known" and fact.value else "（还不知道）"

    def messages(self, state: IntakeState, goal: Goal) -> list[ChatMessage]:
        task = f"类型：{goal.kind}"
        if goal.field:
            fd = self.dictionary.fields.get(goal.field)
            task += f"；涉及的信息：{fd.label if fd else goal.field}"
        if goal.content:
            task += ("\n\n这一步带有一段固定文字，程序会把它原样接在你的话后面。你只写开头的一两句过渡语"
                     "（不超过 60 字），不要重复、改写或总结它，也不要提问。固定文字如下：\n<<<\n"
                     f"{goal.content}\n>>>")
        else:
            task += f"\n\n请写出完整的一条回复。参考说法（意思一致即可，可以换成你自己的话）：{fallback_text(goal, self.dictionary)}"
        user = (f"## 这一步要做的事\n\n{task}\n\n"
                f"## 用户的昵称\n\n{self._nickname(state)}\n\n"
                f"## 最近的对话\n\n{render_turns(state.transcript[-RECENT_TURNS:]) or '（还没有对话）'}")
        return [{"role": "system", "content": self._respond}, {"role": "user", "content": user}]

    def say(self, state: IntakeState, goal: Goal) -> str:
        """模型输出为空、超过 300 字或调用失败时返回 fallback_text。"""
        try:
            text = clean_text(self.model.chat(self.messages(state, goal), temperature=0.7) or "").strip()
        except Exception as e:   # noqa: BLE001 — 回复失败用兜底文字
            self.failures += 1
            logger.info("回复失败：%s: %s", type(e).__name__, e)
            text = ""
        if not text or len(text) > MAX_REPLY_CHARS:
            return fallback_text(goal, self.dictionary)
        if goal.kind in _FIXED_QUESTIONS:
            text = "".join(s for s in _SENTENCE_BOUNDARY.split(text) if "?" not in s and "？" not in s).strip()
            if not text:
                return fallback_text(goal, self.dictionary)
        return f"{text}\n{goal.content}" if goal.content else text

    # ---------------------------------------------------------------- 文字描述

    def texts_messages(self, state: IntakeState, which: str = "self_description") -> list[ChatMessage]:
        profile = state.profile
        birthday = _fragments(state.birthday_quotes)
        messages = [t.content for t in state.transcript if t.role == "user" and t.content.strip()
                    and not _contains(normalized_text(t.content), birthday)
                    and not _BIRTHDAY_WORDS.search(normalized_text(t.content))]
        if which == "self_description":
            private = _fragments([*state.private_quotes, *state.ideal_partner_material,
                                  *(n.quote for n in state.vague_notes),
                                  *(x.quote for x in (*profile.preferences, *profile.rules, *profile.custom_checks)),
                                  *(e.quote for e in profile.extra_facts if not _public_fact(e)),
                                  *(q for k, qs in state.fact_quotes.items()
                                    if k in profile.facts and not _public_fact(profile.facts[k]) for q in qs)])
            private += private_text_fragments(state, self.dictionary)
            messages = [m for m in messages if not _contains(normalized_text(m), private)
                        and not _VISIBILITY_WORDS.search(normalized_text(m))]
            facts = [f"- {self.dictionary.get(k).label}：{self.dictionary.display(k, f.value)}"
                     for k, f in profile.facts.items() if k in self.dictionary and f.status == "known" and _public_fact(f)]
            facts += [f"- {e.topic}：{e.answer}" for e in profile.extra_facts if _public_fact(e)]
            material = "\n".join(facts) or "（没有）"
            user = f"## 请起草 self_description\n\n## 已确认且可以说的事实\n\n{material}"
        else:
            facts = [f"- {self.dictionary.get(k).label}：{self.dictionary.display(k, f.value)}"
                     for k, f in profile.facts.items() if k in self.dictionary and f.status == "known"]
            facts += [f"- {e.topic}：{e.answer}" for e in profile.extra_facts]
            material = "\n".join(facts) or "（没有）"
            user = f"## 请起草 ideal_partner（我想找什么样的人）\n\n## 仅供匹配的事实素材\n\n{material}"
            if state.ideal_partner_material:
                user += "\n\n## 用户说不清具体范围的期望\n\n" + "\n".join(state.ideal_partner_material)
        said = "\n".join(f"- {m}" for m in messages)
        user += f"\n\n## 用户在聊天里说过的话\n\n{said or '（没有）'}"
        return [{"role": "system", "content": self._texts}, {"role": "user", "content": user}]

    def _draft_text(self, messages: list[ChatMessage], which: str) -> str | None:
        try:
            data = chat_json(self.model, messages)
        except Exception as e:   # noqa: BLE001
            self.failures += 1
            logger.info("起草文字描述失败：%s: %s", type(e).__name__, e)
            return None
        value = data.get(which)
        value = clean_text(value).strip() if isinstance(value, str) else ""
        return value if TEXT_MIN_CHARS <= len(value) <= TEXT_MAX_CHARS else None

    def draft_texts(self, state: IntakeState) -> tuple[str, str] | None:
        """分别起草缺少的两段，公开介绍只收到公开素材。"""
        public = state.profile.texts.self_description
        if not public.strip():
            messages = self.texts_messages(state, "self_description")
            public = self._draft_text(messages, "self_description")
            if public is None:
                return None
            if unsafe_self_description(public, state, self.dictionary):
                public = self._draft_text(messages, "self_description")
                if public is None or unsafe_self_description(public, state, self.dictionary):
                    public = next((text for text in _SAFE_INTRO
                                   if not unsafe_self_description(text, state, self.dictionary)), None)
                if public is None:
                    return None
        ideal = state.profile.texts.ideal_partner
        if not ideal.strip():
            ideal = self._draft_text(self.texts_messages(state, "ideal_partner"), "ideal_partner")
        return (public, ideal) if ideal is not None else None
