"""Responder：把 Goal 说成自然的话；起草两段文字描述。

回复模型的输出只作为发给用户的文字，不被解析成任何状态变化。Goal 带有确定性文字（content）时，
模型只写开头的一两句过渡语，content 由代码原样接在后面，所以确定性文字不会被改写。
"""

from __future__ import annotations

import logging

from matchmaker.dictionary import FieldDictionary, Visibility
from matchmaker.intake.extractor import render_turns
from matchmaker.intake.state import Goal, IntakeState, clean_text
from matchmaker.intake.texts import fallback_text
from matchmaker.llm import ChatMessage, ChatModel, chat_json
from matchmaker.paths import PROMPTS_DIR

RESPOND_PROMPT_PATH = PROMPTS_DIR / "intake_respond.md"
TEXTS_PROMPT_PATH = PROMPTS_DIR / "intake_texts.md"
MAX_REPLY_CHARS = 300
TEXT_MIN_CHARS, TEXT_MAX_CHARS = 20, 150     # 负责人决定 F：下限 20
RECENT_TURNS = 6
logger = logging.getLogger(__name__)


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
        return f"{text}\n{goal.content}" if goal.content else text

    # ---------------------------------------------------------------- 文字描述

    def texts_messages(self, state: IntakeState) -> list[ChatMessage]:
        profile = state.profile
        private = [self.dictionary.fields[k].label for k, f in profile.facts.items()
                   if k in self.dictionary.fields and f.visibility != Visibility.SAYABLE]
        private += [e.topic for e in profile.extra_facts if e.visibility != Visibility.SAYABLE]
        said = "\n".join(f"- {t.content}" for t in state.transcript if t.role == "user" and t.content.strip())
        material = "\n".join(f"- {q}" for q in state.ideal_partner_material)
        user = (f"## 用户在聊天里说过的话\n\n{said or '（没有）'}\n\n"
                f"## 不要写进文字里的信息\n\n{'、'.join(private) if private else '（没有）'}")
        if material:
            user += f"\n\n## 用户对另一半的期望里说不清具体范围的（写进「我想找什么样的人」）\n\n{material}"
        return [{"role": "system", "content": self._texts}, {"role": "user", "content": user}]

    def draft_texts(self, state: IntakeState) -> tuple[str, str] | None:
        """返回 (self_description, ideal_partner)；调用失败、缺键、不是文字或长度不在 20 到 150 字之间时返回 None。"""
        try:
            data = chat_json(self.model, self.texts_messages(state))
        except Exception as e:   # noqa: BLE001
            self.failures += 1
            logger.info("起草文字描述失败：%s: %s", type(e).__name__, e)
            return None
        out = []
        for key in ("self_description", "ideal_partner"):
            value = data.get(key)
            value = clean_text(value) if isinstance(value, str) else value
            if not isinstance(value, str) or not TEXT_MIN_CHARS <= len(value.strip()) <= TEXT_MAX_CHARS:
                return None
            out.append(clean_text(value).strip())
        return out[0], out[1]
