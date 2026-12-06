"""LLM 精排（PRD 9.2 第 6 步，默认关闭）。

只在 params.llm_rerank_enabled 为真且给了 reranker 时由引擎调用。精排只改变选中配对的双向分，
不增加也不减少配对；任何一对精排失败时保留原分数。
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date
from typing import Mapping, Protocol, Sequence

from matchmaker.bench.matching.labels import render_card
from matchmaker.dictionary import FieldDictionary
from matchmaker.evaluate import fact_state
from matchmaker.llm import ChatMessage, ChatModel, LLMOutputError, chat_json
from matchmaker.matching.engine import MatchCandidate
from matchmaker.params import Params
from matchmaker.paths import PROMPTS_DIR
from matchmaker.profile import Profile

PROMPT_PATH = PROMPTS_DIR / "rerank.md"


class Reranker(Protocol):
    def score(self, a: Profile, b: Profile) -> float | None:
        """这一对的契合分，0 到 1；失败返回 None。"""
        ...


def _valid_score(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return None
    return value


class LLMReranker:
    """把两人的档案写成中文卡片交给对话模型，要求输出 {"score": 0 到 1, "reason": 一句话}。"""

    def __init__(self, model: ChatModel, dictionary: FieldDictionary, as_of: date):
        self.model = model
        self.dictionary = dictionary
        self.as_of = as_of
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    def _card(self, label: str, profile: Profile) -> str:
        d = self.dictionary
        nickname = profile.facts.get("nickname")
        name = nickname.value if nickname is not None and nickname.value else "（无昵称）"
        gender = profile.facts.get("gender")
        g = d.display("gender", gender.value) if gender is not None and gender.value else "性别未知"
        age = fact_state(profile, "age", d, self.as_of)
        age_text = f"{age.value} 岁" if age.kind == "known" else "年龄未知"
        lines = [f"## {label}：{name}（{g}，{age_text}）", ""] + render_card(profile, d, self.as_of)
        return "\n".join(lines).rstrip()

    def messages(self, a: Profile, b: Profile) -> list[ChatMessage]:
        user = "\n\n".join([self._card("甲", a), self._card("乙", b)])
        return [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": user}]

    def score(self, a: Profile, b: Profile) -> float | None:
        try:
            reply = chat_json(self.model, self.messages(a, b))
        except LLMOutputError:
            return None
        return _valid_score(reply.get("score"))


def select_for_rerank(cands: Sequence[MatchCandidate], top_k: int) -> set[tuple[str, str]]:
    """对每个用户，取其参与的候选配对中按 (−mutual, 对方 id) 排前 top_k 的；返回所有用户所选配对的并集。"""
    by_user: dict[str, list[tuple[float, str, tuple[str, str]]]] = {}
    for c in cands:
        key = (c.a_id, c.b_id)
        by_user.setdefault(c.a_id, []).append((-c.mutual, c.b_id, key))
        by_user.setdefault(c.b_id, []).append((-c.mutual, c.a_id, key))
    selected: set[tuple[str, str]] = set()
    for options in by_user.values():
        options.sort()
        selected.update(key for _, _, key in options[:max(0, top_k)])
    return selected


def apply_rerank(cands: Sequence[MatchCandidate], profiles: Mapping[str, Profile], reranker: Reranker,
                 params: Params) -> list[MatchCandidate]:
    """对选中的每一对调用一次 reranker.score（按输入顺序）。返回值在 0 到 1 之间时
    mutual = (1 − β) × 原 mutual + β × llm_score；返回 None、越界或抛异常时这一对保持原样。
    返回的列表与输入的配对和顺序完全相同。"""
    selected = select_for_rerank(cands, params.llm_rerank_top_k)
    beta = params.llm_rerank_beta
    out: list[MatchCandidate] = []
    for c in cands:
        if (c.a_id, c.b_id) in selected:
            try:
                s = _valid_score(reranker.score(profiles[c.a_id], profiles[c.b_id]))
            except Exception:       # 精排失败不能影响匹配：保留原分数
                s = None
            if s is not None:
                c = replace(c, llm_score=s, mutual=(1 - beta) * c.mutual + beta * s)
        out.append(c)
    return out
