"""LLM 精排（PRD 9.2 第 6 步，默认关闭）。

只在 params.llm_rerank_enabled 为真且给了 reranker 时由引擎调用。精排只改变选中配对的双向分，
不增加也不减少配对；任何一对精排失败时保留原分数。
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from typing import Mapping, Protocol, Sequence

from matchmaker.describe import describe_preference, describe_rule
from matchmaker.dictionary import FieldDictionary
from matchmaker.evaluate import fact_state
from matchmaker.llm import ChatMessage, ChatModel, LLMOutputError, chat_json
from matchmaker.matching.engine import MatchCandidate, MatchReentryError
from matchmaker.params import Params
from matchmaker.paths import PROMPTS_DIR
from matchmaker.profile import Profile, is_number
from matchmaker.score_precision import quantize_score

PROMPT_PATH = PROMPTS_DIR / "rerank.md"
_IDENTIFIERS = frozenset({"user_id", "nickname", "name", "real_name", "phone", "phone_number", "wechat",
                          "wechat_id", "email", "昵称", "姓名", "电话", "电话号码", "手机号", "微信", "微信号", "邮箱"})


class Reranker(Protocol):
    def score(self, a: Profile, b: Profile, as_of: date) -> float | None:
        """这一对的契合分，0 到 1；失败返回 None。"""
        ...


def _valid_score(value) -> float | None:
    if not is_number(value) or not 0.0 <= value <= 1.0:
        return None
    return float(value)


class LLMReranker:
    """把两人的精排卡片以 JSON 交给获准的对话模型。"""

    def __init__(self, model: ChatModel, dictionary: FieldDictionary, as_of: date):
        if getattr(model, "allow_profile_data", False) is not True:
            raise ValueError(f"模型 {model.name} 必须设置 allow_profile_data: true 才能用于精排")
        self.model = model
        self.dictionary = dictionary
        self.as_of = as_of
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    def _card(self, profile: Profile, as_of: date) -> dict:
        d = self.dictionary
        facts = {
            key: "不愿透露" if fact.status == "declined" else d.display(key, fact.value)
            for key, fact in sorted(profile.facts.items())
            if fact.confirmed and key in d.fields and key not in _IDENTIFIERS
        }
        age = fact_state(profile, "age", d, as_of)
        if age.kind == "known":
            facts["age"] = age.value
        prefs = {p.id: p for p in profile.preferences if p.confirmed}
        return {
            "facts": facts,
            "extra_facts": [{"topic": f.topic, "answer": f.answer} for f in profile.extra_facts
                            if f.topic.strip().casefold() not in _IDENTIFIERS],
            "preferences": [describe_preference(p, d) for p in prefs.values()],
            "rules": [describe_rule(r, prefs[r.then.target], d) for r in profile.rules
                      if r.confirmed and r.then.target in prefs],
            "custom_checks": [c.question for c in profile.custom_checks],
            "texts": profile.texts.model_dump(),
        }

    def messages(self, a: Profile, b: Profile, as_of: date | None = None) -> list[ChatMessage]:
        as_of = self.as_of if as_of is None else as_of
        user = json.dumps({"甲": self._card(a, as_of), "乙": self._card(b, as_of)}, ensure_ascii=False)
        return [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": user}]

    def score(self, a: Profile, b: Profile, as_of: date | None = None) -> float | None:
        try:
            reply = chat_json(self.model, self.messages(a, b, as_of))
        except LLMOutputError:
            return None
        return _valid_score(reply.get("score"))


def select_for_rerank(cands: Sequence[MatchCandidate], top_k: int) -> set[tuple[str, str]]:
    """对每个用户，取其参与的候选配对中按 (−mutual, 对方 id) 排前 top_k 的；返回所有用户所选配对的并集。"""
    by_user: dict[str, list[tuple[float, str, tuple[str, str]]]] = {}
    for c in cands:
        key = (c.a_id, c.b_id)
        score = -quantize_score(c.mutual)
        by_user.setdefault(c.a_id, []).append((score, c.b_id, key))
        by_user.setdefault(c.b_id, []).append((score, c.a_id, key))
    selected: set[tuple[str, str]] = set()
    for options in by_user.values():
        options.sort()
        selected.update(key for _, _, key in options[:max(0, top_k)])
    return selected


def apply_rerank(cands: Sequence[MatchCandidate], profiles: Mapping[str, Profile], reranker: Reranker,
                 params: Params, as_of: date | None = None, *,
                 selected: set[tuple[str, str]] | None = None) -> list[MatchCandidate]:
    """对选中的每一对调用一次 reranker.score（按输入顺序）。返回值在 0 到 1 之间时
    mutual = (1 − β) × 原 mutual + β × llm_score；返回 None、越界或抛异常时这一对保持原样。
    返回的列表与输入的配对和顺序完全相同。"""
    if selected is None:
        selected = select_for_rerank(cands, params.llm_rerank_top_k)
    beta = params.llm_rerank_beta
    out: list[MatchCandidate] = []
    for c in cands:
        if (c.a_id, c.b_id) in selected:
            try:
                a, b = profiles[c.a_id], profiles[c.b_id]
                s = _valid_score(reranker.score(a, b, as_of) if as_of is not None else reranker.score(a, b))
            except MatchReentryError:
                raise
            except Exception:       # 精排失败不能影响匹配：保留原分数
                s = None
            if s is not None:
                c = replace(c, llm_score=s, mutual=(1 - beta) * c.mutual + beta * s)
        out.append(c)
    return out
