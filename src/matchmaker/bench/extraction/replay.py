"""IntakeReplayExtractor：用个人 agent 的逐轮提取（TurnExtractor + apply_patch）跑静态 benchmark。

把用例里的对话按顺序重放：每遇到一条用户消息，就用"到这条消息为止的对话"调用一次提取模型，再 apply_patch。
不调用回复模型，agent 的话直接用用例里写好的。重放没有 controller 给出的 awaiting：
- 收到 affirm：只确认上一轮快照中内容未变的条目。推断事实只看上一条用户消息新增的项；
- 收到 flexible：最后新增或修改的那条硬条件降为软偏好，权重 downgraded_weight。
重放结束后，仍未确认的偏好和规则保留在结果里（评分不看偏好的 confirmed）。任何一轮失败都不影响后面的轮次。
"""

from __future__ import annotations

import logging
from datetime import date

from matchmaker.bench.extraction.cases import Turn
from matchmaker.dictionary import FieldDictionary
from matchmaker.intake.extractor import TurnExtractor
from matchmaker.intake.params import IntakeParams
from matchmaker.intake.patch import SetText, apply_patch
from matchmaker.intake.state import IntakeState
from matchmaker.intake.state import Turn as IntakeTurn
from matchmaker.llm import ChatModel
from matchmaker.profile import Profile

logger = logging.getLogger(__name__)


class IntakeReplayExtractor:
    """实现 Extractor 协议。"""

    def __init__(self, model: ChatModel, params: IntakeParams):
        self.model = model
        self.params = params
        self.name = f"intake:{model.name}"
        self.failed_turns = 0

    def extract(self, transcript: list[Turn], dictionary: FieldDictionary, as_of: date) -> Profile:
        extractor = TurnExtractor(self.model, dictionary, self.params)
        turns = [IntakeTurn(role=t.role, content=t.content) for t in transcript]
        profile = Profile(user_id="extracted")
        latest_hard: str | None = None
        last_inferred: set[str] = set()          # 上一条用户消息新推断出的事实
        self.failed_turns = 0
        user_turns = 0
        for i, turn in enumerate(turns):
            if turn.role != "user":
                continue
            inferred_before, last_inferred = last_inferred, set()
            user_turns += 1
            try:
                state = IntakeState(profile=profile, transcript=turns[:i + 1])
                failures = extractor.failures
                ops = [op for op in extractor.extract(state, as_of, keep_rejected=True) if not isinstance(op, SetText)]
                if extractor.failures != failures:
                    self.failed_turns += 1
                    continue
                said = [t.content for t in turns[:i + 1] if t.role == "user"]
                result = apply_patch(profile, ops, said, dictionary, as_of, self.params)
                before = profile
                profile = result.profile.model_copy(deep=True)
                newly_inferred = {k for k, f in profile.facts.items()
                                  if f.status == "known" and not f.confirmed and before.facts.get(k) != f}
                for pid in result.changed_ids:
                    if any(p.id == pid and p.strength == "hard" for p in profile.preferences):
                        latest_hard = pid
                if "flexible" in result.signals and latest_hard is not None:
                    for p in profile.preferences:
                        if p.id == latest_hard and p.strength == "hard":
                            p.strength, p.weight = "soft", self.params.downgraded_weight
                if "affirm" in result.signals and "deny" not in result.signals and i > 0 and turns[i - 1].role == "agent":
                    old_items = {x.id: x for x in (*before.preferences, *before.rules, *before.custom_checks)}
                    for item in (*profile.preferences, *profile.rules, *profile.custom_checks):
                        if item.id in old_items and item == old_items[item.id]:
                            item.confirmed = True
                    old_extras = {e.topic: e for e in before.extra_facts}
                    for item in profile.extra_facts:
                        if item == old_extras.get(item.topic):
                            item.confirmed = True
                    for key in inferred_before:
                        fact = profile.facts.get(key)
                        if fact is not None and fact == before.facts.get(key):
                            fact.confirmed = True
                last_inferred = newly_inferred
            except Exception as e:   # noqa: BLE001 — 一轮失败不影响后面的轮次
                self.failed_turns += 1
                logger.info("重放第 %d 条消息失败：%s: %s", i + 1, type(e).__name__, e)
        if user_turns and self.failed_turns == user_turns:
            raise RuntimeError(f"全部 {user_turns} 轮提取失败")
        return profile
