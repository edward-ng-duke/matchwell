"""IntakeReplayExtractor：用个人 agent 的逐轮提取（TurnExtractor + apply_patch）跑静态 benchmark。

把用例里的对话按顺序重放：每遇到一条用户消息，就用"到这条消息为止的对话"调用一次提取模型，再 apply_patch。
不调用回复模型，agent 的话直接用用例里写好的。重放时没有 controller 给出的 awaiting，所以确认用宽松的规则：
- 收到 affirm：当前所有未确认的偏好、规则设为已确认；上一条用户消息里新推断出的事实也设为已确认
  （实际对话里，推断出事实后的下一轮就是确认它；更早推断的事实不动）；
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

    def extract(self, transcript: list[Turn], dictionary: FieldDictionary, as_of: date) -> Profile:
        extractor = TurnExtractor(self.model, dictionary, self.params)
        turns = [IntakeTurn(role=t.role, content=t.content) for t in transcript]
        profile = Profile(user_id="extracted")
        latest_hard: str | None = None
        last_inferred: set[str] = set()          # 上一条用户消息新推断出的事实
        for i, turn in enumerate(turns):
            if turn.role != "user":
                continue
            inferred_before, last_inferred = last_inferred, set()
            try:
                state = IntakeState(profile=profile, transcript=turns[:i + 1])
                ops = [op for op in extractor.extract(state, as_of) if not isinstance(op, SetText)]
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
                if "affirm" in result.signals:
                    for item in [*profile.preferences, *profile.rules]:
                        item.confirmed = True
                    for key in inferred_before:
                        fact = profile.facts.get(key)
                        if fact is not None and fact.status == "known":
                            fact.confirmed = True
                last_inferred = newly_inferred
            except Exception as e:   # noqa: BLE001 — 一轮失败不影响后面的轮次
                logger.info("重放第 %d 条消息失败：%s: %s", i + 1, type(e).__name__, e)
        return profile
