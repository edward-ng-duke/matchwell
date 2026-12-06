"""IntakeEngine：一轮对话 = 提取模型听懂 → 代码校验、应用、决定下一步 → 回复模型措辞。

没有网络接口、没有数据库：调用方保存 IntakeState（可整体序列化），每收到一条用户消息调用一次 step。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from matchmaker.dictionary import FieldDictionary
from matchmaker.intake.controller import PoolCounter, absorb, next_goal, visibility_settings
from matchmaker.intake.extractor import TurnExtractor
from matchmaker.intake.params import IntakeParams
from matchmaker.intake.patch import MAX_TEXT_CHARS, Rejected, SetText, apply_patch
from matchmaker.intake.responder import Responder, unsafe_self_description
from matchmaker.intake.state import Goal, IntakeState, Turn, clean_text
from matchmaker.intake.texts import fallback_text
from matchmaker.profile import Profile

TEXT_KEYS = ("self_description", "ideal_partner")


@dataclass(frozen=True)
class StepResult:
    state: IntakeState
    reply: str
    goal: Goal
    rejected: tuple[Rejected, ...]


def _manual_text_field(goal: Goal | None) -> str | None:
    """上一轮是否在请用户自己写某一段文字描述（模型起草失败之后）。"""
    if goal is not None and goal.kind == "draft_texts" and goal.field in TEXT_KEYS:
        return goal.field
    return None


class IntakeEngine:
    def __init__(self, extractor: TurnExtractor, responder: Responder, dictionary: FieldDictionary,
                 params: IntakeParams, *, pool_counter: PoolCounter | None = None, pool_small_threshold: int = 10):
        self.extractor = extractor
        self.responder = responder
        self.dictionary = dictionary
        self.params = params
        self.pool_counter = pool_counter
        self.pool_small_threshold = pool_small_threshold

    # ---------------------------------------------------------------- 公开接口

    def start(self, user_id: str, as_of: date) -> StepResult:
        """新用户的第一句话：对空对话调用一次 next_goal（得到 greet）并生成回复。"""
        state, goal = self._next(IntakeState(profile=Profile(user_id=user_id)), as_of)
        return self._reply(state, goal, ())

    def step(self, state: IntakeState, user_message: str, as_of: date) -> StepResult:
        s = state.model_copy(deep=True)
        text = clean_text(user_message or "").strip()[:self.params.max_message_chars]
        s.transcript.append(Turn(role="user", content=text))

        if s.stage == "blocked":
            # 未成年人：不再调用任何模型，固定回复
            goal = Goal(kind="underage")
            s.awaiting = goal
            return self._record(s, goal, fallback_text(goal, self.dictionary), ())
        if not text:
            # 空消息：不调用提取模型，把上一个 Goal 再说一遍
            if s.awaiting is None:
                s, goal = self._next(s, as_of)
            else:
                goal = s.awaiting
            return self._reply(s, goal, ())

        awaiting = s.awaiting
        rejected: list[Rejected] = []
        manual = _manual_text_field(awaiting)
        if manual is not None:
            # 模型起草失败后请用户自己写：用户的回答直接作为这一段文字，不交给提取模型
            ops: list = [SetText(which=manual, text=text[:MAX_TEXT_CHARS])]
        else:
            ops = []
            for op in self.extractor.extract(s, as_of, keep_rejected=True):
                if isinstance(op, SetText) and (awaiting is None or awaiting.kind != "confirm_texts"):
                    rejected.append(Rejected(op=op, reason="模型只能在确认文字描述（confirm_texts）时修改文字描述"))
                else:
                    ops.append(op)
        said = self._user_messages(s)
        overrides = visibility_settings(s, self.dictionary)
        result = apply_patch(s.profile, ops, said, self.dictionary, as_of, self.params, visibility_overrides=overrides)
        candidate = s.model_copy(update={"profile": result.profile})
        unsafe = [op for op in result.applied if isinstance(op, SetText) and op.which == "self_description"
                  and (unsafe_self_description(op.text, s, self.dictionary)
                       or unsafe_self_description(op.text, candidate, self.dictionary))]
        if unsafe:
            rejected.extend(Rejected(op=op, reason="自我介绍包含非公开事实") for op in unsafe)
            result = apply_patch(s.profile, [op for op in ops if op not in unsafe], said, self.dictionary,
                                 as_of, self.params, visibility_overrides=overrides)
        rejected.extend(result.rejected)
        s = absorb(s, result, self.dictionary, as_of, self.params)
        s, goal = self._next(s, as_of)
        if goal.kind == "draft_texts":
            s, goal, more = self._draft(s, goal, awaiting, as_of)
            rejected.extend(more)
        return self._reply(s, goal, tuple(rejected))

    def set_photo_count(self, state: IntakeState, count: int) -> IntakeState:
        return state.model_copy(update={"photo_count": max(0, int(count))}, deep=True)

    # ---------------------------------------------------------------- 内部

    @staticmethod
    def _user_messages(state: IntakeState) -> list[str]:
        return [t.content for t in state.transcript if t.role == "user"]

    def _next(self, state: IntakeState, as_of: date) -> tuple[IntakeState, Goal]:
        return next_goal(state, self.dictionary, as_of, self.params, pool_counter=self.pool_counter,
                         pool_small_threshold=self.pool_small_threshold)

    def _draft(self, s: IntakeState, goal: Goal, previous: Goal | None,
               as_of: date) -> tuple[IntakeState, Goal, tuple[Rejected, ...]]:
        """下一步是 draft_texts：先让模型起草；失败（或已经在请用户自己写）时请用户写还空着的那一段。"""
        if _manual_text_field(previous) is None:
            drafted = self.responder.draft_texts(s)
            if drafted is not None:
                ops = [SetText(which=k, text=v) for k, v in zip(TEXT_KEYS, drafted)
                       if not getattr(s.profile.texts, k).strip()]
                result = apply_patch(s.profile, ops, [], self.dictionary, as_of, self.params)
                if not result.rejected:
                    s = s.model_copy(update={"profile": result.profile}, deep=True)
                    s, goal = self._next(s, as_of)
                    return s, goal, ()
        field = next(k for k in TEXT_KEYS if not getattr(s.profile.texts, k).strip())
        goal = Goal(kind="draft_texts", field=field)
        s = s.model_copy(update={"awaiting": goal}, deep=True)
        return s, goal, ()

    def _reply(self, s: IntakeState, goal: Goal, rejected: tuple[Rejected, ...]) -> StepResult:
        return self._record(s, goal, self.responder.say(s, goal), rejected)

    @staticmethod
    def _record(s: IntakeState, goal: Goal, reply: str, rejected: tuple[Rejected, ...]) -> StepResult:
        s = s.model_copy(deep=True)
        s.transcript.append(Turn(role="agent", content=reply))
        return StepResult(state=s, reply=reply, goal=goal, rejected=tuple(rejected))
