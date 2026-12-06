"""三值条件判断、条件规则和硬条件双向过滤（PRD 7.4、9.2 第 1 步、9.5）。

本模块及其调用链不调用任何 LLM。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from enum import IntEnum
from typing import Any, Callable, Literal

from matchmaker.dictionary import FieldDictionary, FieldType
from matchmaker.profile import (
    Condition,
    Op,
    Profile,
    age_from_birth_year,
    condition_error,
    fact_value_error,
    is_number,
)


class Tri(IntEnum):
    """三值判断结果，数值越大越宽松。"""
    UNSAT = 0
    UNKNOWN = 1
    SAT = 2


@dataclass(frozen=True)
class FactState:
    kind: Literal["known", "declined", "unknown"]
    value: Any = None


# 派生字段的计算方式：(派生字段, 来源字段) → 由来源值和 as_of 算出派生值
_DERIVATIONS: dict[tuple[str, str], Callable[[Any, date], Any]] = {
    ("age", "birth_year"): age_from_birth_year,
}


def _raw_state(profile: Profile, field: str) -> FactState:
    fact = profile.facts.get(field)
    if fact is None or not fact.confirmed:
        return FactState("unknown")
    if fact.status == "declined":
        return FactState("declined")
    if fact.value is None:
        return FactState("unknown")
    return FactState("known", fact.value)


def fact_state(profile: Profile, field: str, dictionary: FieldDictionary, as_of: date) -> FactState:
    """对方某个字段的状态。未出现或未确认 → unknown；拒绝回答 → declined；否则 known。

    派生字段先看来源字段的状态，来源已知时再计算。
    """
    fd = dictionary.fields.get(field)
    if fd is None or fd.derived_from is None:
        return _raw_state(profile, field)
    src = _raw_state(profile, fd.derived_from)
    if src.kind != "known":
        return src
    derive = _DERIVATIONS.get((field, fd.derived_from))
    if derive is None or not is_number(src.value):
        return FactState("unknown")
    return FactState("known", derive(src.value, as_of))


def _compare(op: Op, actual: Any, target: Any, rank: Callable[[Any], int] | None) -> bool:
    if op is Op.CONTAINS_ANY:
        return bool(set(actual) & set(target))
    if op is Op.IN:
        return actual in target
    if op is Op.NOT_IN:
        return actual not in target
    if op is Op.EQ:
        return actual == target
    if op is Op.NE:
        return actual != target
    if op is Op.BETWEEN:
        return target[0] <= actual <= target[1]
    a, t = (rank(actual), rank(target)) if rank else (actual, target)
    if op is Op.LE:
        return a <= t
    return a >= t   # Op.GE


def eval_condition(cond: Condition, other: Profile, dictionary: FieldDictionary, as_of: date) -> Tri:
    """用对方（other）的事实判断一个条件。条件或事实的形状不对时返回 UNKNOWN，不抛异常。"""
    if condition_error(cond.field, cond.op, cond.value, dictionary) is not None:
        return Tri.UNKNOWN
    fd = dictionary.fields[cond.field]
    state = fact_state(other, cond.field, dictionary, as_of)
    if state.kind == "declined":
        return Tri.UNSAT
    if state.kind == "unknown":
        return Tri.UNKNOWN
    # 已知：先确认对方的值本身形状正确（派生字段由代码算出，不需要再查）
    if fd.derived_from is None and fact_value_error(fd, state.value) is not None:
        return Tri.UNKNOWN
    rank = None
    if fd.type is FieldType.ORDERED_ENUM:
        def rank(option: Any) -> int:
            return dictionary.option_rank(cond.field, option)
    return Tri.SAT if _compare(Op(cond.op), state.value, cond.value, rank) else Tri.UNSAT


# ---------------------------------------------------------------- 条件规则和双向过滤

Strength = Literal["hard", "soft", "waived"]


@dataclass(frozen=True)
class PrefResult:
    pref_id: str
    outcome: Tri                                   # 生效后的条件对对方的判断结果；waived 时为 SAT
    strength: Strength                             # 规则生效之后的强度
    condition: Condition                           # 规则生效之后的条件
    weight: int | None                             # 规则生效之后的软偏好权重
    applied_rule_id: str | None
    pending_fields: tuple[str, ...]                # 需要去问对方的字段，已排序去重

    @property
    def release(self) -> Tri:
        """放行值：强度不是 hard 时为 SAT，否则等于 outcome。"""
        return self.outcome if self.strength == "hard" else Tri.SAT


@dataclass(frozen=True)
class DirectionResult:
    passed: bool                                   # 没有任何最终强度为 hard 的偏好是 UNSAT
    results: tuple[PrefResult, ...]                # 所有已确认的偏好，按档案里的顺序
    pending_fields: tuple[str, ...]                # 所有偏好（硬和软）的 pending_fields 合并，已排序去重
    unknown_hard_count: int                        # 最终强度为 hard 且 outcome 为 UNKNOWN 的偏好数


@dataclass(frozen=True)
class PairResult:
    passed: bool
    a_to_b: DirectionResult
    b_to_a: DirectionResult


def _ask_field(field: str, dictionary: FieldDictionary) -> str:
    """要去问对方的字段：派生字段问它的来源字段（例如 age 问 birth_year）。"""
    fd = dictionary.fields.get(field)
    return fd.derived_from if fd is not None and fd.derived_from else field


def _pending(cond: Condition, outcome: Tri, dictionary: FieldDictionary) -> tuple[str, ...]:
    """条件判断为 UNKNOWN 时需要去问的字段。条件本身不合法时问对方也没用，不记。"""
    if outcome is not Tri.UNKNOWN or condition_error(cond.field, cond.op, cond.value, dictionary):
        return ()
    return (_ask_field(cond.field, dictionary),)


def _evaluate_preference(pref, rules, other: Profile, dictionary: FieldDictionary, as_of: date) -> PrefResult:
    def judge(cond: Condition) -> tuple[Tri, tuple[str, ...]]:
        o = eval_condition(cond, other, dictionary, as_of)
        return o, _pending(cond, o, dictionary)

    cond = Condition(field=pref.field, op=pref.op, value=pref.value)
    outcome, pending = judge(cond)
    # 第 1 步：原样
    candidates = [PrefResult(pref.id, outcome, pref.strength, cond, pref.weight, None, pending)]

    # 第 2 步：每条指向它的已确认规则，按规则 id 顺序
    for rule in rules:
        if rule.then.target != pref.id:
            continue
        when = [judge(c) for c in rule.when]
        # 空的 when 是校验错误；运行时按"不生效"处理，不能因为一条坏规则放宽要求
        trigger = min((o for o, _ in when), default=Tri.UNSAT)
        if trigger is Tri.UNSAT:
            continue
        action = rule.then.action
        if action == "waive":
            effect = PrefResult(pref.id, Tri.SAT, "waived", cond, pref.weight, rule.id, ())
        elif action == "replace":
            new_cond = Condition(field=pref.field, op=pref.op, value=rule.then.value)
            new_outcome, new_pending = judge(new_cond)
            effect = PrefResult(pref.id, new_outcome, pref.strength, new_cond, pref.weight, rule.id, new_pending)
        else:  # downgrade：条件和 outcome 不变，降为软偏好
            effect = PrefResult(pref.id, outcome, "soft", cond, rule.then.weight, rule.id, pending)

        if trigger is Tri.SAT:
            candidates.append(effect)
        elif effect.release is not Tri.UNSAT:   # 触发值 UNKNOWN：规则"可能生效"
            fields = {f for _, fs in when for f in fs} | set(effect.pending_fields)
            candidates.append(PrefResult(pref.id, Tri.UNKNOWN, pref.strength, cond, pref.weight, None,
                                         tuple(sorted(fields))))

    # 放行值和判断结果并列时，已生效的规则优先；规则之间按 id。
    best = max(candidates, key=lambda c: (c.release, c.outcome, c.applied_rule_id is not None))
    if best.outcome is Tri.UNKNOWN:
        fields = {f for c in candidates if (c.release, c.outcome) == (best.release, best.outcome)
                  for f in c.pending_fields}
        best = replace(best, pending_fields=tuple(sorted(fields)))
    return best


def evaluate_direction(owner: Profile, other: Profile, dictionary: FieldDictionary, as_of: date) -> DirectionResult:
    """用 other 的事实判断 owner 的每条已确认偏好（应用 owner 的已确认规则之后）。"""
    rules = sorted((r for r in owner.rules if r.confirmed), key=lambda r: r.id)
    results = tuple(
        _evaluate_preference(p, rules, other, dictionary, as_of)
        for p in owner.preferences
        if p.confirmed
    )
    return DirectionResult(
        passed=all(r.release is not Tri.UNSAT for r in results),
        results=results,
        pending_fields=tuple(sorted({f for r in results for f in r.pending_fields})),
        unknown_hard_count=sum(r.strength == "hard" and r.outcome is Tri.UNKNOWN for r in results),
    )


def hard_filter(a: Profile, b: Profile, dictionary: FieldDictionary, as_of: date) -> PairResult:
    """硬条件双向过滤：两个方向都没有"不满足"才通过。"""
    a_to_b = evaluate_direction(a, b, dictionary, as_of)
    b_to_a = evaluate_direction(b, a, dictionary, as_of)
    return PairResult(passed=a_to_b.passed and b_to_a.passed, a_to_b=a_to_b, b_to_a=b_to_a)
