"""三值条件判断、条件规则和硬条件双向过滤（PRD 7.4、9.2 第 1 步、9.5）。

本模块及其调用链不调用任何 LLM。
"""

from __future__ import annotations

from dataclasses import dataclass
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
