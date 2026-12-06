"""软偏好满足度、结构分、方向分和双向分（PRD 9.2 第 2、4、5 步）。

本模块不调用任何模型。所有数值阈值从 Params 读取。
"""

from __future__ import annotations

import math
from datetime import date

from matchmaker.dictionary import FieldDictionary, FieldType
from matchmaker.evaluate import DirectionResult, PrefResult, Tri, eval_condition, fact_state
from matchmaker.params import Params
from matchmaker.profile import Op, Profile


def _tolerance(fd, bound: float) -> float:
    """字段的容差：绝对容差优先，否则相对容差 × |被违反的边界值|，都没有时为 0。"""
    if fd.tolerance is not None:
        return float(fd.tolerance)
    if fd.tolerance_ratio is not None:
        return fd.tolerance_ratio * abs(bound)
    return 0.0


def _numeric(op: Op, actual: float, target, fd) -> float:
    """数值字段不满足时的部分满足度。调用方已确认条件不满足。"""
    if op is Op.NE:
        return 0.0
    if op is Op.BETWEEN:
        lo, hi = target
        bound = lo if actual < lo else hi
    else:   # <=、>=、==：唯一的边界就是目标值
        bound = target
    excess = abs(actual - bound)
    tol = _tolerance(fd, bound)
    if tol <= 0:
        return 0.0
    return max(0.0, 1.0 - excess / tol)


def satisfaction(result: PrefResult, other: Profile, dictionary: FieldDictionary, as_of: date,
                 params: Params) -> float | None:
    """一条偏好对 other 的满足度（0 到 1），用规则生效之后的条件。强度不是 soft 时返回 None。

    条件或对方的值形状不对时（eval_condition 判为未知），按未知处理。
    """
    if result.strength != "soft":
        return None
    cond = result.condition
    state = fact_state(other, cond.field, dictionary, as_of)
    if state.kind == "declined":
        return params.declined_soft_satisfaction
    tri = eval_condition(cond, other, dictionary, as_of)
    if state.kind == "unknown" or tri is Tri.UNKNOWN:
        return params.unknown_soft_satisfaction
    fd = dictionary.fields[cond.field]
    op = Op(cond.op)
    if fd.type is FieldType.TAGS:   # 只允许 contains_any
        wanted = set(cond.value)
        return len(wanted & set(state.value)) / len(wanted)
    if tri is Tri.SAT:
        return 1.0
    if fd.type is FieldType.NUMBER:
        return _numeric(op, state.value, cond.value, fd)
    if fd.type is FieldType.ORDERED_ENUM and op in (Op.LE, Op.GE):
        gap = abs(dictionary.option_rank(cond.field, state.value) - dictionary.option_rank(cond.field, cond.value))
        return params.ordered_enum_near_satisfaction if gap == 1 else 0.0
    return 0.0


def structural_score(direction: DirectionResult, other: Profile, dictionary: FieldDictionary, as_of: date,
                     params: Params) -> float:
    """结构分 = Σ(权重 × 满足度) ÷ Σ(权重)，只算最终强度为 soft 的偏好；没有软偏好时为 1.0。"""
    total = weighted = 0.0
    for r in direction.results:
        s = satisfaction(r, other, dictionary, as_of, params)
        if s is None:
            continue
        w = float(r.weight or 0)
        total += w
        weighted += w * s
    return weighted / total if total > 0 else 1.0


def unknown_penalty(unknown_hard_count: int, params: Params) -> float:
    return max(params.unknown_hard_penalty_floor, 1.0 - params.unknown_hard_penalty * unknown_hard_count)


def direction_score(structural: float, semantic: float | None, unknown_hard_count: int, params: Params) -> float:
    """方向分：有语义分时为 [α × 结构分 + (1 − α) × 语义分] × 未知惩罚，没有时为 结构分 × 未知惩罚。"""
    base = structural if semantic is None else params.alpha * structural + (1 - params.alpha) * semantic
    return base * unknown_penalty(unknown_hard_count, params)


def mutual_score(a_to_b: float, b_to_a: float) -> float:
    """双向分：两个方向分的几何平均。"""
    return math.sqrt(max(0.0, a_to_b) * max(0.0, b_to_a))
