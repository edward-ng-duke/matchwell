"""档案数据模型、校验和入池门槛（PRD 7.1、7.4、8.3）。"""

from __future__ import annotations

import math
from datetime import date
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from matchmaker.dictionary import FieldDef, FieldDictionary, FieldType, Visibility


class _Model(BaseModel):
    # 档案的每一部分都拒绝多余的键，防止拼错的键被悄悄丢掉
    model_config = ConfigDict(extra="forbid")


class Op(str, Enum):
    EQ = "=="
    NE = "!="
    LE = "<="
    GE = ">="
    BETWEEN = "between"
    IN = "in"
    NOT_IN = "not_in"
    CONTAINS_ANY = "contains_any"


class Fact(_Model):
    value: Any | None = None
    status: Literal["known", "declined"] = "known"
    visibility: Visibility = Visibility.SAYABLE
    confirmed: bool = True
    verified: bool = False


class Condition(_Model):
    field: str
    op: Op
    value: Any


class Preference(Condition):
    id: str
    strength: Literal["hard", "soft"]
    weight: int | None = None   # soft 必填，1 到 5
    quote: str = ""
    confirmed: bool = False


class RuleEffect(_Model):
    target: str
    action: Literal["waive", "replace", "downgrade"]
    value: Any | None = None
    weight: int = 3


class Rule(_Model):
    id: str
    when: list[Condition]
    then: RuleEffect
    quote: str = ""
    confirmed: bool = False


class CustomCheck(_Model):
    id: str
    question: str
    quote: str = ""
    confirmed: bool = True      # 个人 agent 新增的写成 False，用户确认后才算数（和事实一样，旧数据视为已确认）


class ExtraFact(_Model):
    topic: str
    answer: str
    visibility: Visibility = Visibility.SAYABLE
    quote: str = ""
    confirmed: bool = True      # 个人 agent 新增或改动的写成 False，确认前只用于匹配


class Texts(_Model):
    self_description: str = ""
    ideal_partner: str = ""


class Profile(_Model):
    user_id: str
    profile_version: int = 1
    status: Literal["onboarding", "in_pool", "paused", "deleted"] = "onboarding"
    facts: dict[str, Fact] = Field(default_factory=dict)
    extra_facts: list[ExtraFact] = Field(default_factory=list)
    preferences: list[Preference] = Field(default_factory=list)
    rules: list[Rule] = Field(default_factory=list)
    custom_checks: list[CustomCheck] = Field(default_factory=list)
    texts: Texts = Field(default_factory=Texts)


# ---------------------------------------------------------------- 类型与运算符

ALLOWED_OPS: dict[FieldType, frozenset[Op]] = {
    FieldType.NUMBER: frozenset({Op.EQ, Op.NE, Op.LE, Op.GE, Op.BETWEEN}),
    FieldType.ORDERED_ENUM: frozenset({Op.EQ, Op.NE, Op.LE, Op.GE, Op.IN, Op.NOT_IN}),
    FieldType.ENUM: frozenset({Op.EQ, Op.NE, Op.IN, Op.NOT_IN}),
    FieldType.DISTRICT: frozenset({Op.EQ, Op.NE, Op.IN, Op.NOT_IN}),
    FieldType.BOOL: frozenset({Op.EQ, Op.NE}),
    FieldType.TAGS: frozenset({Op.CONTAINS_ANY}),
    FieldType.TEXT: frozenset(),
}

MIN_AGE = 18


def is_number(v: Any) -> bool:
    """可按有限浮点数计算的 int 或 float，布尔值不算。"""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def age_from_birth_year(birth_year: int | float, as_of: date) -> int | float:
    return as_of.year - birth_year


def _option_error(fd: FieldDef, v: Any) -> str | None:
    if not isinstance(v, str) or v not in (fd.options or []):
        return f"{v!r} 不是字段 {fd.key} 的选项"
    return None


def _option_list_error(fd: FieldDef, v: Any) -> str | None:
    if not isinstance(v, list) or not v:
        return f"字段 {fd.key} 的值必须是非空的选项列表，收到 {v!r}"
    for item in v:
        err = _option_error(fd, item)
        if err:
            return err
    return None


def condition_error(field: str, op: Op | str, value: Any, dictionary: FieldDictionary) -> str | None:
    """检查一个条件（字段、运算符、值）是否合法；合法返回 None，否则返回一句中文说明。"""
    fd = dictionary.fields.get(field)
    if fd is None:
        return f"字段 {field} 不在字段字典里"
    if fd.type is FieldType.TEXT:
        return f"字段 {field} 是文本类型，不能用于偏好或规则"
    try:
        op = Op(op)
    except ValueError:
        return f"未知的运算符 {op!r}"
    if op not in ALLOWED_OPS[fd.type]:
        return f"字段 {field}（{fd.type.value}）不能使用运算符 {op.value}"
    if fd.type is FieldType.NUMBER:
        if op is Op.BETWEEN:
            if not (isinstance(value, list) and len(value) == 2 and all(is_number(x) for x in value)):
                return f"字段 {field} 的 between 值必须是 [低, 高] 两个数字，收到 {value!r}"
            if value[0] > value[1]:
                return f"字段 {field} 的 between 下界 {value[0]} 大于上界 {value[1]}"
            return None
        if not is_number(value):
            return f"字段 {field} 的值必须是数字，收到 {value!r}"
        return None
    if fd.type is FieldType.BOOL:
        if not isinstance(value, bool):
            return f"字段 {field} 的值必须是布尔值，收到 {value!r}"
        return None
    if fd.type is FieldType.TAGS or op in (Op.IN, Op.NOT_IN):
        return _option_list_error(fd, value)
    return _option_error(fd, value)


def fact_value_error(fd: FieldDef, value: Any) -> str | None:
    """检查已知事实的值是否符合字段类型和范围。"""
    if value is None:
        return f"事实 {fd.key} 状态为已知但没有值"
    if fd.type is FieldType.NUMBER:
        if not is_number(value):
            return f"事实 {fd.key} 的值必须是数字，收到 {value!r}"
        if fd.min is not None and value < fd.min or fd.max is not None and value > fd.max:
            return f"事实 {fd.key} 的值 {value} 超出范围 {fd.min} 到 {fd.max}"
        return None
    if fd.type is FieldType.BOOL:
        return None if isinstance(value, bool) else f"事实 {fd.key} 的值必须是布尔值，收到 {value!r}"
    if fd.type is FieldType.TEXT:
        return None if isinstance(value, str) and value.strip() else f"事实 {fd.key} 的值必须是非空文本"
    if fd.type is FieldType.TAGS:
        if not isinstance(value, list):
            return f"事实 {fd.key} 的值必须是选项列表，收到 {value!r}"
        for item in value:
            err = _option_error(fd, item)
            if err:
                return f"事实 {fd.key}：{err}"
        return None
    err = _option_error(fd, value)
    return f"事实 {fd.key}：{err}" if err else None


def _duplicates(ids: list[str]) -> list[str]:
    seen: set[str] = set()
    dups: list[str] = []
    for i in ids:
        if i in seen and i not in dups:
            dups.append(i)
        seen.add(i)
    return dups


def _check_serializable_values(value: Any) -> None:
    if isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_serializable_values(key)
            _check_serializable_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_serializable_values(item)
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and not is_number(value):
        raise ValueError("档案含超出浮点范围或非有限的数值")


def validate_profile(profile: Profile, dictionary: FieldDictionary, as_of: date) -> list[str]:
    """返回档案里所有不合法之处（中文说明）；合法时返回空列表。"""
    try:
        _check_serializable_values(profile.model_dump())
    except UnicodeEncodeError:
        return ["档案含无效 Unicode（孤立代理字符）"]
    except ValueError as err:
        return [str(err)]
    errors: list[str] = []

    # 事实
    for key, fact in profile.facts.items():
        fd = dictionary.fields.get(key)
        if fd is None:
            errors.append(f"事实 {key} 不在字段字典里")
            continue
        if fd.derived_from is not None:
            errors.append(f"事实 {key} 是由 {fd.derived_from} 派生的字段，不能直接保存")
            continue
        if fact.status == "declined":
            if fact.value is not None:
                errors.append(f"事实 {key} 是拒绝回答状态，不应有值")
            continue
        err = fact_value_error(fd, fact.value)
        if err:
            errors.append(err)
    by = profile.facts.get("birth_year")
    if by is not None and by.status == "known" and is_number(by.value):
        if age_from_birth_year(by.value, as_of) < MIN_AGE:
            errors.append(f"用户未满 {MIN_AGE} 岁（出生年份 {by.value}）")

    # 偏好
    for dup in _duplicates([p.id for p in profile.preferences]):
        errors.append(f"偏好 id {dup} 重复")
    prefs_by_id = {p.id: p for p in profile.preferences}
    for p in profile.preferences:
        err = condition_error(p.field, p.op, p.value, dictionary)
        if err:
            errors.append(f"偏好 {p.id}：{err}")
        elif p.strength == "soft" and (p.weight is None or not 1 <= p.weight <= 5):
            errors.append(f"偏好 {p.id}：软偏好必须给出 1 到 5 的 weight，收到 {p.weight!r}")
        elif p.strength == "hard" and p.weight is not None and not 1 <= p.weight <= 5:
            errors.append(f"偏好 {p.id}：weight 必须在 1 到 5 之间，收到 {p.weight!r}")

    # 规则
    for dup in _duplicates([r.id for r in profile.rules]):
        errors.append(f"规则 id {dup} 重复")
    for r in profile.rules:
        if not r.when:
            errors.append(f"规则 {r.id}：when 不能为空")
        for c in r.when:
            err = condition_error(c.field, c.op, c.value, dictionary)
            if err:
                errors.append(f"规则 {r.id} 的条件：{err}")
        target = prefs_by_id.get(r.then.target)
        if target is None:
            errors.append(f"规则 {r.id}：目标偏好 {r.then.target} 不存在")
            continue
        if r.then.action == "replace":
            if r.then.value is None:
                errors.append(f"规则 {r.id}：replace 必须给出新的值")
            else:
                err = condition_error(target.field, target.op, r.then.value, dictionary)
                if err:
                    errors.append(f"规则 {r.id} 的新值：{err}")
        elif r.then.action == "downgrade" and not 1 <= r.then.weight <= 5:
            errors.append(f"规则 {r.id}：downgrade 的 weight 必须在 1 到 5 之间，收到 {r.then.weight}")

    for dup in _duplicates([c.id for c in profile.custom_checks]):
        errors.append(f"自定义确认项 id {dup} 重复")
    return errors


def pool_entry_gaps(profile: Profile, dictionary: FieldDictionary, photo_count: int) -> list[str]:
    """入池门槛（PRD 8.3）还差什么：字段键、偏好或规则的 id、self_description、ideal_partner、photos。"""
    gaps: list[str] = []
    for key, fd in dictionary.fields.items():
        if not fd.required_for_pool:
            continue
        fact = profile.facts.get(key)
        if fact is None or fact.status != "known" or fact.value is None or not fact.confirmed:
            gaps.append(key)
    gaps.extend(p.id for p in profile.preferences if not p.confirmed)
    gaps.extend(r.id for r in profile.rules if not r.confirmed)
    gaps.extend(c.id for c in profile.custom_checks if not c.confirmed)
    if not profile.texts.self_description.strip():
        gaps.append("self_description")
    if not profile.texts.ideal_partner.strip():
        gaps.append("ideal_partner")
    if photo_count < 1:
        gaps.append("photos")
    return gaps
