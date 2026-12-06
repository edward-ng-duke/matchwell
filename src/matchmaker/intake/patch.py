"""档案修改指令和 apply_patch（PRD 7.4、8.4）。

模型不能直接改档案：提取模型只输出"修改指令"，由这里的确定性代码逐条校验、应用。
- 偏好、规则、自定义确认项的 quote 必须是某一句用户原话的子串，否则拒绝（防止编造）。
- 指令里没有 verified、status、confirmed 这类字段（extra="forbid"），所以任何指令都改不了它们。
- 一条指令被拒绝不影响其他指令。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, Literal, Sequence, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from matchmaker.dictionary import FieldDictionary, Visibility
from matchmaker.intake.params import IntakeParams
from matchmaker.profile import (
    MIN_AGE,
    Condition,
    CustomCheck,
    ExtraFact,
    Fact,
    Op,
    Preference,
    Profile,
    Rule,
    RuleEffect,
    age_from_birth_year,
    condition_error,
    fact_value_error,
    is_number,
    validate_profile,
)

MAX_TEXT_CHARS = 300
SIGNAL_NAMES = ("affirm", "deny", "flexible", "firm", "no_limit", "choose_a", "choose_b", "unsure", "needs_done")
FORBIDDEN_KEYS = frozenset({"verified", "status"})


class _Op(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SetFact(_Op):
    kind: Literal["set_fact"] = "set_fact"
    field: str
    value: Any
    inferred: bool = False


class DeclineFact(_Op):
    kind: Literal["decline_fact"] = "decline_fact"
    field: str


class RemoveFact(_Op):
    kind: Literal["remove_fact"] = "remove_fact"
    field: str


class SetVisibility(_Op):
    kind: Literal["set_visibility"] = "set_visibility"
    field: str
    visibility: Visibility


class UpsertPreference(_Op):
    kind: Literal["upsert_preference"] = "upsert_preference"
    id: str | None = None
    field: str
    op: Op
    value: Any
    strength: Literal["hard", "soft"]
    weight: int | None = None
    quote: str


class RemovePreference(_Op):
    kind: Literal["remove_preference"] = "remove_preference"
    id: str


class UpsertRule(_Op):
    kind: Literal["upsert_rule"] = "upsert_rule"
    id: str | None = None
    when: list[Condition]
    then: RuleEffect
    quote: str


class RemoveRule(_Op):
    kind: Literal["remove_rule"] = "remove_rule"
    id: str


class AddCustomCheck(_Op):
    kind: Literal["add_custom_check"] = "add_custom_check"
    question: str
    quote: str


class AddExtraFact(_Op):
    kind: Literal["add_extra_fact"] = "add_extra_fact"
    topic: str
    answer: str


class SetText(_Op):
    kind: Literal["set_text"] = "set_text"
    which: Literal["self_description", "ideal_partner"]
    text: str


class Signal(_Op):
    kind: Literal["signal"] = "signal"
    name: Literal["affirm", "deny", "flexible", "firm", "no_limit",
                  "choose_a", "choose_b", "unsure", "needs_done"]


PatchOp = Annotated[
    Union[SetFact, DeclineFact, RemoveFact, SetVisibility, UpsertPreference, RemovePreference, UpsertRule,
          RemoveRule, AddCustomCheck, AddExtraFact, SetText, Signal],
    Field(discriminator="kind"),
]
_OP_ADAPTER: TypeAdapter = TypeAdapter(PatchOp)


@dataclass(frozen=True)
class Rejected:
    op: Any            # PatchOp
    reason: str


@dataclass(frozen=True)
class PatchResult:
    profile: Profile                      # 新档案；没有任何变化时与原档案相等且版本号不变
    applied: tuple[Any, ...]
    rejected: tuple[Rejected, ...]
    signals: tuple[str, ...]              # Signal 不改档案，原样交给 controller
    changed_ids: tuple[str, ...]          # 本次新增或内容发生变化的偏好、规则 id


# ---------------------------------------------------------------- 解析模型输出

def parse_ops(raw: Any) -> tuple[list[Any], list[str]]:
    """把模型输出的 {"ops": [...]} 解析成指令列表；无法解析的条目记入错误列表，其余照常返回。"""
    if not isinstance(raw, dict) or not isinstance(raw.get("ops"), list):
        return [], [f"模型输出必须是含 ops 列表的对象，收到 {str(raw)[:200]!r}"]
    ops: list[Any] = []
    errors: list[str] = []
    for i, entry in enumerate(raw["ops"]):
        if not isinstance(entry, dict):
            errors.append(f"第 {i + 1} 条不是对象：{str(entry)[:100]!r}")
            continue
        forbidden = sorted(FORBIDDEN_KEYS & set(entry))
        if forbidden:
            errors.append(f"第 {i + 1} 条含有不允许的键 {', '.join(forbidden)}")
            continue
        try:
            ops.append(_OP_ADAPTER.validate_python(entry))
        except ValidationError as e:
            errors.append(f"第 {i + 1} 条不合法：{e.errors()[0].get('msg', e)}")
    return ops, errors


# ---------------------------------------------------------------- 比较与编号

def _norm(v: Any, ordered: bool = False) -> Any:
    if isinstance(v, bool):
        return ("bool", v)
    if is_number(v):
        return ("num", float(v))
    if isinstance(v, str):
        return ("str", v)
    if isinstance(v, (list, tuple)):
        items = tuple(_norm(x) for x in v)
        return ("seq", items) if ordered else ("set", frozenset(items))
    return ("other", repr(v))


def _cond_key(field: str, op: Op | str, value: Any) -> tuple:
    op = Op(op)
    return (field, op.value, _norm(value, ordered=op is Op.BETWEEN))


def _pref_key(p: Preference | UpsertPreference) -> tuple:
    return (*_cond_key(p.field, p.op, p.value), p.strength)


def _rule_key(r: Rule | UpsertRule) -> tuple:
    t = r.then
    return (frozenset(_cond_key(c.field, c.op, c.value) for c in r.when), t.target, t.action, _norm(t.value),
            t.weight if t.action == "downgrade" else None)


def _next_id(prefix: str, existing: Sequence[str]) -> str:
    numbers = [int(m.group(1)) for i in existing if (m := re.fullmatch(rf"{prefix}(\d+)", i))]
    return f"{prefix}{max(numbers, default=0) + 1}"


def _quote_error(quote: str, said: Sequence[str]) -> str | None:
    q = quote.strip()
    if not q:
        return "quote 为空"
    if not any(q in m for m in said):
        return f"quote「{q}」不是用户说过的原话"
    return None


def is_underage_birth_year(value: Any, as_of: date) -> bool:
    return is_number(value) and value <= as_of.year and age_from_birth_year(value, as_of) < MIN_AGE


def _errors(profile: Profile, dictionary: FieldDictionary, as_of: date) -> set[str]:
    """validate_profile，但不把未满 18 岁算作错误（那由 controller 处理）。"""
    by = profile.facts.get("birth_year")
    if by is not None and by.status == "known" and is_underage_birth_year(by.value, as_of):
        profile = profile.model_copy(deep=True)
        del profile.facts["birth_year"]
    return set(validate_profile(profile, dictionary, as_of))


# ---------------------------------------------------------------- 逐条应用

def _apply_fact_op(p: Profile, op: Any, dictionary: FieldDictionary, as_of: date) -> str | None:
    fd = dictionary.fields.get(op.field)
    if isinstance(op, (RemoveFact, SetVisibility)):
        fact = p.facts.get(op.field)
        if fact is None:
            return f"档案里没有事实 {op.field}"
        if isinstance(op, RemoveFact):
            del p.facts[op.field]
        else:
            fact.visibility = op.visibility
        return None
    if fd is None:
        return f"字段 {op.field} 不在字段字典里"
    if fd.derived_from is not None:
        return f"字段 {op.field} 由 {fd.derived_from} 派生，不能直接写入"
    existing = p.facts.get(op.field)
    visibility = existing.visibility if existing is not None else fd.default_visibility
    if isinstance(op, DeclineFact):
        if existing is None or existing.status != "declined":
            p.facts[op.field] = Fact(status="declined", value=None, visibility=visibility)
        return None
    err = fact_value_error(fd, op.value)
    if err and not (op.field == "birth_year" and is_underage_birth_year(op.value, as_of)
                    and (fd.min is None or op.value >= fd.min)):
        return err
    if existing is not None and existing.status == "known" and _norm(existing.value) == _norm(op.value):
        if not op.inferred:
            existing.confirmed = True        # 同一个值重说一遍：只会从未确认变为已确认，不会反过来
        return None
    p.facts[op.field] = Fact(value=op.value, confirmed=not op.inferred, visibility=visibility)
    return None


def _apply_preference(p: Profile, op: UpsertPreference, said: Sequence[str], dictionary: FieldDictionary,
                      params: IntakeParams) -> str | None:
    err = _quote_error(op.quote, said)
    if err:
        return err
    err = condition_error(op.field, op.op, op.value, dictionary)
    if err:
        return f"偏好的条件不合法：{err}"
    weight = op.weight
    if op.strength == "soft" and weight is None:
        weight = params.default_soft_weight
    if weight is not None and not 1 <= weight <= 5:
        return f"偏好的 weight 必须在 1 到 5 之间，收到 {weight}"
    key = _pref_key(op)
    if op.id is not None:
        index = next((i for i, x in enumerate(p.preferences) if x.id == op.id), None)
        if index is None:
            return f"偏好 {op.id} 不存在"
        if _pref_key(p.preferences[index]) == key:
            return None                       # 内容没变：不改回未确认
        p.preferences[index] = Preference(id=op.id, field=op.field, op=op.op, value=op.value, strength=op.strength,
                                          weight=weight, quote=op.quote.strip(), confirmed=False)
        return None
    if any(_pref_key(x) == key for x in p.preferences):
        return None                           # 与已有的某条完全相同：不重复新增
    p.preferences.append(Preference(id=_next_id("p", [x.id for x in p.preferences]), field=op.field, op=op.op,
                                    value=op.value, strength=op.strength, weight=weight, quote=op.quote.strip(),
                                    confirmed=False))
    return None


def _apply_rule(p: Profile, op: UpsertRule, said: Sequence[str], dictionary: FieldDictionary) -> str | None:
    err = _quote_error(op.quote, said)
    if err:
        return err
    if not op.when:
        return "规则的 when 不能为空"
    for c in op.when:
        err = condition_error(c.field, c.op, c.value, dictionary)
        if err:
            return f"规则的条件不合法：{err}"
    target = next((x for x in p.preferences if x.id == op.then.target), None)
    if target is None:
        return f"规则指向的偏好 {op.then.target} 不存在"
    if op.then.action == "replace":
        if op.then.value is None:
            return "replace 规则必须给出新的值"
        err = condition_error(target.field, target.op, op.then.value, dictionary)
        if err:
            return f"规则的新值不合法：{err}"
    if op.then.action == "downgrade" and not 1 <= op.then.weight <= 5:
        return f"downgrade 规则的 weight 必须在 1 到 5 之间，收到 {op.then.weight}"
    key = _rule_key(op)
    new = dict(when=op.when, then=op.then, quote=op.quote.strip(), confirmed=False)
    if op.id is not None:
        index = next((i for i, x in enumerate(p.rules) if x.id == op.id), None)
        if index is None:
            return f"规则 {op.id} 不存在"
        if _rule_key(p.rules[index]) != key:
            p.rules[index] = Rule(id=op.id, **new)
        return None
    if not any(_rule_key(x) == key for x in p.rules):
        p.rules.append(Rule(id=_next_id("r", [x.id for x in p.rules]), **new))
    return None


def _apply_one(p: Profile, op: Any, said: Sequence[str], dictionary: FieldDictionary, as_of: date,
               params: IntakeParams) -> str | None:
    """在 p 上原地应用一条指令；接受返回 None，拒绝返回原因。"""
    if isinstance(op, (SetFact, DeclineFact, RemoveFact, SetVisibility)):
        return _apply_fact_op(p, op, dictionary, as_of)
    if isinstance(op, UpsertPreference):
        return _apply_preference(p, op, said, dictionary, params)
    if isinstance(op, RemovePreference):
        if not any(x.id == op.id for x in p.preferences):
            return f"偏好 {op.id} 不存在"
        p.preferences = [x for x in p.preferences if x.id != op.id]
        p.rules = [r for r in p.rules if r.then.target != op.id]
        return None
    if isinstance(op, UpsertRule):
        return _apply_rule(p, op, said, dictionary)
    if isinstance(op, RemoveRule):
        if not any(r.id == op.id for r in p.rules):
            return f"规则 {op.id} 不存在"
        p.rules = [r for r in p.rules if r.id != op.id]
        return None
    if isinstance(op, AddCustomCheck):
        err = _quote_error(op.quote, said)
        if err:
            return err
        question = op.question.strip()
        if not question:
            return "自定义确认项的问题不能为空"
        if not any(c.question == question for c in p.custom_checks):
            p.custom_checks.append(CustomCheck(id=_next_id("c", [c.id for c in p.custom_checks]),
                                               question=question, quote=op.quote.strip()))
        return None
    if isinstance(op, AddExtraFact):
        topic, answer = op.topic.strip(), op.answer.strip()
        if not topic or not answer:
            return "补充事实的话题和回答都不能为空"
        for e in p.extra_facts:
            if e.topic == topic:
                e.answer = answer
                return None
        p.extra_facts.append(ExtraFact(topic=topic, answer=answer))
        return None
    if isinstance(op, SetText):
        text = op.text.strip()
        if not text:
            return "文字描述不能为空"
        if len(text) > MAX_TEXT_CHARS:
            return f"文字描述不能超过 {MAX_TEXT_CHARS} 字，收到 {len(text)} 字"
        setattr(p.texts, op.which, text)
        return None
    return f"未知的指令 {type(op).__name__}"


def _content(profile: Profile) -> dict:
    return profile.model_dump(mode="json", exclude={"profile_version"})


def apply_patch(profile: Profile, ops: Sequence[Any], user_messages: Sequence[str], dictionary: FieldDictionary,
                as_of: date, params: IntakeParams) -> PatchResult:
    """按顺序逐条校验并应用指令，返回新档案（原档案不被修改）。规则见计划 Task 1 的表格。"""
    said = [m.strip() for m in user_messages if isinstance(m, str) and m.strip()]
    work = profile.model_copy(deep=True)
    known_errors = _errors(work, dictionary, as_of)
    applied: list[Any] = []
    rejected: list[Rejected] = []
    signals: list[str] = []
    for op in ops:
        if isinstance(op, Signal):
            signals.append(op.name)
            applied.append(op)
            continue
        candidate = work.model_copy(deep=True)
        try:
            reason = _apply_one(candidate, op, said, dictionary, as_of, params)
        except Exception as e:   # noqa: BLE001 — 任何意外都只拒绝这一条
            reason = f"应用失败：{type(e).__name__}: {e}"
        if reason is None:
            # 整体校验：这条指令带来的新错误（例如组合不合法）只拒绝它自己
            new_errors = sorted(_errors(candidate, dictionary, as_of) - known_errors)
            if new_errors:
                reason = "；".join(new_errors)
        if reason is not None:
            rejected.append(Rejected(op=op, reason=reason))
            continue
        work = candidate
        applied.append(op)

    old_prefs = {x.id: x for x in profile.preferences}
    old_rules = {x.id: x for x in profile.rules}
    changed = [x.id for x in work.preferences if x.id not in old_prefs or old_prefs[x.id] != x]
    changed += [x.id for x in work.rules if x.id not in old_rules or old_rules[x.id] != x]
    if _content(work) != _content(profile):
        work.profile_version = profile.profile_version + 1
    else:
        work = profile.model_copy(deep=True)
    return PatchResult(profile=work, applied=tuple(applied), rejected=tuple(rejected), signals=tuple(signals),
                       changed_ids=tuple(changed))
