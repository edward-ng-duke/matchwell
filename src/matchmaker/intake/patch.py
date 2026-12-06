"""档案修改指令和 apply_patch（PRD 7.4、8.4）。

模型不能直接改档案：提取模型只输出"修改指令"，由这里的确定性代码逐条校验、应用。
- 事实、偏好、规则、自定义确认项的 quote 必须是某一句用户原话的子串。
- 指令里没有 verified、status、confirmed 这类字段（extra="forbid"），所以任何指令都改不了它们。
- 一条指令被拒绝不影响其他指令。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, Literal, Sequence, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from matchmaker.dictionary import FieldDictionary, FieldType, Visibility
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
MAX_TEXT_FACT_CHARS = 50      # 昵称、职业这类文本事实
SIGNAL_NAMES = ("affirm", "deny", "flexible", "firm", "no_limit", "choose_a", "choose_b", "unsure", "needs_done")
FORBIDDEN_KEYS = frozenset({"verified", "status"})


class _Op(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SetFact(_Op):
    kind: Literal["set_fact"] = "set_fact"
    field: str
    value: Any
    quote: str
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
    quote: str | None = None


class SetBirthDate(_Op):
    kind: Literal["set_birth_date"] = "set_birth_date"
    month: int = Field(ge=1, le=12)
    day: int = Field(ge=1, le=31)
    quote: str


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


class RemoveCustomCheck(_Op):
    kind: Literal["remove_custom_check"] = "remove_custom_check"
    id: str


class AddExtraFact(_Op):
    kind: Literal["add_extra_fact"] = "add_extra_fact"
    topic: str
    answer: str
    quote: str                              # 用户原话（至少两个字，逐字核对），防止编造
    visibility: Visibility | None = None    # 用户自己说了才给；不给时新增的先"只用于匹配"（确认后由 controller 改成可以说）


class RemoveExtraFact(_Op):
    kind: Literal["remove_extra_fact"] = "remove_extra_fact"
    topic: str


class SetText(_Op):
    kind: Literal["set_text"] = "set_text"
    which: Literal["self_description", "ideal_partner"]
    text: str


class Signal(_Op):
    kind: Literal["signal"] = "signal"
    name: Literal["affirm", "deny", "flexible", "firm", "no_limit",
                  "choose_a", "choose_b", "unsure", "needs_done"]


class NoteVague(_Op):
    """说不清的需求（"不要太矮""人靠谱一点"）：不改档案，记进待澄清列表，agent 之后问一次（负责人决定 三-3）。"""
    kind: Literal["note_vague"] = "note_vague"
    quote: str                     # 用户原话（至少两个字，逐字核对）
    field: str | None = None       # 猜到对应的字段时给出


PatchOp = Annotated[
    Union[SetFact, DeclineFact, RemoveFact, SetVisibility, SetBirthDate, UpsertPreference, RemovePreference, UpsertRule,
          RemoveRule, AddCustomCheck, RemoveCustomCheck, AddExtraFact, RemoveExtraFact, SetText, Signal, NoteVague],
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
    vague: tuple[tuple[str, str | None], ...] = ()   # note_vague：(用户原文里的那一段, 猜到的字段)
    visibility_updates: tuple[tuple[str, Visibility], ...] = ()
    visibility_requests: tuple[tuple[str, bool], ...] = ()   # 最后一项指令是否请求公开
    birth_year_conflict: bool = False
    birth_date: SetBirthDate | None = None


# ---------------------------------------------------------------- 解析模型输出

def parse_ops(raw: Any, *, keep_rejected: bool = False) -> tuple[list[Any], list[str]]:
    """保留失败指令时，Rejected 放回原位置，以便给本批新增项分配编号。"""
    if not isinstance(raw, dict) or not isinstance(raw.get("ops"), list):
        return [], [f"模型输出必须是含 ops 列表的对象，收到 {str(raw)[:200]!r}"]
    ops: list[Any] = []
    errors: list[str] = []
    for i, entry in enumerate(raw["ops"]):
        if not isinstance(entry, dict):
            reason = f"不是对象：{str(entry)[:100]!r}"
        elif forbidden := sorted(FORBIDDEN_KEYS & set(entry)):
            reason = f"含有不允许的键 {', '.join(forbidden)}"
        else:
            try:
                ops.append(_OP_ADAPTER.validate_python(entry))
                continue
            except ValidationError as e:
                reason = f"不合法：{e.errors()[0].get('msg', e)}"
        reason = f"第 {i + 1} 条{reason}"
        errors.append(reason)
        if keep_rejected:
            ops.append(Rejected(op=entry, reason=reason))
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


MIN_QUOTE_CHARS = 2


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """NFKC（全角半角统一）并去掉所有空白；同时记下规范化后每个字符来自原文的哪个位置。"""
    out: list[str] = []
    where: list[int] = []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", ch):
            if not c.isspace():
                out.append(c)
                where.append(i)
    return "".join(out), where


def normalized_text(text: str) -> str:
    return _normalize_with_map(text)[0]


def _find_quote(quote: str, said: Sequence[str]) -> tuple[str | None, str | None]:
    """在用户说过的话里找 quote（双方都规范化后比较）。找到返回 (用户原文里的那一段, None)，否则 (None, 原因)。"""
    q = normalized_text(quote)
    if len(q) < MIN_QUOTE_CHARS:
        return None, f"quote「{quote.strip()}」太短，至少要 {MIN_QUOTE_CHARS} 个字"
    for message in said:
        norm, where = _normalize_with_map(message)
        k = norm.find(q)
        if k >= 0:
            return message[where[k]:where[k + len(q) - 1] + 1], None
    return None, f"quote「{quote.strip()}」不是用户说过的原话"


def is_underage_birth_year(value: Any, as_of: date) -> bool:
    return is_number(value) and value <= as_of.year and age_from_birth_year(value, as_of) < MIN_AGE


def profile_errors(profile: Profile, dictionary: FieldDictionary, as_of: date) -> set[str]:
    """validate_profile，但不把未满 18 岁算作错误（那由 controller 处理）。"""
    by = profile.facts.get("birth_year")
    if by is not None and by.status == "known" and is_underage_birth_year(by.value, as_of):
        profile = profile.model_copy(deep=True)
        del profile.facts["birth_year"]
    return set(validate_profile(profile, dictionary, as_of))


def intake_condition_error(field: str, op: Op, value: Any, dictionary: FieldDictionary) -> str | None:
    err = condition_error(field, op, value, dictionary)
    if err or dictionary.get(field).type is not FieldType.NUMBER:
        return err
    fd = dictionary.get(field)
    return next((error for v in (value if op is Op.BETWEEN else [value])
                 if (error := fact_value_error(fd, v)) is not None), None)


# ---------------------------------------------------------------- 逐条应用

def _apply_fact_op(p: Profile, op: Any, said: Sequence[str], dictionary: FieldDictionary, as_of: date) -> str | None:
    fd = dictionary.fields.get(op.field)
    if isinstance(op, RemoveFact):
        if op.field not in p.facts:
            return f"档案里没有事实 {op.field}"
        del p.facts[op.field]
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
    _, err = _find_quote(op.quote, said)
    if err:
        return err
    if op.field == "birth_year" and (not is_number(op.value) or int(op.value) != op.value):
        return "出生年份必须是整数"
    err = fact_value_error(fd, op.value)
    if err is None and fd.type is FieldType.TEXT and len(op.value.strip()) > MAX_TEXT_FACT_CHARS:
        return f"{fd.label}不能超过 {MAX_TEXT_FACT_CHARS} 字，收到 {len(op.value.strip())} 字"
    # 未满 18 岁的出生年份（即使字典给了上限、超出了它）也照存，交给 controller 封禁；只限用户亲口说的
    if err and not (op.field == "birth_year" and not op.inferred and is_underage_birth_year(op.value, as_of)
                    and (fd.min is None or op.value >= fd.min)):
        return err
    if op.field == "birth_year" and op.inferred and is_underage_birth_year(op.value, as_of):
        return f"推断出的{fd.label} {op.value} 未满 {MIN_AGE} 岁，不保存（只有用户亲口说的才会据此封禁）"
    if (op.inferred and existing is not None and existing.status == "known" and existing.confirmed
            and _norm(existing.value) != _norm(op.value)):
        return f"推断出的值不能覆盖用户已确认的{fd.label}"
    if op.inferred and existing is not None and existing.status == "declined":
        return f"用户拒绝回答了{fd.label}，推断出的值不能覆盖它（拒绝回答的项不再追问）"
    if existing is not None and existing.status == "known" and _norm(existing.value) == _norm(op.value):
        if not op.inferred:
            existing.confirmed = True        # 同一个值重说一遍：只会从未确认变为已确认，不会反过来
        return None
    p.facts[op.field] = Fact(value=op.value, confirmed=not op.inferred, visibility=visibility)
    return None


def _apply_preference(p: Profile, op: UpsertPreference, said: Sequence[str], dictionary: FieldDictionary,
                      params: IntakeParams, new_id: str | None, aliases: dict[str, str | None]) -> str | None:
    quote, err = _find_quote(op.quote, said)
    if err:
        return err
    err = intake_condition_error(op.field, op.op, op.value, dictionary)
    if err:
        return f"偏好的条件不合法：{err}"
    weight = op.weight
    if weight is not None and not 1 <= weight <= 5:
        return f"偏好的 weight 必须在 1 到 5 之间，收到 {weight}"
    key = _pref_key(op)
    index = None
    if op.id is not None:
        index = next((i for i, x in enumerate(p.preferences) if x.id == op.id), None)
        if index is None:
            return f"偏好 {op.id} 不存在"
    if op.strength == "soft" and weight is None:
        # 带 id 修改时权重为空：保留原来的权重（例如取舍题校准过的），不退回默认值
        old_weight = p.preferences[index].weight if index is not None else None
        weight = old_weight if old_weight is not None else params.default_soft_weight
    if index is not None:
        old = p.preferences[index]
        if _pref_key(old) == key:
            if op.strength == "soft" and weight != old.weight:
                old.weight = weight           # 只改权重：照改，不需要重新确认
            return None                       # 内容没变：不改回未确认
        if (old.field, Op(old.op)) != (op.field, Op(op.op)):
            # 换了字段或运算符：按先删后加处理，指向原条目的规则（条件、放宽的值都是针对原条目的）一并删除
            p.rules = [r for r in p.rules if r.then.target != op.id]
        p.preferences[index] = Preference(id=op.id, field=op.field, op=op.op, value=op.value, strength=op.strength,
                                          weight=weight, quote=quote, confirmed=False)
        return None
    assert new_id is not None
    same = next((x for x in p.preferences if _pref_key(x) == key), None)
    if same is not None:
        aliases[new_id] = same.id             # 同批规则仍可按预留编号引用这条偏好
        return None                           # 与已有的某条完全相同：不重复新增
    p.preferences.append(Preference(id=new_id, field=op.field, op=op.op,
                                    value=op.value, strength=op.strength, weight=weight, quote=quote,
                                    confirmed=False))
    return None


def _apply_rule(p: Profile, op: UpsertRule, said: Sequence[str], dictionary: FieldDictionary,
                new_id: str | None, aliases: dict[str, str | None]) -> str | None:
    quote, err = _find_quote(op.quote, said)
    if err:
        return err
    if not op.when:
        return "规则的 when 不能为空"
    for c in op.when:
        err = intake_condition_error(c.field, c.op, c.value, dictionary)
        if err:
            return f"规则的条件不合法：{err}"
    target = next((x for x in p.preferences if x.id == op.then.target), None)
    if target is None:
        return f"规则指向的偏好 {op.then.target} 不存在"
    if op.then.action == "replace":
        if op.then.value is None:
            return "replace 规则必须给出新的值"
        err = intake_condition_error(target.field, target.op, op.then.value, dictionary)
        if err:
            return f"规则的新值不合法：{err}"
    if op.then.action == "downgrade" and not 1 <= op.then.weight <= 5:
        return f"downgrade 规则的 weight 必须在 1 到 5 之间，收到 {op.then.weight}"
    key = _rule_key(op)
    new = dict(when=op.when, then=op.then, quote=quote, confirmed=False)
    if op.id is not None:
        index = next((i for i, x in enumerate(p.rules) if x.id == op.id), None)
        if index is None:
            return f"规则 {op.id} 不存在"
        if _rule_key(p.rules[index]) != key:
            p.rules[index] = Rule(id=op.id, **new)
        return None
    assert new_id is not None
    same = next((x for x in p.rules if _rule_key(x) == key), None)
    if same is not None:
        aliases[new_id] = same.id
    else:
        p.rules.append(Rule(id=new_id, **new))
    return None


def _apply_one(p: Profile, op: Any, said: Sequence[str], dictionary: FieldDictionary, as_of: date,
               params: IntakeParams, new_id: str | None, aliases: dict[str, str | None]) -> str | None:
    """在 p 上原地应用一条指令；接受返回 None，拒绝返回原因。"""
    if isinstance(op, (SetFact, DeclineFact, RemoveFact)):
        return _apply_fact_op(p, op, said, dictionary, as_of)
    if isinstance(op, UpsertPreference):
        return _apply_preference(p, op, said, dictionary, params, new_id, aliases)
    if isinstance(op, RemovePreference):
        if not any(x.id == op.id for x in p.preferences):
            return f"偏好 {op.id} 不存在"
        p.preferences = [x for x in p.preferences if x.id != op.id]
        p.rules = [r for r in p.rules if r.then.target != op.id]
        return None
    if isinstance(op, UpsertRule):
        return _apply_rule(p, op, said, dictionary, new_id, aliases)
    if isinstance(op, RemoveRule):
        if not any(r.id == op.id for r in p.rules):
            return f"规则 {op.id} 不存在"
        p.rules = [r for r in p.rules if r.id != op.id]
        return None
    if isinstance(op, AddCustomCheck):
        quote, err = _find_quote(op.quote, said)
        if err:
            return err
        question = op.question.strip()
        if not question:
            return "自定义确认项的问题不能为空"
        assert new_id is not None
        same = next((c for c in p.custom_checks if c.question == question), None)
        if same is not None:
            aliases[new_id] = same.id
        else:
            p.custom_checks.append(CustomCheck(id=new_id, question=question, quote=quote, confirmed=False))
        return None
    if isinstance(op, RemoveCustomCheck):
        if not any(c.id == op.id for c in p.custom_checks):
            return f"自定义确认项 {op.id} 不存在"
        p.custom_checks = [c for c in p.custom_checks if c.id != op.id]
        return None
    if isinstance(op, AddExtraFact):
        topic, answer = op.topic.strip(), op.answer.strip()
        if not topic or not answer:
            return "补充事实的话题和回答都不能为空"
        quote, err = _find_quote(op.quote, said)
        if err:
            return err
        for e in p.extra_facts:
            if e.topic == topic:
                if e.answer != answer:
                    e.answer, e.quote, e.confirmed = answer, quote, False
                return None
        p.extra_facts.append(ExtraFact(topic=topic, answer=answer, quote=quote, confirmed=False,
                                       visibility=Visibility.MATCH_ONLY))
        return None
    if isinstance(op, RemoveExtraFact):
        topic = op.topic.strip()
        if not any(e.topic == topic for e in p.extra_facts):
            return f"补充事实 {topic} 不存在"
        p.extra_facts = [e for e in p.extra_facts if e.topic != topic]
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


def _resolve_refs(op: Any, aliases: dict[str, str | None]) -> tuple[Any, str | None]:
    """把指令里引用的本批预留编号换成实际 id，拒绝依赖失败条目的指令。"""
    if isinstance(op, UpsertRule):
        ref = op.then.target
        target = aliases.get(ref, ref)
        if target is None:
            return op, f"偏好 {ref} 在这一次没有新增成功，不能引用它"
        if target != ref:
            op = op.model_copy(update={"then": op.then.model_copy(update={"target": target})})
    if not isinstance(op, (UpsertPreference, RemovePreference, UpsertRule, RemoveRule, RemoveCustomCheck)):
        return op, None
    ref = op.id
    actual = aliases.get(ref, ref)
    if ref is None or actual == ref:
        return op, None
    if actual is None:
        return op, f"条目 {ref} 在这一次没有新增成功，不能引用它"
    return op.model_copy(update={"id": actual}), None


def visibility_item(p: Profile, key: str) -> Fact | ExtraFact | None:
    return p.facts.get(key) or next((e for e in p.extra_facts if e.topic == key), None)


def apply_visibility(p: Profile, overrides: dict[str, Visibility]) -> None:
    for key, level in overrides.items():
        item = visibility_item(p, key)
        if item is not None:
            item.visibility = level


_BIRTH_DATE = re.compile(r"(?<!\d)(?:(\d{4})(?:年|[-/.]))?(\d{1,2})(?:月|[-/.])(\d{1,2})(?!\d)")
_DATE_NUMBER = re.compile(r"[一二三四五六七八九十]{1,3}(?=[月日号])")


def _date_number(match: re.Match) -> str:
    value = match[0]
    digits = "零一二三四五六七八九"
    tens, ten, ones = value.partition("十")
    if not ten:
        return str(digits.index(value)) if len(value) == 1 else value
    if len(tens) > 1 or len(ones) > 1:
        return value
    return str((digits.index(tens) if tens else 1) * 10 + (digits.index(ones) if ones else 0))


def _birth_date_error(op: SetBirthDate, p: Profile, said: Sequence[str]) -> str | None:
    by = p.facts.get("birth_year")
    if by is None or by.status != "known" or not by.confirmed:
        return "先确认出生年份，再记录出生月日"
    quote, err = _find_quote(op.quote, said[-1:])
    if err:
        return err
    year = int(by.value)
    try:
        date(year, op.month, op.day)
    except ValueError:
        return "出生月日和出生年份无法组成有效日期"
    text = _DATE_NUMBER.sub(_date_number, normalized_text(quote))
    if not any((not y or int(y) == year) and (int(m), int(d)) == (op.month, op.day)
               for y, m, d in _BIRTH_DATE.findall(text)):
        return "出生月日须与本轮用户原话中的日期一致"
    return None


def apply_patch(profile: Profile, ops: Sequence[Any], user_messages: Sequence[str], dictionary: FieldDictionary,
                as_of: date, params: IntakeParams, *,
                visibility_overrides: dict[str, Visibility] | None = None) -> PatchResult:
    """按顺序逐条校验并应用指令，返回新档案（原档案不被修改）。规则见计划 Task 1 的表格。"""
    said = [m.strip() for m in user_messages if isinstance(m, str) and m.strip()]
    work = profile.model_copy(deep=True)
    known_errors = profile_errors(work, dictionary, as_of)
    applied: list[Any] = []
    rejected: list[Rejected] = []
    signals: list[str] = []
    vague: list[tuple[str, str | None]] = []
    # 新增条目按出现顺序预留编号。解析失败也占号，免得后面的编号前移。
    next_ids = {prefix: int(_next_id(prefix, [x.id for x in items])[1:])
                for prefix, items in (("p", profile.preferences), ("r", profile.rules), ("c", profile.custom_checks))}
    new_kinds = {"upsert_preference": "p", "upsert_rule": "r", "add_custom_check": "c"}
    aliases: dict[str, str | None] = {}       # 预留编号 → 实际 id（被拒绝为 None）
    restrictions: dict[str, Visibility] = {}
    requests: dict[str, bool] = {}
    birthdays: list[SetBirthDate] = []
    birth_years = set()
    for op in ops:
        entry = op.op if isinstance(op, Rejected) else op
        if isinstance(entry, SetFact) and entry.field == "birth_year" and is_number(entry.value):
            birth_years.add(entry.value)
        elif (isinstance(entry, dict) and entry.get("kind") == "set_fact" and entry.get("field") == "birth_year"
              and is_number(entry.get("value"))):
            birth_years.add(entry["value"])
    birth_year_conflict = len(birth_years) > 1

    def visibility_error(op: SetVisibility | AddExtraFact) -> str | None:
        if op.visibility is Visibility.SAYABLE:
            return _find_quote(op.quote or "", said[-1:])[1]
        return None

    def record_visibility(key: str, level: Visibility) -> None:
        requests.pop(key, None)
        requests[key] = level is Visibility.SAYABLE
        if level is not Visibility.SAYABLE:
            restrictions[key] = level

    def reserve(entry: Any) -> str | None:
        kind, key = ((entry.get("kind"), entry.get("id")) if isinstance(entry, dict)
                     else (getattr(entry, "kind", None), getattr(entry, "id", None)))
        prefix = new_kinds.get(kind) if isinstance(kind, str) else None
        if prefix is None or (prefix != "c" and key is not None):
            return None
        item_id = f"{prefix}{next_ids[prefix]}"
        next_ids[prefix] += 1
        return item_id

    def attempt(op: Any, new_id: str | None) -> tuple[str | None, Any]:
        nonlocal work
        candidate = work.model_copy(deep=True)
        op_used = op
        try:
            op_used, reason = _resolve_refs(op, aliases)
            if reason is None:
                reason = _apply_one(candidate, op_used, said, dictionary, as_of, params, new_id, aliases)
        except Exception as e:   # noqa: BLE001 — 任何意外都只拒绝这一条
            reason = f"应用失败：{type(e).__name__}: {e}"
        if reason is None:
            # 整体校验：这条指令带来的新错误（例如组合不合法）只拒绝它自己
            new_errors = sorted(profile_errors(candidate, dictionary, as_of) - known_errors)
            if new_errors:
                reason = "；".join(new_errors)
        if reason is None:
            work = candidate
        return reason, op_used

    for op in ops:
        new_id = reserve(op.op if isinstance(op, Rejected) else op)
        if isinstance(op, Rejected):
            rejected.append(op)
            if new_id is not None:
                aliases[new_id] = None
            continue
        if isinstance(op, SetBirthDate):
            birthdays.append(op)
            continue
        if birth_year_conflict and isinstance(op, (SetFact, RemoveFact, DeclineFact)) and op.field == "birth_year":
            rejected.append(Rejected(op=op, reason="本轮有多个不同出生年份，需要先澄清"))
            continue
        if isinstance(op, Signal):
            signals.append(op.name)
            applied.append(op)
            continue
        if isinstance(op, NoteVague):
            quote, reason = _find_quote(op.quote, said)
            if reason is None and op.field is not None and op.field not in dictionary.fields:
                reason = f"字段字典里没有 {op.field}"
            if reason is not None:
                rejected.append(Rejected(op=op, reason=reason))
            else:
                vague.append((quote, op.field))
                applied.append(op)
            continue
        if isinstance(op, SetVisibility):
            key = op.field.strip()
            reason = visibility_error(op) if key else "可见性的字段或话题不能为空"
            if reason:
                rejected.append(Rejected(op=op, reason=reason))
            else:
                record_visibility(key, op.visibility)
                applied.append(op)
            continue
        reason = visibility_error(op) if isinstance(op, AddExtraFact) else None
        op_used = op
        if reason is None:
            reason, op_used = attempt(op, new_id)
        if reason is not None:
            rejected.append(Rejected(op=op, reason=reason))
            if new_id is not None:
                aliases[new_id] = None
            continue
        if new_id is not None:
            aliases.setdefault(new_id, new_id)
        if isinstance(op, AddExtraFact) and op.visibility is not None:
            record_visibility(op.topic.strip(), op.visibility)
        applied.append(op_used)
    apply_visibility(work, {**(visibility_overrides or {}), **restrictions})
    birthday = None
    for op in birthdays:
        reason = "先澄清出生年份" if birth_year_conflict else _birth_date_error(op, work, said)
        if reason:
            rejected.append(Rejected(op=op, reason=reason))
        else:
            birthday = op
            applied.append(op)

    old_prefs = {x.id: x for x in profile.preferences}
    old_rules = {x.id: x for x in profile.rules}
    # 只改权重不算"内容发生变化"：不需要重新确认，同一句话里的"对"照样能确认它
    changed = [x.id for x in work.preferences
               if x.id not in old_prefs or old_prefs[x.id].model_dump(exclude={"weight"}) != x.model_dump(exclude={"weight"})]
    changed += [x.id for x in work.rules if x.id not in old_rules or old_rules[x.id] != x]
    if _content(work) != _content(profile):
        work.profile_version = profile.profile_version + 1
    else:
        work = profile.model_copy(deep=True)
    return PatchResult(profile=work, applied=tuple(applied), rejected=tuple(rejected), signals=tuple(signals),
                       changed_ids=tuple(changed), vague=tuple(vague), visibility_updates=tuple(restrictions.items()),
                       visibility_requests=tuple(requests.items()), birth_year_conflict=birth_year_conflict,
                       birth_date=birthday)
