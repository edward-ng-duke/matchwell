"""把条件、规则写成给人看的中文句子（用于虚拟用户的原话和标注卡片）。"""

from __future__ import annotations

from matchmaker.dictionary import FieldDictionary, FieldType
from matchmaker.profile import Condition, Op, Preference, Rule


def describe_condition(cond: Condition, dictionary: FieldDictionary) -> str:
    fd = dictionary.get(cond.field)
    label = fd.label
    op = Op(cond.op)

    def show(v) -> str:
        return dictionary.display(cond.field, v)

    if fd.type is FieldType.BOOL:
        value = cond.value if op is Op.EQ else not cond.value
        return f"{label}：{show(value)}"
    if op is Op.BETWEEN:
        return f"{label}在 {show(cond.value[0])} 到 {show(cond.value[1])} 之间"
    if op is Op.CONTAINS_ANY:
        return f"{label}包含{show(cond.value)}中的任意一项"
    if op is Op.IN:
        return f"{label}是" + "或".join(show(v) for v in cond.value)
    if op is Op.NOT_IN:
        return f"{label}不是" + "、".join(show(v) for v in cond.value)
    is_enum = fd.type is not FieldType.NUMBER
    sep = "是" if is_enum else " "
    if op is Op.LE:
        return f"{label}最多为{show(cond.value)}" if is_enum else f"{label}不超过 {show(cond.value)}"
    if op is Op.GE:
        return f"{label}至少{sep}{show(cond.value)}"
    if op is Op.EQ:
        return f"{label}是{show(cond.value)}" if is_enum else f"{label}等于 {show(cond.value)}"
    return f"{label}不是{show(cond.value)}" if is_enum else f"{label}不等于 {show(cond.value)}"


def describe_preference(pref: Preference, dictionary: FieldDictionary) -> str:
    text = describe_condition(pref, dictionary)
    if pref.strength == "hard":
        return f"{text}（硬条件）"
    return f"{text}（加分项，权重 {pref.weight}）"


def describe_rule(rule: Rule, target: Preference | None, dictionary: FieldDictionary) -> str:
    when = "，并且".join(describe_condition(c, dictionary) for c in rule.when)
    if target is None:
        return f"如果对方{when}，那么偏好 {rule.then.target} 改变"
    original = describe_condition(target, dictionary)
    action = rule.then.action
    if action == "replace":
        new = Condition(field=target.field, op=target.op, value=rule.then.value)
        effect = f"「{original}」改为「{describe_condition(new, dictionary)}」"
    elif action == "waive":
        effect = f"「{original}」不再要求"
    else:
        effect = f"「{original}」从硬条件降为加分项"
    return f"如果对方{when}，那么{effect}"
