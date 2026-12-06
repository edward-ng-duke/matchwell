"""所有确定性的中文文字：总结、可见性告知、举例追问、拒绝回答的后果、各种 Goal 的兜底文字。

这些文字不经过模型，回复模型只在前面加一两句过渡语，所以内容不会被改写。
"""

from __future__ import annotations

import re
from typing import Sequence

from matchmaker.describe import describe_condition, describe_preference, describe_rule
from matchmaker.dictionary import FieldDictionary, FieldType, Visibility
from matchmaker.intake.patch import intake_condition_error, visibility_item
from matchmaker.intake.state import Goal
from matchmaker.profile import Fact, Op, Preference, Profile, fact_value_error

# ---------------------------------------------------------------- 小工具


def plain_label(field: str, dictionary: FieldDictionary) -> str:
    """去掉括号里的单位：身高（厘米）→ 身高。"""
    fd = dictionary.fields.get(field)
    if fd is None:
        return field
    return re.sub(r"（.*?）", "", fd.label)


def _fmt(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.1f}"


# 数值的说法；没有列出的字段用"<中文名>是 X"
_NUMBER_PHRASES = {
    "age": "{} 岁",
    "birth_year": "{} 年出生",
    "height_cm": "身高 {} 厘米",
    "weight_kg": "体重 {} 公斤",
    "income_wan": "年收入 {} 万",
    "assets_wan": "资产 {} 万",
}
# 选项的说法（"<中文名>是<选项>"读起来别扭的字段）
_OPTION_PHRASES = {
    "smoking": {"never": "不吸烟", "occasionally": "偶尔吸烟", "regularly": "经常吸烟"},
    "drinking": {"never": "不喝酒", "socially": "只在社交场合喝酒", "regularly": "经常喝酒"},
    "exercise": {"rarely": "很少运动", "sometimes": "偶尔运动", "often": "经常运动"},
    "sleep_schedule": {"early": "早睡早起", "normal": "作息正常", "late": "是个夜猫子"},
    "wants_children": {"yes": "想要孩子", "no": "不想要孩子", "open": "要不要孩子看情况"},
}
# 是否类字段的说法
_BOOL_PHRASES = {
    "accepts_pets": ("接受宠物", "不接受宠物"),
    "has_pet": ("养宠物", "不养宠物"),
    "has_property": ("在上海有房", "在上海没有房"),
    "has_car": ("有车", "没有车"),
    "has_children": ("有孩子", "没有孩子"),
}


def _number_phrase(field: str, x: float, dictionary: FieldDictionary) -> str:
    template = _NUMBER_PHRASES.get(field)
    return template.format(_fmt(x)) if template else f"{plain_label(field, dictionary)}是 {_fmt(x)}"


def _option_phrase(field: str, option: str, dictionary: FieldDictionary) -> str:
    special = _OPTION_PHRASES.get(field, {})
    if option in special:
        return special[option]
    return f"{plain_label(field, dictionary)}是{dictionary.option_label(field, option)}"


def _bool_phrase(field: str, value: bool, dictionary: FieldDictionary) -> str:
    if field in _BOOL_PHRASES:
        return _BOOL_PHRASES[field][0 if value else 1]
    return f"{plain_label(field, dictionary)}：{'是' if value else '否'}"


# ---------------------------------------------------------------- 举例追问

def _number_example(pref: Preference, fd) -> float | None:
    def step(v: float) -> float:
        return abs(v) * 0.1 if fd.tolerance_ratio is not None else 1

    op, v = Op(pref.op), pref.value
    if op is Op.LE:
        return v + step(v)
    if op is Op.GE:
        return v - step(v)
    if op is Op.BETWEEN:
        return v[1] + step(v[1])
    return None


def _option_example(pref: Preference, fd, dictionary: FieldDictionary) -> str | None:
    op, v, options = Op(pref.op), pref.value, list(fd.options or [])
    if fd.type is FieldType.ORDERED_ENUM and op in (Op.LE, Op.GE, Op.EQ):
        t = dictionary.option_rank(pref.field, v)
        if op is Op.GE:
            r = t - 1
        elif op is Op.LE:
            r = t + 1
        else:
            r = t - 1 if t > 0 else t + 1
        return options[r] if 0 <= r < len(options) else None
    if op is Op.EQ:
        return next((o for o in options if o != v), None)
    if op is Op.NE:
        return v
    if op is Op.IN:
        return next((o for o in options if o not in v), None)
    if op is Op.NOT_IN:
        return next((o for o in options if o in v), None)
    return None


def borderline_example(pref: Preference, dictionary: FieldDictionary) -> str | None:
    """为硬条件造一个"差一点"的例子，用于追问是否真的不能商量；造不出时返回 None。"""
    fd = dictionary.fields.get(pref.field)
    if fd is None or intake_condition_error(pref.field, pref.op, pref.value, dictionary):
        return None
    phrase: str | None = None
    if fd.type is FieldType.NUMBER:
        x = _number_example(pref, fd)
        if x is None or fact_value_error(fd, x):
            return None
        x = round(x, 1)      # 校验用户实际看到的数值
        if fact_value_error(fd, x):
            return None
        if Op(pref.op) is Op.GE and x >= pref.value or Op(pref.op) is Op.LE and x <= pref.value:
            return None
        if Op(pref.op) is Op.BETWEEN and pref.value[0] <= x <= pref.value[1]:
            return None
        phrase = _number_phrase(pref.field, x, dictionary)
    elif fd.type is FieldType.BOOL:
        value = (not pref.value) if Op(pref.op) is Op.EQ else pref.value
        phrase = _bool_phrase(pref.field, bool(value), dictionary)
    elif fd.type in (FieldType.ORDERED_ENUM, FieldType.ENUM, FieldType.DISTRICT):
        option = _option_example(pref, fd, dictionary)
        phrase = None if option is None else _option_phrase(pref.field, option, dictionary)
    if not phrase:
        return None
    sep = " " if phrase[0].isdigit() else ""
    return f"如果有个人各方面都合适，但是{sep}{phrase}，你愿意认识吗？"


# ---------------------------------------------------------------- 总结、确认

def _rule_line(profile: Profile, rule, dictionary: FieldDictionary) -> str:
    target = next((p for p in profile.preferences if p.id == rule.then.target), None)
    return describe_rule(rule, target, dictionary)


def _pending(item) -> str:
    return "" if item.confirmed else "（待你确认）"


def _readback_groups(profile: Profile, dictionary: FieldDictionary) -> list[tuple[str, list[str]]]:
    return [
        ("关于你", [f"- {_fact_line(profile, key, dictionary)}{_pending(fact)}"
                  for key, fact in profile.facts.items()]),
        ("一定要满足的", [f"- {describe_preference(p, dictionary)}{_pending(p)}"
                    for p in profile.preferences if p.strength == "hard"]),
        ("加分项", [f"- {describe_preference(p, dictionary)}{_pending(p)}"
                 for p in profile.preferences if p.strength == "soft"]),
        ("特殊情况", [f"- {_rule_line(profile, r, dictionary)}{_pending(r)}" for r in profile.rules]),
        ("我会替你问对方的事", [f"- {c.question}{_pending(c)}" for c in profile.custom_checks]),
        ("你说的关于自己的其他情况", [f"- {e.topic}：{e.answer}{_pending(e)}" for e in profile.extra_facts]),
    ]


def readback_entries(profile: Profile, dictionary: FieldDictionary) -> list[str]:
    return [line for _, lines in _readback_groups(profile, dictionary) for line in lines]


def readback_text(profile: Profile, dictionary: FieldDictionary) -> str:
    """确认轮的总结（PRD 8.2 第 3 步）。"""
    blocks = [f"{title}：\n" + "\n".join(lines) for title, lines in _readback_groups(profile, dictionary) if lines]
    if not blocks:
        return "目前你还没有提具体的要求，我会按整体感觉帮你留意。我理解得对吗？"
    return "我把你的资料和要求整理了一下：\n\n" + "\n\n".join(blocks) + "\n\n我理解得对吗？"


def readback_which_text() -> str:
    return "哪一条不对？直接告诉我正确的说法就行；要是其实都对，也跟我说一声。"


def _fact_line(profile: Profile, key: str, dictionary: FieldDictionary) -> str:
    fact = profile.facts[key]
    if fact.status == "declined":
        return f"你的{plain_label(key, dictionary)}：不愿透露"
    if key not in dictionary:
        return f"{key}：{fact.value}"
    if dictionary.get(key).type is FieldType.BOOL and isinstance(fact.value, bool):
        return f"{plain_label(key, dictionary)}：{dictionary.display(key, fact.value)}"
    return f"你的{plain_label(key, dictionary)}是{dictionary.display(key, fact.value)}"


def confirm_visibility_text(profile: Profile, key: str, dictionary: FieldDictionary) -> str:
    item = visibility_item(profile, key)
    detail = _fact_line(profile, key, dictionary) if isinstance(item, Fact) else f"{key}：{item.answer}"
    return f"你同意我把这一项直接告诉对方吗？\n- {detail}"


def confirm_items_text(profile: Profile, ids: Sequence[str], dictionary: FieldDictionary) -> str:
    """当场确认（PRD 8.4）：逐条列出待确认的偏好、规则、事实。"""
    prefs = {p.id: p for p in profile.preferences}
    rules = {r.id: r for r in profile.rules}
    lines = []
    for i in ids:
        if i in prefs:
            lines.append(f"- {describe_preference(prefs[i], dictionary)}")
        elif i in rules:
            lines.append(f"- {_rule_line(profile, rules[i], dictionary)}")
        elif i in profile.facts:
            lines.append(f"- {_fact_line(profile, i, dictionary)}")
        elif (c := next((c for c in profile.custom_checks if c.id == i), None)) is not None:
            lines.append(f"- 替你问对方：{c.question}")
        elif (e := next((e for e in profile.extra_facts if f"extra:{e.topic}" == i), None)) is not None:
            lines.append(f"- 关于你：{e.topic}，{e.answer}")
    return "我记一下：\n" + "\n".join(lines) + "\n这样对吗？"


def ask_change_text(profile: Profile, ids: Sequence[str], dictionary: FieldDictionary) -> str:
    """用户否认了对已确认条目的修改：说明已恢复原来的说法，问他到底想怎么改（负责人决定 A）。"""
    lines = confirm_items_text(profile, ids, dictionary).splitlines()[1:-1]
    return ("好，那我先按原来的记着：\n" + "\n".join(lines)
            + "\n你想怎么改？直接告诉我新的说法就行；不想改的话也跟我说一声。")


def clarify_rule_text(profile: Profile, rule_id: str, dictionary: FieldDictionary) -> str:
    """"年龄不是问题"这类没有边界的规则：问清放宽到多少，还是完全不限。"""
    rule = next(r for r in profile.rules if r.id == rule_id)
    target = next((p for p in profile.preferences if p.id == rule.then.target), None)
    when = "，并且".join(describe_condition(c, dictionary) for c in rule.when)
    what = f"「{describe_condition(target, dictionary)}」这条要求" if target is not None else "这条要求"
    return (f"你说过「{rule.quote}」。我想问清楚：如果对方{when}，{what}是放宽到某个范围（比如放到多少），"
            f"还是完全不限？")


def clarify_vague_text(quote: str, field: str | None, dictionary: FieldDictionary) -> str:
    """说不清的需求：引用原话问一次（负责人决定 三-3）。"""
    if field is not None and field in dictionary.fields:
        ask = f"{plain_label(field, dictionary)}大概什么样算合适？"
    else:
        ask = "具体是指哪方面、大概什么样？"
    return f"你说过「{quote}」，能再具体说说吗？{ask}要是其实没什么要求，或者说不好，也直接告诉我。"


def pool_small_text(count: int) -> str:
    return (f"按你现在的条件，目前池子里和你互相符合的人只有 {count} 位，比较少。"
            f"有没有哪一条可以放宽一点？")


def texts_content(profile: Profile) -> str:
    """文字描述确认（PRD 8.2 第 4 步）。"""
    return (f"【我是什么样的人】\n{profile.texts.self_description}\n\n"
            f"【我想找什么样的人】\n{profile.texts.ideal_partner}\n\n"
            "这样写可以吗？想改哪里直接告诉我。")


def required_fact_text(field: str, dictionary: FieldDictionary) -> str:
    """问入池必填项（第 18 行，以及入池后必填项变成未知时）。问题本身也在里面：回复模型不在过渡语里提问。"""
    return (f"{plain_label(field, dictionary)}是开始匹配必须要有的一项，不说的话暂时没法帮你开始匹配。"
            f"{ask_fact_question(field, dictionary)}")


# ---------------------------------------------------------------- 可见性告知、拒绝回答

_LEVELS = (
    (Visibility.SAYABLE, "可以直接告诉对方的"),
    (Visibility.MATCH_ONLY, "只用来匹配、不会告诉对方的"),
    (Visibility.ASK_FIRST, "对方问到时会先来问你的"),
)


def _visibility_groups(profile: Profile, dictionary: FieldDictionary) -> list[tuple[str, list[str]]]:
    groups = []
    for level, heading in _LEVELS:
        lines = []
        for key in dictionary.fields:
            fact = profile.facts.get(key)
            if fact is None or fact.visibility != level:
                continue
            value = "不愿透露" if fact.status == "declined" else dictionary.display(key, fact.value)
            lines.append(f"- {dictionary.get(key).label}：{value}")
        lines += [f"- {e.topic}：{e.answer}" for e in profile.extra_facts if e.visibility == level]
        groups.append((heading, lines))
    return groups


_VISIBILITY_INFO = (
    "你对另一半的要求和择偶条件，永远只用来匹配，不会给对方看，也不会被转述。"
    "照片只在你们双方都有意向之后才会给对方看。",
    "两段文字介绍里，「我是什么样的人」会给对方看；\n「我想找什么样的人」只用来匹配，不会给对方看。",
    "以上任何一项都可以随时改，比如想把某一项改成不告诉别人，直接跟我说就行。",
)


def visibility_notice_entries(profile: Profile, dictionary: FieldDictionary) -> list[str]:
    entries = [f"{heading}：\n{line}" for heading, lines in _visibility_groups(profile, dictionary) for line in lines]
    return entries + list(_VISIBILITY_INFO)


def visibility_notice_text(profile: Profile, dictionary: FieldDictionary) -> str:
    """注册时明确告诉用户哪些信息会被对方看到（PRD 7.3）。"""
    parts = ["开始匹配之前，跟你说清楚你的信息会怎么用："]
    parts += [f"{heading}：\n" + ("\n".join(lines) if lines else "- （暂无）")
              for heading, lines in _visibility_groups(profile, dictionary)]
    parts += _VISIBILITY_INFO
    parts[-1] += "这样可以吗？"
    return "\n\n".join(parts)


def decline_consequence_text(field: str, dictionary: FieldDictionary) -> str:
    """拒绝回答的后果（PRD 7.2）。入池必填项不能"以后不再问"：开始匹配之前还会再问（第 18 行）。"""
    label = plain_label(field, dictionary)
    if dictionary.get(field).required_for_pool:
        return (f"不想说{label}的话，我先记成「不愿透露」。不过{label}是开始匹配必须要有的一项，"
                f"没有它暂时没法帮你匹配；想好了随时告诉我。这样可以吗？")
    return (f"不想说{label}也没关系，我记成「不愿透露」，以后不会再问你。"
            f"提醒一下：对{label}有硬性要求的人，就不会匹配到你了。这样可以吗？")


# ---------------------------------------------------------------- 兜底文字

_ASK_FACT_QUESTIONS = {
    "nickname": "先认识一下，我该怎么称呼你？",
    "gender": "你是男生还是女生？",
    "birth_year": "你是哪一年出生的？",
    "height_cm": "你身高多少？",
    "weight_kg": "体重方便说一下吗？",
    "education": "你的最高学历是？",
    "occupation": "你现在做什么工作？",
    "industry": "你在哪个行业？",
    "district": "你平时住在上海哪个区？",
    "marital_status": "你目前是未婚、离异还是丧偶？",
    "has_children": "你有孩子吗？",
    "relationship_goal": "这次想找的是哪种关系？先认识看看、认真长期交往，还是以结婚为目的？",
    "income_wan": "年收入大概多少，方便说吗？",
    "assets_wan": "资产大概有多少，方便说吗？",
}


def ask_fact_question(field: str | None, dictionary: FieldDictionary) -> str:
    if field in _ASK_FACT_QUESTIONS:
        return _ASK_FACT_QUESTIONS[field]
    return f"方便说一下你的{plain_label(field, dictionary)}吗？" if field else "能再多说一点你的情况吗？"


_FIXED = {
    "greet": "你好呀！我是你的专属红娘助手。接下来我们像朋友聊天一样，我一次问你一件事，帮你找到合适的人。"
             "先说说，我该怎么称呼你？",
    "ask_needs": "说说你希望另一半是什么样的人吧？年龄、身高、学历、性格、生活习惯，想到什么说什么；"
                 "如果没有别的了，直接告诉我就好。",
    "confirm_items": "我刚才记下的这些，对吗？",
    "probe_hard": "想确认一下这条是不是真的不能商量。",
    "clarify_rule": "你说的那个特殊情况，我想问清楚：是放宽到某个范围，还是完全不限？",
    "tradeoff": "来做个小选择，帮我弄清楚你更看重哪一点。",
    "readback": "好，我把你的要求整体捋一遍。",
    "pool_small": "按你现在的条件，目前符合的人比较少。有没有哪一条可以放宽一点？",
    "confirm_texts": "我帮你写了两段介绍，你看看：",
    "visibility_notice": "开始匹配之前，跟你说一下你的信息会怎么用。",
    "upload_photo": "最后一步：请上传 1 到 3 张你的照片。照片只会在你们双方都有意向之后给对方看。传好了跟我说一声～",
    "done": "都准备好了！你的资料已经完整，我会开始帮你留意合适的人。之后想补充或修改什么，随时来找我。",
    "ongoing_ack": "收到～还有什么想补充或修改的，随时告诉我。",
    "underage": "抱歉，这个产品只面向 18 岁及以上的用户，暂时没法为你继续服务。",
}

# content 本身就是完整的一段话、不需要再加开场白的 Goal
_CONTENT_ONLY = frozenset({"confirm_items", "clarify_rule", "pool_small", "visibility_notice", "explain_decline",
                           "ask_change", "readback_which", "clarify_vague", "confirm_visibility",
                           "ask_birthday", "clarify_birth_year"})


def fallback_text(goal: Goal, dictionary: FieldDictionary) -> str:
    """每种 Goal 一段不依赖模型的中文；content 非空时一定原样包含 content。"""
    kind, content = goal.kind, goal.content
    if kind == "ask_fact":
        return content or ask_fact_question(goal.field, dictionary)      # content（必填项说明）已经带着问题
    if kind == "explain_decline" and not content:
        return decline_consequence_text(goal.field, dictionary) if goal.field else "不想说也没关系，我记下了。"
    if kind == "draft_texts":
        if goal.field == "ideal_partner":
            text = "那你希望找什么样的人？也用两三句话说说吧。"
        else:
            text = "我想帮你写一段自我介绍。能不能用两三句话说说你是什么样的人？比如性格、平时怎么过周末。"
        return f"{text}\n{content}" if content else text
    if content:
        if kind in _CONTENT_ONLY:
            return content
        return f"{_FIXED.get(kind, '')}\n{content}".strip()
    return _FIXED.get(kind, "好的。")
