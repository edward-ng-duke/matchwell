from typing import get_args

import pytest

from matchmaker.intake.state import Goal, GoalKind, IntakeState, Turn
from matchmaker.intake.texts import (
    ask_fact_question,
    borderline_example,
    confirm_items_text,
    decline_consequence_text,
    fallback_text,
    readback_text,
    required_fact_text,
    visibility_notice_text,
)
from matchmaker.profile import CustomCheck, ExtraFact, Fact, Preference, Profile, Rule
from tests.intake_helpers import D


def hard(field, op, value, id="p1") -> Preference:
    return Preference(id=id, field=field, op=op, value=value, strength="hard", quote="原话", confirmed=True)


PROFILE_WITH_HARD_SOFT_RULE_AND_ONE_PENDING = Profile(
    user_id="u1",
    preferences=[
        hard("age", "<=", 30),
        Preference(id="p2", field="height_cm", op=">=", value=175, strength="soft", weight=4, quote="最好175以上",
                   confirmed=True),
        Preference(id="p3", field="smoking", op="==", value="never", strength="hard", quote="不抽烟", confirmed=False),
    ],
    rules=[Rule(id="r1", when=[{"field": "assets_wan", "op": ">=", "value": 1000}],
                then={"target": "p1", "action": "replace", "value": 45}, quote="有1000万的话", confirmed=True)],
    custom_checks=[CustomCheck(id="c1", question="对方是否介意另一半经常出差？", quote="经常出差")],
)


# ---------------------------------------------------------------- 总结

def test_readback_groups_and_marks_pending():
    text = readback_text(PROFILE_WITH_HARD_SOFT_RULE_AND_ONE_PENDING, D)
    assert text.index("一定要满足的") < text.index("加分项") < text.index("特殊情况") < text.index("我会替你问对方的事")
    assert "年龄不超过 30" in text and "（待你确认）" in text and text.rstrip().endswith("我理解得对吗？")
    assert "年龄不超过 45" in text and "对方是否介意另一半经常出差？" in text
    # 只有待确认的那一条标"（待你确认）"
    assert text.count("（待你确认）") == 1
    pending_line = next(line for line in text.splitlines() if "（待你确认）" in line)
    assert "吸烟" in pending_line


def test_readback_omits_empty_groups():
    p = Profile(user_id="u1", preferences=[hard("age", "<=", 30)])
    text = readback_text(p, D)
    assert "一定要满足的" in text and "加分项" not in text and "特殊情况" not in text
    assert "我会替你问对方的事" not in text and text.rstrip().endswith("我理解得对吗？")
    empty = readback_text(Profile(user_id="u1"), D)
    assert "一定要满足的" not in empty and empty.rstrip().endswith("我理解得对吗？")


# ---------------------------------------------------------------- 举例追问

@pytest.mark.parametrize("pref, fragment", [
    (hard("age", "<=", 30), "31 岁"), (hard("height_cm", ">=", 175), "174"),
    (hard("income_wan", ">=", 50), "45"), (hard("education", ">=", "bachelor"), "大专"),
    (hard("accepts_pets", "==", True), "不"),
    (hard("age", ">=", 25), "24 岁"), (hard("assets_wan", "<=", 100), "110"),
    (hard("height_cm", "between", [170, 185]), "186"),
    (hard("education", "<=", "master"), "博士"), (hard("smoking", "==", "never"), "偶尔吸"),
    (hard("marital_status", "!=", "divorced"), "离异"), (hard("district", "in", ["xuhui", "jingan"]), "黄浦"),
    (hard("has_children", "==", False), "有孩子"), (hard("hukou", "==", "shanghai"), "非上海户口"),
])
def test_borderline_example(pref, fragment):
    text = borderline_example(pref, D)
    assert fragment in text and text.endswith("你愿意认识吗？") and "各方面都合适" in text


def test_borderline_example_none_for_tags():
    assert borderline_example(hard("interests", "contains_any", ["hiking"]), D) is None
    assert borderline_example(hard("age", "==", 30), D) is None
    # 已经在最低一级，没有"差一级"
    assert borderline_example(hard("education", ">=", "high_school_or_below"), D) is None


def test_age_example_reads_naturally():
    assert borderline_example(hard("age", "<=", 30), D) == "如果有个人各方面都合适，但是 31 岁，你愿意认识吗？"


# ---------------------------------------------------------------- 可见性告知、拒绝回答、确认

def test_visibility_notice_lists_three_levels_and_states_preferences_are_private():
    p = Profile(user_id="u1", facts={
        "height_cm": Fact(value=163),
        "income_wan": Fact(value=30, visibility="match_only"),
        "religion": Fact(value="none", visibility="ask_first"),
        "assets_wan": Fact(status="declined", value=None),
    }, extra_facts=[ExtraFact(topic="出差频率", answer="一个月一半时间在外地")])
    text = visibility_notice_text(p, D)
    i1, i2, i3 = (text.index("可以直接告诉对方的"), text.index("只用来匹配、不会告诉对方的"),
                  text.index("对方问到时会先来问你的"))
    assert i1 < text.index("身高（厘米）：163") < i2 < text.index("年收入（万元）：30") < i3 < text.index("宗教信仰：无")
    assert "出差频率：一个月一半时间在外地" in text
    assert "资产（万元）：不愿透露" in text.split("对方问到时")[0]     # 拒绝回答的也说明，和"可以说"的放在一起
    assert "择偶" in text and "永远" in text and "不会给对方看" in text
    assert "照片" in text


def test_decline_consequence_mentions_field_and_hard_requirement():
    text = decline_consequence_text("income_wan", D)
    assert "年收入" in text and "硬性要求" in text and "不会匹配到你" in text


def test_confirm_items_text_lists_each_item():
    p = PROFILE_WITH_HARD_SOFT_RULE_AND_ONE_PENDING.model_copy(deep=True)
    p.facts["has_pet"] = Fact(value=True, confirmed=False)
    text = confirm_items_text(p, ["p3", "r1", "has_pet"], D)
    assert "吸烟是不吸烟" in text and "年龄不超过 45" in text and "养宠物" in text
    assert text.rstrip().endswith("对吗？")


# ---------------------------------------------------------------- 兜底文字和状态

def test_every_goal_kind_has_fallback_containing_content():
    for kind in get_args(GoalKind):
        assert "【内容】" in fallback_text(Goal(kind=kind, field="height_cm", content="【内容】"), D)


def test_every_goal_kind_has_nonempty_fallback_without_content():
    for kind in get_args(GoalKind):
        assert fallback_text(Goal(kind=kind), D).strip()
    assert "身高" in fallback_text(Goal(kind="ask_fact", field="height_cm"), D)
    for key, fd in D.fields.items():
        if fd.required_for_pool or fd.ask_at_intake:
            assert fallback_text(Goal(kind="ask_fact", field=key), D).endswith(("？", "?"))


def test_state_roundtrips_through_json():
    state = IntakeState(profile=PROFILE_WITH_HARD_SOFT_RULE_AND_ONE_PENDING, stage="confirm",
                        transcript=[Turn(role="agent", content="你好"), Turn(role="user", content="嗨")],
                        awaiting=Goal(kind="tradeoff", ids=["p1", "p2"], content="A 还是 B？"),
                        asked_facts=["weight_kg"], tradeoffs_done=[["p1", "p2"]], readback_version=3)
    assert IntakeState.model_validate_json(state.model_dump_json()) == state


def test_decline_of_a_required_field_says_it_is_needed_and_does_not_promise_never_asking():
    # 必填项拒绝回答后，入池前还会再问（第 18 行），所以不能说"以后不会再问你"
    text = decline_consequence_text("education", D)
    assert "学历" in text and "必须" in text and "不会再问" not in text
    assert "不会再问" in decline_consequence_text("income_wan", D)


def test_required_fact_text_ends_with_the_question_and_fallback_does_not_repeat_it():
    # 回复模型被要求不在过渡语里提问，所以问题必须在 content 里
    text = required_fact_text("education", D)
    assert "开始匹配必须" in text and text.endswith(ask_fact_question("education", D))
    assert fallback_text(Goal(kind="ask_fact", field="education", content=text), D) == text


def test_visibility_notice_explains_which_of_the_two_texts_the_other_side_sees():
    # 负责人决定 I：「我是什么样的人」给对方看；「我想找什么样的人」只用于匹配
    text = visibility_notice_text(Profile(user_id="u1"), D)
    line = next(x for x in text.splitlines() if "我想找什么样的人" in x)
    assert "只用来匹配" in line and "不会给对方看" in line
    line = next(x for x in text.splitlines() if "我是什么样的人" in x)
    assert "会给对方看" in line and "不会给对方看" not in line
