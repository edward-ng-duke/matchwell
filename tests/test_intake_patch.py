from datetime import date

import pytest
from pydantic import ValidationError

from matchmaker.dictionary import Visibility
from matchmaker.intake.params import IntakeParams, load_intake_params
from matchmaker.intake.patch import (
    AddCustomCheck,
    AddExtraFact,
    DeclineFact,
    RemoveFact,
    RemovePreference,
    RemoveRule,
    SetFact,
    SetText,
    SetVisibility,
    Signal,
    UpsertRule,
    apply_patch,
    parse_ops,
)
from matchmaker.profile import validate_profile
from tests.intake_helpers import AS_OF, D, PARAMS, SAID, base, pref, rule

AGE_PREF = pref(None, "age", "<=", 30, "hard", "我希望对方30岁以下")
ASSET_WHEN = [{"field": "assets_wan", "op": ">=", "value": 1000}]


FACT_EVIDENCE = [
    "我养宠物，平时遛狗", "没有宗教", "年薪30万", "年薪35万", "年薪40万", "年薪50万",
    "身高一米七", "身高170", "身高150", "我是2010年出生的", "我住徐汇", "我住松江",
    "叫我" + "小" * 50, "职业是" + "产" * 51,
]


def apply(profile, ops, said=(*SAID, *FACT_EVIDENCE)):
    return apply_patch(profile, ops, said, D, AS_OF, PARAMS)


def with_age_pref(confirmed: bool = False):
    profile = apply(base(), [AGE_PREF]).profile
    if confirmed:
        profile = profile.model_copy(deep=True)
        profile.preferences[0].confirmed = True
    return profile


# ---------------------------------------------------------------- 参数

def test_params_defaults_and_yaml_agree(tmp_path):
    assert load_intake_params() == IntakeParams()
    p = IntakeParams()
    assert (p.max_confirm_items_per_turn, p.max_needs_turns, p.max_tradeoff_questions, p.downgraded_weight,
            p.default_soft_weight, p.extraction_window_turns, p.max_message_chars) == (3, 8, 4, 4, 3, 12, 2000)
    bad = tmp_path / "intake.yaml"
    bad.write_text("max_needs_turns: 5\nno_such_key: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_intake_params(bad)


# ---------------------------------------------------------------- 事实

def test_set_fact_and_inferred_flag():
    r = apply(base(), [SetFact(field="height_cm", value=163, quote="163"), SetFact(field="has_pet", value=True, quote="平时遛狗", inferred=True)])
    facts = r.profile.facts
    assert facts["height_cm"].value == 163 and facts["height_cm"].confirmed
    assert facts["has_pet"].value is True and not facts["has_pet"].confirmed
    assert facts["height_cm"].visibility is Visibility.SAYABLE and not facts["height_cm"].verified
    # 字段默认可见性：宗教是"问过主人才能说"
    r = apply(base(), [SetFact(field="religion", value="none", quote="没有宗教")])
    assert r.profile.facts["religion"].visibility is Visibility.ASK_FIRST


def test_set_fact_keeps_existing_visibility_and_same_value_never_unconfirms():
    p = apply(base(), [SetFact(field="income_wan", value=30, quote="年薪30万")]).profile
    p = apply(p, [SetVisibility(field="income_wan", visibility="match_only")]).profile
    r = apply(p, [SetFact(field="income_wan", value=35, quote="年薪35万")])
    assert r.profile.facts["income_wan"].visibility is Visibility.MATCH_ONLY
    assert r.profile.facts["income_wan"].value == 35
    # 已确认的事实被模型以"推断"重复一遍：不改回未确认，档案不变
    r2 = apply(r.profile, [SetFact(field="income_wan", value=35, quote="年薪35万", inferred=True)])
    assert r2.profile.facts["income_wan"].confirmed and r2.profile == r.profile
    # 推断的事实被用户确认后，模型给出 inferred=False：改为已确认
    p = apply(base(), [SetFact(field="has_pet", value=True, quote="平时遛狗", inferred=True)]).profile
    assert apply(p, [SetFact(field="has_pet", value=True, quote="养宠物")]).profile.facts["has_pet"].confirmed


def test_decline_and_set_visibility():
    r = apply(base(), [DeclineFact(field="income_wan"), SetFact(field="height_cm", value=163, quote="163"),
                       SetVisibility(field="height_cm", visibility="match_only")])
    assert r.profile.facts["income_wan"].status == "declined" and r.profile.facts["income_wan"].value is None
    assert r.profile.facts["height_cm"].visibility is Visibility.MATCH_ONLY
    # 后来又愿意说了：拒绝回答改为已知
    r2 = apply(r.profile, [SetFact(field="income_wan", value=40, quote="年薪40万")])
    assert r2.profile.facts["income_wan"].status == "known" and r2.profile.facts["income_wan"].value == 40
    # 没有事实时仍可登记可见性，删除不存在的事实会拒绝
    r3 = apply(base(), [SetVisibility(field="height_cm", visibility="match_only"), RemoveFact(field="height_cm")])
    assert len(r3.rejected) == 1 and not r3.profile.facts
    assert dict(r3.visibility_updates) == {"height_cm": Visibility.MATCH_ONLY}
    r4 = apply(r.profile, [RemoveFact(field="height_cm")])
    assert "height_cm" not in r4.profile.facts


# ---------------------------------------------------------------- 偏好

def test_upsert_preference_assigns_ids_and_is_unconfirmed():
    r = apply(base(), [pref(None, "age", "<=", 30, "hard", "我希望对方30岁以下")])
    assert [(p.id, p.confirmed) for p in r.profile.preferences] == [("p1", False)]
    assert r.changed_ids == ("p1",) and r.profile.profile_version == base().profile_version + 1
    r2 = apply(r.profile, [pref(None, "smoking", "==", "never", "soft", "不抽烟")])
    assert [p.id for p in r2.profile.preferences] == ["p1", "p2"]
    assert r2.profile.preferences[1].weight == PARAMS.default_soft_weight


def test_quote_must_be_user_substring():
    r = apply(base(), [pref(None, "height_cm", ">=", 180, "hard", "要一米八以上")])
    assert not r.profile.preferences and "quote" in r.rejected[0].reason
    # 首尾空白不影响；空 quote 一律拒绝
    assert apply(base(), [pref(None, "age", "<=", 30, "hard", "  对方30岁以下 ")]).profile.preferences
    r = apply(base(), [pref(None, "age", "<=", 30, "hard", "   ")])
    assert not r.profile.preferences and "quote" in r.rejected[0].reason


def test_rule_needs_existing_target_and_gets_id():
    r = apply(base(), [rule(None, ASSET_WHEN, "p1", "waive", SAID[1])])
    assert not r.profile.rules and "p1" in r.rejected[0].reason
    # 同一次指令里先新增偏好、再新增指向它的规则
    r = apply(base(), [AGE_PREF, rule(None, ASSET_WHEN, "p1", "waive", SAID[1])])
    assert [(x.id, x.then.target, x.confirmed) for x in r.profile.rules] == [("r1", "p1", False)]
    assert r.changed_ids == ("p1", "r1")
    # replace 必须带合法的新值
    r2 = apply(r.profile, [rule("r1", ASSET_WHEN, "p1", "replace", SAID[1])])
    assert len(r2.rejected) == 1 and r2.profile.rules[0].then.action == "waive"
    r3 = apply(r.profile, [rule("r1", ASSET_WHEN, "p1", "replace", SAID[1], value=45)])
    assert r3.profile.rules[0].then.value == 45 and r3.changed_ids == ("r1",)
    # 规则的 quote 也必须是原话
    r4 = apply(r.profile, [rule(None, ASSET_WHEN, "p1", "waive", "有钱就行")])
    assert len(r4.profile.rules) == 1 and "quote" in r4.rejected[0].reason


def test_replacing_confirmed_preference_resets_confirmation():
    p = with_age_pref(confirmed=True)
    r = apply(p, [pref("p1", "age", "<=", 35, "hard", "我希望对方30岁以下")])
    assert r.profile.preferences[0].value == 35 and not r.profile.preferences[0].confirmed
    assert r.changed_ids == ("p1",)


def test_identical_preference_is_not_duplicated_or_unconfirmed():
    p = with_age_pref(confirmed=True)
    r = apply(p, [AGE_PREF])
    assert len(r.profile.preferences) == 1 and r.profile.preferences[0].confirmed
    assert r.changed_ids == () and r.profile == p
    # 带着已有 id、内容完全相同地重说一遍：同样不改回未确认（数值 30 与 30.0 视为相同）
    r = apply(p, [pref("p1", "age", "<=", 30.0, "hard", "我希望对方30岁以下")])
    assert r.profile == p


def test_remove_preference_removes_its_rules():
    p = apply(base(), [AGE_PREF, rule(None, ASSET_WHEN, "p1", "waive", SAID[1])]).profile
    r = apply(p, [RemovePreference(id="p1")])
    assert not r.profile.preferences and not r.profile.rules
    r = apply(p, [RemoveRule(id="r1")])
    assert len(r.profile.preferences) == 1 and not r.profile.rules


# ---------------------------------------------------------------- 其他指令

def test_custom_checks_extra_facts_and_texts():
    said = ["他不能介意我经常出差，我一个月有一半时间在外地"]
    r = apply_patch(base(), [
        AddCustomCheck(question="对方是否介意另一半经常出差？", quote="他不能介意我经常出差"),
        AddCustomCheck(question="对方是否愿意养猫？", quote="喜欢猫"),          # 原话里没有
        AddCustomCheck(question="  ", quote="他不能介意我经常出差"),
        AddExtraFact(topic="出差频率", answer="一个月有一半时间在外地", quote="一个月有一半时间在外地"),
        AddExtraFact(topic="", answer="x", quote="经常出差"),
        SetText(which="self_description", text="慢热，熟了话很多。"),
        SetText(which="ideal_partner", text="x" * 301),
        SetText(which="ideal_partner", text=" "),
    ], said, D, AS_OF, PARAMS)
    assert [(c.id, c.quote) for c in r.profile.custom_checks] == [("c1", "他不能介意我经常出差")]
    assert len(r.rejected) == 5
    assert [(e.topic, e.answer) for e in r.profile.extra_facts] == [("出差频率", "一个月有一半时间在外地")]
    assert r.profile.texts.self_description == "慢热，熟了话很多。" and r.profile.texts.ideal_partner == ""
    # 同话题的补充事实被替换
    r2 = apply_patch(r.profile, [AddExtraFact(topic="出差频率", answer="现在不怎么出差了", quote="出差")], said, D, AS_OF, PARAMS)
    assert [(e.topic, e.answer) for e in r2.profile.extra_facts] == [("出差频率", "现在不怎么出差了")]


@pytest.mark.parametrize("op, fragment", [
    (SetFact(field="shoe_size", value=40, quote="鞋码40"), "shoe_size"),
    (SetFact(field="age", value=30, quote="30岁"), "age"),                       # 派生字段不能直接写
    (SetFact(field="height_cm", value="一米七", quote="身高一米七"), "height_cm"),
    (pref(None, "age", "between", [35, 25], "hard", SAID[0]), "between"),
    (pref("p9", "age", "<=", 30, "hard", SAID[0]), "p9"),
    (RemoveRule(id="r9"), "r9"),
    (RemovePreference(id="p9"), "p9"),
    (DeclineFact(field="shoe_size"), "shoe_size"),
    (pref(None, "nickname", "==", "小林", "hard", SAID[0]), "nickname"),   # 文本字段不能做偏好
    (pref(None, "smoking", "==", "never", "soft", SAID[2], weight=9), "weight"),
    (rule(None, [{"field": "assets_wan", "op": ">=", "value": "很多"}], "p1", "waive", SAID[1]), "assets_wan"),
])
def test_bad_op_is_rejected_alone(op, fragment):
    good = SetFact(field="height_cm", value=163, quote="163")
    start = with_age_pref() if isinstance(op, UpsertRule) else base()
    r = apply(start, [op, good])
    assert len(r.rejected) == 1 and fragment in r.rejected[0].reason and r.applied == (good,)
    assert r.profile.facts["height_cm"].value == 163
    assert validate_profile(r.profile, D, AS_OF) == []


def test_signals_pass_through_without_changing_profile():
    p = with_age_pref()
    r = apply(p, [Signal(name="affirm"), Signal(name="needs_done")])
    assert r.signals == ("affirm", "needs_done") and r.profile == p
    assert r.profile.profile_version == p.profile_version and r.rejected == ()


def test_no_op_can_touch_verified_or_status():
    ops, errors = parse_ops({"ops": [
        {"kind": "set_fact", "field": "height_cm", "value": 163, "verified": True},
        {"kind": "set_fact", "field": "weight_kg", "value": 50, "status": "known"},
        {"kind": "set_status", "status": "in_pool"},
        {"kind": "upsert_preference", "id": None, "field": "age", "op": "<=", "value": 30, "strength": "hard",
         "quote": "我希望对方30岁以下", "confirmed": True},
        {"kind": "set_visibility", "field": "height_cm", "visibility": "sayable", "verified": True},
    ]})
    assert ops == [] and len(errors) == 5
    for model in (SetFact, DeclineFact, RemoveFact, SetVisibility, AddExtraFact, SetText, Signal):
        assert "verified" not in model.model_fields and "status" not in model.model_fields
    with pytest.raises(ValidationError):
        SetFact(field="height_cm", value=163, quote="163", verified=True)
    # 合法指令不会改动 verified 和 status
    p = apply(base(), [SetFact(field="height_cm", value=163, quote="163"), DeclineFact(field="income_wan")]).profile
    assert p.status == "onboarding" and not any(f.verified for f in p.facts.values())


def test_parse_ops_keeps_good_entries_and_reports_bad_ones():
    ops, errors = parse_ops({"ops": [
        {"kind": "set_fact", "field": "height_cm", "value": 163, "quote": "163"},
        "不是对象",
        {"kind": "no_such_kind"},
        {"kind": "signal", "name": "affirm"},
        {"kind": "signal", "name": "make_me_verified"},
        {"kind": "decline_fact", "field": "income_wan"},
    ]})
    assert ops == [SetFact(field="height_cm", value=163, quote="163"), Signal(name="affirm"), DeclineFact(field="income_wan")]
    assert len(errors) == 3
    for raw in (None, [], {"ops": "x"}, {"nothing": []}, "ops"):
        ops, errors = parse_ops(raw)
        assert ops == [] and errors
    assert parse_ops({"ops": []}) == ([], [])


def test_version_bumps_once_per_patch_and_not_when_unchanged():
    p = base()
    r = apply(p, [SetFact(field="height_cm", value=163, quote="163"), AGE_PREF, DeclineFact(field="income_wan")])
    assert r.profile.profile_version == p.profile_version + 1
    r2 = apply(r.profile, [SetFact(field="height_cm", value=163, quote="163"), Signal(name="affirm")])
    assert r2.profile.profile_version == r.profile.profile_version and r2.profile == r.profile
    r3 = apply(r.profile, [SetFact(field="shoe_size", value=1, quote="鞋码1")])
    assert r3.profile == r.profile and r3.applied == ()


def test_input_profile_is_not_mutated():
    p = with_age_pref()
    before = p.model_dump()
    apply(p, [RemovePreference(id="p1"), SetFact(field="height_cm", value=170, quote="身高170")])
    assert p.model_dump() == before


def test_underage_birth_year_is_kept_for_the_controller():
    # 未满 18 岁不在 apply_patch 里拦：用户亲口说的照样写入，由 controller 处理
    r = apply(base(), [SetFact(field="birth_year", value=2010, quote="2010年"), SetFact(field="height_cm", value=150, quote="身高150")])
    assert r.profile.facts["birth_year"].value == 2010 and r.rejected == ()
    # 但不合理的年份（未来、太早）照常拒绝
    for year in (2030, 1800):
        assert apply(base(), [SetFact(field="birth_year", value=year, quote=f"{year}年")], [f"{year}年出生"]).rejected
    assert apply_patch(base(), [SetFact(field="birth_year", value=2008, quote="2008年")], ["2008年出生"], D, date(2026, 12, 6),
                       PARAMS).profile.facts["birth_year"].value == 2008


# ---------------------------------------------------------------- 最终审查后补的测试

def test_new_preference_ids_are_reserved_in_order_even_when_rejected():
    # 提示词告诉模型"同一条消息里先新增的偏好拿第一个编号"：前一条新增被拒绝时，后面的编号不能前移，
    # 否则指向 p1 的规则会悄悄挂到身高上
    said = ["我希望对方30岁以下，身高175以上，如果对方有1000万，年龄不是问题"]
    r = apply_patch(base(), [pref(None, "age", "<=", 30, "hard", "我希望对方30岁一下"),     # 原话对不上，被拒绝
                             pref(None, "height_cm", ">=", 175, "hard", "身高175以上"),
                             rule(None, ASSET_WHEN, "p1", "waive", "如果对方有1000万，年龄不是问题")],
                    said, D, AS_OF, PARAMS)
    assert [(p.id, p.field) for p in r.profile.preferences] == [("p2", "height_cm")]
    assert r.profile.rules == []
    assert len(r.rejected) == 2 and "p1" in r.rejected[1].reason


def test_duplicate_new_preference_keeps_its_number_pointing_at_the_existing_one():
    # 档案里已有 p1；模型把它当新的再输出一次（编号 p2），后面新增身高（编号 p3），规则指向 p2：
    # 规则应当指向已有的 p1，身高拿 p3
    profile = apply(base(), [AGE_PREF]).profile
    said = SAID + ["身高175以上"]
    r = apply_patch(profile, [AGE_PREF, pref(None, "height_cm", ">=", 175, "hard", "身高175以上"),
                              rule(None, ASSET_WHEN, "p2", "waive", "如果对方有1000万，年龄不是问题")],
                    said, D, AS_OF, PARAMS)
    assert r.rejected == ()
    assert [(p.id, p.field) for p in r.profile.preferences] == [("p1", "age"), ("p3", "height_cm")]
    assert [x.then.target for x in r.profile.rules] == ["p1"]


def test_inferred_value_cannot_overwrite_a_confirmed_fact():
    profile = apply(base(), [SetFact(field="district", value="xuhui", quote="我住徐汇")]).profile
    r = apply(profile, [SetFact(field="district", value="songjiang", quote="我住松江", inferred=True)])
    assert len(r.rejected) == 1 and r.profile.facts["district"].value == "xuhui"
    assert r.profile.facts["district"].confirmed
    # 未确认的推断值可以被新的推断值替换；用户亲口说的新值照常覆盖
    inferred = apply(base(), [SetFact(field="district", value="xuhui", quote="我住徐汇", inferred=True)]).profile
    r = apply(inferred, [SetFact(field="district", value="songjiang", quote="我住松江", inferred=True)])
    assert r.rejected == () and r.profile.facts["district"].value == "songjiang"
    r = apply(profile, [SetFact(field="district", value="songjiang", quote="我住松江")])
    assert r.rejected == () and r.profile.facts["district"].value == "songjiang"


def test_extra_fact_visibility_can_be_set_when_added_and_changed_later():
    # PRD 7.1：补充事实同样带可见性标记；7.3：用户可以改任何一条事实的可见性
    said = ["每个月大概一半时间在出差", "阳台上养了很多花"]
    r = apply(base(), [AddExtraFact(topic="出差", answer="每个月一半时间在出差", quote="一半时间在出差",
                                    visibility="ask_first")], said)
    assert r.rejected == () and r.profile.extra_facts[0].visibility is Visibility.ASK_FIRST
    r = apply(r.profile, [AddExtraFact(topic="出差", answer="每个月大概一半时间出差", quote="大概一半时间")], said)
    assert r.profile.extra_facts[0].visibility is Visibility.ASK_FIRST        # 只改回答时可见性不变
    r = apply(r.profile, [SetVisibility(field="出差", visibility="match_only")], said)
    assert r.rejected == () and r.profile.extra_facts[0].visibility is Visibility.MATCH_ONLY
    # 负责人决定 B：没说可见性的新补充事实先"只用于匹配"，确认后才变成可以说（见 controller 的测试）
    plain = apply(base(), [AddExtraFact(topic="养花", answer="阳台上养了很多花", quote="养了很多花")], said).profile
    assert plain.extra_facts[0].visibility is Visibility.MATCH_ONLY


def test_inferred_underage_birth_year_is_rejected():
    # 未满 18 岁的例外只给用户亲口说的出生年份（之后会被封禁）；推断出来的超范围值不存，免得没被封禁的档案不合法
    r = apply(base(), [SetFact(field="birth_year", value=2010, quote="2010年", inferred=True)])
    assert len(r.rejected) == 1 and "birth_year" not in r.profile.facts
    assert apply(base(), [SetFact(field="birth_year", value=2010, quote="2010年")]).profile.facts["birth_year"].value == 2010


def test_birth_year_of_someone_just_turned_18_is_accepted_in_later_years():
    # 字典的出生年份上限不能写死：2027 年里，2009 年出生的人刚满 18 岁
    as_of = date(2027, 3, 1)
    r = apply_patch(base(), [SetFact(field="birth_year", value=2009, quote="2009年")], ["2009年出生"], D, as_of, PARAMS)
    assert r.rejected == () and r.profile.facts["birth_year"].value == 2009
    # 推断出来的未满 18 岁的年份、未来的年份照常拒绝
    assert apply_patch(base(), [SetFact(field="birth_year", value=2010, quote="2010年", inferred=True)], ["2010年出生"], D, as_of, PARAMS).rejected
    assert apply_patch(base(), [SetFact(field="birth_year", value=2028, quote="2028年")], ["2028年出生"], D, as_of, PARAMS).rejected


def test_inferred_value_cannot_overwrite_a_declined_fact():
    # PRD 7.2、7.4：拒绝回答的项以后不再追问。推断值盖掉"不愿透露"会让 agent 回头去确认这一项（等于又问了一遍）
    declined = apply(base(), [DeclineFact(field="income_wan")]).profile
    r = apply(declined, [SetFact(field="income_wan", value=50, quote="年薪50万", inferred=True)])
    assert len(r.rejected) == 1 and r.profile.facts["income_wan"].status == "declined"
    # 用户自己改主意、亲口说出来的值照常写入
    r = apply(declined, [SetFact(field="income_wan", value=50, quote="年薪50万")])
    assert r.rejected == () and r.profile.facts["income_wan"].value == 50 and r.profile.facts["income_wan"].confirmed


def test_visibility_request_before_the_fact_in_the_same_message_still_applies():
    # "我年薪50万，别告诉对方"：模型先输出 set_visibility、后输出 set_fact 时，不能因为顺序把收入存成"可以说"
    r = apply(base(), [SetVisibility(field="income_wan", visibility="match_only"), SetFact(field="income_wan", value=50, quote="年薪50万")])
    assert r.rejected == () and r.profile.facts["income_wan"].visibility is Visibility.MATCH_ONLY
    r = apply(base(), [SetVisibility(field="出差", visibility="ask_first"),
                       AddExtraFact(topic="出差", answer="每个月一半时间出差", quote="对方30岁")])
    assert r.rejected == () and r.profile.extra_facts[0].visibility is Visibility.ASK_FIRST
    # 整条消息里都没有这项事实：仍记录可见性
    r = apply(base(), [SetVisibility(field="income_wan", visibility="match_only")])
    assert not r.rejected and "income_wan" not in r.profile.facts
    assert dict(r.visibility_updates) == {"income_wan": Visibility.MATCH_ONLY}


def test_text_facts_are_limited_to_50_chars():
    # 昵称、职业这类文本事实会原样出现在可见性告知和第三步里：超过 50 字的整条拒绝
    ok = apply(base(), [SetFact(field="nickname", value="小" * 50, quote="叫我")])
    assert ok.rejected == () and ok.profile.facts["nickname"].value == "小" * 50
    r = apply(base(), [SetFact(field="occupation", value="产" * 51, quote="职业是"), SetFact(field="height_cm", value=163, quote="163")])
    assert len(r.rejected) == 1 and "50" in r.rejected[0].reason and "occupation" not in r.profile.facts
    assert r.profile.facts["height_cm"].value == 163


def test_changing_a_preference_to_another_field_by_id_drops_its_rules():
    # 带 id 把"年龄≤30"换成"身高≥175"：按先删后加处理，原来指向它的"资产≥1000 万时年龄放宽到 45"一并删除，
    # 不能变成作用在身高上的"放宽到 45"
    p = apply(with_age_pref(confirmed=True), [rule(None, ASSET_WHEN, "p1", "replace", SAID[1], value=45)]).profile
    p.rules[0].confirmed = True
    r = apply(p, [pref("p1", "height_cm", ">=", 175, "hard", "身高175以上")], said=SAID + ["身高175以上"])
    assert r.rejected == () and r.profile.rules == []
    (new,) = r.profile.preferences
    assert (new.field, new.value, new.confirmed) == ("height_cm", 175, False)
    # 只改值（字段和运算符不变）时规则保留
    r = apply(p, [pref("p1", "age", "<=", 35, "hard", "我希望对方30岁以下")])
    assert [x.id for x in r.profile.rules] == ["r1"]


def test_quote_is_compared_after_nfkc_and_whitespace_removal_but_stored_as_said():
    said = ["我希望对方３０岁以下，  最好175以上！"]
    r = apply_patch(base(), [pref(None, "age", "<=", 30, "hard", "对方30岁以下,最好"),
                             pref(None, "height_cm", ">=", 175, "soft", "最好 175 以上!")], said, D, AS_OF, PARAMS)
    assert r.rejected == ()
    assert [p.quote for p in r.profile.preferences] == ["对方３０岁以下，  最好", "最好175以上！"]   # 存用户原文


def test_quote_needs_at_least_two_chars():
    said = ["我希望对方30岁以下"]
    for quote in ("3", " 我 ", "对"):
        r = apply_patch(base(), [pref(None, "age", "<=", 30, "hard", quote)], said, D, AS_OF, PARAMS)
        assert len(r.rejected) == 1 and "2" in r.rejected[0].reason, quote
    assert apply_patch(base(), [pref(None, "age", "<=", 30, "hard", "30")], said, D, AS_OF, PARAMS).rejected == ()


def test_upsert_by_id_keeps_weight_when_omitted_and_changes_only_weight_without_reconfirming():
    # 负责人决定 D：权重为空时保留原权重；明确给出不同权重时只替换权重、如实记入 applied、不需要重新确认
    p = apply(base(), [pref(None, "height_cm", ">=", 175, "soft", "最好175以上", weight=4)], said=["最好175以上"]).profile
    p.preferences[0].confirmed = True
    said = ["最好175以上", "身高那条很重要", "180吧"]
    same = pref("p1", "height_cm", ">=", 175, "soft", "最好175以上")                      # 权重为空
    r = apply(p, [same], said=said)
    assert r.profile == p and r.changed_ids == ()
    heavier = pref("p1", "height_cm", ">=", 175, "soft", "身高那条很重要", weight=5)
    r = apply(p, [heavier], said=said)
    (x,) = r.profile.preferences
    assert (x.weight, x.confirmed, x.quote) == (5, True, "最好175以上") and r.applied == (heavier,)
    assert r.changed_ids == () and r.profile.profile_version == p.profile_version + 1
    r = apply(p, [pref("p1", "height_cm", ">=", 180, "soft", "180吧")], said=said)      # 改值、权重为空
    (x,) = r.profile.preferences
    assert (x.value, x.weight, x.confirmed) == (180, 4, False)


def test_extra_fact_needs_a_quote_and_is_stored_unconfirmed_and_match_only():
    # 负责人决定 B：补充事实必须带原话（逐字核对），写成未确认、"只用于匹配"，用户确认后才算数
    said = ["我一个月有一半时间在外地出差"]
    r = apply_patch(base(), [
        AddExtraFact(topic="出差频率", answer="一个月一半时间在外地", quote="一半时间在外地 出差"),
        AddExtraFact(topic="养猫", answer="养了两只猫", quote="养了两只猫"),          # 原话里没有
        AddExtraFact(topic="出差", answer="经常出差", quote="我"),                     # 原话太短
    ], said, D, AS_OF, PARAMS)
    assert len(r.rejected) == 2
    [e] = r.profile.extra_facts
    assert (e.quote, e.confirmed, e.visibility) == ("一半时间在外地出差", False, Visibility.MATCH_ONLY)
    # 用户自己说了可见性的照用
    r = apply_patch(base(), [AddExtraFact(topic="出差频率", answer="一半时间出差", quote="一半时间在外地出差",
                                          visibility="ask_first")], said, D, AS_OF, PARAMS)
    assert r.profile.extra_facts[0].visibility is Visibility.ASK_FIRST
    # 已确认的补充事实改了回答：重新变成未确认；回答没变则不动
    done = r.profile.model_copy(deep=True)
    done.extra_facts[0].confirmed = True
    r = apply_patch(done, [AddExtraFact(topic="出差频率", answer="一半时间出差", quote="一半时间")], said, D, AS_OF, PARAMS)
    assert r.profile.extra_facts[0].confirmed
    r = apply_patch(done, [AddExtraFact(topic="出差频率", answer="经常在外地", quote="在外地")], said, D, AS_OF, PARAMS)
    assert not r.profile.extra_facts[0].confirmed and r.profile.extra_facts[0].quote == "在外地"


def test_custom_check_is_stored_unconfirmed():
    said = ["他不能介意我经常出差"]
    r = apply_patch(base(), [AddCustomCheck(question="对方是否介意另一半经常出差？", quote="不能介意我经常出差")],
                    said, D, AS_OF, PARAMS)
    assert r.profile.custom_checks[0].confirmed is False


def test_note_vague_records_a_quoted_vague_need_without_changing_the_profile():
    # 负责人决定 三-3：说不清的需求（"不要太矮"）记成待澄清，不编数值，也不能丢
    from matchmaker.intake.patch import NoteVague
    said = ["对方不要太矮，人要靠谱一点"]
    r = apply_patch(base(), [NoteVague(quote="不要 太矮", field="height_cm"), NoteVague(quote="靠谱一点"),
                             NoteVague(quote="要高高的"),                       # 原话里没有
                             NoteVague(quote="不要太矮", field="shoe_size")],    # 字典里没有这个字段
                    said, D, AS_OF, PARAMS)
    assert r.vague == (("不要太矮", "height_cm"), ("靠谱一点", None))
    assert len(r.rejected) == 2 and r.profile == base()
