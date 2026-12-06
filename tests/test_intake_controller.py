"""流程控制（计划 Task 3）：absorb 和 next_goal 两张表逐行测试。用脚本化的 PatchResult 逐轮喂入，不调用模型。"""

from datetime import date

from matchmaker.intake.controller import absorb, next_goal
from matchmaker.intake.params import IntakeParams
from matchmaker.dictionary import Visibility
from matchmaker.intake.patch import (
    AddCustomCheck,
    AddExtraFact,
    DeclineFact,
    RemoveFact,
    RemovePreference,
    SetFact,
    SetText,
    Signal,
    apply_patch,
)
from matchmaker.intake.state import Goal, IntakeState, Turn
from matchmaker.intake.texts import readback_text
from matchmaker.profile import ExtraFact, Fact, Preference, Profile, Rule, Texts, pool_entry_gaps, validate_profile
from tests.intake_helpers import AS_OF, D, PARAMS, REQUIRED_VALUES, pref, rule

ASK_AT_INTAKE = [k for k, fd in D.fields.items() if fd.ask_at_intake]
REQUIRED = [k for k, fd in D.fields.items() if fd.required_for_pool]
ASSET_WHEN = [{"field": "assets_wan", "op": ">=", "value": 1000}]
VALUES = {**REQUIRED_VALUES, "weight_kg": 50, "income_wan": 30, "assets_wan": 200}
TEXTS = Texts(self_description="慢热，熟了以后话很多，周末喜欢做饭。", ideal_partner="情绪稳定，愿意沟通。")


def sig(*names):
    return [Signal(name=n) for n in names]


def step(state: IntakeState, text: str, *ops, params: IntakeParams = PARAMS, **kw):
    """模拟一轮：记入用户消息 → apply_patch → absorb → next_goal，返回 (新状态, Goal)。"""
    state = state.model_copy(deep=True)
    state.transcript.append(Turn(role="user", content=text))
    said = [t.content for t in state.transcript if t.role == "user"]
    result = apply_patch(state.profile, list(ops), said, D, AS_OF, params)
    assert result.rejected == (), result.rejected
    state = absorb(state, result, D, AS_OF, params)
    state, goal = next_goal(state, D, AS_OF, params, **kw)
    state.transcript.append(Turn(role="agent", content=goal.content or goal.kind))
    return state, goal


def start() -> tuple[IntakeState, Goal]:
    return next_goal(IntakeState(profile=Profile(user_id="u1")), D, AS_OF, PARAMS)


def profile_with(prefs=(), rules=(), facts=None, texts=None) -> Profile:
    data = {k: Fact(value=v) for k, v in REQUIRED_VALUES.items()}
    data.update(facts or {})
    return Profile(user_id="u1", facts=data, preferences=list(prefs), rules=list(rules), texts=texts or Texts())


def at(stage, profile, awaiting=None, history=(), **kw) -> IntakeState:
    """某个阶段中途的状态：默认基本信息已经问完。history 是之前说过的用户原话。"""
    kw.setdefault("asked_facts", list(ASK_AT_INTAKE))
    transcript = [Turn(role="agent", content="……")]
    for text in history:
        transcript += [Turn(role="user", content=text), Turn(role="agent", content="……")]
    return IntakeState(profile=profile, stage=stage, awaiting=awaiting, transcript=transcript, **kw)


def P(id, field, op, value, strength="hard", confirmed=True, weight=None, quote="原话"):
    if strength == "soft" and weight is None:
        weight = 3
    return Preference(id=id, field=field, op=op, value=value, strength=strength, weight=weight, quote=quote,
                      confirmed=confirmed)


def R(id, target, action="waive", value=None, confirmed=True, quote="原话"):
    return Rule(id=id, when=ASSET_WHEN, then={"target": target, "action": action, "value": value}, quote=quote,
                confirmed=confirmed)


# ================================================================ 完整流程

def test_happy_path_goal_sequence():
    s, g = start()
    kinds = [g.kind]
    s, g = step(s, "你好呀")
    kinds.append(g.kind)
    while g.kind == "ask_fact":
        value = VALUES[g.field]
        s, g = step(s, f"我是{value}", SetFact(field=g.field, value=value, quote=f"我是{value}"))
        kinds.append(g.kind)
    s, g = step(s, "我希望对方30岁以下，最好175以上",
                pref(None, "age", "<=", 30, "hard", "我希望对方30岁以下"),
                pref(None, "height_cm", ">=", 175, "soft", "最好175以上"))
    kinds.append(g.kind)
    assert g.ids == ["p1", "p2"]
    s, g = step(s, "对", *sig("affirm"))
    kinds.append(g.kind)
    s, g = step(s, "最好不抽烟，住徐汇或者静安更好，没别的了",
                pref(None, "smoking", "==", "never", "soft", "最好不抽烟"),
                pref(None, "district", "in", ["xuhui", "jingan"], "soft", "住徐汇或者静安更好"), *sig("needs_done"))
    kinds.append(g.kind)
    s, g = step(s, "对的", *sig("affirm"))
    kinds.append(g.kind)
    assert g.ids == ["p1"] and "31 岁" in g.content
    s, g = step(s, "不行，必须30以下", *sig("firm"))
    kinds.append(g.kind)
    while g.kind == "tradeoff":
        s, g = step(s, "A", *sig("choose_a"))
        kinds.append(g.kind)
    assert "年龄不超过 30" in g.content and s.readback_version == s.profile.profile_version
    s, g = step(s, "对", *sig("affirm"))
    kinds.append(g.kind)
    # 引擎起草两段文字后，经 apply_patch 写入
    result = apply_patch(s.profile, [SetText(which="self_description", text=TEXTS.self_description),
                                     SetText(which="ideal_partner", text=TEXTS.ideal_partner)], [], D, AS_OF, PARAMS)
    s, g = next_goal(absorb(s, result, D, AS_OF, PARAMS), D, AS_OF, PARAMS)
    kinds.append(g.kind)
    assert TEXTS.self_description in g.content
    s, g = step(s, "可以", *sig("affirm"))
    kinds.append(g.kind)
    s, g = step(s, "好的", *sig("affirm"))
    kinds.append(g.kind)
    s = s.model_copy(update={"photo_count": 1})
    s, g = step(s, "传好了")
    kinds.append(g.kind)

    assert kinds == (["greet"] + ["ask_fact"] * (len(REQUIRED) + 3)
                     + ["ask_needs", "confirm_items", "ask_needs", "confirm_items", "probe_hard"]
                     + ["tradeoff"] * 3
                     + ["readback", "draft_texts", "confirm_texts", "visibility_notice", "upload_photo", "done"])
    assert s.stage == "done" and s.ready_for_pool and s.texts_confirmed and s.notice_acked
    assert validate_profile(s.profile, D, AS_OF) == [] and pool_entry_gaps(s.profile, D, 1) == []
    assert all(p.confirmed for p in s.profile.preferences)
    assert [p.weight for p in s.profile.preferences if p.strength == "soft"] == [5, 3, 1]
    assert s.awaiting == g and s.profile.status == "onboarding"


def test_first_questions_follow_dictionary_order_nickname_first():
    s, g = start()
    assert g.kind == "greet"
    s, g = step(s, "嗨")
    asked = [g.field]
    while g.kind == "ask_fact":
        s, g = step(s, f"我是{VALUES[g.field]}", SetFact(field=g.field, value=VALUES[g.field], quote=f"我是{VALUES[g.field]}"))
        asked.append(g.field)
    assert asked[:-1] == REQUIRED + ASK_AT_INTAKE and asked[0] == "nickname"
    assert s.asked_facts == REQUIRED + ASK_AT_INTAKE and s.stage == "needs"


def test_known_facts_are_not_asked_again():
    # 用户在回答昵称时顺带说了年龄和身高 → 不再问这两项；主动说了收入 → 也不问收入
    s, g = start()
    s, g = step(s, "你好")
    assert g.field == "nickname"
    s, g = step(s, "叫我小林，96年的，163，年薪30万", SetFact(field="nickname", value="小林", quote="小林"),
                SetFact(field="birth_year", value=1996, quote="96年"), SetFact(field="height_cm", value=163, quote="163"),
                SetFact(field="income_wan", value=30, quote="年薪30万"))
    asked = []
    while g.kind == "ask_fact":
        asked.append(g.field)
        s, g = step(s, f"我是{VALUES[g.field]}", SetFact(field=g.field, value=VALUES[g.field], quote=f"我是{VALUES[g.field]}"))
    assert not {"nickname", "birth_year", "height_cm", "income_wan"} & set(asked)
    assert asked == [k for k in REQUIRED + ASK_AT_INTAKE if k not in ("nickname", "birth_year", "height_cm",
                                                                       "income_wan")]
    assert g.kind == "ask_needs"


def test_answering_a_different_question_still_counts_and_reasks_missing_required():
    # 问身高时用户答了学历：学历记下，身高还会再问
    s = at("basics", profile_with(facts={}), asked_facts=[])
    s.profile.facts.pop("height_cm")
    s.profile.facts.pop("education")
    s, g = next_goal(s, D, AS_OF, PARAMS)
    assert (g.kind, g.field) == ("ask_fact", "height_cm")
    s, g = step(s, "我是本科", SetFact(field="education", value="bachelor", quote="本科"))
    assert (g.kind, g.field) == ("ask_fact", "height_cm") and s.profile.facts["education"].value == "bachelor"


# ================================================================ absorb 表

def test_confirm_items_affirm_confirms_only_untouched_ids():
    p = profile_with(prefs=[P("p1", "age", "<=", 30, confirmed=False),
                            P("p2", "height_cm", ">=", 175, "soft", confirmed=False)],
                     facts={"has_pet": Fact(value=True, confirmed=False)})
    s = at("needs", p, awaiting=Goal(kind="confirm_items", ids=["p1", "p2", "has_pet"]))
    s, g = step(s, "对，不过年龄改成35以下吧", *sig("affirm"),
                pref("p1", "age", "<=", 35, "hard", "年龄改成35以下"))
    prefs = {x.id: x for x in s.profile.preferences}
    assert not prefs["p1"].confirmed and prefs["p1"].value == 35 and prefs["p2"].confirmed
    assert s.profile.facts["has_pet"].confirmed
    assert g.kind == "confirm_items" and g.ids == ["p1"] and "年龄不超过 35" in g.content


def test_confirm_items_affirm_does_not_confirm_items_not_asked_about():
    p = profile_with(prefs=[P("p1", "age", "<=", 30, confirmed=False), P("p2", "smoking", "==", "never",
                                                                         confirmed=False)])
    s = at("needs", p, awaiting=Goal(kind="confirm_items", ids=["p1"]))
    s, g = step(s, "对", *sig("affirm"))
    assert [x.confirmed for x in s.profile.preferences] == [True, False]
    assert g.kind == "confirm_items" and g.ids == ["p2"]


def test_confirm_items_deny_removes_pending_and_their_rules():
    p = profile_with(prefs=[P("p1", "age", "<=", 30, confirmed=False), P("p2", "height_cm", ">=", 170),
                            P("p3", "smoking", "==", "never", confirmed=False)],
                     rules=[R("r1", "p1", confirmed=True), R("r2", "p2", confirmed=False)],
                     facts={"has_pet": Fact(value=True, confirmed=False), "has_car": Fact(value=True)})
    s = at("needs", p, awaiting=Goal(kind="confirm_items", ids=["p1", "r2", "has_pet"]))
    s, g = step(s, "不对", *sig("deny"))
    assert [x.id for x in s.profile.preferences] == ["p2", "p3"]
    assert s.profile.rules == []                       # r1 指向被删的 p1；r2 本身被否认
    assert "has_pet" not in s.profile.facts and "has_car" in s.profile.facts
    assert g.kind == "confirm_items" and g.ids == ["p3"]


def test_confirm_items_deny_keeps_item_corrected_in_the_same_message():
    p = profile_with(prefs=[P("p1", "age", "<=", 30, confirmed=False)])
    s = at("needs", p, awaiting=Goal(kind="confirm_items", ids=["p1"]))
    s, g = step(s, "不对，是35岁以下", *sig("deny"), pref("p1", "age", "<=", 35, "hard", "35岁以下"))
    assert [(x.id, x.value, x.confirmed) for x in s.profile.preferences] == [("p1", 35, False)]
    assert g.kind == "confirm_items" and g.ids == ["p1"]


def test_confirm_items_order_and_cap():
    p = profile_with(prefs=[P(f"p{i}", "height_cm", ">=", 160 + i, confirmed=False) for i in range(1, 4)],
                     rules=[R("r1", "p1", confirmed=False)], facts={"has_pet": Fact(value=True, confirmed=False)})
    s, g = next_goal(at("needs", p), D, AS_OF, PARAMS)
    assert g.ids == ["p1", "p2", "p3"]
    s, g = step(s, "对", *sig("affirm"))
    assert g.ids == ["r1", "has_pet"]
    s, g = step(s, "对", *sig("affirm"))
    assert g.kind == "ask_needs"


def test_probe_flexible_downgrades_with_weight_4_and_stays_confirmed():
    s = at("confirm", profile_with(prefs=[P("p1", "age", "<=", 30)]))
    s, g = next_goal(s, D, AS_OF, PARAMS)
    assert g.kind == "probe_hard" and g.ids == ["p1"] and g.content == (
        "如果有个人各方面都合适，但是 31 岁，你愿意认识吗？")
    version = s.profile.profile_version
    s, g = step(s, "那也可以", *sig("flexible"))
    p1 = s.profile.preferences[0]
    assert (p1.strength, p1.weight, p1.confirmed) == ("soft", PARAMS.downgraded_weight, True)
    assert s.probed == ["p1"] and s.profile.profile_version == version + 1
    assert g.kind == "readback"


def test_probe_firm_keeps_hard():
    s, g = next_goal(at("confirm", profile_with(prefs=[P("p1", "age", "<=", 30), P("p2", "height_cm", ">=", 175)])),
                     D, AS_OF, PARAMS)
    s, g = step(s, "不行", *sig("firm"))
    assert s.profile.preferences[0].strength == "hard" and s.probed == ["p1"]
    assert g.kind == "probe_hard" and g.ids == ["p2"] and "174" in g.content
    s, g = step(s, "也不行", *sig("firm"))
    assert g.kind == "readback" and s.probed == ["p1", "p2"]


def test_probe_without_answer_asks_again():
    s, g = next_goal(at("confirm", profile_with(prefs=[P("p1", "age", "<=", 30)])), D, AS_OF, PARAMS)
    s, g = step(s, "你猜")
    assert g.kind == "probe_hard" and g.ids == ["p1"] and s.probed == []


def test_hard_condition_without_example_is_marked_probed_directly():
    s = at("confirm", profile_with(prefs=[P("p1", "interests", "contains_any", ["hiking"]), P("p2", "age", "<=", 30)]))
    s, g = next_goal(s, D, AS_OF, PARAMS)
    assert g.kind == "probe_hard" and g.ids == ["p2"] and s.probed == ["p1"]


def test_waive_rule_is_clarified_once():
    base_prefs = [P("p1", "age", "<=", 30)]
    # 回答"完全不限"
    s = at("confirm", profile_with(prefs=base_prefs, rules=[R("r1", "p1", quote="有1000万，年龄不是问题")]),
           probed=["p1"])
    s, g = next_goal(s, D, AS_OF, PARAMS)
    assert g.kind == "clarify_rule" and g.ids == ["r1"] and "有1000万，年龄不是问题" in g.content
    assert "完全不限" in g.content
    s, g = step(s, "完全不限", *sig("no_limit"))
    assert s.clarified_rules == ["r1"] and g.kind == "readback"
    # 回答一个边界：规则被改成 replace，记为已澄清，新值仍需确认
    s = at("confirm", profile_with(prefs=base_prefs, rules=[R("r1", "p1", quote="有1000万，年龄不是问题")]),
           probed=["p1"], history=["不过如果对方有1000万，年龄不是问题"])
    s, g = next_goal(s, D, AS_OF, PARAMS)
    s, g = step(s, "那也别超过45吧", rule("r1", ASSET_WHEN, "p1", "replace", "有1000万，年龄不是问题", value=45))
    assert s.clarified_rules == ["r1"] and g.kind == "confirm_items" and g.ids == ["r1"]
    s, g = step(s, "对", *sig("affirm"))
    assert g.kind == "readback"
    # 没有回答：再问一次
    s = at("confirm", profile_with(prefs=base_prefs, rules=[R("r1", "p1")]), probed=["p1"])
    s, g = next_goal(s, D, AS_OF, PARAMS)
    s, g = step(s, "嗯……")
    assert g.kind == "clarify_rule" and s.clarified_rules == []


def test_unconfirmed_waive_rule_is_confirmed_before_clarifying():
    s = at("confirm", profile_with(prefs=[P("p1", "age", "<=", 30)], rules=[R("r1", "p1", confirmed=False)]),
           probed=["p1"])
    s, g = next_goal(s, D, AS_OF, PARAMS)
    assert g.kind == "confirm_items" and g.ids == ["r1"]
    s, g = step(s, "对", *sig("affirm"))
    assert g.kind == "clarify_rule"


def _softs(n):
    # 五个不同的字段（同一字段的两条不出取舍题）
    specs = [("height_cm", ">=", 170), ("smoking", "==", "never"), ("drinking", "<=", "socially"),
             ("education", ">=", "bachelor"), ("district", "in", ["xuhui"])]
    return [P(f"p{i}", *specs[i - 1], strength="soft") for i in range(1, n + 1)]


def test_tradeoff_count_is_capped_by_pairs_and_max():
    for n, expected in ((2, 1), (3, 3), (5, 4), (1, 0)):
        s, g = next_goal(at("confirm", profile_with(prefs=_softs(n))), D, AS_OF, PARAMS)
        count = 0
        while g.kind == "tradeoff":
            count += 1
            s, g = step(s, "B", *sig("choose_b"))
        assert count == expected and g.kind == "readback"
        assert len(s.tradeoffs_done) == expected


def test_tradeoff_choices_change_weights():
    prefs = [P("p1", "height_cm", ">=", 175, "soft", weight=3), P("p2", "smoking", "==", "never", "soft", weight=3)]
    s, g = next_goal(at("confirm", profile_with(prefs=prefs)), D, AS_OF, PARAMS)
    assert g.ids == ["p1", "p2"] and g.content.startswith("A 满足")
    s2, _ = step(s, "A", *sig("choose_a"))
    assert [x.weight for x in s2.profile.preferences] == [4, 2] and s2.tradeoffs_done == [["p1", "p2"]]
    s3, _ = step(s, "说不好", *sig("unsure"))
    assert [x.weight for x in s3.profile.preferences] == [3, 3] and s3.tradeoffs_done == [["p1", "p2"]]
    s4, g4 = step(s, "都行吧哈哈")                    # 没有选择：再问一次
    assert g4.kind == "tradeoff" and s4.tradeoffs_done == []


def test_needs_stage_ends_on_signal_or_after_max_turns():
    s, g = next_goal(at("needs", profile_with()), D, AS_OF, PARAMS)
    assert g.kind == "ask_needs"
    s2, g2 = step(s, "没有了", *sig("needs_done"))
    assert s2.stage == "confirm" and g2.kind == "readback"
    turns = 0
    while g.kind == "ask_needs":
        turns += 1
        s, g = step(s, "嗯……让我想想")
    assert turns == PARAMS.max_needs_turns and s.needs_turns == PARAMS.max_needs_turns and g.kind == "readback"
    # 确认之后回到 ask_needs 不算一轮需求；needs_done 只在问需求时有效
    s, g = next_goal(at("needs", profile_with(prefs=[P("p1", "age", "<=", 30, confirmed=False)])), D, AS_OF, PARAMS)
    s, g = step(s, "对，没别的了", *sig("affirm", "needs_done"))
    assert s.stage == "needs" and s.needs_turns == 0 and g.kind == "ask_needs"


def test_readback_affirm_moves_to_texts():
    s, g = next_goal(at("confirm", profile_with(), probed=[]), D, AS_OF, PARAMS)
    assert g.kind == "readback"
    s, g = step(s, "对", *sig("affirm"))
    assert s.stage == "texts" and g.kind == "draft_texts"


def test_readback_affirm_ignored_if_profile_changed_since():
    # 改口后必须重念
    s, g = next_goal(at("confirm", profile_with(prefs=[P("p1", "age", "<=", 30)]), probed=["p1"]), D, AS_OF, PARAMS)
    assert g.kind == "readback"
    first_version = s.readback_version
    s, g = step(s, "对，哦我刚才说错了，我其实165", *sig("affirm"), SetFact(field="height_cm", value=165, quote="165"))
    assert s.stage == "confirm" and g.kind == "readback" and s.readback_version == first_version + 1
    s, g = step(s, "对，年龄改成32以下", *sig("affirm"), pref("p1", "age", "<=", 32, "hard", "年龄改成32以下"))
    assert s.stage == "confirm" and g.kind == "confirm_items"
    s, g = step(s, "对", *sig("affirm"))
    # 已经追问过的硬条件只是改了数值：按流程表不再追问（probed 按 id 记录）
    assert g.kind == "readback" and "年龄不超过 32" in g.content
    s, g = step(s, "对", *sig("affirm"))
    assert s.stage == "texts"


def test_confirm_texts_affirm_and_edit():
    p = profile_with(texts=TEXTS)
    s, g = next_goal(at("texts", p), D, AS_OF, PARAMS)
    assert g.kind == "confirm_texts" and TEXTS.ideal_partner in g.content
    # 用户改了一段并说"其他都行"：改过的文字要再确认一次
    s2, g2 = step(s, "第二段改成：希望对方幽默一点，其他都行", *sig("affirm"),
                  SetText(which="ideal_partner", text="希望对方幽默一点。"))
    assert not s2.texts_confirmed and s2.stage == "texts" and g2.kind == "confirm_texts"
    assert "希望对方幽默一点。" in g2.content
    s3, g3 = step(s2, "可以了", *sig("affirm"))
    assert s3.texts_confirmed and s3.stage == "notice" and g3.kind == "visibility_notice"


def test_texts_changed_after_confirmed_go_back_to_texts():
    p = profile_with(texts=TEXTS)
    s = at("notice", p, texts_confirmed=True, awaiting=Goal(kind="confirm_texts"))
    s, g = step(s, "第一段我想改一下", SetText(which="self_description", text="其实我挺外向的。"))
    assert not s.texts_confirmed and s.stage == "texts" and g.kind == "confirm_texts"


def test_visibility_notice_affirm_and_repeat():
    p = profile_with(texts=TEXTS)
    s, g = next_goal(at("notice", p, texts_confirmed=True), D, AS_OF, PARAMS)
    assert g.kind == "visibility_notice" and "永远" in g.content
    s2, g2 = step(s, "收入是30万", SetFact(field="income_wan", value=30, quote="收入是30万"))
    assert g2.kind == "readback" and not s2.notice_acked
    s3, g3 = step(s2, "好的", *sig("affirm"))
    assert not s3.notice_acked and g3.kind == "visibility_notice"
    s4, g4 = step(s3, "我知道了", *sig("affirm"))
    assert s4.notice_acked and g4.kind == "upload_photo"


def test_photo_required_before_done():
    p = profile_with(texts=TEXTS)
    s, g = next_goal(at("notice", p, texts_confirmed=True, notice_acked=True), D, AS_OF, PARAMS)
    assert g.kind == "upload_photo"
    s, g = step(s, "传好了")                      # 其实没有传
    assert g.kind == "upload_photo" and s.stage == "notice" and not s.ready_for_pool
    s = s.model_copy(update={"photo_count": 2})
    s, g = step(s, "这次真的传好了")
    assert g.kind == "done" and s.stage == "done" and s.ready_for_pool


def test_change_after_texts_returns_to_confirm():
    p = profile_with(prefs=[P("p1", "age", "<=", 30)], texts=TEXTS)
    s = at("notice", p, texts_confirmed=True, probed=["p1"], awaiting=Goal(kind="visibility_notice"))
    s, g = step(s, "等下，我还要求对方不抽烟", pref(None, "smoking", "==", "never", "hard", "对方不抽烟"))
    assert s.stage == "confirm" and g.kind == "confirm_items" and g.ids == ["p2"]
    s, g = step(s, "对", *sig("affirm"))
    assert g.kind == "probe_hard" and g.ids == ["p2"]
    s, g = step(s, "不行", *sig("firm"))
    assert g.kind == "readback" and "吸烟" in g.content
    s, g = step(s, "对", *sig("affirm"))
    assert s.stage == "texts" and g.kind == "confirm_texts"       # 文字还在，直接再确认一次
    s, g = step(s, "可以", *sig("affirm"))
    assert s.stage == "notice" and g.kind == "visibility_notice"
    s, g = step(s, "好", *sig("affirm"))
    assert g.kind == "upload_photo"


def test_change_during_texts_stage_returns_to_confirm():
    p = profile_with(prefs=[P("p1", "age", "<=", 30)], texts=TEXTS)
    s = at("texts", p, probed=["p1"], awaiting=Goal(kind="confirm_texts"))
    s, g = step(s, "年龄改成35以下吧", pref("p1", "age", "<=", 35, "hard", "年龄改成35以下"))
    assert s.stage == "confirm" and g.kind == "confirm_items"


def test_decline_triggers_one_explanation():
    s = at("basics", profile_with(), asked_facts=[])
    s, g = next_goal(s, D, AS_OF, PARAMS)
    assert (g.kind, g.field) == ("ask_fact", "weight_kg")
    s, g = step(s, "体重就不说了", DeclineFact(field="weight_kg"))
    assert (g.kind, g.field) == ("explain_decline", "weight_kg") and "体重" in g.content
    assert "硬性要求" in g.content and s.explained_declines == ["weight_kg"]
    s, g = step(s, "没关系")
    assert (g.kind, g.field) == ("ask_fact", "income_wan")
    # 两项一起拒绝：一次解释一项；已经解释过的不再解释
    s, g = step(s, "收入资产都不说，体重也别问了", DeclineFact(field="income_wan"), DeclineFact(field="assets_wan"),
                DeclineFact(field="weight_kg"))
    assert (g.kind, g.field) == ("explain_decline", "income_wan")
    s, g = step(s, "嗯")
    assert (g.kind, g.field) == ("explain_decline", "assets_wan")
    s, g = step(s, "嗯")
    assert g.kind == "ask_needs"


def test_declined_required_fact_blocks_done_until_answered():
    p = profile_with(texts=TEXTS)
    p.facts["gender"] = Fact(status="declined", value=None)
    s = at("notice", p, texts_confirmed=True, notice_acked=True, photo_count=1, explained_declines=["gender"])
    s, g = next_goal(s, D, AS_OF, PARAMS)
    assert (g.kind, g.field) == ("ask_fact", "gender") and "开始匹配必须" in g.content
    s, g = step(s, "还是不想说", DeclineFact(field="gender"))
    assert (g.kind, g.field) == ("ask_fact", "gender") and s.stage == "notice" and not s.ready_for_pool
    s, g = step(s, "好吧，女", SetFact(field="gender", value="female", quote="好吧，女"))
    assert g.kind == "readback" and not s.ready_for_pool
    s, g = step(s, "资料都对", *sig("affirm"))
    assert g.kind == "visibility_notice"
    s, g = step(s, "知道了", *sig("affirm"))
    assert g.kind == "done" and s.ready_for_pool


def test_declined_required_fact_is_skipped_in_basics():
    s = at("basics", profile_with(facts={}), asked_facts=[])
    s.profile.facts.pop("gender")
    s, g = next_goal(s, D, AS_OF, PARAMS)
    assert (g.kind, g.field) == ("ask_fact", "gender")
    s, g = step(s, "这个不想说", DeclineFact(field="gender"))
    assert g.kind == "explain_decline"
    s, g = step(s, "嗯")
    assert (g.kind, g.field) == ("ask_fact", "weight_kg")


def test_pool_small_warning_once_per_version():
    # pool_counter 返回 3 → pool_small；同一版本不重复提醒
    kw = dict(pool_counter=lambda profile: 3, pool_small_threshold=10)
    s = at("confirm", profile_with(prefs=[P("p1", "age", "<=", 30)]), probed=["p1"])
    s, g = next_goal(s, D, AS_OF, PARAMS, **kw)
    assert g.kind == "pool_small" and "3 位" in g.content and s.pool_warned_version == s.profile.profile_version
    s, g = step(s, "我再想想", **kw)
    assert g.kind == "readback"
    # 用户改了条件：版本变了，确认后再次提醒
    s, g = step(s, "那年龄放宽到35吧", pref("p1", "age", "<=", 35, "hard", "年龄放宽到35"), **kw)
    assert g.kind == "confirm_items"
    s, g = step(s, "对", *sig("affirm"), **kw)
    assert g.kind == "pool_small"
    # 人数够多时不提醒
    s, g = next_goal(at("confirm", profile_with(), probed=[]), D, AS_OF, PARAMS, pool_counter=lambda p: 50)
    assert g.kind == "readback"


def test_underage_blocks_forever():
    s, g = start()
    s, g = step(s, "我叫小林，2010年的", SetFact(field="nickname", value="小林", quote="小林"),
                SetFact(field="birth_year", value=2010, quote="2010年"))
    assert g.kind == "underage" and s.stage == "blocked"
    s, g = step(s, "我改一下，其实是1996年的", SetFact(field="birth_year", value=1996, quote="1996年"))
    assert g.kind == "underage" and s.stage == "blocked"
    s, g = step(s, "对", *sig("affirm"))
    assert g.kind == "underage"


def test_done_then_new_preference_is_confirmed_inline_and_ready_flag_recomputed():
    p = profile_with(prefs=[P("p1", "age", "<=", 30)], texts=TEXTS)
    s = at("notice", p, texts_confirmed=True, notice_acked=True, photo_count=1, probed=["p1"])
    s, g = next_goal(s, D, AS_OF, PARAMS)
    assert g.kind == "done" and s.ready_for_pool
    s, g = step(s, "谢谢")
    assert g.kind == "ongoing_ack" and s.ready_for_pool
    s, g = step(s, "对了，我希望对方不抽烟", pref(None, "smoking", "==", "never", "hard", "我希望对方不抽烟"))
    assert s.stage == "done" and g.kind == "confirm_items" and g.ids == ["p2"] and not s.ready_for_pool
    s, g = step(s, "对", *sig("affirm"))
    assert s.stage == "done" and g.kind == "ongoing_ack" and s.ready_for_pool
    # 入池之后拒绝回答：照常解释一次
    s, g = step(s, "收入我不想说了", DeclineFact(field="income_wan"))
    assert g.kind == "explain_decline" and not s.ready_for_pool


def test_irrelevant_signals_are_ignored():
    # 在 ask_fact 时收到 affirm、choose_a：状态不变
    s = at("basics", profile_with())
    s.profile.facts.pop("height_cm")
    s, g = next_goal(s, D, AS_OF, PARAMS)
    assert (g.kind, g.field) == ("ask_fact", "height_cm")
    before = s.model_copy(deep=True)
    s2, g2 = step(s, "对，A", *sig("affirm", "choose_a", "flexible", "needs_done", "deny", "no_limit"))
    assert s2.profile == before.profile and g2 == g
    assert s2.model_dump(exclude={"transcript"}) == before.model_dump(exclude={"transcript"})
    # 在 readback 时收到 deny、choose_b：不推进（负责人决定 E 之后，只说"不对"时改为问哪一条，不再原样重念）
    s, g = next_goal(at("confirm", profile_with(), probed=[]), D, AS_OF, PARAMS)
    s2, g2 = step(s, "不", *sig("deny", "choose_b"))
    assert s2.stage == "confirm" and g2.kind == "readback_which"


def test_next_goal_does_not_mutate_input_and_sets_awaiting():
    s = at("confirm", profile_with(prefs=[P("p1", "interests", "contains_any", ["hiking"])]))
    before = s.model_dump()
    s2, g = next_goal(s, D, AS_OF, PARAMS)
    assert s.model_dump() == before and s2.awaiting == g and s2.probed == ["p1"]


def test_absorb_does_not_mutate_input():
    s = at("needs", profile_with(prefs=[P("p1", "age", "<=", 30, confirmed=False)]),
           awaiting=Goal(kind="confirm_items", ids=["p1"]))
    before = s.model_dump()
    result = apply_patch(s.profile, sig("affirm"), [], D, AS_OF, PARAMS)
    absorb(s, result, D, AS_OF, PARAMS)
    assert s.model_dump() == before


def test_birth_year_as_of_matters():
    # 2008 年出生：2026 年满 18 岁，可以继续
    s = at("basics", profile_with(facts={"birth_year": Fact(value=2008)}))
    _, g = next_goal(s, D, date(2026, 12, 6), PARAMS)
    assert g.kind != "underage"


# ================================================================ 最终审查后补的测试

def test_unconfirmed_underage_birth_year_is_confirmed_before_blocking():
    # PRD 7.4：未确认的事实按未知处理，不能直接永久封禁（apply_patch 已经不存推断出的超范围年份，这里是第二道保险）
    p = profile_with()
    p.facts["birth_year"] = Fact(value=2010, confirmed=False)
    s, g = next_goal(at("basics", p), D, AS_OF, PARAMS)
    assert s.stage != "blocked" and g.kind == "confirm_items" and "birth_year" in g.ids
    denied, g2 = step(s, "不是，那是我来上海的年份", *sig("deny"))
    assert denied.stage != "blocked" and "birth_year" not in denied.profile.facts
    assert (g2.kind, g2.field) == ("ask_fact", "birth_year")
    s, g = step(s, "对", *sig("affirm"))
    assert g.kind == "underage" and s.stage == "blocked"


def test_new_hard_condition_reusing_a_deleted_id_is_still_probed():
    # 删掉 p1 之后新加的硬条件会重新拿到 p1；"追问过"的记录不能被它继承（PRD 8.2：每条硬条件都要举例追问）
    s = at("confirm", profile_with(prefs=[P("p1", "age", "<=", 30)]), probed=["p1"], awaiting=Goal(kind="readback"))
    s, g = step(s, "年龄无所谓了", RemovePreference(id="p1"))
    assert g.kind == "readback" and s.probed == []
    s, g = step(s, "不过身高必须175以上", pref(None, "height_cm", ">=", 175, "hard", "身高必须175以上"))
    assert (g.kind, g.ids) == ("confirm_items", ["p1"])
    s, g = step(s, "对", *sig("affirm"))
    assert (g.kind, g.ids) == ("probe_hard", ["p1"])


def test_tradeoff_and_clarify_records_are_dropped_with_their_items():
    prefs = [P("p1", "height_cm", ">=", 175, "soft"), P("p2", "smoking", "==", "never", "soft")]
    s = at("confirm", profile_with(prefs=prefs, rules=[R("r1", "p1")]), tradeoffs_done=[["p1", "p2"]],
           clarified_rules=["r1"], awaiting=Goal(kind="readback"))
    s, g = step(s, "身高无所谓了", RemovePreference(id="p1"))
    assert s.tradeoffs_done == [] and s.clarified_rules == [] and g.kind == "readback"


def test_done_user_who_loses_a_required_fact_is_asked_for_it_again():
    # 入池后必填事实变成未知（例如用户收回了说过的学历）：不能悄悄掉出池子，要像第 5 行那样问到知道或明确拒绝为止
    s = at("done", profile_with(texts=TEXTS), texts_confirmed=True, notice_acked=True, photo_count=1,
           ready_for_pool=True)
    s, g = step(s, "我学历说错了，先删掉吧", RemoveFact(field="education"))
    assert s.stage == "done" and not s.ready_for_pool
    assert (g.kind, g.field) == ("ask_fact", "education") and "开始匹配必须" in g.content
    assert g.content.rstrip().endswith("？")
    s, g = step(s, "硕士", SetFact(field="education", value="master", quote="硕士"))
    assert g.kind == "readback" and not s.ready_for_pool
    s, g = step(s, "资料都对", *sig("affirm"))
    assert g.kind == "draft_texts"
    s, g = step(s, "补一段介绍", SetText(which="self_description", text=TEXTS.self_description))
    assert g.kind == "confirm_texts"
    s, g = step(s, "文字没问题", *sig("affirm"))
    assert g.kind == "visibility_notice"
    s, g = step(s, "知道了", *sig("affirm"))
    assert g.kind == "done" and s.ready_for_pool
    # 入池后明确拒绝回答必填项：解释一次（说明暂时没法匹配），之后不追着问
    s, g = step(s, "学历我不想说了", DeclineFact(field="education"))
    assert g.kind == "explain_decline" and "必须" in g.content and not s.ready_for_pool
    s, g = step(s, "嗯")
    assert g.kind == "ongoing_ack" and not s.ready_for_pool


# ================================================================ 独立审查补的测试

def test_user_found_underage_after_pool_entry_is_no_longer_ready_for_pool():
    # 入池后（ready_for_pool 为真）用户说出自己未满 18 岁：被封禁的同时必须不再算作可入池
    s = at("done", profile_with(texts=TEXTS), photo_count=1, ready_for_pool=True, texts_confirmed=True,
           notice_acked=True, awaiting=Goal(kind="ongoing_ack"))
    s, g = step(s, "其实我是2010年的", SetFact(field="birth_year", value=2010, quote="2010年"))
    assert g.kind == "underage" and s.stage == "blocked"
    assert not s.ready_for_pool


def test_tradeoff_with_both_choices_in_one_message_is_not_applied():
    # 和 affirm/deny、flexible/firm 一样：同一句话里既选 A 又选 B，不能按信号的先后随便采用一个
    prefs = [P("p1", "height_cm", ">=", 175, "soft", weight=3), P("p2", "smoking", "==", "never", "soft", weight=3)]
    s, g = next_goal(at("confirm", profile_with(prefs=prefs)), D, AS_OF, PARAMS)
    for order in (("choose_a", "choose_b"), ("choose_b", "choose_a")):
        s2, g2 = step(s, "A吧，不对B，算了都行", *sig(*order))
        assert [x.weight for x in s2.profile.preferences] == [3, 3]
        assert g2.kind == "tradeoff" and s2.tradeoffs_done == []


def test_probe_answer_that_changes_the_value_and_is_flexible_keeps_the_new_value_and_weight():
    # "35 以内都行，这条可以商量"：以改后的值为准再降级；模型给了权重就用它，不强行覆盖成 4
    s = at("confirm", profile_with(prefs=[P("p1", "age", "<=", 30)]), history=["我希望对方30岁以下"],
           awaiting=Goal(kind="probe_hard", ids=["p1"]))
    s2, _ = step(s, "35以内都行，可以商量", pref("p1", "age", "<=", 35, "soft", "35以内都行", weight=2), *sig("flexible"))
    (p,) = s2.profile.preferences
    assert (p.value, p.strength, p.weight) == (35, "soft", 2) and "p1" in s2.probed
    # 模型只改了值、仍标成硬条件：改后的值降级，没有权重时用 downgraded_weight
    s3, _ = step(s, "35以内都行，可以商量", pref("p1", "age", "<=", 35, "hard", "35以内都行"), *sig("flexible"))
    (p,) = s3.profile.preferences
    assert (p.value, p.strength, p.weight) == (35, "soft", PARAMS.downgraded_weight)


def test_weight_only_change_after_readback_does_not_send_back_to_confirm():
    s = at("texts", profile_with(prefs=[P("p1", "height_cm", ">=", 175, "soft", weight=3, quote="最好175以上")],
                                 texts=TEXTS), history=["最好175以上"], awaiting=Goal(kind="confirm_texts"))
    s2, g = step(s, "身高那条很重要", pref("p1", "height_cm", ">=", 175, "soft", "身高那条很重要", weight=5))
    assert s2.profile.preferences[0].weight == 5 and s2.profile.preferences[0].confirmed
    assert s2.stage == "texts" and g.kind == "confirm_texts"


def test_affirm_with_weight_only_change_still_confirms():
    s = at("needs", profile_with(prefs=[P("p1", "height_cm", ">=", 175, "soft", confirmed=False, quote="最好175以上")]),
           history=["最好175以上"], awaiting=Goal(kind="confirm_items", ids=["p1"]))
    s2, _ = step(s, "对，这条挺重要的", pref("p1", "height_cm", ">=", 175, "soft", "这条挺重要的", weight=5), *sig("affirm"))
    assert s2.profile.preferences[0].confirmed and s2.profile.preferences[0].weight == 5


def test_denying_a_change_to_a_confirmed_item_restores_it_and_asks_what_to_change():
    # 负责人决定 A：被否认的是"对已确认条目的修改"时，恢复修改前的已确认版本（连同原来指向它的规则），再问用户想怎么改
    base_state = at("done", profile_with(prefs=[P("p1", "age", "<=", 30, quote="我希望对方30岁以下")],
                                         rules=[R("r1", "p1", "replace", 45, quote="有1000万的话45也行")], texts=TEXTS),
                    history=["我希望对方30岁以下", "有1000万的话45也行"], photo_count=1, texts_confirmed=True,
                    notice_acked=True, awaiting=Goal(kind="ongoing_ack"))
    for change in (pref("p1", "age", "<=", 35, "hard", "35也行"),
                   pref("p1", "height_cm", ">=", 175, "hard", "35也行")):        # 换字段：规则也被删了
        s, g = step(base_state, "35也行", change)
        assert g.kind == "confirm_items" and g.ids == ["p1"]
        s, g = step(s, "不对", *sig("deny"))
        assert s.profile.preferences == base_state.profile.preferences
        assert s.profile.rules == base_state.profile.rules
        assert g.kind == "ask_change" and "年龄不超过 30" in g.content
        assert not s.confirmed_backup
    # 全新的条目被否认：照旧删除
    s, g = step(base_state, "最好不抽烟", pref(None, "smoking", "==", "never", "soft", "最好不抽烟"))
    s, g = step(s, "不对", *sig("deny"))
    assert [x.id for x in s.profile.preferences] == ["p1"] and g.kind != "ask_change"


def test_bare_deny_at_readback_asks_which_item_and_rereads_the_same_summary_at_most_once():
    # 负责人决定 E：念总结时只说"不对"，问"哪一条不对？"，不原样重念；同一份总结最多重念一次
    s, g = next_goal(at("confirm", profile_with(prefs=[P("p1", "age", "<=", 30)]), probed=["p1"]), D, AS_OF, PARAMS)
    assert g.kind == "readback"
    summary = g.content
    s, g = step(s, "不对", *sig("deny"))
    assert g.kind == "readback_which" and "哪一条不对" in g.content
    s, g = step(s, "嗯……")                              # 还是没说哪一条：重念一次
    assert g.kind == "readback" and g.content == summary
    s, g = step(s, "不对", *sig("deny"))
    assert g.kind == "readback_which"
    s, g = step(s, "嗯……")                              # 已经重念过一次：不再重念
    assert g.kind == "readback_which"
    s, g = step(s, "哦没事，是对的", *sig("affirm"))
    assert s.stage == "texts"
    # 说了哪一条、改了内容：照常走确认，之后念新的总结
    s, g = next_goal(at("confirm", profile_with(prefs=[P("p1", "age", "<=", 30)]), probed=["p1"],
                        history=["我希望对方30岁以下"]), D, AS_OF, PARAMS)
    s, g = step(s, "不对", *sig("deny"))
    s, g = step(s, "年龄改成35", pref("p1", "age", "<=", 35, "hard", "年龄改成35"))
    assert g.kind == "confirm_items"


def test_photos_removed_after_pool_entry_asks_to_upload_again():
    # 负责人决定（三-1(a)）：入池后照片数变成 0，请用户重新上传；传好后回到 ongoing_ack、ready_for_pool 恢复
    s = at("done", profile_with(texts=TEXTS), photo_count=0, ready_for_pool=True, texts_confirmed=True,
           notice_acked=True, awaiting=Goal(kind="ongoing_ack"))
    s, g = step(s, "我把照片删了")
    assert g.kind == "upload_photo" and not s.ready_for_pool
    s = s.model_copy(update={"photo_count": 1})
    s, g = step(s, "传好了")
    assert g.kind == "ongoing_ack" and s.ready_for_pool


# ================================================================ 负责人决定 B：补充事实和自定义确认项要确认

TRAVEL = "我一个月有一半时间在外地出差，他不能介意这个"


def _travel_ops(visibility=None):
    return (AddExtraFact(topic="出差频率", answer="一个月一半时间在外地出差", quote="一个月有一半时间在外地出差",
                         visibility=visibility),
            AddCustomCheck(question="对方是否介意另一半经常出差？", quote="他不能介意这个"))


def test_extra_facts_and_custom_checks_are_confirmed_before_use():
    s = at("needs", profile_with())
    s, g = step(s, TRAVEL, *_travel_ops())
    assert g.kind == "confirm_items" and g.ids == ["c1", "extra:出差频率"]
    assert "对方是否介意另一半经常出差" in g.content and "一个月一半时间在外地出差" in g.content
    assert s.profile.extra_facts[0].visibility is Visibility.MATCH_ONLY
    s, g = step(s, "对", *sig("affirm"))
    e, c = s.profile.extra_facts[0], s.profile.custom_checks[0]
    assert e.confirmed and e.visibility is Visibility.SAYABLE and c.confirmed


def test_extra_fact_the_user_wants_private_stays_private_after_confirm():
    s = at("needs", profile_with())
    s, g = step(s, TRAVEL + "，出差这事别跟对方说", *_travel_ops("match_only"))
    s, g = step(s, "对", *sig("affirm"))
    e = s.profile.extra_facts[0]
    assert e.confirmed and e.visibility is Visibility.MATCH_ONLY


def test_denied_extra_fact_and_custom_check_are_removed():
    s = at("needs", profile_with())
    s, g = step(s, TRAVEL, *_travel_ops())
    s, g = step(s, "不对", *sig("deny"))
    assert s.profile.extra_facts == [] and s.profile.custom_checks == []


def test_denied_change_of_confirmed_extra_fact_restores_it():
    p = profile_with()
    p.extra_facts = [ExtraFact(topic="出差频率", answer="一个月一半时间在外地出差", quote="一半时间")]
    s = at("needs", p, history=["我一个月有一半时间在外地出差"])
    s, g = step(s, "现在基本不出差了", AddExtraFact(topic="出差频率", answer="基本不出差", quote="基本不出差"))
    assert g.kind == "confirm_items" and g.ids == ["extra:出差频率"]
    assert s.profile.extra_facts[0].visibility is Visibility.MATCH_ONLY
    s, g = step(s, "不对", *sig("deny"))
    e = s.profile.extra_facts[0]
    assert (e.answer, e.confirmed, e.visibility) == ("一个月一半时间在外地出差", True, Visibility.SAYABLE)
    assert g.kind == "ask_change" and "一个月一半时间在外地出差" in g.content


def test_custom_check_added_after_readback_is_confirmed_and_readback_lists_extra_facts():
    s = at("texts", profile_with(texts=TEXTS), history=["我一个月有一半时间在外地出差"])
    s, g = step(s, TRAVEL, *_travel_ops())
    assert g.kind == "confirm_items" and "c1" in g.ids
    s, g = step(s, "对", *sig("affirm"))
    assert s.profile.custom_checks[0].confirmed
    text = readback_text(s.profile, D)
    assert "一个月一半时间在外地出差" in text and "对方是否介意另一半经常出差" in text


# ================================================================ 负责人决定 三-3：说不清的需求

def _vague(quote, field=None):
    from matchmaker.intake.patch import NoteVague
    return NoteVague(quote=quote, field=field)


def test_vague_need_is_asked_once_after_hard_conditions_and_before_texts():
    s = at("needs", profile_with(prefs=[P("p1", "age", "<=", 30)]))
    s, g = step(s, "对方不要太矮", _vague("不要太矮", "height_cm"))
    assert [(n.quote, n.field) for n in s.vague_notes] == [("不要太矮", "height_cm")]
    s, g = step(s, "没别的了", *sig("needs_done"))
    assert g.kind == "probe_hard"                          # 硬条件先追问
    s, g = step(s, "不行", *sig("firm"))
    assert g.kind == "clarify_vague" and "不要太矮" in g.content and g.ids == [s.vague_notes[0].id]
    s, g = step(s, "175以上吧", pref(None, "height_cm", ">=", 175, "hard", "175以上"))
    assert s.vague_notes[0].preference_id == "p2" and not s.ideal_partner_material
    assert g.kind == "confirm_items"
    s, g = step(s, "对", *sig("affirm"))
    assert not s.vague_notes and not s.ideal_partner_material


def test_vague_need_without_result_goes_into_texts_material_and_is_not_asked_again():
    s = at("needs", profile_with())
    s, g = step(s, "人要靠谱一点", _vague("靠谱一点"))
    s, g = step(s, "没了", *sig("needs_done"))
    assert g.kind == "clarify_vague" and "靠谱一点" in g.content
    s, g = step(s, "就是那种感觉吧")
    assert s.vague_notes == [] and s.ideal_partner_material == ["靠谱一点"]
    assert g.kind == "readback"


def test_vague_need_cleared_by_no_limit_or_by_a_preference_on_its_field():
    s = at("needs", profile_with())
    s, g = step(s, "收入别太低，个子也别太矮", _vague("收入别太低", "income_wan"), _vague("别太矮", "height_cm"))
    s, g = step(s, "身高170以上", pref(None, "height_cm", ">=", 170, "hard", "身高170以上"))
    assert [n.field for n in s.vague_notes] == ["income_wan", "height_cm"]
    s, g = step(s, "对", *sig("affirm"))
    assert [n.field for n in s.vague_notes] == ["income_wan"]
    s, g = step(s, "没了", *sig("needs_done"))
    while g.kind != "clarify_vague":
        s, g = step(s, "嗯", *sig("firm"))
    s, g = step(s, "其实收入无所谓", *sig("no_limit"))
    assert s.vague_notes == [] and s.ideal_partner_material == []


def test_vague_need_said_after_pool_entry_is_asked_before_ongoing_ack():
    s = at("done", profile_with(texts=TEXTS), texts_confirmed=True, notice_acked=True, photo_count=1)
    s, g = step(s, "对了，希望对方性格开朗一点", _vague("性格开朗一点"))
    assert g.kind == "clarify_vague"
    s, g = step(s, "说不好", *sig("unsure"))
    assert g.kind == "ongoing_ack" and s.ideal_partner_material == ["性格开朗一点"]
