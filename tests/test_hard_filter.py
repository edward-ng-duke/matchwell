from datetime import date

import pytest

from matchmaker.dictionary import load_dictionary
from matchmaker.evaluate import Tri, evaluate_direction, hard_filter
from matchmaker.profile import Fact, Preference
from tests.factories import make_profile

AS_OF = date(2026, 12, 6)
D = load_dictionary()

WOMAN_PREFS = [{"id": "p1", "field": "age", "op": "<=", "value": 30, "strength": "hard"}]
RULE_REPLACE = {"id": "r1", "when": [{"field": "assets_wan", "op": ">=", "value": 1000}],
                "then": {"target": "p1", "action": "replace", "value": 45}}


def woman(rules=(RULE_REPLACE,), prefs=WOMAN_PREFS): return make_profile("w", preferences=list(prefs), rules=list(rules))


def man(birth_year, assets=None):                     # assets: 数字、"declined" 或 None（未知）
    facts = {"gender": "male", "birth_year": birth_year, "height_cm": 178}
    if assets == "declined": facts["assets_wan"] = {"status": "declined"}
    elif assets is not None: facts["assets_wan"] = assets
    return make_profile("m", facts=facts)             # make_profile 默认不含 assets_wan


@pytest.mark.parametrize("birth_year, assets, passed, outcome, rule, pending", [
    (1978, 1200, False, Tri.UNSAT,   "r1", ()),               # 48 岁，资产 1200 万：并列取已生效的规则，仍不满足
    (1984, 1200, True,  Tri.SAT,     "r1", ()),               # 42 岁，资产 1200 万
    (1984, 500,  False, Tri.UNSAT,   None, ()),               # 42 岁，资产 500 万
    (1984, "declined", False, Tri.UNSAT, None, ()),           # 42 岁，拒绝回答资产
    (1984, None, True,  Tri.UNKNOWN, None, ("assets_wan",)),  # 42 岁，资产未知
    (1998, None, True,  Tri.SAT,     None, ()),               # 28 岁，规则无关
])
def test_prd_9_5_cases(birth_year, assets, passed, outcome, rule, pending):
    d = evaluate_direction(woman(), man(birth_year, assets), D, AS_OF)
    r = d.results[0]
    assert (d.passed, r.outcome, r.applied_rule_id, r.pending_fields) == (passed, outcome, rule, pending)
    assert d.unknown_hard_count == (1 if outcome is Tri.UNKNOWN else 0)


def test_prd_9_5_pending_list_reaches_direction_result():
    d = evaluate_direction(woman(), man(1984, None), D, AS_OF)
    assert d.pending_fields == ("assets_wan",)
    assert d.results[0].strength == "hard" and d.results[0].condition.value == 30


def test_waive_and_downgrade():
    waive = {**RULE_REPLACE, "then": {"target": "p1", "action": "waive"}}
    down  = {**RULE_REPLACE, "then": {"target": "p1", "action": "downgrade", "weight": 2}}
    r = evaluate_direction(woman([waive]), man(1970, 1200), D, AS_OF)
    assert r.passed and r.results[0].strength == "waived"
    r = evaluate_direction(woman([down]), man(1970, 1200), D, AS_OF)
    assert r.passed and (r.results[0].strength, r.results[0].weight) == ("soft", 2)
    assert r.results[0].condition.value == 30 and r.results[0].outcome is Tri.UNSAT   # 降级后仍按原条件计分
    assert r.unknown_hard_count == 0


def test_replace_result_carries_new_condition():
    d = evaluate_direction(woman(), man(1984, 1200), D, AS_OF)
    assert d.results[0].condition.value == 45 and d.results[0].strength == "hard"


def test_multiple_rules_take_most_lenient_regardless_of_order():
    strict = {"id": "r0", "when": [{"field": "education", "op": ">=", "value": "master"}],
              "then": {"target": "p1", "action": "replace", "value": 35}}
    m = man(1984, 1200); m.facts["education"] = Fact(value="master")   # 42 岁，两条规则都触发：r0 放宽到 35 仍不满足，r1 放宽到 45 满足
    a = evaluate_direction(woman([strict, RULE_REPLACE]), m, D, AS_OF)
    b = evaluate_direction(woman([RULE_REPLACE, strict]), m, D, AS_OF)
    assert a == b and a.passed and a.results[0].applied_rule_id == "r1"


def test_tie_between_rules_goes_to_lower_rule_id():
    r2 = {**RULE_REPLACE, "id": "r2", "then": {"target": "p1", "action": "replace", "value": 50}}
    a = evaluate_direction(woman([r2, RULE_REPLACE]), man(1984, 1200), D, AS_OF)
    assert a.results[0].applied_rule_id == "r1"


def test_rule_with_multiple_when_needs_all():
    rule = {"id": "r1", "when": [{"field": "assets_wan", "op": ">=", "value": 1000},
                                 {"field": "has_property", "op": "==", "value": True}],
            "then": {"target": "p1", "action": "replace", "value": 45}}
    m = man(1984, 1200)
    d = evaluate_direction(woman([rule]), m, D, AS_OF)           # has_property 未知
    assert d.passed and d.results[0].outcome is Tri.UNKNOWN and d.pending_fields == ("has_property",)
    m.facts["has_property"] = Fact(value=False)
    assert not evaluate_direction(woman([rule]), m, D, AS_OF).passed
    m.facts["has_property"] = Fact(value=True)
    assert evaluate_direction(woman([rule]), m, D, AS_OF).results[0].applied_rule_id == "r1"


def test_unknown_trigger_with_unknown_new_condition_ties_with_original():
    # 偏好对身高有要求，规则在资产未知时"可能生效"，生效后的身高条件也未知。
    # 两个候选都是 (UNKNOWN, UNKNOWN)，合并触发条件和身高的待确认字段。
    prefs = [{"id": "p1", "field": "height_cm", "op": ">=", "value": 180, "strength": "hard"}]
    rule = {"id": "r1", "when": [{"field": "assets_wan", "op": ">=", "value": 1000}],
            "then": {"target": "p1", "action": "replace", "value": 170}}
    m = man(1990); del m.facts["height_cm"]
    d = evaluate_direction(woman([rule], prefs), m, D, AS_OF)
    assert d.passed and d.results[0].outcome is Tri.UNKNOWN
    assert d.results[0].pending_fields == ("assets_wan", "height_cm") and d.results[0].applied_rule_id is None


def test_unknown_trigger_that_would_not_help_is_not_a_candidate():
    # 规则生效后仍不满足（48 岁 > 45），资产未知也帮不上忙
    d = evaluate_direction(woman(), man(1978, None), D, AS_OF)
    assert not d.passed and d.results[0].pending_fields == ()


def test_pending_field_for_derived_age_is_birth_year():
    m = man(1990); del m.facts["birth_year"]
    d = evaluate_direction(woman(rules=[]), m, D, AS_OF)
    assert d.passed and d.unknown_hard_count == 1 and d.pending_fields == ("birth_year",)


def test_unconfirmed_preference_and_rule_are_ignored():
    unconfirmed_pref = [{**WOMAN_PREFS[0], "confirmed": False}]
    d = evaluate_direction(woman(rules=[], prefs=unconfirmed_pref), man(1970), D, AS_OF)
    assert d.results == () and d.passed
    unconfirmed_rule = {**RULE_REPLACE, "confirmed": False}
    d = evaluate_direction(woman([unconfirmed_rule]), man(1984, 1200), D, AS_OF)
    assert not d.passed and d.results[0].applied_rule_id is None


def test_rule_targeting_unconfirmed_preference_is_ignored():
    prefs = [{**WOMAN_PREFS[0], "confirmed": False},
             {"id": "p2", "field": "height_cm", "op": ">=", "value": 175, "strength": "hard"}]
    d = evaluate_direction(woman([RULE_REPLACE], prefs), man(1984, 1200), D, AS_OF)
    assert d.passed and [r.pref_id for r in d.results] == ["p2"]


def test_soft_preferences_never_block():
    soft = [{"id": "p2", "field": "height_cm", "op": ">=", "value": 190, "strength": "soft", "weight": 4}]
    d = evaluate_direction(woman(rules=[], prefs=soft), man(1998), D, AS_OF)
    assert d.passed and d.results[0].outcome is Tri.UNSAT and d.unknown_hard_count == 0


def test_soft_preference_unknown_fields_are_pending_too():
    soft = [{"id": "p2", "field": "has_car", "op": "==", "value": True, "strength": "soft", "weight": 2}]
    d = evaluate_direction(woman(rules=[], prefs=soft), man(1998), D, AS_OF)
    assert d.passed and d.pending_fields == ("has_car",) and d.unknown_hard_count == 0


def test_soft_preference_rule_can_change_value():
    soft = [{"id": "p2", "field": "height_cm", "op": ">=", "value": 180, "strength": "soft", "weight": 4}]
    rule = {"id": "r1", "when": [{"field": "has_property", "op": "==", "value": True}],
            "then": {"target": "p2", "action": "replace", "value": 175}}
    m = man(1998); m.facts["has_property"] = Fact(value=True)
    r = evaluate_direction(woman([rule], soft), m, D, AS_OF).results[0]
    assert (r.outcome, r.applied_rule_id, r.strength, r.weight) == (Tri.SAT, "r1", "soft", 4)


def test_malformed_preference_does_not_crash():
    bad = [{"id": "p1", "field": "age", "op": "between", "value": [35, 25], "strength": "hard"}]
    d = evaluate_direction(woman(rules=[], prefs=bad), man(1998), D, AS_OF)
    assert d.passed and d.results[0].outcome is Tri.UNKNOWN


def test_hard_filter_needs_both_directions():
    picky_man = man(1998); picky_man.preferences = [Preference(id="m1", field="height_cm", op=">=", value=175,
                                                               strength="hard", confirmed=True)]
    res = hard_filter(woman(rules=[]), picky_man, D, AS_OF)   # 女方默认身高低于 175
    assert res.a_to_b.passed and not res.b_to_a.passed and not res.passed


def test_hard_filter_passes_when_both_directions_pass():
    res = hard_filter(woman(), man(1984, 1200), D, AS_OF)
    assert res.passed and res.a_to_b.results[0].applied_rule_id == "r1" and res.b_to_a.results == ()
