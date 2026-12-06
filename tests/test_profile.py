from datetime import date

import pytest

from matchmaker.dictionary import load_dictionary
from matchmaker.profile import Fact, Profile, pool_entry_gaps, validate_profile
from tests.factories import make_profile

AS_OF = date(2026, 12, 6)
D = load_dictionary()

# PRD 7.4 的示例，原样照抄
PRD_7_4_EXAMPLE = {
  "user_id": "u_1024",
  "profile_version": 7,
  "status": "in_pool",
  "facts": {
    "gender":      {"value": "female", "visibility": "sayable", "confirmed": True, "verified": False},
    "birth_year":  {"value": 1996,     "visibility": "sayable", "confirmed": True, "verified": False},
    "assets_wan":  {"value": 300,      "visibility": "sayable", "confirmed": True, "verified": False},
    "has_pet":     {"value": True,     "visibility": "sayable", "confirmed": True, "verified": False},
    "income_wan":  {"status": "declined"}
  },
  "extra_facts": [
    {"topic": "出差频率", "answer": "每个月大约一半时间在外地出差", "visibility": "sayable"}
  ],
  "preferences": [
    {"id": "p1", "field": "age", "op": "<=", "value": 30,
     "strength": "hard", "quote": "我希望对方30岁以下", "confirmed": True},
    {"id": "p2", "field": "height_cm", "op": ">=", "value": 175,
     "strength": "soft", "weight": 4, "quote": "最好175以上吧", "confirmed": True},
    {"id": "p3", "field": "accepts_pets", "op": "==", "value": True,
     "strength": "hard", "quote": "他得愿意养宠物", "confirmed": True}
  ],
  "rules": [
    {"id": "r1",
     "when": [{"field": "assets_wan", "op": ">=", "value": 1000}],
     "then": {"target": "p1", "action": "replace", "value": 45},
     "quote": "如果对方有1000万，年龄不是问题", "confirmed": True}
  ],
  "custom_checks": [
    {"id": "c1", "question": "他是否介意另一半经常出差？", "quote": "我一个月有一半时间在出差"}
  ],
  "texts": {
    "self_description": "慢热，熟了以后话很多。周末喜欢带猫在家做饭……",
    "ideal_partner": "情绪稳定，有自己的事业，愿意花时间陪伴……"
  }
}


def test_parses_prd_example():
    p = Profile.model_validate(PRD_7_4_EXAMPLE)
    assert p.facts["income_wan"].status == "declined"
    assert p.rules[0].then.action == "replace" and p.rules[0].then.value == 45
    assert validate_profile(p, D, AS_OF) == []


def test_prd_example_roundtrips_to_same_json_shape():
    p = Profile.model_validate(PRD_7_4_EXAMPLE)
    dumped = p.model_dump(mode="json")
    assert dumped["preferences"][0]["op"] == "<="
    assert Profile.model_validate(dumped) == p


def test_default_factory_profile_is_valid_and_pool_ready():
    p = make_profile()
    assert validate_profile(p, D, AS_OF) == []
    assert pool_entry_gaps(p, D, photo_count=1) == []


def test_factory_wraps_bare_values_and_overrides_defaults():
    p = make_profile(facts={"height_cm": 170, "income_wan": {"status": "declined"},
                            "has_pet": {"value": True, "confirmed": False}},
                     preferences=[{"id": "p1", "field": "age", "op": "<=", "value": 30, "strength": "hard"}])
    assert p.facts["height_cm"] == Fact(value=170)
    assert p.facts["income_wan"].status == "declined"
    assert p.facts["has_pet"].confirmed is False
    assert p.facts["gender"].value == "female" and p.facts["birth_year"].value == 1996
    assert p.preferences[0].confirmed is True
    assert "assets_wan" not in p.facts


@pytest.mark.parametrize("pref, fragment", [
    ({"field": "shoe_size", "op": "<=", "value": 40, "strength": "hard"}, "shoe_size"),
    ({"field": "has_pet", "op": ">=", "value": True, "strength": "hard"}, ">="),
    ({"field": "age", "op": "<=", "value": "30", "strength": "hard"}, "age"),
    ({"field": "age", "op": "between", "value": [35, 25], "strength": "hard"}, "between"),
    ({"field": "education", "op": ">=", "value": "phd", "strength": "hard"}, "phd"),
    ({"field": "height_cm", "op": ">=", "value": 175, "strength": "soft"}, "weight"),
    ({"field": "occupation", "op": "==", "value": "医生", "strength": "hard"}, "occupation"),
])
def test_invalid_preferences_are_reported(pref, fragment):
    errors = validate_profile(make_profile(preferences=[{"id": "px", **pref}]), D, AS_OF)
    assert len(errors) == 1 and fragment in errors[0]


@pytest.mark.parametrize("pref", [
    {"field": "age", "op": "<=", "value": True, "strength": "hard"},           # 布尔不是数字
    {"field": "district", "op": "in", "value": "xuhui", "strength": "hard"},   # in 要列表
    {"field": "interests", "op": "contains_any", "value": ["skiing"], "strength": "hard"},
    {"field": "interests", "op": "==", "value": ["coffee"], "strength": "hard"},
    {"field": "has_car", "op": "==", "value": "true", "strength": "hard"},
    {"field": "age", "op": "between", "value": [25], "strength": "hard"},
    {"field": "height_cm", "op": ">=", "value": 175, "strength": "soft", "weight": 6},
])
def test_more_type_errors_are_reported(pref):
    assert len(validate_profile(make_profile(preferences=[{"id": "px", **pref}]), D, AS_OF)) == 1


def test_valid_preference_shapes_pass():
    prefs = [
        {"id": "a", "field": "age", "op": "between", "value": [25, 32], "strength": "hard"},
        {"id": "b", "field": "education", "op": "in", "value": ["master", "doctorate"], "strength": "hard"},
        {"id": "c", "field": "interests", "op": "contains_any", "value": ["coffee"], "strength": "soft", "weight": 2},
        {"id": "d", "field": "has_car", "op": "!=", "value": False, "strength": "soft", "weight": 1},
        {"id": "e", "field": "income_wan", "op": ">=", "value": 30.5, "strength": "hard"},
    ]
    assert validate_profile(make_profile(preferences=prefs), D, AS_OF) == []


def test_rule_target_must_exist():
    p = make_profile(rules=[{"id": "r1", "when": [{"field": "assets_wan", "op": ">=", "value": 1000}],
                             "then": {"target": "nope", "action": "waive"}}])
    assert any("nope" in e for e in validate_profile(p, D, AS_OF))


def test_rule_conditions_are_checked():
    p = make_profile(preferences=[{"id": "p1", "field": "age", "op": "<=", "value": 30, "strength": "hard"}],
                     rules=[{"id": "r1", "when": [{"field": "assets_wan", "op": ">=", "value": "很多"}],
                             "then": {"target": "p1", "action": "waive"}}])
    errors = validate_profile(p, D, AS_OF)
    assert len(errors) == 1 and "r1" in errors[0] and "assets_wan" in errors[0]


def test_replace_requires_value_and_fact_out_of_range():
    p1 = {"id": "p1", "field": "age", "op": "<=", "value": 30, "strength": "hard"}
    when = [{"field": "assets_wan", "op": ">=", "value": 1000}]
    p = make_profile(preferences=[p1], rules=[{"id": "r1", "when": when, "then": {"target": "p1", "action": "replace"}}])
    errors = validate_profile(p, D, AS_OF)
    assert len(errors) == 1 and "r1" in errors[0]
    # replace 的新值也要符合目标偏好的运算符
    p = make_profile(preferences=[p1], rules=[{"id": "r1", "when": when,
                                               "then": {"target": "p1", "action": "replace", "value": [30, 45]}}])
    assert len(validate_profile(p, D, AS_OF)) == 1
    # 事实超出范围、不在选项里
    assert any("height_cm" in e for e in validate_profile(make_profile(facts={"height_cm": 300}), D, AS_OF))
    assert any("suzhou" in e for e in validate_profile(make_profile(facts={"district": "suzhou"}), D, AS_OF))


def test_fact_shape_errors():
    for facts, fragment in [
        ({"shoe_size": 40}, "shoe_size"),
        ({"age": 30}, "age"),                         # 派生字段不能直接存
        ({"has_pet": "yes"}, "has_pet"),
        ({"interests": ["coffee", "skiing"]}, "skiing"),
        ({"height_cm": "178"}, "height_cm"),
        ({"income_wan": {"status": "declined", "value": 30}}, "income_wan"),
    ]:
        errors = validate_profile(make_profile(facts=facts), D, AS_OF)
        assert len(errors) >= 1 and any(fragment in e for e in errors), (facts, errors)


def test_duplicate_ids_are_reported():
    pref = {"field": "age", "op": "<=", "value": 30, "strength": "hard"}
    p = make_profile(preferences=[{"id": "p1", **pref}, {"id": "p1", **pref}])
    assert any("p1" in e for e in validate_profile(p, D, AS_OF))


def test_under_18_is_reported():
    assert any("18" in e for e in validate_profile(make_profile(facts={"birth_year": 2010}), D, AS_OF))


def test_exactly_18_is_allowed():
    assert validate_profile(make_profile(facts={"birth_year": 2008}), D, AS_OF) == []


def test_pool_entry_gaps():
    p = make_profile(preferences=[{"id": "p1", "field": "age", "op": "<=", "value": 30,
                                   "strength": "hard", "confirmed": False}])
    del p.facts["district"]; p.texts.self_description = ""
    gaps = pool_entry_gaps(p, D, photo_count=0)
    assert {"district", "p1", "self_description", "photos"} <= set(gaps)


def test_pool_entry_gaps_requires_known_and_confirmed_required_facts():
    p = make_profile(facts={"height_cm": {"value": 170, "confirmed": False},
                            "education": {"status": "declined"}},
                     rules=[{"id": "r9", "when": [{"field": "has_car", "op": "==", "value": True}],
                             "then": {"target": "p1", "action": "waive"}, "confirmed": False}],
                     preferences=[{"id": "p1", "field": "age", "op": "<=", "value": 30, "strength": "hard"}])
    p.texts.ideal_partner = "   "
    assert set(pool_entry_gaps(p, D, photo_count=1)) == {"height_cm", "education", "r9", "ideal_partner"}


def test_birth_year_upper_bound_follows_as_of_instead_of_a_fixed_year():
    # 字典里不写死出生年份上限：从 2027 年起，2009 年出生的人刚满 18 岁，应当合法
    assert D.get("birth_year").max is None
    assert validate_profile(make_profile(facts={"birth_year": 2009}), D, date(2027, 1, 1)) == []
    assert any("18" in e for e in validate_profile(make_profile(facts={"birth_year": 2010}), D, date(2027, 1, 1)))
    assert any("18" in e for e in validate_profile(make_profile(facts={"birth_year": 2030}), D, date(2027, 1, 1)))


def test_unconfirmed_custom_check_blocks_pool_entry():
    # 负责人决定 B：自定义确认项也要用户确认过才用
    p = make_profile(custom_checks=[{"id": "c1", "question": "对方是否介意另一半经常出差？", "confirmed": False}])
    assert "c1" in pool_entry_gaps(p, D, photo_count=1)
    p.custom_checks[0].confirmed = True
    assert pool_entry_gaps(p, D, photo_count=1) == []
