from datetime import date

import pytest

from matchmaker.dictionary import load_dictionary
from matchmaker.evaluate import FactState, Tri, eval_condition, fact_state
from matchmaker.profile import Condition
from tests.factories import make_profile

AS_OF = date(2026, 12, 6)
D = load_dictionary()


def other(**facts): return make_profile(user_id="u2", facts={"gender": "male", **facts})
def c(field, op, value): return Condition(field=field, op=op, value=value)


@pytest.mark.parametrize("facts, cond, expected", [
    ({"birth_year": 1998}, c("age", "<=", 30), Tri.SAT),            # 28 岁
    ({"birth_year": 1990}, c("age", "<=", 30), Tri.UNSAT),          # 36 岁
    ({"birth_year": 1996}, c("age", "between", [28, 30]), Tri.SAT), # 边界含在内
    ({"education": "master"}, c("education", ">=", "bachelor"), Tri.SAT),
    ({"education": "associate"}, c("education", ">=", "bachelor"), Tri.UNSAT),
    ({"district": "xuhui"}, c("district", "in", ["xuhui", "jingan"]), Tri.SAT),
    ({"smoking": "regularly"}, c("smoking", "not_in", ["regularly"]), Tri.UNSAT),
    ({"accepts_pets": True}, c("accepts_pets", "==", True), Tri.SAT),
    ({"interests": ["hiking", "coffee"]}, c("interests", "contains_any", ["coffee", "yoga"]), Tri.SAT),
    ({"interests": ["hiking"]}, c("interests", "contains_any", ["coffee"]), Tri.UNSAT),
    ({"income_wan": {"status": "declined"}}, c("income_wan", ">=", 50), Tri.UNSAT),
    ({}, c("accepts_pets", "==", True), Tri.UNKNOWN),
    ({"has_pet": {"value": True, "confirmed": False}}, c("has_pet", "==", True), Tri.UNKNOWN),
    ({"birth_year": {"status": "declined"}}, c("age", "<=", 30), Tri.UNSAT),
    ({"height_cm": 178}, c("height_cm", ">=", "175"), Tri.UNKNOWN),  # 类型不符不崩溃
])
def test_eval_condition(facts, cond, expected):
    assert eval_condition(cond, other(**facts), D, AS_OF) is expected


@pytest.mark.parametrize("facts, cond, expected", [
    ({"birth_year": 1996}, c("age", "between", [31, 35]), Tri.UNSAT),
    ({"birth_year": 1996}, c("age", "==", 30), Tri.SAT),
    ({"birth_year": 1996}, c("age", "!=", 30), Tri.UNSAT),
    ({"height_cm": 175}, c("height_cm", ">=", 175), Tri.SAT),
    ({"height_cm": 175}, c("height_cm", "<=", 174.5), Tri.UNSAT),
    ({"education": "master"}, c("education", "<=", "bachelor"), Tri.UNSAT),
    ({"education": "master"}, c("education", "in", ["master", "doctorate"]), Tri.SAT),
    ({"education": "master"}, c("education", "==", "master"), Tri.SAT),
    ({"marital_status": "divorced"}, c("marital_status", "!=", "divorced"), Tri.UNSAT),
    ({"marital_status": "divorced"}, c("marital_status", "not_in", ["widowed"]), Tri.SAT),
    ({"has_children": False}, c("has_children", "!=", True), Tri.SAT),
    ({"income_wan": 40}, c("income_wan", ">=", 50), Tri.UNSAT),
    ({"interests": []}, c("interests", "contains_any", ["coffee"]), Tri.UNSAT),
])
def test_more_operators(facts, cond, expected):
    assert eval_condition(cond, other(**facts), D, AS_OF) is expected


@pytest.mark.parametrize("facts, cond", [
    ({"height_cm": 178}, c("height_cm", "between", [175])),        # between 形状不对
    ({"height_cm": 178}, c("height_cm", "between", [190, 175])),   # 上下界写反
    ({"education": "master"}, c("education", ">=", "phd")),        # 选项不在字典里
    ({"has_car": True}, c("has_car", "==", "true")),               # 字符串当布尔
    ({"height_cm": 178}, c("height_cm", ">=", True)),              # 布尔当数字
    ({"district": "xuhui"}, c("district", "in", "xuhui")),         # in 不是列表
    ({"interests": ["coffee"]}, c("interests", "==", ["coffee"])), # tags 不支持 ==
    ({"height_cm": 178}, c("shoe_size", ">=", 40)),                # 字段不存在
    ({"height_cm": "178"}, c("height_cm", ">=", 175)),             # 对方的事实类型就不对
    ({}, c("occupation", "==", "医生")),                            # 文本字段
])
def test_malformed_conditions_are_unknown_not_errors(facts, cond):
    assert eval_condition(cond, other(**facts), D, AS_OF) is Tri.UNKNOWN


def test_age_unknown_when_birth_year_missing():
    p = other(); del p.facts["birth_year"]
    assert eval_condition(c("age", "<=", 30), p, D, AS_OF) is Tri.UNKNOWN


def test_age_unknown_when_birth_year_unconfirmed():
    p = other(birth_year={"value": 1998, "confirmed": False})
    assert eval_condition(c("age", "<=", 30), p, D, AS_OF) is Tri.UNKNOWN


def test_fact_state_kinds():
    p = other(birth_year=1998, income_wan={"status": "declined"})
    assert fact_state(p, "age", D, AS_OF) == FactState("known", 28)
    assert fact_state(p, "income_wan", D, AS_OF) == FactState("declined")
    assert fact_state(p, "assets_wan", D, AS_OF) == FactState("unknown")
    assert fact_state(p, "height_cm", D, AS_OF) == FactState("known", 165)


def test_tri_order_is_lenient_upwards():
    assert Tri.UNSAT < Tri.UNKNOWN < Tri.SAT
