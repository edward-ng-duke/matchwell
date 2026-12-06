import math

import pytest

from matchmaker.evaluate import evaluate_direction
from matchmaker.matching.scoring import (
    direction_score,
    mutual_score,
    satisfaction,
    structural_score,
    unknown_penalty,
)
from matchmaker.params import Params
from tests.matching_helpers import AS_OF, D, hard, man, soft, woman


def _result(pref, facts, rules=None):
    owner = woman("w1", preferences=[pref], rules=rules)
    other = man("m1", facts=facts)
    return evaluate_direction(owner, other, D, AS_OF).results[0], other


@pytest.mark.parametrize("pref, facts, expected", [
    (soft("p", "height_cm", ">=", 175, 4), {"height_cm": 178}, 1.0),
    (soft("p", "height_cm", ">=", 175, 4), {"height_cm": 173}, 0.6),          # 容差 5
    (soft("p", "height_cm", ">=", 175, 4), {"height_cm": 165}, 0.0),
    (soft("p", "income_wan", ">=", 50, 3), {"income_wan": 41}, 0.4),          # 容差 0.3 × 50 = 15
    (soft("p", "age", "between", [28, 35], 3), {"birth_year": 1989}, 0.6),    # 37 岁，容差 5
    (soft("p", "education", ">=", "master", 3), {"education": "bachelor"}, 0.5),
    (soft("p", "education", ">=", "master", 3), {"education": "associate"}, 0.0),
    (soft("p", "smoking", "==", "never", 3), {"smoking": "occasionally"}, 0.0),
    (soft("p", "interests", "contains_any", ["coffee", "yoga", "hiking"], 2), {"interests": ["coffee"]}, 1 / 3),
    (soft("p", "accepts_pets", "==", True, 5), {}, 0.5),
    (soft("p", "income_wan", ">=", 50, 3), {"income_wan": {"status": "declined"}}, 0.25),
    (soft("p", "birth_year", ">=", 1990, 3), {"birth_year": 1989}, 0.0),      # 字段没有容差
])
def test_satisfaction(pref, facts, expected):
    result, other = _result(pref, facts)
    assert satisfaction(result, other, D, AS_OF, Params()) == pytest.approx(expected)


@pytest.mark.parametrize("pref, facts, expected", [
    (soft("p", "height_cm", "<=", 170, 3), {"height_cm": 172}, 0.6),          # 超出上界
    (soft("p", "age", "between", [28, 35], 3), {"birth_year": 2000}, 0.6),    # 26 岁，低于下界 2 岁
    (soft("p", "height_cm", "==", 175, 3), {"height_cm": 176}, 0.8),
    (soft("p", "height_cm", "!=", 175, 3), {"height_cm": 175}, 0.0),
    (soft("p", "height_cm", "!=", 175, 3), {"height_cm": 176}, 1.0),
    (soft("p", "education", "<=", "bachelor", 3), {"education": "master"}, 0.5),
    (soft("p", "education", "<=", "bachelor", 3), {"education": "doctorate"}, 0.0),
    (soft("p", "education", "in", ["master", "doctorate"], 3), {"education": "bachelor"}, 0.0),
    (soft("p", "district", "in", ["xuhui", "jingan"], 3), {"district": "jingan"}, 1.0),
    (soft("p", "accepts_pets", "==", True, 3), {"accepts_pets": False}, 0.0),
    (soft("p", "interests", "contains_any", ["coffee", "yoga"], 2), {"interests": ["coffee", "yoga", "music"]}, 1.0),
    (soft("p", "interests", "contains_any", ["coffee", "yoga"], 2), {"interests": ["music"]}, 0.0),
    (soft("p", "income_wan", ">=", 0, 3), {"income_wan": 0}, 1.0),
    (soft("p", "income_wan", "<=", 0, 3), {"income_wan": 5}, 0.0),           # 相对容差算出 0 → 不满足即 0
])
def test_satisfaction_more_cases(pref, facts, expected):
    result, other = _result(pref, facts)
    assert satisfaction(result, other, D, AS_OF, Params()) == pytest.approx(expected)


def test_unknown_and_near_satisfaction_come_from_params():
    p = Params(unknown_soft_satisfaction=0.3, ordered_enum_near_satisfaction=0.7)
    result, other = _result(soft("p", "accepts_pets", "==", True, 5), {})
    assert satisfaction(result, other, D, AS_OF, p) == pytest.approx(0.3)
    result, other = _result(soft("p", "education", ">=", "master", 3), {"education": "bachelor"})
    assert satisfaction(result, other, D, AS_OF, p) == pytest.approx(0.7)


def test_hard_and_waived_have_no_satisfaction():
    result, other = _result(hard("p", "height_cm", ">=", 175), {"height_cm": 173})
    assert result.strength == "hard"
    assert satisfaction(result, other, D, AS_OF, Params()) is None
    rule = {"id": "r1", "when": [{"field": "income_wan", "op": ">=", "value": 50}],
            "then": {"target": "p", "action": "waive"}}
    result, other = _result(soft("p", "height_cm", ">=", 175, 3), {"height_cm": 173, "income_wan": 60}, [rule])
    assert result.strength == "waived"
    assert satisfaction(result, other, D, AS_OF, Params()) is None


def test_downgraded_preference_scores_with_rule_weight():
    rule = {"id": "r1", "when": [{"field": "income_wan", "op": ">=", "value": 50}],
            "then": {"target": "p1", "action": "downgrade", "weight": 2}}
    owner = woman("w1", preferences=[hard("p1", "height_cm", ">=", 180, weight=5),
                                     soft("p2", "education", ">=", "bachelor", 2)], rules=[rule])
    other = man("m1", facts={"height_cm": 178, "income_wan": 60})
    direction = evaluate_direction(owner, other, D, AS_OF)
    downgraded = direction.results[0]
    assert (downgraded.strength, downgraded.weight) == ("soft", 2)
    assert satisfaction(downgraded, other, D, AS_OF, Params()) == pytest.approx(0.6)
    # 权重取规则的 2，而不是原偏好的 5：(2 × 0.6 + 2 × 1.0) / 4
    assert structural_score(direction, other, D, AS_OF, Params()) == pytest.approx(0.8)


def test_structural_score():
    # 权重 4 满足度 0.6，权重 2 满足度 1.0 → (2.4 + 2.0) / 6；硬条件不参与
    owner = woman("w1", preferences=[soft("p1", "height_cm", ">=", 175, 4),
                                     soft("p2", "education", ">=", "bachelor", 2),
                                     hard("p3", "birth_year", ">=", 1985)])
    other = man("m1", facts={"height_cm": 173})
    direction = evaluate_direction(owner, other, D, AS_OF)
    assert structural_score(direction, other, D, AS_OF, Params()) == pytest.approx(0.7333, abs=1e-4)


def test_structural_score_without_soft_preferences_is_one():
    other = man("m1")
    for prefs in ([], [hard("p1", "height_cm", ">=", 170)]):
        direction = evaluate_direction(woman("w1", preferences=prefs), other, D, AS_OF)
        assert structural_score(direction, other, D, AS_OF, Params()) == 1.0


def test_unknown_penalty():
    p = Params()
    assert unknown_penalty(0, p) == 1.0
    assert unknown_penalty(3, p) == pytest.approx(0.7)
    assert unknown_penalty(9, p) == 0.5


def test_direction_and_mutual():
    p = Params()
    assert direction_score(0.8, 0.5, 0, p) == pytest.approx(0.71)
    assert direction_score(0.8, 0.5, 2, p) == pytest.approx(0.568)
    assert direction_score(0.8, 0.5, 7, p) == pytest.approx(0.355)            # 惩罚不低于 0.5
    assert direction_score(0.8, None, 0, p) == pytest.approx(0.8)
    assert mutual_score(0.81, 0.49) == pytest.approx(0.63)
    assert mutual_score(0.0, 0.9) == 0.0
    assert mutual_score(0.64, 0.64) == pytest.approx(math.sqrt(0.64 * 0.64))
