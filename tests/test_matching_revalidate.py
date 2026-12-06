import pytest

from matchmaker.matching.pool_feedback import compatible_count, pool_is_small
from matchmaker.matching.revalidate import revalidate
from matchmaker.params import Params
from tests.matching_helpers import AS_OF, D, hard, man, woman

BAD_PREF = {"id": "bad", "field": "height_cm", "op": ">=", "value": "很高", "strength": "hard"}


def _pair(now_fails):
    w = woman("w1", preferences=[hard("h", "accepts_pets", "==", True)])
    m = man("m1", facts={"accepts_pets": False} if now_fails else {})     # 未知 → 现在明确为 False
    return w, m


@pytest.mark.parametrize("stage, now_fails, expected", [
    ("before_shown", False, "keep"), ("before_shown", True, "end_silently"),
    ("deciding", False, "keep"), ("deciding", True, "end_not_matched"),
    ("after_mutual_yes", False, "keep"), ("after_mutual_yes", True, "keep"),
])
def test_revalidate(stage, now_fails, expected):
    w, m = _pair(now_fails)
    assert revalidate(w, m, stage, D, AS_OF) == expected
    assert revalidate(m, w, stage, D, AS_OF) == expected


@pytest.mark.parametrize("stage, expected", [
    ("before_shown", "end_silently"), ("deciding", "end_not_matched"), ("after_mutual_yes", "keep"),
])
def test_revalidate_invalid_profile_counts_as_failing(stage, expected):
    w = woman("w1", preferences=[BAD_PREF])          # 格式不合法的硬条件在过滤里会被当作"未知"放行
    m = man("m1")
    assert revalidate(w, m, stage, D, AS_OF) == expected
    assert revalidate(m, w, stage, D, AS_OF) == expected


def _feedback_pool():
    return [
        man("m1", facts={"height_cm": 180}), man("m2", facts={"height_cm": 182}), man("m3", facts={"height_cm": 176}),
        man("m4", facts={"height_cm": 170}),                                          # 不满足女方的硬条件
        man("m5", facts={"height_cm": 180}, preferences=[hard("x", "height_cm", ">=", 170)]),   # 女方 165，不满足他
        man("m6", facts={"height_cm": 180}, status="paused"),
        man("m7", facts={"height_cm": 180}, preferences=[BAD_PREF]),                 # 格式不合法
        woman("w2"),
    ]


def test_compatible_count():
    # 池子：3 个双向通过的男性、1 个不满足女方硬条件的、1 个女方不满足其硬条件的、1 个已暂停的、1 个女性 → 3
    w = woman("w1", preferences=[hard("h", "height_cm", ">=", 175)])
    assert compatible_count(w, _feedback_pool(), D, AS_OF) == 3
    assert compatible_count(w, _feedback_pool() + [w], D, AS_OF) == 3          # 本人在池子里也不计


def test_compatible_count_for_onboarding_user():
    w = woman("w1", preferences=[hard("h", "height_cm", ">=", 175)], status="onboarding")
    assert compatible_count(w, _feedback_pool(), D, AS_OF) == 3


def test_compatible_count_ignores_capacity_and_unknown_gender():
    w = woman("w1", facts={"gender": {"status": "declined"}})
    assert compatible_count(w, _feedback_pool(), D, AS_OF) == 0
    m = man("m9")
    assert compatible_count(m, _feedback_pool(), D, AS_OF) == 1               # 只有 w2


def test_pool_is_small():
    assert pool_is_small(9, Params()) and not pool_is_small(10, Params())
    assert pool_is_small(10, Params(pool_small_threshold=11))


def test_compatible_count_is_zero_when_users_own_profile_is_invalid():
    # 本人格式有误的硬条件会被判成"未知"而放行，人数会虚高；不合法时直接返回 0
    pool = [man(f"m{i}") for i in range(3)]
    ok = woman("w1", preferences=[hard("h", "height_cm", ">=", 170)])
    bad = woman("w1", preferences=[hard("h", "height_cm", ">=", "很高")])
    assert compatible_count(ok, pool, D, AS_OF) == 3
    assert compatible_count(bad, pool, D, AS_OF) == 0
