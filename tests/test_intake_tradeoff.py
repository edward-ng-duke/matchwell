from matchmaker.intake.params import IntakeParams
from matchmaker.intake.tradeoff import apply_tradeoff, next_tradeoff
from matchmaker.profile import Preference, Profile
from tests.intake_helpers import D, PARAMS


def soft(id, field, op, value, weight, confirmed=True) -> Preference:
    return Preference(id=id, field=field, op=op, value=value, strength="soft", weight=weight, quote="原话",
                      confirmed=confirmed)


def profile(*prefs) -> Profile:
    return Profile(user_id="u1", preferences=list(prefs))


THREE = profile(soft("p1", "height_cm", ">=", 175, 3), soft("p2", "district", "in", ["xuhui"], 5),
                soft("p3", "smoking", "==", "never", 4))


def test_next_tradeoff_prefers_closest_weights_and_skips_done():
    q = next_tradeoff(THREE, [], D, PARAMS)
    assert (q.first_id, q.second_id) == ("p1", "p3")            # 权重差 1，id 最小
    q = next_tradeoff(THREE, [["p1", "p3"]], D, PARAMS)
    assert (q.first_id, q.second_id) == ("p2", "p3")
    q = next_tradeoff(THREE, [["p3", "p1"], ["p2", "p3"]], D, PARAMS)   # 顺序不同也算问过
    assert (q.first_id, q.second_id) == ("p1", "p2")
    assert next_tradeoff(THREE, [["p1", "p3"], ["p2", "p3"], ["p1", "p2"]], D, PARAMS) is None


def test_tradeoff_text():
    q = next_tradeoff(THREE, [], D, PARAMS)
    assert q.text == ("A 满足「身高（厘米）至少 175」，但不满足「吸烟是不吸烟」；B 相反。"
                      "其他都差不多，你更想认识谁？")


def test_no_tradeoff_with_fewer_than_two_confirmed_soft():
    assert next_tradeoff(profile(soft("p1", "height_cm", ">=", 175, 3)), [], D, PARAMS) is None
    hard = Preference(id="p2", field="age", op="<=", value=30, strength="hard", quote="x", confirmed=True)
    assert next_tradeoff(profile(soft("p1", "height_cm", ">=", 175, 3), hard), [], D, PARAMS) is None
    pending = soft("p2", "smoking", "==", "never", 3, confirmed=False)
    assert next_tradeoff(profile(soft("p1", "height_cm", ">=", 175, 3), pending), [], D, PARAMS) is None


def test_tradeoff_stops_at_max():
    specs = [("height_cm", ">=", 170), ("smoking", "==", "never"), ("drinking", "<=", "socially"),
             ("education", ">=", "bachelor"), ("district", "in", ["xuhui"])]       # 五个不同字段，10 对
    five = profile(*[soft(f"p{i}", *specs[i - 1], 3) for i in range(1, 6)])
    done: list[list[str]] = []
    while (q := next_tradeoff(five, done, D, PARAMS)) is not None:
        done.append([q.first_id, q.second_id])
    assert len(done) == PARAMS.max_tradeoff_questions == 4
    assert next_tradeoff(five, done[:1], D, IntakeParams(max_tradeoff_questions=1)) is None


def test_apply_tradeoff_clamps_weights():
    # 权重 (5, 1) 选 a → (5, 1)；权重 (3, 3) 选 b → (2, 4)；unsure → 不变；confirmed 不变
    p = profile(soft("p1", "height_cm", ">=", 175, 5), soft("p2", "smoking", "==", "never", 1))
    out = apply_tradeoff(p, ["p1", "p2"], "a")
    assert [x.weight for x in out.preferences] == [5, 1]
    p = profile(soft("p1", "height_cm", ">=", 175, 3), soft("p2", "smoking", "==", "never", 3))
    out = apply_tradeoff(p, ["p1", "p2"], "b")
    assert [x.weight for x in out.preferences] == [2, 4] and all(x.confirmed for x in out.preferences)
    assert apply_tradeoff(p, ["p1", "p2"], "unsure") == p
    assert [x.weight for x in apply_tradeoff(p, ["p1", "p2"], "a").preferences] == [4, 2]
    assert [x.weight for x in p.preferences] == [3, 3]          # 原档案不被修改
    # 其中一条已经不在了：不改
    assert apply_tradeoff(p, ["p1", "p9"], "a") == p


def test_no_tradeoff_between_two_preferences_on_the_same_field():
    # "A 满足身高≥180 但不满足身高≥175"是不可能的人（负责人决定 C）
    p = profile(soft("p1", "height_cm", ">=", 175, 3), soft("p2", "height_cm", ">=", 180, 3),
                soft("p3", "smoking", "==", "never", 5))
    pairs = []
    done = []
    while (q := next_tradeoff(p, done, D, PARAMS)) is not None:
        pairs.append({q.first_id, q.second_id})
        done.append([q.first_id, q.second_id])
    assert {"p1", "p2"} not in pairs and len(pairs) == 2
    assert next_tradeoff(profile(soft("p1", "height_cm", ">=", 175, 3), soft("p2", "height_cm", "<=", 185, 3)),
                         [], D, PARAMS) is None
