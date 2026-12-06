import json
from datetime import date

import pytest
import yaml

from matchmaker.bench.extraction import (
    CATEGORIES,
    THRESHOLDS,
    BaselineLLMExtractor,
    Case,
    CaseError,
    EmptyExtractor,
    GoldEchoExtractor,
    load_cases,
    run,
    score,
)
from matchmaker.bench.extraction.__main__ import main as cli_main
from matchmaker.dictionary import load_dictionary
from matchmaker.llm import FakeChatModel
from matchmaker.profile import Fact, Preference, Profile

D = load_dictionary()
AS_OF = date(2026, 12, 6)

GOLD = {
    "user_id": "gold",
    "facts": {"height_cm": {"value": 163}, "education": {"value": "master"}},
    "preferences": [
        {"id": "p1", "field": "age", "op": "<=", "value": 30, "strength": "hard",
         "quote": "我希望对方30岁以下", "confirmed": True},
        {"id": "p2", "field": "height_cm", "op": ">=", "value": 175, "strength": "soft", "weight": 3,
         "quote": "最好175以上", "confirmed": True},
    ],
    "rules": [
        {"id": "r1", "when": [{"field": "assets_wan", "op": ">=", "value": 1000}],
         "then": {"target": "p1", "action": "replace", "value": 45},
         "quote": "如果对方有1000万，年龄不是问题", "confirmed": True},
    ],
}


def case(**kw) -> Case:
    """内存里的最小用例：gold 含 2 条事实、1 条硬条件 p1、1 条软偏好 p2、1 条规则 r1。"""
    cid = kw.pop("id", "explicit-001")
    data = {
        "id": cid,
        "category": "explicit",
        "description": "测试用例",
        "as_of": AS_OF,
        "transcript": [
            {"role": "agent", "content": "对另一半有什么要求？"},
            {"role": "user", "content": f"我希望对方30岁以下，最好175以上（{cid}）"},
            {"role": "agent", "content": "还有吗？"},
            {"role": "user", "content": "如果对方有1000万，年龄不是问题，那也别超过45吧"},
            {"role": "agent", "content": "你自己多高、什么学历？"},
            {"role": "user", "content": "163，硕士"},
        ],
        "gold": GOLD,
        "unscored_facts": ["nickname", "occupation"],
    }
    data.update(kw)
    return Case.model_validate(data)


def gold_copy(c: Case) -> Profile:
    return c.gold.model_copy(deep=True)


class FixedExtractor:
    """对每个用例返回预先改好的档案。"""
    name = "fixed"

    def __init__(self, mutate):
        self.mutate = mutate
        self.cases: dict = {}

    def bind(self, cases):
        self.cases = {tuple((t.role, t.content) for t in c.transcript): c for c in cases}
        return self

    def extract(self, transcript, dictionary, as_of):
        c = self.cases[tuple((t.role, t.content) for t in transcript)]
        p = gold_copy(c)
        self.mutate(p)
        return p


def perfect(r) -> bool:
    """五项比例指标都是 1.0，陷阱命中数为 0。"""
    return all(r.metrics[k] == 1.0 for k in THRESHOLDS) and r.metrics["trap_hits"] == 0


def run_with(mutate, cases=None):
    cases = cases or [case()]
    return run(cases, FixedExtractor(mutate).bind(cases), D)


def test_categories_and_thresholds_match_prd():
    assert len(CATEGORIES) == 9
    assert THRESHOLDS == {"fact_accuracy": 0.95, "hard_recall": 0.95, "strength_accuracy": 0.90,
                          "rule_accuracy": 0.85, "no_fabrication": 0.98}


def test_gold_echo_scores_perfect():
    cases = [case()]; r = run(cases, GoldEchoExtractor(cases), D)
    assert perfect(r) and all(r.passed.values())
    assert set(r.metrics) == {*THRESHOLDS, "trap_hits", "unsupported_content"}
    assert set(r.passed) == {*THRESHOLDS, "trap_hits"}
    assert r.failed_cases == [] and r.by_category["explicit"] == r.metrics


def test_empty_extractor():
    r = run([case()], EmptyExtractor(), D)
    assert r.metrics["fact_accuracy"] == 0 and r.metrics["hard_recall"] == 0
    assert r.metrics["rule_accuracy"] == 0 and r.metrics["no_fabrication"] == 1.0
    assert r.metrics["strength_accuracy"] == 1.0          # 没有内容相同的偏好对，分母为 0
    assert not r.passed["fact_accuracy"] and r.passed["no_fabrication"]


def test_hard_extracted_as_soft_hurts_recall_and_strength():
    def mutate(p):
        p.preferences[0].strength = "soft"; p.preferences[0].weight = 3
    r = run_with(mutate)
    assert r.metrics["hard_recall"] == 0.0 and r.metrics["strength_accuracy"] == 0.5
    assert r.metrics["no_fabrication"] == 1.0 and r.metrics["rule_accuracy"] == 1.0


def test_soft_extracted_as_hard_hurts_strength_only():
    def mutate(p):
        p.preferences[1].strength = "hard"
    r = run_with(mutate)
    assert r.metrics["hard_recall"] == 1.0 and r.metrics["strength_accuracy"] == 0.5
    assert r.metrics["no_fabrication"] == 1.0


def test_wrong_value_is_miss_and_fabrication():
    def mutate(p):
        p.preferences[0].value = 35
    r = run_with(mutate)
    assert r.metrics["hard_recall"] == 0.0 and r.metrics["no_fabrication"] < 1.0
    # 规则指向的偏好内容也变了，所以规则同样没匹配上、同样算编造：5 项里 2 项编造
    assert r.metrics["rule_accuracy"] == 0.0 and r.metrics["no_fabrication"] == pytest.approx(3 / 5)


def test_value_comparison_is_numeric_and_lists_are_sets():
    def mutate(p):
        p.preferences[0].value = 30.0
        p.facts["height_cm"] = Fact(value=163.0)
        p.preferences[2].value = ["jingan", "xuhui"]           # 标准答案是 ["xuhui", "jingan"]
    extra = {**GOLD, "preferences": GOLD["preferences"] + [
        {"id": "p3", "field": "district", "op": "in", "value": ["xuhui", "jingan"], "strength": "hard",
         "quote": "x", "confirmed": True}]}
    r = run_with(mutate, [case(gold=extra)])
    assert perfect(r)


@pytest.mark.parametrize("bad_value", [[35, 28], [28, 35, 35]])
def test_between_bounds_are_ordered_not_a_set(bad_value):
    # between 的值是有序的 [低, 高]，不是集合：上下界写反（计划 Review Focus 2 列出的常见模型错误）
    # 或多出一个元素都是不合法的条件，在匹配里会被判为 UNKNOWN 而失去过滤作用，不能算提取正确
    gold = {**GOLD, "preferences": [{**GOLD["preferences"][0], "op": "between", "value": [28, 35]},
                                    GOLD["preferences"][1]]}
    c = case(gold=gold)
    r = run([c], FixedExtractor(lambda p: setattr(p.preferences[0], "value", bad_value)).bind([c]), D)
    assert r.metrics["hard_recall"] == 0.0 and r.metrics["no_fabrication"] < 1.0


def test_rule_replacing_a_between_needs_ordered_bounds():
    gold = {**GOLD,
            "preferences": [{**GOLD["preferences"][0], "op": "between", "value": [28, 30]}, GOLD["preferences"][1]],
            "rules": [{**GOLD["rules"][0], "then": {"target": "p1", "action": "replace", "value": [28, 45]}}]}
    c = case(gold=gold)
    assert run([c], GoldEchoExtractor([c]), D).metrics["rule_accuracy"] == 1.0
    r = run([c], FixedExtractor(lambda p: setattr(p.rules[0].then, "value", [45, 28])).bind([c]), D)
    assert r.metrics["rule_accuracy"] == 0.0


def _gold_with(pref: dict) -> dict:
    return {**GOLD, "preferences": [GOLD["preferences"][0], GOLD["preferences"][1],
                                    {"id": "p3", "strength": "hard", "quote": "x", "confirmed": True, **pref}]}


@pytest.mark.parametrize("gold_cond, extracted_cond", [
    (("drinking", "!=", "regularly"), ("drinking", "<=", "socially")),
    (("drinking", "!=", "regularly"), ("drinking", "in", ["never", "socially"])),
    (("marital_status", "==", "never_married"), ("marital_status", "not_in", ["divorced", "widowed"])),
    (("has_pet", "!=", False), ("has_pet", "==", True)),
    (("education", "==", "doctorate"), ("education", ">=", "doctorate")),
    (("district", "==", "pudong"), ("district", "in", ["pudong"])),
])
def test_option_and_bool_conditions_compare_by_meaning(gold_cond, extracted_cond):
    f, op, v = gold_cond
    c = case(gold=_gold_with({"field": f, "op": op, "value": v}))

    def mutate(p):
        ef, eop, ev = extracted_cond
        p.preferences[2] = p.preferences[2].model_copy(update={"field": ef, "op": eop, "value": ev})
    r = run([c], FixedExtractor(mutate).bind([c]), D)
    assert r.metrics["hard_recall"] == 1.0 and r.metrics["no_fabrication"] == 1.0


@pytest.mark.parametrize("gold_cond, extracted_cond", [
    (("drinking", "!=", "regularly"), ("drinking", "==", "never")),
    (("marital_status", "==", "never_married"), ("marital_status", "!=", "divorced")),
    (("has_pet", "!=", False), ("has_pet", "==", False)),
    (("education", ">=", "bachelor"), ("education", ">=", "master")),
])
def test_different_option_sets_are_still_different(gold_cond, extracted_cond):
    f, op, v = gold_cond
    c = case(gold=_gold_with({"field": f, "op": op, "value": v}))

    def mutate(p):
        ef, eop, ev = extracted_cond
        p.preferences[2] = p.preferences[2].model_copy(update={"field": ef, "op": eop, "value": ev})
    r = run([c], FixedExtractor(mutate).bind([c]), D)
    assert r.metrics["hard_recall"] == pytest.approx(1 / 2) and r.metrics["no_fabrication"] < 1.0


def test_rule_when_and_replace_compare_by_meaning():
    gold = {**GOLD, "preferences": [{**GOLD["preferences"][0], "field": "smoking", "op": "==", "value": "never"},
                                    GOLD["preferences"][1]],
            "rules": [{"id": "r1", "when": [{"field": "has_property", "op": "==", "value": True},
                                            {"field": "education", "op": "in", "value": ["master", "doctorate"]}],
                       "then": {"target": "p1", "action": "replace", "value": "occasionally"},
                       "quote": "x", "confirmed": True}]}
    c = case(gold=gold)

    def mutate(p):
        p.preferences[0] = p.preferences[0].model_copy(update={"op": "<=", "value": "never"})
        p.rules[0].when = [p.rules[0].when[0].model_copy(update={"op": "!=", "value": False}),
                           p.rules[0].when[1].model_copy(update={"op": ">=", "value": "master"})]
        p.rules[0].then.value = "occasionally"          # 目标改成 <= 之后，<= occasionally 与 == occasionally 含义不同
    r = run([c], FixedExtractor(mutate).bind([c]), D)
    assert r.metrics["hard_recall"] == 1.0 and r.metrics["rule_accuracy"] == 0.0

    def mutate_same(p):                                 # 偏好写成 in [never]，replace 之后是 in [occasionally]
        p.preferences[0] = p.preferences[0].model_copy(update={"op": "in", "value": ["never"]})
        p.rules[0].when = [p.rules[0].when[0].model_copy(update={"op": "!=", "value": False}),
                           p.rules[0].when[1].model_copy(update={"op": ">=", "value": "master"})]
        p.rules[0].then.value = ["occasionally"]
    r = run([c], FixedExtractor(mutate_same).bind([c]), D)
    assert perfect(r)


def test_string_number_does_not_equal_number():
    def mutate(p):
        p.preferences[0].value = "30"
    assert run_with(mutate).metrics["hard_recall"] == 0.0


def test_extra_preference_is_fabrication():
    def mutate(p):
        p.preferences.append(Preference(id="p9", field="smoking", op="==", value="never",
                                        strength="hard", confirmed=True))
    r = run_with(mutate)
    assert r.metrics["no_fabrication"] == pytest.approx(5 / 6)
    assert r.metrics["hard_recall"] == 1.0


def test_duplicate_preference_counts_as_fabrication():
    def mutate(p):
        p.preferences.append(p.preferences[0].model_copy(update={"id": "p9"}))
    assert run_with(mutate).metrics["no_fabrication"] == pytest.approx(5 / 6)


def test_must_not_extract_trap_counts():
    trap_case = case(must_not_extract=[{"kind": "preference", "field": "weight_kg"},
                                       {"kind": "fact", "field": "income_wan"}])

    def mutate(p):
        p.preferences.append(Preference(id="p9", field="weight_kg", op="<=", value=60,
                                        strength="soft", weight=2, confirmed=True))
        p.facts["income_wan"] = Fact(value=30)
    r = run_with(mutate, [trap_case])
    assert r.metrics["no_fabrication"] == pytest.approx(5 / 7)     # 每项只算一次
    assert r.metrics["fact_accuracy"] == 1.0 and r.metrics["hard_recall"] == 1.0
    assert r.metrics["trap_hits"] == 2 and r.passed["trap_hits"] is False
    assert r.by_category["explicit"]["trap_hits"] == 2


def test_trap_hits_only_count_trapped_items():
    trap_case = case(must_not_extract=[{"kind": "preference", "field": "weight_kg"}])

    def mutate(p):                                 # 编造了一条不在陷阱里的偏好：算编造，不算陷阱命中
        p.preferences.append(Preference(id="p9", field="smoking", op="==", value="never",
                                        strength="hard", confirmed=True))
    r = run_with(mutate, [trap_case])
    assert r.metrics["trap_hits"] == 0 and r.passed["trap_hits"] and r.metrics["no_fabrication"] < 1.0


def test_trap_hits_sum_over_cases_and_items():
    a = case(id="a", must_not_extract=[{"kind": "fact", "field": "income_wan"}])
    b = case(id="b", category="fuzzy", must_not_extract=[{"kind": "preference", "field": "weight_kg"}])

    def mutate(p):
        p.facts["income_wan"] = Fact(value=30)
        p.preferences.append(Preference(id="p8", field="weight_kg", op="<=", value=60,
                                        strength="soft", weight=2, confirmed=True))
        p.preferences.append(Preference(id="p9", field="weight_kg", op="<=", value=70,
                                        strength="hard", confirmed=True))
    r = run([a, b], FixedExtractor(mutate).bind([a, b]), D)
    assert r.metrics["trap_hits"] == 3
    assert r.by_category["explicit"]["trap_hits"] == 1 and r.by_category["fuzzy"]["trap_hits"] == 2


def test_trap_overrides_gold_match():
    # 用例自相矛盾时（标准答案里有、又不许提取），按编造算；正式用例由 GoldEcho 测试保证不出现这种情况
    trap_case = case(must_not_extract=[{"kind": "rule", "field": "assets_wan"}])
    r = run(([trap_case]), GoldEchoExtractor([trap_case]), D)
    assert r.metrics["no_fabrication"] == pytest.approx(4 / 5) and r.metrics["trap_hits"] == 1


def test_rule_trap_matches_target_field():
    trap_case = case(must_not_extract=[{"kind": "rule", "field": "age"}])
    r = run(([trap_case]), GoldEchoExtractor([trap_case]), D)
    assert r.metrics["no_fabrication"] == pytest.approx(4 / 5) and r.metrics["trap_hits"] == 1


def test_unscored_and_text_facts_ignored():
    def mutate(p):
        p.facts["nickname"] = Fact(value="小林")          # 不计分
        p.facts["occupation"] = Fact(value="医生")        # text 类型
    r = run_with(mutate)
    assert perfect(r)
    gold_with_text = {**GOLD, "facts": {**GOLD["facts"], "nickname": {"value": "小林"},
                                        "occupation": {"value": "医生"}}}
    r = run([case(gold=gold_with_text)], EmptyExtractor(), D)
    assert r.metrics["fact_accuracy"] == 0.0               # 只有 2 条计分事实，都没提取到
    c = case(gold=gold_with_text, unscored_facts=[])
    r = run([c], FixedExtractor(lambda p: p.facts.pop("occupation")).bind([c]), D)
    assert r.metrics["fact_accuracy"] == 1.0               # occupation 是 text，即使不在 unscored_facts 也不计分


def test_fact_status_value_and_confirmed_must_match():
    r = run_with(lambda p: p.facts.__setitem__("height_cm", Fact(status="declined")))
    assert r.metrics["fact_accuracy"] == 0.5 and r.metrics["no_fabrication"] == pytest.approx(4 / 5)
    r = run_with(lambda p: p.facts.__setitem__("height_cm", Fact(value=163, confirmed=False)))
    # 推断出的事实标成未确认与标准答案不一致：算不准确，但内容没编，不算编造
    assert r.metrics["fact_accuracy"] == 0.5 and r.metrics["no_fabrication"] == 1.0
    r = run_with(lambda p: p.facts.__setitem__("hometown", Fact(value="jiangsu")))
    assert r.metrics["no_fabrication"] == pytest.approx(5 / 6)


@pytest.mark.parametrize("change", [
    lambda r: r.when.__setitem__(0, r.when[0].model_copy(update={"value": 500})),
    lambda r: setattr(r.then, "action", "waive") or setattr(r.then, "value", None),
    lambda r: setattr(r.then, "value", 40),
    lambda r: setattr(r.then, "target", "p2") or setattr(r.then, "value", 170),
    lambda r: r.when.append(r.when[0].model_copy(update={"field": "has_car", "op": "==", "value": True})),
])
def test_rule_needs_same_when_action_value_and_target(change):
    r = run_with(lambda p: change(p.rules[0]))
    assert r.metrics["rule_accuracy"] == 0.0 and r.metrics["no_fabrication"] == pytest.approx(4 / 5)


def test_rule_match_ignores_ids_and_when_order():
    gold = {**GOLD, "rules": [{**GOLD["rules"][0], "when": [
        {"field": "assets_wan", "op": ">=", "value": 1000}, {"field": "has_car", "op": "==", "value": True}]}]}
    c = case(gold=gold)

    def mutate(p):
        p.preferences[0].id = "a"; p.rules[0].then.target = "a"; p.rules[0].id = "x"
        p.rules[0].when.reverse()
    r = run([c], FixedExtractor(mutate).bind([c]), D)
    assert perfect(r)


def test_empty_denominators_score_one():
    no_rules = case(gold={**GOLD, "rules": []})
    r = run([no_rules], EmptyExtractor(), D)
    assert r.metrics["rule_accuracy"] == 1.0
    nothing = case(gold={"user_id": "gold"})
    r = run([nothing], EmptyExtractor(), D)
    assert perfect(r)


def test_metrics_aggregate_by_item_and_by_category():
    a = case(id="a")
    b = case(id="b", category="fuzzy", gold={**GOLD, "rules": []})
    r = run([a, b], FixedExtractor(lambda p: p.rules.clear()).bind([a, b]), D)
    assert r.metrics["rule_accuracy"] == 0.0                 # 只有 a 有规则，没提取到
    assert r.by_category["fuzzy"]["rule_accuracy"] == 1.0
    assert r.by_category["explicit"]["rule_accuracy"] == 0.0
    assert set(r.by_category) == {"explicit", "fuzzy"}


VALID_JSON_FOR_B = json.dumps({**GOLD, "preferences": [{**p, "confirmed": False} for p in GOLD["preferences"]]},
                              ensure_ascii=False)


def test_failed_extraction_is_recorded_and_run_continues():
    cases = [case(id="a"), case(id="b")]
    model = FakeChatModel(["乱码"] * 3 + [VALID_JSON_FOR_B])
    r = run(cases, BaselineLLMExtractor(model), D)
    assert r.failed_cases == ["a"] and r.metrics["hard_recall"] == 0.5


def test_invalid_profile_shape_is_a_failure_too():
    cases = [case(id="a"), case(id="b")]
    bad = json.dumps({"preferences": [{"field": "age"}]})          # 缺 id/op/value/strength
    r = run(cases, BaselineLLMExtractor(FakeChatModel([bad, VALID_JSON_FOR_B])), D)
    assert r.failed_cases == ["a"]


def test_extractor_exception_is_a_failure():
    class Boom:
        name = "boom"
        def extract(self, transcript, dictionary, as_of):
            raise RuntimeError("网络超时")
    r = run([case()], Boom(), D)
    assert r.failed_cases == ["explicit-001"] and r.metrics["hard_recall"] == 0.0


def test_baseline_marks_everything_confirmed():
    model = FakeChatModel([VALID_JSON_FOR_B])
    p = BaselineLLMExtractor(model).extract(case().transcript, D, AS_OF)
    assert all(x.confirmed for x in p.preferences) and p.preferences
    unconfirmed_rule = json.dumps({"facts": {}, "preferences": GOLD["preferences"],
                                   "rules": [{**GOLD["rules"][0], "confirmed": False}]}, ensure_ascii=False)
    p = BaselineLLMExtractor(FakeChatModel([unconfirmed_rule])).extract(case().transcript, D, AS_OF)
    assert p.rules[0].confirmed and p.user_id


def test_baseline_prompt_contains_dictionary_and_transcript():
    model = FakeChatModel([VALID_JSON_FOR_B])
    BaselineLLMExtractor(model).extract(case().transcript, D, AS_OF)
    call = model.calls[0]
    text = "\n".join(m["content"] for m in call["messages"])
    assert call["json_mode"] is True
    assert "education" in text and "doctorate" in text and "博士" in text
    assert "163，硕士" in text and "2026-12-06" in text


def _write_case(path, **overrides):
    data = case().model_dump(mode="json")
    data.update(overrides)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def test_load_cases_reads_yaml(tmp_path):
    _write_case(tmp_path / "explicit-001.yaml")
    _write_case(tmp_path / "fuzzy-001.yaml", id="fuzzy-001", category="fuzzy")
    cases = load_cases(tmp_path, D)
    assert [c.id for c in cases] == ["explicit-001", "fuzzy-001"] and cases[0].as_of == AS_OF


@pytest.mark.parametrize("overrides", [
    {"category": "nonsense"},
    {"gold": {**GOLD, "preferences": [{**GOLD["preferences"][0], "value": "30"}], "rules": []}},
    {"gold": {**GOLD, "facts": {"district": {"value": "suzhou"}}}},
    {"must_not_extract": [{"kind": "preference", "field": "shoe_size"}]},
    {"transcript": [{"role": "robot", "content": "hi"}]},
])
def test_load_cases_rejects_invalid_gold_and_unknown_category(tmp_path, overrides):
    _write_case(tmp_path / "bad.yaml", **overrides)
    with pytest.raises(CaseError):
        load_cases(tmp_path, D)


def test_load_cases_rejects_duplicate_ids(tmp_path):
    _write_case(tmp_path / "a.yaml")
    _write_case(tmp_path / "b.yaml")
    with pytest.raises(CaseError):
        load_cases(tmp_path, D)


def test_score_without_run():
    c = case()
    r = score([c], {c.id: None})
    assert r.failed_cases == [c.id] and r.metrics["fact_accuracy"] == 0.0


def test_cli_enforce_exit_code(tmp_path, capsys):
    cases_dir = tmp_path / "cases"; cases_dir.mkdir()
    _write_case(cases_dir / "explicit-001.yaml")
    out = tmp_path / "reports" / "extraction.json"
    code = cli_main(["--extractor", "empty", "--cases", str(cases_dir), "--out", str(out), "--enforce"])
    assert code == 1 and "未达标" in capsys.readouterr().out
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["extractor"] == "empty" and report["metrics"]["no_fabrication"] == 1.0
    assert cli_main(["--extractor", "gold", "--cases", str(cases_dir), "--out", str(out), "--enforce"]) == 0
    printed = capsys.readouterr().out
    assert "达标" in printed and "未达标" not in printed and "1.00" in printed
    assert cli_main(["--extractor", "empty", "--cases", str(cases_dir), "--out", str(out)]) == 0


def test_cli_reports_trap_hits_and_enforces_them(tmp_path, capsys, monkeypatch):
    cases_dir = tmp_path / "cases"; cases_dir.mkdir()
    _write_case(cases_dir / "explicit-001.yaml", must_not_extract=[{"kind": "rule", "field": "assets_wan"}])
    out = tmp_path / "o.json"
    # 用例自相矛盾（标准答案里的规则命中陷阱），gold 回显会命中 1 次
    monkeypatch.setattr("matchmaker.bench.extraction.cases.check_case", lambda case, d: [])
    code = cli_main(["--extractor", "gold", "--cases", str(cases_dir), "--out", str(out), "--enforce"])
    printed = capsys.readouterr().out
    assert code == 1 and "陷阱命中数" in printed
    assert json.loads(out.read_text(encoding="utf-8"))["metrics"]["trap_hits"] == 1


def test_cli_baseline_needs_model(tmp_path, capsys):
    cases_dir = tmp_path / "cases"; cases_dir.mkdir()
    _write_case(cases_dir / "explicit-001.yaml")
    with pytest.raises(SystemExit):
        cli_main(["--extractor", "baseline", "--cases", str(cases_dir), "--out", str(tmp_path / "o.json")])
