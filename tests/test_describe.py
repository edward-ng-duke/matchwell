from matchmaker.describe import describe_condition, describe_rule
from matchmaker.dictionary import load_dictionary
from matchmaker.profile import Condition, Preference, Rule

D = load_dictionary()


def c(field, op, value): return Condition(field=field, op=op, value=value)


def test_describe_condition_in_chinese():
    assert describe_condition(c("age", "between", [25, 32]), D) == "年龄在 25 到 32 之间"
    assert describe_condition(c("age", "<=", 30), D) == "年龄不超过 30"
    assert describe_condition(c("height_cm", ">=", 175), D) == "身高（厘米）至少 175"
    assert describe_condition(c("education", ">=", "bachelor"), D) == "学历至少是本科"
    assert describe_condition(c("district", "in", ["xuhui", "jingan"]), D) == "居住区域是徐汇或静安"
    assert describe_condition(c("smoking", "not_in", ["regularly"]), D) == "吸烟不是经常吸"
    assert describe_condition(c("has_children", "==", False), D) == "是否有孩子：否"
    assert describe_condition(c("interests", "contains_any", ["coffee", "hiking"]), D) == "兴趣包含咖啡、徒步中的任意一项"
    assert describe_condition(c("marital_status", "==", "never_married"), D) == "婚姻状况是未婚"
    assert describe_condition(c("marital_status", "!=", "divorced"), D) == "婚姻状况不是离异"


def test_describe_rule():
    target = Preference(id="p1", field="age", op="<=", value=30, strength="hard")
    rule = Rule(id="r1", when=[{"field": "assets_wan", "op": ">=", "value": 1000}],
                then={"target": "p1", "action": "replace", "value": 45})
    assert describe_rule(rule, target, D) == "如果对方资产（万元）至少 1000，那么「年龄不超过 30」改为「年龄不超过 45」"
    waive = rule.model_copy(update={"then": rule.then.model_copy(update={"action": "waive", "value": None})})
    assert describe_rule(waive, target, D).endswith("那么「年龄不超过 30」不再要求")
    down = rule.model_copy(update={"then": rule.then.model_copy(update={"action": "downgrade", "value": None})})
    assert describe_rule(down, target, D).endswith("那么「年龄不超过 30」从硬条件降为加分项")


def test_describe_ordered_enum_upper_bound_reads_naturally():
    assert describe_condition(c("smoking", "<=", "occasionally"), D) == "吸烟最多为偶尔吸"
    assert describe_condition(c("drinking", "<=", "socially"), D) == "饮酒最多为社交场合喝"
