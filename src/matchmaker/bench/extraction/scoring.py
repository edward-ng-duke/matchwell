"""提取结果与标准答案比对（PRD 13.1）。

- 内容相同：比较条件的含义，不比较写法（PRD 13.1）。选项类和是否类字段（enum、ordered_enum、district、bool）
  先换算成"满足它的取值集合"，集合相同即相同；数值和 tags 字段看 (field, op, value)，列表按集合比较
  （between 的 [低, 高] 除外，按顺序比较），数字按数值比较。规则看 when 的条件集合、action、
  replace 之后的条件，以及目标偏好的内容相同。
- fact_accuracy：标准答案里计分的事实中，提取结果的状态、值、是否已确认都相同的比例。
  text 类型字段和 unscored_facts 不计分。
- hard_recall：标准答案的硬条件中，提取结果里存在内容相同且也是 hard 的比例。
- strength_accuracy：内容相同的偏好对中，强度一致的比例。
- rule_accuracy：标准答案的规则中被匹配到的比例。
- no_fabrication：1 − 编造项数 ÷ 提取出的总项数。命中 must_not_extract 的项也算编造。
- trap_hits：全部用例里命中 must_not_extract 的提取项数（整数），达标条件是等于 0。
- 分母为 0 的指标记为 1.0。所有指标按"项"在全部用例上汇总，by_category 按类别分别汇总。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from matchmaker.bench.extraction.cases import Case
from matchmaker.dictionary import FieldDictionary, FieldType, load_dictionary
from matchmaker.intake.patch import normalized_text
from matchmaker.profile import Condition, Fact, Op, Preference, Profile, Rule, condition_error, is_number

THRESHOLDS = {"fact_accuracy": 0.95, "hard_recall": 0.95, "strength_accuracy": 0.90,
              "rule_accuracy": 0.85, "no_fabrication": 0.98}
METRICS = tuple(THRESHOLDS)            # 五项比例指标；trap_hits 另算（PRD 13.1：陷阱命中数必须为 0）
TRAP_HITS_MAX = 0


@dataclass
class ExtractionReport:
    extractor: str
    metrics: dict[str, float]          # 五项比例指标，加上 trap_hits（整数）
    passed: dict[str, bool]
    by_category: dict[str, dict[str, float]]
    failed_cases: list[str]
    partial_failed_cases: list[str] = field(default_factory=list)
    no_extractable_cases: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- 内容比较

def norm(v: Any) -> Any:
    """把值变成可比较、可哈希的形状：数字按数值，列表按集合，布尔与数字区分开。"""
    if isinstance(v, bool):
        return ("bool", v)
    if is_number(v):
        return ("num", float(v))
    if isinstance(v, str):
        return ("str", v)
    if v is None:
        return ("none",)
    if isinstance(v, (list, tuple)):
        return ("set", frozenset(norm(x) for x in v))
    return ("other", repr(v))


def norm_for_op(op: Op | str, v: Any) -> Any:
    """按运算符规整条件的值：between 的值是有序的 [低, 高]，不能按集合比较（写反的上下界不算相同）。"""
    if Op(op) is Op.BETWEEN and isinstance(v, (list, tuple)):
        return ("seq", tuple(norm(x) for x in v))
    return norm(v)


# 按含义比较的字段类型：条件换算成"满足它的取值集合"
_SET_TYPES = frozenset({FieldType.ENUM, FieldType.ORDERED_ENUM, FieldType.DISTRICT, FieldType.BOOL})


def satisfying_values(field: str, op: Op | str, value: Any, dictionary: FieldDictionary) -> frozenset | None:
    """选项类和是否类字段的条件所对应的"满足它的取值集合"。其他类型或条件本身不合法时返回 None。"""
    fd = dictionary.fields.get(field)
    if fd is None or fd.type not in _SET_TYPES or condition_error(field, op, value, dictionary) is not None:
        return None
    op = Op(op)
    domain = [True, False] if fd.type is FieldType.BOOL else list(fd.options or [])
    if op is Op.EQ:
        return frozenset(x for x in domain if x == value)
    if op is Op.NE:
        return frozenset(x for x in domain if x != value)
    if op is Op.IN:
        return frozenset(x for x in domain if x in value)
    if op is Op.NOT_IN:
        return frozenset(x for x in domain if x not in value)
    t = dictionary.option_rank(field, value)
    if op is Op.LE:
        return frozenset(x for x in domain if dictionary.option_rank(field, x) <= t)
    return frozenset(x for x in domain if dictionary.option_rank(field, x) >= t)   # Op.GE


def condition_key(c: Condition, dictionary: FieldDictionary) -> tuple:
    """条件的内容。选项类和是否类字段比较含义（满足它的取值集合），其他字段比较 (运算符, 值)。"""
    values = satisfying_values(c.field, c.op, c.value, dictionary)
    if values is not None:
        return (c.field, "satisfied_by", values)
    return (c.field, Op(c.op).value, norm_for_op(c.op, c.value))


def rule_key(rule: Rule, prefs_by_id: dict[str, Preference], dictionary: FieldDictionary) -> tuple:
    target = prefs_by_id.get(rule.then.target)
    if target is None:
        new_value: Any = norm(rule.then.value)
    elif rule.then.action == "replace":     # 比较 replace 之后的条件
        new_value = condition_key(Condition(field=target.field, op=target.op, value=rule.then.value), dictionary)
    else:
        new_value = norm(rule.then.value)
    return (frozenset(condition_key(c, dictionary) for c in rule.when), rule.then.action, new_value,
            condition_key(target, dictionary) if target is not None else None,
            rule.then.weight if rule.then.action == "downgrade" else None)


def fact_content(f: Fact) -> tuple:
    return (f.status, norm(f.value))


# ---------------------------------------------------------------- 计数

@dataclass
class _Counts:
    fact_total: int = 0
    fact_hit: int = 0
    hard_total: int = 0
    hard_hit: int = 0
    pair_total: int = 0
    pair_same: int = 0
    rule_total: int = 0
    rule_hit: int = 0
    items_total: int = 0
    items_fabricated: int = 0
    trap_hits: int = 0
    unsupported_content: int = 0

    def add(self, other: "_Counts") -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def metrics(self) -> dict[str, float]:
        """五项比例指标和 trap_hits（整数）。"""
        def ratio(num: int, den: int) -> float:
            return 1.0 if den == 0 else num / den
        return {
            "fact_accuracy": ratio(self.fact_hit, self.fact_total),
            "hard_recall": ratio(self.hard_hit, self.hard_total),
            "strength_accuracy": ratio(self.pair_same, self.pair_total),
            "rule_accuracy": ratio(self.rule_hit, self.rule_total),
            "no_fabrication": 1.0 - ratio(self.items_fabricated, self.items_total) if self.items_total else 1.0,
            "trap_hits": self.trap_hits,
            "unsupported_content": self.unsupported_content,
        }


def _scored_fact_keys(facts: dict[str, Fact], case: Case, dictionary: FieldDictionary) -> list[str]:
    keys = []
    for key in facts:
        if key in case.unscored_facts:
            continue
        fd = dictionary.fields.get(key)
        if fd is not None and fd.type is FieldType.TEXT:
            continue
        keys.append(key)
    return keys


def _pair_preferences(gold: list[Preference], extracted: list[Preference],
                      dictionary: FieldDictionary) -> dict[int, int]:
    """把标准答案的偏好与内容相同的提取偏好一一配对（优先强度也相同的）。返回 gold 下标 → extracted 下标。"""
    used: set[int] = set()
    pairs: dict[int, int] = {}
    for gi, g in enumerate(gold):
        key = condition_key(g, dictionary)
        candidates = [ei for ei, e in enumerate(extracted) if ei not in used and condition_key(e, dictionary) == key]
        if not candidates:
            continue
        same = [ei for ei in candidates if extracted[ei].strength == g.strength]
        ei = (same or candidates)[0]
        used.add(ei)
        pairs[gi] = ei
    return pairs


def _trapped(case: Case, kind: str, fields: set[str]) -> bool:
    return any(t.kind == kind and t.field in fields for t in case.must_not_extract)


def score_case(case: Case, extracted: Profile | None, dictionary: FieldDictionary) -> _Counts:
    gold = case.gold
    n = _Counts()
    gold_fact_keys = _scored_fact_keys(gold.facts, case, dictionary)
    n.fact_total = len(gold_fact_keys)
    n.hard_total = sum(p.strength == "hard" for p in gold.preferences)
    n.rule_total = len(gold.rules)
    if extracted is None:
        return n
    said = [normalized_text(turn.content) for turn in case.transcript if turn.role == "user"]
    for item in (*extracted.extra_facts, *extracted.custom_checks):
        quote = normalized_text(item.quote)
        n.unsupported_content += not quote or not any(quote in text for text in said)

    # 事实
    for key in gold_fact_keys:
        e = extracted.facts.get(key)
        g = gold.facts[key]
        if e is not None and fact_content(e) == fact_content(g) and e.confirmed == g.confirmed:
            n.fact_hit += 1
    for key in _scored_fact_keys(extracted.facts, case, dictionary):
        n.items_total += 1
        g = gold.facts.get(key)
        trapped = _trapped(case, "fact", {key})
        n.trap_hits += trapped
        if g is None or fact_content(g) != fact_content(extracted.facts[key]) or trapped:
            n.items_fabricated += 1

    # 偏好
    pairs = _pair_preferences(gold.preferences, extracted.preferences, dictionary)
    for gi, ei in pairs.items():
        g, e = gold.preferences[gi], extracted.preferences[ei]
        n.pair_total += 1
        n.pair_same += g.strength == e.strength
        n.hard_hit += g.strength == "hard" and e.strength == "hard"
    paired = set(pairs.values())
    for ei, e in enumerate(extracted.preferences):
        n.items_total += 1
        trapped = _trapped(case, "preference", {e.field})
        n.trap_hits += trapped
        if ei not in paired or trapped:
            n.items_fabricated += 1

    # 规则
    gold_prefs = {p.id: p for p in gold.preferences}
    ext_prefs = {p.id: p for p in extracted.preferences}
    gold_keys = [rule_key(r, gold_prefs, dictionary) for r in gold.rules]
    matched_ext: set[int] = set()
    for gk in gold_keys:
        for ei, r in enumerate(extracted.rules):
            if ei not in matched_ext and rule_key(r, ext_prefs, dictionary) == gk:
                matched_ext.add(ei)
                n.rule_hit += 1
                break
    for ei, r in enumerate(extracted.rules):
        n.items_total += 1
        fields = {c.field for c in r.when}
        target = ext_prefs.get(r.then.target)
        if target is not None:
            fields.add(target.field)
        trapped = _trapped(case, "rule", fields)
        n.trap_hits += trapped
        if ei not in matched_ext or trapped:
            n.items_fabricated += 1
    return n


def score(cases: list[Case], extracted: dict[str, Profile | None],
          dictionary: FieldDictionary | None = None, extractor: str = "") -> ExtractionReport:
    """None（或缺席）表示该用例提取失败：它的标准答案项全部算未命中，id 记入 failed_cases。"""
    dictionary = dictionary or load_dictionary()
    total = _Counts()
    by_cat: dict[str, _Counts] = defaultdict(_Counts)
    failed: list[str] = []
    for case in cases:
        result = extracted.get(case.id)
        if result is None:
            failed.append(case.id)
        counts = score_case(case, result, dictionary)
        total.add(counts)
        by_cat[case.category].add(counts)
    metrics = total.metrics()
    return ExtractionReport(
        extractor=extractor,
        metrics=metrics,
        passed={**{k: metrics[k] >= THRESHOLDS[k] for k in METRICS}, "trap_hits": metrics["trap_hits"] <= TRAP_HITS_MAX},
        by_category={cat: c.metrics() for cat, c in sorted(by_cat.items())},
        failed_cases=failed,
    )
