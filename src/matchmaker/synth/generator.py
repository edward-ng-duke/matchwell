"""虚拟用户生成器（PRD 13.2）。分布读自 config/synth/<池子>.yaml，所有随机由 seed 决定，不调用 LLM。

每个虚拟用户有一组隐藏的性格特征（本人的特征和想要的对方特征，各 6 个维度，取值 -1 到 1）。
"我是什么样的人"由本人特征生成，"我想找什么样的人"由想要的特征生成。隐藏特征不进 Profile，
另存为池子文件旁边的 <池名>.traits.json，只供 benchmark 分析使用。
"""

from __future__ import annotations

import json
import math
import random
from datetime import date
from pathlib import Path
from typing import Any, Callable

import yaml

from matchmaker.describe import describe_condition, describe_rule
from matchmaker.dictionary import FieldDictionary, Visibility
from matchmaker.evaluate import _compare
from matchmaker.paths import CONFIG_DIR, REPO_ROOT
from matchmaker.profile import Fact, Preference, Profile, Rule, RuleEffect, Texts, Condition, validate_profile

SYNTH_CONFIG_DIR = CONFIG_DIR / "synth"
DEFAULT_SYNTH_PATH = SYNTH_CONFIG_DIR / "loose.yaml"
POOLS_DIR = REPO_ROOT / "benchmarks" / "matching" / "pools"

# 隐藏性格特征的维度（键 → 中文名）。中文名只用于文档和分析，不出现在生成的文字里。
TRAIT_DIMS: dict[str, str] = {
    "extraversion": "外向程度",
    "planning": "计划性",
    "ambition": "事业心程度",
    "family": "顾家程度",
    "adventure": "爱冒险程度",
    "expressiveness": "情感表达程度",
}
TRAIT_LEVELS = ("very_low", "low", "high", "very_high")
Traits = dict[str, dict[str, float]]      # {"self": {维度: 取值}, "wanted": {维度: 取值}}

Spec = tuple[str, str, Any]            # (field, op, value)


class SynthConfigError(ValueError):
    """分布配置与字段字典或短语库对不上。"""


# ---------------------------------------------------------------- 随机工具

def _wchoice(rng: random.Random, weights: dict) -> Any:
    keys = list(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]


def _trunc_normal(rng: random.Random, mean: float, sd: float, lo: float, hi: float) -> float:
    for _ in range(100):
        x = rng.gauss(mean, sd)
        if lo <= x <= hi:
            return x
    return min(max(mean, lo), hi)


def _uniform_int(rng: random.Random, bounds: list[int]) -> int:
    return rng.randint(int(bounds[0]), int(bounds[1]))


def _round_up(x: float, step: int) -> int:
    return int(math.ceil(x / step) * step)


def _round_to(x: float, step: int) -> int:
    return int(round(x / step) * step)


# ---------------------------------------------------------------- 配置

def load_synth_config(path: Path, dictionary: FieldDictionary) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    errors: list[str] = []

    def check_options(field: str, keys) -> None:
        options = dictionary.get(field).options
        if options is None:          # bool 字段
            options = [True, False]
        bad = [k for k in keys if k not in options]
        if bad:
            errors.append(f"{field} 的分布里有字典之外的取值：{bad}")

    check_options("education", cfg["education_weights"])
    check_options("industry", cfg["industry_weights"])
    check_options("industry", cfg["occupations"])
    check_options("district", cfg["district_weights"])
    check_options("hometown", cfg["hometown_weights"])
    check_options("marital_status", cfg["marital_status_weights"])
    check_options("relationship_goal", cfg["relationship_goal_weights"])
    for group in cfg["district_groups"].values():
        check_options("district", group)
    for field, weights in cfg["option_weights"].items():
        check_options(field, weights)
    for field in cfg["missing_rate"]:
        if field not in dictionary.fields:
            errors.append(f"missing_rate 里的字段 {field} 不在字典里")
    if set(cfg["traits"]["coupling"]) != set(TRAIT_DIMS):
        errors.append(f"traits.coupling 的维度必须是 {sorted(TRAIT_DIMS)}")
    if errors:
        raise SynthConfigError("；".join(errors))
    cfg["text_bank"] = load_text_bank(Path(path).parent / cfg["texts_file"])
    return cfg


def load_text_bank(path: Path) -> dict:
    """短语库：{"self" | "wanted": {维度: {档: [措辞, ...]}}}。"""
    bank = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for part in ("self", "wanted"):
        if set(bank.get(part, {})) != set(TRAIT_DIMS):
            raise SynthConfigError(f"{path} 的 {part} 必须恰好包含维度 {sorted(TRAIT_DIMS)}")
        for dim, levels in bank[part].items():
            if set(levels) != set(TRAIT_LEVELS) or not all(levels.values()):
                raise SynthConfigError(f"{path} 的 {part}.{dim} 必须给 {list(TRAIT_LEVELS)} 每一档至少一种措辞")
        known = {s for levels in bank[part].values() for items in levels.values() for s in items}
        conflicts = (bank.get("conflicts") or {}).get(part) or {}
        unknown = [s for s in conflicts if s not in known]
        if unknown:
            raise SynthConfigError(f"{path} 的 conflicts.{part} 里有短语库之外的措辞：{unknown}")
    return bank


# ---------------------------------------------------------------- 一个人的事实

class _Person:
    """生成过程中的一个人：已知的值（不论最终是否写进档案）和最终的事实。"""

    def __init__(self, gender: str):
        self.gender = gender
        self.values: dict[str, Any] = {}       # 这个人"真实"的值
        self.facts: dict[str, Fact] = {}       # 写进档案的事实

    def known(self, field: str) -> Any | None:
        f = self.facts.get(field)
        return f.value if f is not None and f.status == "known" else None


def _tilt(weights: dict, up: list, down: list, x: float) -> dict:
    """把 up 里的取值权重乘 e^x、down 里的乘 e^(−x)。"""
    return {k: w * (math.exp(x) if k in up else math.exp(-x) if k in down else 1.0) for k, w in weights.items()}


def _weighted_sample(rng: random.Random, weights: dict, k: int) -> set:
    """按权重不放回地抽 k 个（权重为 0 的不抽）。每个选项消耗一个随机数，顺序固定。"""
    keyed = []
    for option, w in weights.items():
        u = rng.random()
        if w > 0:
            keyed.append((u ** (1.0 / w), option))
    keyed.sort(key=lambda t: t[0], reverse=True)
    return {option for _, option in keyed[:k]}


def _make_facts(p: _Person, rng: random.Random, cfg: dict, d: FieldDictionary, as_of: date,
                own: dict[str, float]) -> None:
    """own 是本人的隐藏特征：通过 cfg["trait_links"] 轻微影响部分字段的分布。"""
    g = p.gender
    v = p.values
    links = cfg["trait_links"]
    a = cfg["age"]
    age = int(round(_trunc_normal(rng, a["mean"], a["sd"], a["min"], a["max"])))
    v["age"] = age
    v["birth_year"] = as_of.year - age
    h = cfg["height_cm"][g]
    v["height_cm"] = int(round(_trunc_normal(rng, h["mean"], h["sd"], h["min"], h["max"])))
    w = cfg["weight_kg"]
    bmi = rng.gauss(w[g]["bmi_mean"], w[g]["bmi_sd"])
    v["weight_kg"] = int(min(max(round(bmi * (v["height_cm"] / 100) ** 2), w["min"]), w["max"]))
    v["education"] = _wchoice(rng, cfg["education_weights"])
    industry_weights = _tilt(cfg["industry_weights"], links["ambitious_industries"], links["steady_industries"],
                             links["ambition_industry"] * own["ambition"])
    industry = _wchoice(rng, industry_weights)
    while industry == "student" and age > cfg["student_max_age"]:
        industry = _wchoice(rng, industry_weights)
    v["industry"] = industry
    v["occupation"] = rng.choice(cfg["occupations"][industry])

    inc = cfg["income_wan"]
    log_income = (math.log(inc["median"]) + inc["log_per_year"] * (age - inc["pivot_age"])
                  + inc["education_log_offset"][v["education"]] + links["ambition_income"] * own["ambition"]
                  + rng.gauss(0, inc["sigma"]))
    v["income_wan"] = int(min(max(round(math.exp(log_income)), inc["min"]), inc["max"]))
    ast = cfg["assets_wan"]
    log_assets = (math.log(ast["median"]) + ast["log_per_year"] * (age - ast["pivot_age"])
                  + ast["income_log_coef"] * (log_income - math.log(inc["median"])) + rng.gauss(0, ast["sigma"]))
    v["assets_wan"] = int(min(max(round(math.exp(log_assets)), ast["min"]), ast["max"]))

    v["district"] = _wchoice(rng, cfg["district_weights"])
    listed = cfg["hometown_weights"]
    others = [o for o in d.get("hometown").options if o not in listed]
    hometown_weights = {**listed, **{o: cfg["other_hometown_total"] / len(others) for o in others}}
    v["hometown"] = _wchoice(rng, hometown_weights)
    v["marital_status"] = _wchoice(rng, cfg["marital_status_weights"])
    v["has_children"] = rng.random() < cfg["has_children_rate"][v["marital_status"]]
    v["relationship_goal"] = _wchoice(rng, _tilt(cfg["relationship_goal_weights"], ["marriage"], ["open_to_meet"],
                                                 links["family_goal"] * own["family"]))
    for field, weights in cfg["option_weights"].items():
        if field == "wants_children":
            weights = _tilt(weights, ["yes"], ["no"], links["family_wants_children"] * own["family"])
        v[field] = _wchoice(rng, weights)
    if v["has_pet"]:
        v["accepts_pets"] = True
    k = _uniform_int(rng, [cfg["interests_count"]["min"], cfg["interests_count"]["max"]])
    options = d.get("interests").options
    excluded = set(cfg["interest_exclusions"]["sport_interests"]) if v["exercise"] == "rarely" else set()
    if v["accepts_pets"] is False:
        excluded.add("pets")
    if v["drinking"] == "never":
        excluded.add("wine_tasting")
    interest_weights = {}
    for o in options:
        w = 0.0 if o in excluded else 1.0
        if o in links["outdoor_interests"]:
            w *= math.exp(links["adventure_outdoor"] * own["adventure"])
        if o in links["social_interests"]:
            w *= math.exp(links["extraversion_social"] * own["extraversion"])
        interest_weights[o] = w
    chosen = _weighted_sample(rng, interest_weights, k)
    v["interests"] = [o for o in options if o in chosen]
    v["nickname"] = (rng.choice(cfg["nickname_parts"]["prefix"]) + rng.choice(cfg["nickname_parts"]["core"])
                     + rng.choice(cfg["nickname_parts"]["suffix"]))
    v["gender"] = g

    for key, fd in d.fields.items():
        if fd.derived_from:
            continue
        visibility = fd.default_visibility
        if fd.required_for_pool:
            p.facts[key] = Fact(value=v[key], visibility=visibility)
        elif fd.ask_at_intake:
            if rng.random() < cfg["declined_rate"]:
                p.facts[key] = Fact(status="declined", visibility=visibility)
            else:
                if rng.random() < cfg["match_only_rate"].get(key, 0.0):
                    visibility = Visibility.MATCH_ONLY
                p.facts[key] = Fact(value=v[key], visibility=visibility)
        elif rng.random() >= cfg["missing_rate"][key]:
            p.facts[key] = Fact(value=v[key], visibility=visibility)


# ---------------------------------------------------------------- 偏好模板

def _age_spec(p: _Person, rng, cfg, d, soft: bool) -> Spec | None:
    ap = cfg["age_pref"][p.gender]
    age = p.values["age"]
    below, above = _uniform_int(rng, ap["below"]), _uniform_int(rng, ap["above"])
    if soft:                       # 软偏好的范围窄一些
        below, above = max(1, below - 1), max(1, above - 2)
    lo, hi = max(cfg["age_pref"]["floor"], age - below), age + above
    if rng.random() < 0.25:
        return ("age", "<=", hi)
    return ("age", "between", [lo, hi])


def _height_min_spec(p, rng, cfg, d, soft) -> Spec | None:
    if p.gender != "female":
        return None
    hp = cfg["height_min_pref"]
    own = p.values["height_cm"]
    value = _round_up(own + _uniform_int(rng, hp["above_own"]), hp["round_to"])
    return ("height_cm", ">=", min(max(value, own), 200))


def _height_max_spec(p, rng, cfg, d, soft) -> Spec | None:
    if p.gender != "male":
        return None
    return ("height_cm", "<=", p.values["height_cm"] + _uniform_int(rng, cfg["height_max_pref"]["above_own"]))


def _education_min_spec(p, rng, cfg, d, soft) -> Spec | None:
    options = d.get("education").options
    rank = options.index(p.values["education"]) - rng.choice([0, 1])
    if rank <= 0:
        return None
    return ("education", ">=", options[rank])


def _education_up_spec(p, rng, cfg, d, soft) -> Spec | None:
    options = d.get("education").options
    rank = min(options.index(p.values["education"]) + 1, len(options) - 1)
    return ("education", ">=", options[rank])


def _never_married_spec(p, rng, cfg, d, soft) -> Spec | None:
    if p.values["marital_status"] != "never_married":
        return None
    if rng.random() < 0.5:
        return ("marital_status", "==", "never_married")
    return ("marital_status", "not_in", ["divorced", "widowed"])


def _no_children_spec(p, rng, cfg, d, soft) -> Spec | None:
    return None if p.values["has_children"] else ("has_children", "==", False)


def _district_near_spec(p, rng, cfg, d, soft) -> Spec | None:
    groups = cfg["district_groups"]
    own = p.values["district"]
    mine = [name for name, members in groups.items() if own in members]
    if not mine:
        return None
    first = rng.choice(mine)
    second = rng.choice([name for name in groups if name != first])
    members = set(groups[first]) | set(groups[second])
    return ("district", "in", [o for o in d.get("district").options if o in members])


def _no_smoking_spec(p, rng, cfg, d, soft) -> Spec | None:
    if p.values["smoking"] == "regularly":
        return None
    if rng.random() < 0.6:
        return ("smoking", "not_in", ["regularly"])
    return ("smoking", "<=", "occasionally")


def _income_min_spec(p, rng, cfg, d, soft) -> Spec | None:
    ip = cfg["income_min_pref"]
    base = p.known("income_wan") or cfg["income_wan"]["median"]
    value = _round_to(max(ip["floor"], base * rng.uniform(*ip["ratio"])), ip["round_to"])
    return ("income_wan", ">=", max(value, ip["floor"]))


def _goal_compatible_spec(p, rng, cfg, d, soft) -> Spec | None:
    goal = p.values["relationship_goal"]
    compatible = {"marriage": ["long_term", "marriage"], "long_term": ["long_term", "marriage"],
                  "open_to_meet": ["open_to_meet", "long_term"]}[goal]
    return ("relationship_goal", "in", compatible)


def _accepts_pets_spec(p, rng, cfg, d, soft) -> Spec | None:
    return ("accepts_pets", "==", True) if p.known("has_pet") is True else None


def _interests_spec(p, rng, cfg, d, soft) -> Spec | None:
    own = p.known("interests") or rng.sample(d.get("interests").options, 3)
    picks = set(rng.sample(own, min(len(own), rng.choice([2, 3]))))
    return ("interests", "contains_any", [o for o in d.get("interests").options if o in picks])


def _exercise_spec(p, rng, cfg, d, soft) -> Spec | None:
    return ("exercise", ">=", "sometimes")


def _drinking_spec(p, rng, cfg, d, soft) -> Spec | None:
    return ("drinking", "<=", "socially")


def _sleep_spec(p, rng, cfg, d, soft) -> Spec | None:
    own = p.known("sleep_schedule")
    return ("sleep_schedule", "==", own) if own else None


def _property_spec(p, rng, cfg, d, soft) -> Spec | None:
    return ("has_property", "==", True)


def _car_spec(p, rng, cfg, d, soft) -> Spec | None:
    return ("has_car", "==", True)


def _hometown_spec(p, rng, cfg, d, soft) -> Spec | None:
    own = p.known("hometown")
    return ("hometown", "in", [own]) if own else None


def _wants_children_spec(p, rng, cfg, d, soft) -> Spec | None:
    own = p.known("wants_children")
    if own in (None, "open"):
        return None
    return ("wants_children", "in", [own, "open"])


def _weight_max_spec(p, rng, cfg, d, soft) -> Spec | None:
    w = cfg["weight_kg"]["female"]
    typical = w["bmi_mean"] * 1.65 ** 2
    return ("weight_kg", "<=", int(round(typical * rng.uniform(*cfg["weight_max_pref"]["ratio_of_typical"]))))


TEMPLATES: dict[str, Callable[..., Spec | None]] = {
    "age": _age_spec,
    "height_min": _height_min_spec,
    "height_max": _height_max_spec,
    "education_min": _education_min_spec,
    "education_up": _education_up_spec,
    "never_married": _never_married_spec,
    "no_children": _no_children_spec,
    "district_near": _district_near_spec,
    "no_smoking": _no_smoking_spec,
    "income_min": _income_min_spec,
    "goal_compatible": _goal_compatible_spec,
    "accepts_pets": _accepts_pets_spec,
    "interests": _interests_spec,
    "exercise": _exercise_spec,
    "drinking": _drinking_spec,
    "sleep": _sleep_spec,
    "property": _property_spec,
    "car": _car_spec,
    "hometown": _hometown_spec,
    "wants_children": _wants_children_spec,
    "weight_max": _weight_max_spec,
}

# 条件规则模板指向哪种硬条件模板（按性别）
RULE_TARGETS = {
    "relax_age_assets": {"female": "age", "male": "age"},
    "relax_age_income": {"female": "age", "male": "age"},
    "waive_education_income": {"female": "education_min", "male": "education_min"},
    "downgrade_height_property": {"female": "height_min", "male": "height_max"},
    "waive_district_car": {"female": "district_near", "male": "district_near"},
}


def _pick_specs(p: _Person, rng, cfg, d, weights: dict[str, float], count: int, soft: bool,
                used_fields: set[str], forced: list[str] = ()) -> list[tuple[str, Spec]]:
    """按权重不放回地抽模板，跳过不适用于本人的和字段已被用过的。返回 (模板名, spec)。"""
    picked: list[tuple[str, Spec]] = []
    remaining = dict(weights)
    order = [t for t in forced if t in TEMPLATES]
    while len(picked) < count and (order or remaining):
        if order:
            name = order.pop(0)
            remaining.pop(name, None)
        else:
            name = _wchoice(rng, remaining)
            del remaining[name]
        spec = TEMPLATES[name](p, rng, cfg, d, soft)
        if spec is None or spec[0] in used_fields:
            continue
        used_fields.add(spec[0])
        picked.append((name, spec))
    return picked


def _make_rule(template: str, target: Preference, rng, cfg) -> Rule:
    rt = cfg["rule_templates"]
    if template in ("relax_age_assets", "relax_age_income"):
        relax = _uniform_int(rng, rt["age_relax_years"])
        value = [target.value[0], target.value[1] + relax] if target.op.value == "between" else target.value + relax
        then = RuleEffect(target=target.id, action="replace", value=value)
        if template == "relax_age_assets":
            when = [Condition(field="assets_wan", op=">=", value=rng.choice(rt["assets_threshold"]))]
        else:
            when = [Condition(field="income_wan", op=">=", value=rng.choice(rt["income_threshold"]))]
    elif template == "waive_education_income":
        then = RuleEffect(target=target.id, action="waive")
        when = [Condition(field="income_wan", op=">=", value=rng.choice(rt["income_threshold"]))]
    elif template == "downgrade_height_property":
        then = RuleEffect(target=target.id, action="downgrade", weight=rng.randint(2, 4))
        when = [Condition(field="has_property", op="==", value=True)]
    else:  # waive_district_car
        then = RuleEffect(target=target.id, action="waive")
        when = [Condition(field="has_car", op="==", value=True)]
    return Rule(id="r1", when=when, then=then, confirmed=True)


def _make_preferences(p: _Person, rng, cfg, d) -> tuple[list[Preference], list[Rule]]:
    g = p.gender
    hard_n = _wchoice(rng, cfg["hard_count_weights"])
    soft_n = _wchoice(rng, cfg["soft_count_weights"])
    rule_template = None
    forced: list[str] = []
    if rng.random() < cfg["rule_rate"]:
        rule_template = _wchoice(rng, cfg["rule_templates"]["weights"])
        forced = [RULE_TARGETS[rule_template][g]]

    used: set[str] = set()
    hard = _pick_specs(p, rng, cfg, d, cfg["hard_template_weights"][g], hard_n, False, used, forced)
    soft = _pick_specs(p, rng, cfg, d, cfg["soft_template_weights"][g], soft_n, True, used)

    prefs: list[Preference] = []
    by_template: dict[str, Preference] = {}
    for strength, specs in (("hard", hard), ("soft", soft)):
        for name, (field, op, value) in specs:
            pref = Preference(id=f"p{len(prefs) + 1}", field=field, op=op, value=value, strength=strength,
                              weight=rng.randint(1, 5) if strength == "soft" else None, confirmed=True)
            pref.quote = "希望对方" + describe_condition(pref, d)
            prefs.append(pref)
            if strength == "hard":
                by_template[name] = pref

    rules: list[Rule] = []
    if rule_template is not None:
        target = by_template.get(RULE_TARGETS[rule_template][g])
        if target is not None:
            rule = _make_rule(rule_template, target, rng, cfg)
            rule.quote = describe_rule(rule, target, d)
            rules.append(rule)
    return prefs, rules


# ---------------------------------------------------------------- 隐藏特征与文字

def _clip(x: float) -> float:
    return round(min(1.0, max(-1.0, x)), 3)


def _make_traits(rng: random.Random, cfg: dict) -> Traits:
    t = cfg["traits"]
    own = {d: _clip(rng.gauss(0.0, t["own_sd"])) for d in TRAIT_DIMS}
    wanted = {}
    for d in TRAIT_DIMS:
        c = t["coupling"][d] + rng.gauss(0.0, t["coupling_sd"])
        wanted[d] = _clip(c * own[d] + rng.gauss(0.0, t["wanted_noise_sd"]))
    return {"self": own, "wanted": wanted}


def trait_level(value: float) -> str | None:
    """取值所在的档；|取值| < 0.15 时返回 None（这一维不写进文字）。"""
    if value <= -0.5:
        return "very_low"
    if value <= -0.15:
        return "low"
    if value < 0.15:
        return None
    if value < 0.5:
        return "high"
    return "very_high"


def describe_traits(values: dict[str, float], bank: dict, rng: random.Random, count: int,
                    usable: Callable[[str], bool] | None = None) -> list[str]:
    """按 |取值| 从大到小写最多 count 个维度（|取值| < 0.15 的不写），每个维度在所在档里随机选一种措辞。
    usable 给出时只用它认可的措辞；某一档的措辞都不能用时，这一维不写，改写下一个维度。
    同样的取值和同样状态的 rng 得到同样的结果。"""
    order = sorted(TRAIT_DIMS, key=lambda d: (-abs(values[d]), list(TRAIT_DIMS).index(d)))
    phrases = []
    for d in order:
        if len(phrases) >= count:
            break
        level = trait_level(values[d])
        if level is None:
            continue
        options = [s for s in bank[d][level] if usable is None or usable(s)]
        if options:
            phrases.append(rng.choice(options))
    return phrases


def _conflict_hit(cond: dict, p: _Person, prefs: list[Preference], d: FieldDictionary) -> bool:
    v = p.values
    if "fact" in cond:
        return v.get(cond["fact"]) in cond["in"]
    if "interests_lack" in cond:
        return cond["interests_lack"] not in v["interests"]
    if "interests_any" in cond:
        return bool(set(cond["interests_any"]) & set(v["interests"]))
    if "hard" in cond:
        return any(x.strength == "hard" and x.field == cond["hard"] for x in prefs)
    if "hard_rejects" in cond:
        field = cond["hard_rejects"]
        rank = (lambda x: d.option_rank(field, x)) if d.get(field).options else None
        return any(x.strength == "hard" and x.field == field and not _compare(x.op, cond["value"], x.value, rank)
                   for x in prefs)
    raise SynthConfigError(f"不认识的冲突条件：{cond}")


def _usable(part: str, p: _Person, prefs: list[Preference], cfg: dict, d: FieldDictionary) -> Callable[[str], bool]:
    conflicts = (cfg["text_bank"].get("conflicts") or {}).get(part) or {}
    return lambda s: not any(_conflict_hit(c, p, prefs, d) for c in conflicts.get(s, []))


def _make_texts(p: _Person, prefs: list[Preference], traits: Traits, rng: random.Random, cfg: dict,
                d: FieldDictionary) -> Texts:
    v = p.values
    bank = cfg["text_bank"]
    parts = [f"{v['occupation']}，住在{d.option_label('district', v['district'])}。"]
    parts += [f"{s}。" for s in describe_traits(traits["self"], bank["self"], rng, _uniform_int(rng, cfg["self_trait_count"]),
                                                  _usable("self", p, prefs, cfg, d))]
    interests = p.known("interests")
    if interests:
        parts.append(f"平时喜欢{d.display('interests', interests)}。")
    wanted = describe_traits(traits["wanted"], bank["wanted"], rng, _uniform_int(rng, cfg["wanted_trait_count"]),
                             _usable("wanted", p, prefs, cfg, d))
    ideal = "".join(f"{s}。" for s in wanted) + cfg["goal_phrases"][v["relationship_goal"]]
    return Texts(self_description="".join(parts), ideal_partner=ideal)


# ---------------------------------------------------------------- 对外接口

def generate_pool_with_traits(n: int, seed: int, dictionary: FieldDictionary, as_of: date,
                              config_path: Path = DEFAULT_SYNTH_PATH) -> tuple[list[Profile], dict[str, Traits]]:
    """生成 n 个已入池的虚拟用户和他们的隐藏特征（user_id → Traits）。同样的参数得到同样的结果。

    隐藏特征用一条由 seed 派生的随机流，先于档案生成，并通过 trait_links 轻微影响部分字段的分布；
    档案的结构化部分用 seed 的随机流；每个人的文字用由 (seed, user_id) 派生的随机流，所以文字只取决于
    这个人的特征、事实、硬条件和 seed。文字跳过与本人真实取值或硬条件冲突的措辞（见 texts.yaml 的 conflicts）。"""
    cfg = load_synth_config(config_path, dictionary)
    rng = random.Random(seed)
    trait_rng = random.Random(f"{seed}:traits")
    n_male = int(round(n * cfg["male_share"]))
    genders = ["male"] * n_male + ["female"] * (n - n_male)
    rng.shuffle(genders)

    pool: list[Profile] = []
    all_traits: dict[str, Traits] = {}
    for i, gender in enumerate(genders, start=1):
        user_id = f"s{i:04d}"
        person = _Person(gender)
        traits = _make_traits(trait_rng, cfg)
        _make_facts(person, rng, cfg, dictionary, as_of, traits["self"])
        prefs, rules = _make_preferences(person, rng, cfg, dictionary)
        texts = _make_texts(person, prefs, traits, random.Random(f"{seed}:{user_id}:texts"), cfg, dictionary)
        profile = Profile(user_id=user_id, status="in_pool", facts=person.facts,
                          preferences=prefs, rules=rules, texts=texts)
        errors = validate_profile(profile, dictionary, as_of)
        if errors:   # 生成器自己的错误，不应发生
            raise RuntimeError(f"生成的 {profile.user_id} 不合法：{errors}")
        pool.append(profile)
        all_traits[user_id] = traits
    return pool, all_traits


def generate_pool(n: int, seed: int, dictionary: FieldDictionary, as_of: date,
                  config_path: Path = DEFAULT_SYNTH_PATH) -> list[Profile]:
    """生成 n 个已入池的虚拟用户，user_id 为 s0001 起的顺序编号。同样的参数得到同样的结果。"""
    return generate_pool_with_traits(n, seed, dictionary, as_of, config_path)[0]


def save_pool(pool: list[Profile], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [p.model_dump(mode="json") for p in pool]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def load_pool(path: Path) -> list[Profile]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Profile.model_validate(item) for item in data]


def traits_path_for(pool_path: Path) -> Path:
    """池子文件旁边的隐藏特征文件：<池名>.traits.json。"""
    pool_path = Path(pool_path)
    return pool_path.with_name(f"{pool_path.stem}.traits.json")


def save_traits(traits: dict[str, Traits], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(traits, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def load_traits(path: Path) -> dict[str, Traits]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
