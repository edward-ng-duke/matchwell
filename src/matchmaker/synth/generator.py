"""虚拟用户生成器（PRD 13.2）。所有分布读自 config/synth.yaml，所有随机由 seed 决定，不调用 LLM。"""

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
from matchmaker.paths import CONFIG_DIR
from matchmaker.profile import Fact, Preference, Profile, Rule, RuleEffect, Texts, Condition, validate_profile

DEFAULT_SYNTH_PATH = CONFIG_DIR / "synth.yaml"

Spec = tuple[str, str, Any]            # (field, op, value)


class SynthConfigError(ValueError):
    """config/synth.yaml 与字段字典对不上。"""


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
    if errors:
        raise SynthConfigError("；".join(errors))
    return cfg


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


def _make_facts(p: _Person, rng: random.Random, cfg: dict, d: FieldDictionary, as_of: date) -> None:
    g = p.gender
    v = p.values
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
    industry = _wchoice(rng, cfg["industry_weights"])
    while industry == "student" and age > cfg["student_max_age"]:
        industry = _wchoice(rng, cfg["industry_weights"])
    v["industry"] = industry
    v["occupation"] = rng.choice(cfg["occupations"][industry])

    inc = cfg["income_wan"]
    log_income = (math.log(inc["median"]) + inc["log_per_year"] * (age - inc["pivot_age"])
                  + inc["education_log_offset"][v["education"]] + rng.gauss(0, inc["sigma"]))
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
    v["relationship_goal"] = _wchoice(rng, cfg["relationship_goal_weights"])
    for field, weights in cfg["option_weights"].items():
        v[field] = _wchoice(rng, weights)
    if v["has_pet"]:
        v["accepts_pets"] = True
    k = _uniform_int(rng, [cfg["interests_count"]["min"], cfg["interests_count"]["max"]])
    options = d.get("interests").options
    chosen = set(rng.sample(options, k))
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


def _make_texts(p: _Person, rng, cfg, d) -> Texts:
    v = p.values
    parts = [f"{v['occupation']}，住在{d.option_label('district', v['district'])}。",
             f"{rng.choice(cfg['personality'])}。"]
    interests = p.known("interests")
    if interests:
        parts.append(f"平时喜欢{d.display('interests', interests)}。")
    traits = rng.sample(cfg["partner_traits"], 2)
    ideal = f"希望对方{traits[0]}、{traits[1]}。{cfg['goal_phrases'][v['relationship_goal']]}"
    return Texts(self_description="".join(parts), ideal_partner=ideal)


# ---------------------------------------------------------------- 对外接口

def generate_pool(n: int, seed: int, dictionary: FieldDictionary, as_of: date,
                  config_path: Path = DEFAULT_SYNTH_PATH) -> list[Profile]:
    """生成 n 个已入池的虚拟用户，user_id 为 s0001 起的顺序编号。同样的参数得到同样的结果。"""
    cfg = load_synth_config(config_path, dictionary)
    rng = random.Random(seed)
    n_male = int(round(n * cfg["male_share"]))
    genders = ["male"] * n_male + ["female"] * (n - n_male)
    rng.shuffle(genders)

    pool: list[Profile] = []
    for i, gender in enumerate(genders, start=1):
        person = _Person(gender)
        _make_facts(person, rng, cfg, dictionary, as_of)
        prefs, rules = _make_preferences(person, rng, cfg, dictionary)
        profile = Profile(user_id=f"s{i:04d}", status="in_pool", facts=person.facts,
                          preferences=prefs, rules=rules, texts=_make_texts(person, rng, cfg, dictionary))
        errors = validate_profile(profile, dictionary, as_of)
        if errors:   # 生成器自己的错误，不应发生
            raise RuntimeError(f"生成的 {profile.user_id} 不合法：{errors}")
        pool.append(profile)
    return pool


def save_pool(pool: list[Profile], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [p.model_dump(mode="json") for p in pool]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def load_pool(path: Path) -> list[Profile]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Profile.model_validate(item) for item in data]
