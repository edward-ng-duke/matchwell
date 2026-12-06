import re
from collections import Counter
from pathlib import Path

from matchmaker.bench.extraction import THRESHOLDS, GoldEchoExtractor, load_cases, run
from matchmaker.dictionary import load_dictionary
from matchmaker.paths import REPO_ROOT

D = load_dictionary()
CASES_DIR = REPO_ROOT / "benchmarks" / "extraction" / "cases"
CASES = load_cases(CASES_DIR, D)

QUOTAS = {"explicit": 8, "fuzzy": 8, "conditional": 8, "soft_hard": 8, "contradiction": 6,
          "declined": 5, "implicit": 6, "colloquial": 6, "out_of_dictionary": 5}


def test_quotas():
    assert Counter(c.category for c in CASES) == QUOTAS and len({c.id for c in CASES}) == 60


def test_file_names_match_ids():
    assert sorted(p.stem for p in CASES_DIR.glob("*.yaml")) == sorted(c.id for c in CASES)
    assert all(c.id.startswith(c.category + "-") for c in CASES)


def test_quotes_are_user_substrings():
    for c in CASES:
        said = [t.content for t in c.transcript if t.role == "user"]
        for item in [*c.gold.preferences, *c.gold.rules]:
            assert item.quote and any(item.quote in s for s in said), (c.id, item.id)


def test_transcript_length_and_traps():
    assert all(6 <= len(c.transcript) <= 20 for c in CASES)
    for cat in QUOTAS:
        assert any(c.must_not_extract for c in CASES if c.category == cat), cat


def test_transcripts_alternate_and_start_with_agent():
    for c in CASES:
        assert c.transcript[0].role == "agent", c.id
        assert all(a.role != b.role for a, b in zip(c.transcript, c.transcript[1:])), c.id


def test_declined_and_implicit_conventions():
    assert all(any(f.status == "declined" for f in c.gold.facts.values()) for c in CASES if c.category == "declined")
    # 隐含信息类：每个用例至少有一条推断出的、未经确认的事实
    assert all(any(not f.confirmed for f in c.gold.facts.values()) for c in CASES if c.category == "implicit")


def test_gold_items_are_confirmed_and_text_fields_unscored():
    for c in CASES:
        assert {"nickname", "occupation"} <= set(c.unscored_facts), c.id
        assert all(p.confirmed for p in c.gold.preferences) and all(r.confirmed for r in c.gold.rules), c.id
        assert c.gold.user_id == "gold" and not c.gold.custom_checks and not c.gold.extra_facts, c.id


def test_conditional_cases_have_rules():
    assert all(c.gold.rules for c in CASES if c.category == "conditional" and not c.must_not_extract)
    assert sum(bool(c.gold.rules) for c in CASES if c.category == "conditional") >= 6


def test_gold_echo_is_perfect_on_real_cases():
    r = run(CASES, GoldEchoExtractor(CASES), D)
    assert all(r.metrics[k] == 1.0 for k in THRESHOLDS) and r.metrics["trap_hits"] == 0 and all(r.passed.values())


# 用户提到对方时用的称呼（"他""她""哥哥""男生"……）；"其他"里的"他"不算
GENDERED_ADDRESS = re.compile(r"(?<!其)[他她]|男生|女生|男的|女的|哥哥|弟弟|姐姐|妹妹")


def test_gender_inferred_only_from_address_is_unscored():
    # README 约定：性别只能从称呼推断时，标准答案不写性别，并把 gender 放进 unscored_facts
    for c in CASES:
        if "gender" in c.unscored_facts:
            assert "gender" not in c.gold.facts, c.id
        user_said = " ".join(t.content for t in c.transcript if t.role == "user")
        if GENDERED_ADDRESS.search(user_said) and "gender" not in c.gold.facts:
            assert "gender" in c.unscored_facts, c.id
