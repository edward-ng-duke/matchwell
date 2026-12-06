import json
import math
from collections import Counter
from pathlib import Path

import yaml

from matchmaker.bench.extraction import compare as compare_mod
from matchmaker.bench.extraction import load_cases, score
from matchmaker.bench.extraction.compare import compare, main as compare_main
from matchmaker.bench.extraction.dynamic import (
    STYLES,
    DynamicReport,
    Persona,
    SimulatedUser,
    make_personas,
    persona_case,
    run_dynamic,
)
from matchmaker.intake.engine import IntakeEngine
from matchmaker.intake.extractor import TurnExtractor
from matchmaker.intake.responder import TEXTS_PROMPT_PATH, Responder
from matchmaker.intake.state import Turn
from matchmaker.llm import FakeChatModel
from matchmaker.paths import PROMPTS_DIR
from matchmaker.profile import Fact
from matchmaker.synth.generator import load_pool, load_traits
from tests.factories import make_profile
from tests.intake_helpers import AS_OF, D, PARAMS, ops_json

ROOT = Path(__file__).resolve().parents[1]
POOL_PATH = ROOT / "benchmarks" / "matching" / "pools" / "tight.json"
CASES_DIR = ROOT / "benchmarks" / "extraction" / "cases"
POOL = load_pool(POOL_PATH)
TEXTS_PROMPT = TEXTS_PROMPT_PATH.read_text(encoding="utf-8")
DRAFT = json.dumps({"self_description": "我" * 80, "ideal_partner": "你" * 80}, ensure_ascii=False)
METRIC_KEYS = {"fact_accuracy", "hard_recall", "strength_accuracy", "rule_accuracy", "no_fabrication",
               "completion_rate", "median_user_turns", "unconfirmed_rate",
               "leakage_avg", "leakage_max", "unsupported_content"}


def truth(user_id="t1", **facts):
    return make_profile(user_id, facts={"weight_kg": 50, "income_wan": 30, "assets_wan": 200, **facts})


def persona(user_id="t1", style="direct", **facts):
    return Persona(id=user_id, truth=truth(user_id, **facts), style=style, declines=())


# ---------------------------------------------------------------- 脚本化的 agent 模型

def all_facts_ops(profile):
    return [{"kind": "set_fact", "field": k, "value": f.value, "quote": "嗯嗯"} for k, f in profile.facts.items()
            if f.status == "known" and (D.fields[k].required_for_pool or D.fields[k].ask_at_intake)]


def good_extractor(profile):
    """按"上一轮 agent 在问什么"给出指令：问候时一次给出全部事实，之后一路肯定。"""
    def fn(messages):
        text = messages[-1]["content"]
        if "类型：greet" in text:
            return ops_json(*all_facts_ops(profile))
        if "类型：ask_needs" in text:
            return ops_json({"kind": "signal", "name": "needs_done"})
        if any(f"类型：{k}" in text for k in ("readback", "confirm_texts", "visibility_notice")):
            return ops_json({"kind": "signal", "name": "affirm"})
        return ops_json()
    return FakeChatModel(fn, name="agent")


def responder_model():
    return FakeChatModel(lambda m: DRAFT if m[0]["content"] == TEXTS_PROMPT else "好的。", name="agent")


def factory(extract_models, photo_calls=None):
    models = iter(extract_models)

    def make():
        engine = IntakeEngine(TurnExtractor(next(models), D, PARAMS), Responder(responder_model(), D), D, PARAMS)
        if photo_calls is not None:
            original = engine.set_photo_count

            def counted(state, count):
                photo_calls.append(count)
                return original(state, count)
            engine.set_photo_count = counted
        return engine
    return make


SIM = FakeChatModel(lambda m: "嗯嗯", name="sim")


# ---------------------------------------------------------------- 人物设定

def test_personas_are_deterministic_balanced_and_styled():
    personas = make_personas(POOL, 20, seed=20261206)
    assert len(personas) == 20 and len({p.id for p in personas}) == 20
    genders = Counter(p.truth.facts["gender"].value for p in personas)
    assert genders == {"male": 10, "female": 10}
    assert set(p.style for p in personas) == set(STYLES)
    assert personas == make_personas(POOL, 20, seed=20261206)
    assert [p.id for p in personas] != [p.id for p in make_personas(POOL, 20, seed=1)]
    for p in personas:
        assert p.declines == tuple(k for k, f in p.truth.facts.items() if f.status == "declined")
    assert any(p.declines for p in make_personas(POOL, 40, seed=20261206))


def test_simulated_user_prompt_contains_card_and_style_but_no_traits():
    traits = load_traits(POOL_PATH.with_name("tight.traits.json"))
    p = next(x for x in make_personas(POOL, 40, seed=20261206) if x.declines)
    p = Persona(id=p.id, truth=p.truth, style="vague_first", declines=p.declines)
    sim = SimulatedUser(FakeChatModel(["好的"]), p, D, AS_OF)
    prompt = sim.system_prompt()
    assert p.truth.facts["nickname"].value in prompt and "身高（厘米）" in prompt
    assert p.truth.texts.self_description in prompt
    assert "模糊" in prompt                                        # vague_first 的风格说明
    for key in p.declines:
        assert D.fields[key].label in prompt.split("拒绝回答")[-1]
    for name, value in {**traits[p.id]["self"], **traits[p.id]["wanted"]}.items():
        assert name not in prompt and str(value) not in prompt
    # 对话里 agent 的话是模型的输入（user），模拟用户自己说过的话是 assistant
    sim.reply([Turn(role="agent", content="你好"), Turn(role="user", content="嗨"),
               Turn(role="agent", content="多高？")])
    sent = sim.model.calls[0]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]


def test_sim_user_prompt_file_mentions_required_rules():
    text = (PROMPTS_DIR / "sim_user.md").read_text(encoding="utf-8")
    for word in ("没想过", "都行", "问到才说", "拒绝", "坚持", "商量", "一两句", "{card}", "{style}", "{declines}"):
        assert word in text, word


# ---------------------------------------------------------------- 动态对话

def test_run_dynamic_with_scripted_models():
    # 一个走完流程（reached_pool 为真），一个在 max_user_turns 时没走完。
    # 完整流程至少要 6 条用户消息（回答问候、说没有要求、确认总结、确认文字、确认告知、传照片后），所以上限取 6。
    a, b = persona("a1"), persona("b1")
    report = run_dynamic([a, b], factory([good_extractor(a.truth), FakeChatModel(lambda m: ops_json())]), SIM, D,
                         AS_OF, max_user_turns=6)
    assert isinstance(report, DynamicReport) and len(report.results) == 2
    ra, rb = report.results
    assert ra.persona_id == "a1" and ra.reached_pool and ra.user_turns == 6 and ra.rejected_ops == 0
    assert not rb.reached_pool and rb.user_turns == 6
    assert report.metrics["completion_rate"] == 0.5 and set(report.metrics) == METRIC_KEYS
    assert report.metrics["median_user_turns"] == 6
    assert report.sim_model == "sim" and report.agent_model == "agent"
    assert ra.final.facts["height_cm"].value == a.truth.facts["height_cm"].value


def test_photo_uploaded_when_asked():
    a = persona("a1")
    calls: list[int] = []
    report = run_dynamic([a], factory([good_extractor(a.truth)], calls), SIM, D, AS_OF, max_user_turns=10)
    assert calls == [1] and report.results[0].reached_pool


def test_sim_failure_ends_that_conversation_only():
    def boom(messages):
        raise RuntimeError("模拟用户挂了")
    a = persona("a1")
    report = run_dynamic([a, persona("b1")], factory([good_extractor(a.truth), good_extractor(a.truth)]),
                         FakeChatModel(boom), D, AS_OF, max_user_turns=6)
    assert [r.user_turns for r in report.results] == [0, 0] and report.metrics["completion_rate"] == 0.0
    assert math.isnan(report.metrics["median_user_turns"])


def test_dynamic_scoring_only_scores_required_and_ask_at_intake_facts():
    # 真相里的 has_pet 没被提取：不扣分；必填项错了才扣分
    p = persona("a1", has_pet=True, hometown="jiangsu")
    case = persona_case(p, D, AS_OF)
    assert "has_pet" in case.unscored_facts and "hometown" in case.unscored_facts and "nickname" in case.unscored_facts
    assert "height_cm" not in case.unscored_facts and "income_wan" not in case.unscored_facts
    final = p.truth.model_copy(deep=True)
    del final.facts["has_pet"]
    final.facts["hometown"] = Fact(value="zhejiang")             # 不计分的字段提取错了也不算编造
    report = score([case], {case.id: final}, D)
    assert report.metrics["fact_accuracy"] == 1.0 and report.metrics["no_fabrication"] == 1.0
    final.facts["height_cm"] = Fact(value=150)
    assert score([case], {case.id: final}, D).metrics["fact_accuracy"] < 1.0


def test_unconfirmed_rate_counts_pending_preferences_and_rules():
    a = persona("a1")
    pending = ops_json({"kind": "upsert_preference", "id": None, "field": "age", "op": "<=", "value": 30,
                        "strength": "hard", "quote": "嗯嗯"})
    report = run_dynamic([a], factory([FakeChatModel(lambda m: pending)]), SIM, D, AS_OF, max_user_turns=2)
    assert report.metrics["unconfirmed_rate"] == 1.0


# ---------------------------------------------------------------- 多模型对比

def write_models(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump({"chat": {"fake-a": {"provider": "fake"}, "fake-b": {"provider": "fake"},
                                             "sim": {"provider": "fake"}}}), encoding="utf-8")
    return path


def test_compare_cli_static_only_with_fake_models(tmp_path, capsys):
    out = tmp_path / "cmp.json"
    code = compare_main(["--models", "fake-a,fake-b", "--sim-model", "sim", "--cases", str(CASES_DIR),
                         "--pool", str(POOL_PATH), "--personas", "4", "--seed", "20261206", "--as-of", "2026-12-06",
                         "--out", str(out), "--models-config", str(write_models(tmp_path)), "--static-only"])
    printed = capsys.readouterr().out
    assert code == 0
    rows = [line for line in printed.splitlines() if line.startswith(("fake-a", "fake-b"))]
    assert len(rows) == 2 and "模型" in printed and "完成率" in printed
    data = json.loads(out.read_text(encoding="utf-8"))
    assert [m["model"] for m in data["models"]] == ["fake-a", "fake-b"]
    assert data["models"][0]["static"]["metrics"]["trap_hits"] == 0 and data["models"][0]["dynamic"] is None
    assert data["models"][0]["static"]["usage"]["calls"] > 60


def test_compare_cli_with_dynamic_and_fake_models(tmp_path, capsys):
    out = tmp_path / "cmp.json"
    code = compare_main(["--models", "fake-a", "--sim-model", "sim", "--cases", str(CASES_DIR), "--pool",
                         str(POOL_PATH), "--personas", "2", "--seed", "7", "--as-of", "2026-12-06", "--out", str(out),
                         "--models-config", str(write_models(tmp_path)), "--max-user-turns", "3"])
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    dyn = data["models"][0]["dynamic"]
    assert set(dyn["metrics"]) == METRIC_KEYS and dyn["metrics"]["median_user_turns"] is None
    assert len(data["personas"]) == 2 and "fake-a" in capsys.readouterr().out


def test_compare_uses_same_personas_for_every_model(monkeypatch):
    seen = []
    real = compare_mod.run_dynamic

    def spy(personas, engine_factory, sim_model, dictionary, as_of, **kw):
        seen.append((list(personas), sim_model))
        return real(personas, engine_factory, sim_model, dictionary, as_of, **kw)
    monkeypatch.setattr(compare_mod, "run_dynamic", spy)
    personas = make_personas(POOL, 4, seed=3)
    cases = load_cases(CASES_DIR, D)[:2]
    models = [FakeChatModel(lambda m: ops_json(), name="m1"), FakeChatModel(lambda m: ops_json(), name="m2")]
    rows = compare(models, SIM, cases, personas, D, AS_OF, PARAMS, max_user_turns=2)
    assert [r["model"] for r in rows] == ["m1", "m2"]
    assert len(seen) == 2 and seen[0][0] == seen[1][0] == personas and seen[0][1] is seen[1][1] is SIM
