import json
from pathlib import Path

import pytest

from matchmaker.bench.extraction import IntakeReplayExtractor, MeteredChatModel, Turn, load_cases, run, score
from matchmaker.bench.extraction.__main__ import main as cli_main
from matchmaker.llm import FakeChatModel
from tests.intake_helpers import AS_OF, D, PARAMS, ops_json

CASES_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "extraction" / "cases"


def T(*pairs):
    return [Turn(role=r, content=c) for r, c in pairs]


def queue(*replies):
    """按顺序返回；元素是异常时抛出。"""
    items = list(replies)

    def fn(messages):
        item = items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
    return FakeChatModel(fn, name="scripted")


def pref(id, field, op, value, strength, quote, weight=None):
    return {"kind": "upsert_preference", "id": id, "field": field, "op": op, "value": value, "strength": strength,
            "weight": weight, "quote": quote}


def sig(name):
    return {"kind": "signal", "name": name}


def test_replay_calls_model_once_per_user_turn():
    transcript = T(("agent", "你好"), ("user", "嗨"), ("agent", "多高？"), ("user", "163"), ("user", "哦对了"))
    model = FakeChatModel([ops_json()] * 3)
    IntakeReplayExtractor(model, PARAMS).extract(transcript, D, AS_OF)
    assert len(model.calls) == 3
    # 每次只交给模型"到这条消息为止"的对话
    last = [c["messages"][-1]["content"] for c in model.calls]
    assert "「嗨」" in last[0] and "163" not in last[0] and "「163」" in last[1] and "「哦对了」" in last[2]
    assert IntakeReplayExtractor(model, PARAMS).name == "intake:fake"


def test_replay_builds_profile_across_turns():
    # 用 conditional-001 的对话和按轮脚本化的模型输出，结果与该用例的标准答案内容相同（score 五项为 1.0）
    case = next(c for c in load_cases(CASES_DIR, D) if c.id == "conditional-001")
    when = [{"field": "assets_wan", "op": ">=", "value": 1000}]
    model = queue(
        ops_json(pref(None, "age", "<=", 30, "hard", "我希望对方30岁以下")),
        ops_json(sig("firm"), {"kind": "upsert_rule", "id": None, "when": when,
                               "then": {"target": "p1", "action": "waive"},
                               "quote": "如果对方有1000万，年龄不是问题"}),
        ops_json({"kind": "upsert_rule", "id": "r1", "when": when,
                  "then": {"target": "p1", "action": "replace", "value": 45}, "quote": "那也别超过45吧"}),
    )
    profile = IntakeReplayExtractor(model, PARAMS).extract(case.transcript, D, case.as_of)
    report = score([case], {case.id: profile}, D)
    assert all(report.metrics[k] == 1.0 for k in ("fact_accuracy", "hard_recall", "strength_accuracy",
                                                    "rule_accuracy", "no_fabrication"))
    assert report.metrics["trap_hits"] == 0
    assert [(r.id, r.then.action, r.then.value) for r in profile.rules] == [("r1", "replace", 45)]


def test_replay_affirm_confirms_pending_and_flexible_downgrades_latest_hard():
    transcript = T(("agent", "要求？"), ("user", "我希望对方30岁以下"), ("agent", "身高呢？"),
                   ("user", "175以上，这个必须"), ("agent", "174 的话愿意认识吗？"), ("user", "那可以"),
                   ("agent", "我记一下……对吗？"), ("user", "对"))
    model = queue(ops_json(pref(None, "age", "<=", 30, "hard", "我希望对方30岁以下")),
                  ops_json(pref(None, "height_cm", ">=", 175, "hard", "175以上，这个必须")),
                  ops_json(sig("flexible")), ops_json(sig("affirm")))
    profile = IntakeReplayExtractor(model, PARAMS).extract(transcript, D, AS_OF)
    p1, p2 = profile.preferences
    assert (p1.strength, p2.strength, p2.weight) == ("hard", "soft", PARAMS.downgraded_weight)
    assert p1.confirmed and p2.confirmed
    # 没有 affirm 时保持未确认（评分不看偏好的 confirmed）
    model = queue(ops_json(pref(None, "age", "<=", 30, "hard", "我希望对方30岁以下")))
    profile = IntakeReplayExtractor(model, PARAMS).extract(transcript[:2], D, AS_OF)
    assert not profile.preferences[0].confirmed


def test_replay_affirm_confirms_only_facts_inferred_in_the_previous_user_message():
    # 实际对话里，推断出一条事实后下一轮就是确认它（next_goal 第 4 行），所以紧跟着的"对"确认的是它（implicit-002）
    transcript = T(("agent", "压力大吗？"), ("user", "主要是房贷压力有点大"), ("agent", "你在上海买房了？"),
                   ("user", "对，前年买的"))
    model = queue(ops_json({"kind": "set_fact", "field": "has_property", "value": True, "quote": "主要是房贷压力有点大", "inferred": True}),
                  ops_json(sig("affirm")))
    assert IntakeReplayExtractor(model, PARAMS).extract(transcript, D, AS_OF).facts["has_property"].confirmed
    # 推断之后隔了一条消息才说"对"：肯定的是别的事，推断的事实仍未确认（implicit-001）
    transcript = T(("agent", "周末干嘛？"), ("user", "周末都在遛狗"), ("agent", "对另一半有要求吗？"),
                   ("user", "年龄28到35吧"), ("agent", "这个是硬性的吗？"), ("user", "对"))
    model = queue(ops_json({"kind": "set_fact", "field": "has_pet", "value": True, "quote": "周末都在遛狗", "inferred": True}),
                  ops_json(pref(None, "age", "between", [28, 35], "hard", "年龄28到35吧")), ops_json(sig("affirm")))
    profile = IntakeReplayExtractor(model, PARAMS).extract(transcript, D, AS_OF)
    assert not profile.facts["has_pet"].confirmed and profile.preferences[0].confirmed


def test_replay_survives_a_failed_turn():
    transcript = T(("user", "我163"), ("user", "随便说点"), ("user", "本科"))
    model = queue(ops_json({"kind": "set_fact", "field": "height_cm", "value": 163, "quote": "我163"}), ConnectionError("断了"),
                  ops_json({"kind": "set_fact", "field": "education", "value": "bachelor", "quote": "本科"},
                           {"kind": "set_text", "which": "self_description", "text": "不该写入"}))
    profile = IntakeReplayExtractor(model, PARAMS).extract(transcript, D, AS_OF)
    assert profile.facts["height_cm"].value == 163 and profile.facts["education"].value == "bachelor"
    assert profile.texts.self_description == ""


def test_metered_model_counts_calls_chars_and_time():
    metered = MeteredChatModel(FakeChatModel(['{"x":1}', "de"], name="m1"))
    assert metered.name == "m1" and metered.calls == 0
    msgs = [{"role": "system", "content": "一二三"}, {"role": "user", "content": "四五"}]
    assert metered.chat(msgs, json_mode=True) == '{"x":1}'
    assert metered.chat(msgs) == "de"
    assert (metered.calls, metered.prompt_chars, metered.completion_chars) == (2, 10, 9)
    assert metered.seconds >= 0 and metered.errors == 0
    # 调用失败也计数，异常照常抛出
    with pytest.raises(RuntimeError):
        metered.chat(msgs)
    assert metered.calls == 3 and metered.errors == 1 and metered.prompt_chars == 15


def test_run_with_intake_extractor_scores_every_case():
    cases = load_cases(CASES_DIR, D)
    report = run(cases, IntakeReplayExtractor(FakeChatModel(lambda m: ops_json()), PARAMS), D)
    assert report.failed_cases == [] and report.extractor == "intake:fake"


def test_cli_intake_extractor_with_fake_model(tmp_path, capsys):
    # 能跑完 60 个用例并写出报告（config/models.yaml 的 fake 没有预设回复，每次调用都失败，分数很低是预期的）
    out = tmp_path / "r.json"
    code = cli_main(["--extractor", "intake", "--model", "fake", "--cases", str(CASES_DIR), "--out", str(out)])
    printed = capsys.readouterr().out
    assert code == 0 and "intake:fake" in printed and "60 个用例" in printed and "模型调用" in printed
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["extractor"] == "intake:fake" and len(data["failed_cases"]) == 60
    assert data["usage"]["calls"] > 60


def test_cli_intake_needs_model(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli_main(["--extractor", "intake", "--cases", str(CASES_DIR), "--out", str(tmp_path / "r.json")])
    assert "--model" in capsys.readouterr().err
