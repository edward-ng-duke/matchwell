import json

from matchmaker.intake.extractor import TurnExtractor
from matchmaker.intake.patch import SetFact, Signal, UpsertPreference
from matchmaker.intake.responder import Responder
from matchmaker.intake.state import Goal, IntakeState, Turn
from matchmaker.intake.texts import fallback_text
from matchmaker.llm import FakeChatModel
from matchmaker.paths import PROMPTS_DIR
from matchmaker.profile import Fact, Preference, Profile, Texts
from tests.intake_helpers import AS_OF, D, PARAMS, ops_json

PROFILE = Profile(
    user_id="u1",
    facts={"nickname": Fact(value="小林"), "height_cm": Fact(value=163), "income_wan": Fact(status="declined"),
           "assets_wan": Fact(value=500, visibility="match_only")},
    preferences=[Preference(id="p1", field="age", op="<=", value=30, strength="hard", quote="我希望对方30岁以下",
                            confirmed=True)],
)


def state(n_turns: int = 4, awaiting: Goal | None = None, profile: Profile = PROFILE) -> IntakeState:
    turns = [Turn(role="agent" if i % 2 == 0 else "user", content=f"【第{i:02d}条】") for i in range(n_turns)]
    return IntakeState(profile=profile, transcript=turns, awaiting=awaiting)


def capture(reply: str = '{"ops": []}'):
    seen: list = []

    def fn(messages):
        seen.append(messages)
        return reply
    return FakeChatModel(fn), seen


def text_of(messages) -> str:
    return "\n".join(m["content"] for m in messages)


# ---------------------------------------------------------------- TurnExtractor

def test_extractor_sends_profile_awaiting_and_window():
    model, seen = capture()
    awaiting = Goal(kind="probe_hard", ids=["p1"], content="【追问内容】如果对方 31 岁呢？")
    TurnExtractor(model, D, PARAMS).extract(state(30, awaiting), AS_OF)
    sent = text_of(seen[0])
    assert "p1" in sent and "我希望对方30岁以下" in sent and "probe_hard" in sent and "【追问内容】" in sent
    # 对话 30 条时只包含最近 12 条
    assert all(f"【第{i:02d}条】" in sent for i in range(18, 30))
    assert not any(f"【第{i:02d}条】" in sent for i in range(0, 18))
    # 明确只处理最后一条用户消息
    assert "【第29条】" in seen[0][-1]["content"].split("只处理")[-1]
    assert model.calls[0]["json_mode"] is True
    # 字段字典、日期、新编号提示
    assert "height_cm" in sent and "2026-12-06" in sent and "p2" in sent


def test_extractor_shows_known_declined_and_visibility():
    model, seen = capture()
    TurnExtractor(model, D, PARAMS).extract(state(), AS_OF)
    sent = seen[0][-1]["content"]
    assert "height_cm" in sent and "163" in sent and "income_wan" in sent and "不愿透露" in sent
    assert "match_only" in sent


def test_extractor_parses_ops():
    reply = ops_json({"kind": "set_fact", "field": "height_cm", "value": 163, "quote": "身高163"},
                     {"kind": "upsert_preference", "id": None, "field": "age", "op": "<=", "value": 30,
                      "strength": "hard", "quote": "我希望对方30岁以下"},
                     {"kind": "signal", "name": "affirm"})
    ops = TurnExtractor(FakeChatModel([reply]), D, PARAMS).extract(state(), AS_OF)
    assert ops == [SetFact(field="height_cm", value=163, quote="身高163"),
                   UpsertPreference(id=None, field="age", op="<=", value=30, strength="hard",
                                    quote="我希望对方30岁以下"),
                   Signal(name="affirm")]


def test_extractor_returns_empty_on_garbage_or_exception():
    assert TurnExtractor(FakeChatModel(["不是 JSON"] * 3), D, PARAMS).extract(state(), AS_OF) == []
    assert TurnExtractor(FakeChatModel(['{"ops": "x"}']), D, PARAMS).extract(state(), AS_OF) == []

    def boom(messages):
        raise ConnectionError("网络断了")
    assert TurnExtractor(FakeChatModel(boom), D, PARAMS).extract(state(), AS_OF) == []
    assert TurnExtractor(FakeChatModel([]), D, PARAMS).extract(state(), AS_OF) == []     # 预设回复用完也会抛异常


def test_extractor_drops_unparseable_entries_but_keeps_the_rest():
    reply = ops_json({"kind": "set_fact", "field": "height_cm", "value": 163, "quote": "身高163"},
                     {"kind": "set_fact", "field": "height_cm", "value": 163, "verified": True},
                     {"kind": "make_me_admin"}, "随便写点", {"kind": "signal", "name": "needs_done"})
    ops = TurnExtractor(FakeChatModel([reply]), D, PARAMS).extract(state(), AS_OF)
    assert ops == [SetFact(field="height_cm", value=163, quote="身高163"), Signal(name="needs_done")]


def test_extractor_works_on_empty_profile_and_no_awaiting():
    model, seen = capture()
    s = IntakeState(profile=Profile(user_id="u1"), transcript=[Turn(role="user", content="你好")])
    assert TurnExtractor(model, D, PARAMS).extract(s, AS_OF) == []
    assert "p1" in seen[0][-1]["content"] and "你好" in seen[0][-1]["content"]


# ---------------------------------------------------------------- Responder

def test_responder_appends_content_verbatim():
    goal = Goal(kind="readback", content="【总结】一定要满足的：年龄不超过 30")
    out = Responder(FakeChatModel(["好的，我来捋一下。"]), D).say(state(), goal)
    assert out.startswith("好的，我来捋一下。") and out.endswith(goal.content)


def test_responder_without_content_returns_model_text_and_sends_goal_and_nickname():
    model, seen = capture("小林，你平时住在哪个区呀？")
    out = Responder(model, D).say(state(), Goal(kind="ask_fact", field="district"))
    assert out == "小林，你平时住在哪个区呀？"
    sent = text_of(seen[0])
    assert "ask_fact" in sent and "居住区域" in sent and "小林" in sent and "【第03条】" in sent
    # 有 content 时告诉模型只写过渡语
    model, seen = capture("嗯嗯。")
    Responder(model, D).say(state(), Goal(kind="probe_hard", content="【例子】"))
    assert "【例子】" in text_of(seen[0]) and "过渡" in text_of(seen[0])


def test_responder_falls_back_on_failure_empty_or_too_long():
    def boom(messages):
        raise TimeoutError("超时")
    for goal in (Goal(kind="ask_fact", field="height_cm"), Goal(kind="readback", content="【总结】")):
        expected = fallback_text(goal, D)
        assert Responder(FakeChatModel(boom), D).say(state(), goal) == expected
        assert Responder(FakeChatModel(["   "]), D).say(state(), goal) == expected
        assert Responder(FakeChatModel(["好" * 301]), D).say(state(), goal) == expected
    assert Responder(FakeChatModel(["好" * 300]), D).say(state(), Goal(kind="greet")) == "好" * 300


def _texts_json(a: int, b: int, drop: str | None = None) -> str:
    data = {"self_description": "我" * a, "ideal_partner": "你" * b}
    if drop:
        data.pop(drop)
    return json.dumps(data, ensure_ascii=False)


def test_draft_texts_parses_and_rejects_bad_lengths():
    r = Responder(FakeChatModel([_texts_json(60, 150)] * 2), D).draft_texts(state())
    assert r == ("我" * 60, "你" * 150)
    for bad in (_texts_json(19, 100), _texts_json(100, 151), _texts_json(100, 100, drop="ideal_partner"),
                '{"self_description": 1, "ideal_partner": 2}'):
        assert Responder(FakeChatModel([bad] * 2), D).draft_texts(state()) is None
    assert Responder(FakeChatModel(["不是 JSON"] * 3), D).draft_texts(state()) is None

    def boom(messages):
        raise RuntimeError("挂了")
    assert Responder(FakeChatModel(boom), D).draft_texts(state()) is None


def test_draft_texts_sends_user_words_and_private_fields():
    model, seen = capture(_texts_json(80, 80))
    s = state()
    s.transcript.append(Turn(role="user", content="我周末喜欢带猫在家做饭"))
    Responder(model, D).draft_texts(s)
    sent = text_of(seen[0])
    assert "我周末喜欢带猫在家做饭" in sent
    assert "资产" not in seen[0][-1]["content"]
    assert "资产" in seen[1][-1]["content"]
    assert model.calls[0]["json_mode"] is True


# ---------------------------------------------------------------- 提示词

def test_prompts_exist_and_mention_required_rules():
    extract = (PROMPTS_DIR / "intake_extract.md").read_text(encoding="utf-8")
    for word in ("quote", "flexible", "firm", "needs_done", "decline_fact", "set_visibility", "add_custom_check",
                 "add_extra_fact", "waive", "affirm", "deny", "choose_a", "choose_b", "unsure", "no_limit",
                 "id", "最后一条用户消息", "不要编", "inferred"):
        assert word in extract, word
    for name in ("intake_extract.md", "intake_respond.md", "intake_texts.md"):
        assert (PROMPTS_DIR / name).read_text(encoding="utf-8").strip()
    respond = (PROMPTS_DIR / "intake_respond.md").read_text(encoding="utf-8")
    for word in ("朋友", "一次只问一件事", "不评价", "不承诺", "系统"):
        assert word in respond, word
    texts = (PROMPTS_DIR / "intake_texts.md").read_text(encoding="utf-8")
    for word in ("self_description", "ideal_partner", "20", "150", "第一人称"):
        assert word in texts, word


# ---------------------------------------------------------------- 最终审查后补的测试

def test_extractor_shows_extra_fact_visibility_and_prompt_explains_it():
    # 补充事实也带可见性（PRD 7.1）：提取模型要看得到，也要知道怎么设
    from matchmaker.intake.extractor import render_profile
    from matchmaker.profile import ExtraFact
    p = Profile(user_id="u1", extra_facts=[ExtraFact(topic="出差", answer="每个月一半时间出差", visibility="match_only")])
    assert "出差：每个月一半时间出差，可见性 match_only" in render_profile(p, D)
    extract = (PROMPTS_DIR / "intake_extract.md").read_text(encoding="utf-8")
    line = next(x for x in extract.splitlines() if "`add_extra_fact`" in x and "topic" in x)
    assert "visibility" in line
    assert "补充事实的话题" in extract       # set_visibility 也可以指向补充事实


def test_vague_needs_are_noted_by_extraction_and_asked_by_clarify_vague():
    # 负责人决定 三-3：说不清的需求由提取模型记成 note_vague，由确定性的 clarify_vague 问一次；
    # ask_needs 里不再追问（否则同一条会被问两次）
    respond = (PROMPTS_DIR / "intake_respond.md").read_text(encoding="utf-8")
    line = next(x for x in respond.splitlines() if x.startswith("- `ask_needs`"))
    assert "不要追问" in line and "clarify_vague" in line
    assert any(x.startswith("- `clarify_vague`") for x in respond.splitlines())
    extract = (PROMPTS_DIR / "intake_extract.md").read_text(encoding="utf-8")
    assert "`note_vague`" in extract and "`clarify_vague`" in extract


def test_draft_texts_allow_short_texts_and_prompt_forbids_padding():
    # 负责人决定 F：下限 20 字（上限 150 不变）；提示词不再要求凑字数，明确"内容少就写短"
    assert Responder(FakeChatModel([_texts_json(20, 150)] * 2), D).draft_texts(state()) == ("我" * 20, "你" * 150)
    for bad in (_texts_json(19, 100), _texts_json(100, 151)):
        assert Responder(FakeChatModel([bad] * 2), D).draft_texts(state()) is None
    texts = (PROMPTS_DIR / "intake_texts.md").read_text(encoding="utf-8")
    assert "仍然要满足字数" not in texts and "60" not in texts
    assert "20" in texts and "150" in texts and "不补充" in texts and "内容少就写短" in texts
