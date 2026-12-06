"""动态提取 benchmark（PRD 13.1"动态"）：用模型扮演虚拟用户和个人 agent 对话，结束后比对最终档案和"真相"档案。

- 人物设定：从虚拟用户池里按 seed 抽 n 个档案（男女各半）作为真相，每人分配一种说话风格；
  declines 取真相里状态为拒绝回答的字段。
- 模拟用户：把真相档案用 render_card 写成中文交给模型，加上风格说明（不含隐藏性格特征）。
- 评分：复用 score_case。事实只对"入池必填"和"会问、可不答"的字段计分，因为第一步的 agent 只主动问这些；
  真相里的其他事实放进 unscored_facts。text 类型字段和 nickname 不计分。偏好和规则全部计分。
"""

from __future__ import annotations

import logging
import math
import random
import statistics
from dataclasses import dataclass
from datetime import date
from typing import Callable, Sequence

from matchmaker.bench.extraction.cases import Case
from matchmaker.bench.extraction.scoring import METRICS, score
from matchmaker.bench.matching.labels import render_card
from matchmaker.dictionary import FieldDictionary, FieldType
from matchmaker.intake.engine import IntakeEngine
from matchmaker.intake.state import Turn
from matchmaker.llm import ChatMessage, ChatModel
from matchmaker.paths import PROMPTS_DIR
from matchmaker.profile import Profile, age_from_birth_year

SIM_PROMPT_PATH = PROMPTS_DIR / "sim_user.md"
STYLES = ("direct", "vague_first", "talkative", "terse", "changes_mind")
STYLE_GUIDES = {
    "direct": "说话直接，问什么答什么，数字类的信息和要求直接给出卡片上的具体数字。",
    "vague_first": "数字类的信息或要求，第一次被问到时先给模糊的说法（\"不要太矮吧\"\"收入还行\"\"年纪别太大\"），"
                   "agent 追问时再给出卡片上的具体数字。",
    "talkative": "话多、爱聊，回答时会顺带多说一件卡片上的相关信息，偶尔扯两句生活琐事，但不会一次把所有信息都说完。",
    "terse": "惜字如金，能用几个字回答就不多说，经常只回一个词或一个数字。",
    "changes_mind": "在对话中改一次口：挑卡片上的某一项信息或某一条要求，第一次说的时候说一个和卡片不同的值，"
                    "过一两轮后主动更正为卡片上的值（\"哦等下，我刚才说错了……\"）。整段对话只改口这一次。",
}
DYNAMIC_METRICS = (*METRICS, "completion_rate", "median_user_turns", "unconfirmed_rate")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Persona:
    id: str
    truth: Profile
    style: str
    declines: tuple[str, ...]


def make_personas(pool: Sequence[Profile], n: int, seed: int) -> list[Persona]:
    """按 seed 抽 n 个人（男女各半，男性 n // 2 个），每人按 seed 分配一种风格（n ≥ 5 时五种风格都会出现）。"""
    rng = random.Random(seed)

    def of(gender: str) -> list[Profile]:
        return sorted((p for p in pool if p.facts.get("gender") is not None and p.facts["gender"].value == gender),
                      key=lambda p: p.user_id)

    n_male = n // 2
    chosen = rng.sample(of("male"), n_male) + rng.sample(of("female"), n - n_male)
    styles = [STYLES[i % len(STYLES)] for i in range(n)]
    rng.shuffle(styles)
    return [Persona(id=p.user_id, truth=p, style=s,
                    declines=tuple(k for k, f in p.facts.items() if f.status == "declined"))
            for p, s in zip(chosen, styles)]


# ---------------------------------------------------------------- 模拟用户

def _identity(profile: Profile, dictionary: FieldDictionary, as_of: date) -> list[str]:
    lines = []
    nickname = profile.facts.get("nickname")
    if nickname is not None and nickname.value:
        lines.append(f"- 昵称：{nickname.value}")
    gender = profile.facts.get("gender")
    if gender is not None and gender.value:
        lines.append(f"- 性别：{dictionary.display('gender', gender.value)}")
    by = profile.facts.get("birth_year")
    if by is not None and by.value:
        lines.append(f"- 年龄：{age_from_birth_year(by.value, as_of)} 岁")
    return lines


class SimulatedUser:
    def __init__(self, model: ChatModel, persona: Persona, dictionary: FieldDictionary, as_of: date):
        self.model = model
        self.persona = persona
        self.dictionary = dictionary
        self.as_of = as_of
        self._template = SIM_PROMPT_PATH.read_text(encoding="utf-8")

    def system_prompt(self) -> str:
        p = self.persona
        card = "\n".join(["**我是谁**", "", *_identity(p.truth, self.dictionary, self.as_of), "",
                          *render_card(p.truth, self.dictionary, self.as_of)]).strip()
        declines = "、".join(self.dictionary.get(k).label for k in p.declines) or "（没有，被问到的都可以回答）"
        return (self._template.replace("{card}", card).replace("{declines}", declines)
                .replace("{style}", STYLE_GUIDES.get(p.style, STYLE_GUIDES["direct"])))

    def messages(self, transcript: Sequence[Turn]) -> list[ChatMessage]:
        msgs: list[ChatMessage] = [{"role": "system", "content": self.system_prompt()}]
        # 从模拟用户的角度：agent 的话是输入（user），自己说过的话是 assistant
        msgs += [{"role": "user" if t.role == "agent" else "assistant", "content": t.content} for t in transcript]
        return msgs

    def reply(self, transcript: Sequence[Turn]) -> str:
        return (self.model.chat(self.messages(transcript), temperature=0.7) or "").strip()


# ---------------------------------------------------------------- 运行与评分

@dataclass
class DynamicResult:
    persona_id: str
    reached_pool: bool
    user_turns: int
    final: Profile
    rejected_ops: int


@dataclass
class DynamicReport:
    agent_model: str
    sim_model: str
    metrics: dict[str, float]     # 五项提取指标 + completion_rate + median_user_turns + unconfirmed_rate
    results: list[DynamicResult]


def scored_fact_keys(dictionary: FieldDictionary) -> set[str]:
    """动态评分计分的事实：入池必填和"会问、可不答"的字段，不含 text 类型（昵称、职业）。"""
    return {k for k, fd in dictionary.fields.items()
            if (fd.required_for_pool or fd.ask_at_intake) and fd.type is not FieldType.TEXT}


def persona_case(persona: Persona, dictionary: FieldDictionary, as_of: date) -> Case:
    """把真相档案当作标准答案。真相里不计分的事实（以及 nickname）放进 unscored_facts。"""
    scored = scored_fact_keys(dictionary)
    unscored = ["nickname"] + [k for k in dictionary.fields if k not in scored and k != "nickname"]
    return Case(id=persona.id, category="dynamic", description=f"动态：{persona.style}", as_of=as_of,
                transcript=[], gold=persona.truth, unscored_facts=unscored)


def dynamic_metrics(personas: Sequence[Persona], results: Sequence[DynamicResult], dictionary: FieldDictionary,
                    as_of: date) -> dict[str, float]:
    cases = [persona_case(p, dictionary, as_of) for p in personas]
    report = score(cases, {r.persona_id: r.final for r in results}, dictionary)
    metrics = {k: report.metrics[k] for k in METRICS}
    n = len(results)
    reached = [r.user_turns for r in results if r.reached_pool]
    metrics["completion_rate"] = len(reached) / n if n else 0.0
    metrics["median_user_turns"] = float(statistics.median(reached)) if reached else math.nan
    items = [x for r in results for x in [*r.final.preferences, *r.final.rules]]
    metrics["unconfirmed_rate"] = sum(not x.confirmed for x in items) / len(items) if items else 0.0
    return metrics


def run_dynamic(personas: Sequence[Persona], engine_factory: Callable[[], IntakeEngine], sim_model: ChatModel,
                dictionary: FieldDictionary, as_of: date, *, max_user_turns: int = 60) -> DynamicReport:
    """每个人物一段对话：engine.start → 循环（模拟用户回复 → engine.step），agent 请用户上传照片时
    set_photo_count(1)，直到 stage 为 done（或 blocked）或达到 max_user_turns。模拟用户调用失败时结束这段对话。"""
    results: list[DynamicResult] = []
    agent_model = ""
    for persona in personas:
        engine = engine_factory()
        agent_model = agent_model or getattr(engine.extractor.model, "name", "")
        sim = SimulatedUser(sim_model, persona, dictionary, as_of)
        r = engine.start(persona.id, as_of)
        state = r.state
        turns = rejected = 0
        while state.stage not in ("done", "blocked") and turns < max_user_turns:
            if r.goal.kind == "upload_photo":
                state = engine.set_photo_count(state, 1)
            try:
                message = sim.reply(state.transcript)
            except Exception as e:   # noqa: BLE001 — 模拟用户失败只结束这一段对话
                logger.warning("模拟用户 %s 调用失败，结束这段对话：%s: %s", persona.id, type(e).__name__, e)
                break
            turns += 1
            r = engine.step(state, message, as_of)
            rejected += len(r.rejected)
            state = r.state
        results.append(DynamicResult(persona_id=persona.id, reached_pool=state.stage == "done" and state.ready_for_pool,
                                     user_turns=turns, final=state.profile, rejected_ops=rejected))
    return DynamicReport(agent_model=agent_model, sim_model=sim_model.name,
                         metrics=dynamic_metrics(personas, results, dictionary, as_of), results=results)
