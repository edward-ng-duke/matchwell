"""TurnExtractor：每一轮调用一次提取模型，把用户刚说的话变成修改指令（PRD 8.4）。"""

from __future__ import annotations

import json
import logging
import re
from datetime import date
from typing import Any

from matchmaker.dictionary import FieldDictionary
from matchmaker.intake.params import IntakeParams
from matchmaker.intake.patch import parse_ops
from matchmaker.intake.state import IntakeState, Turn, clean_json
from matchmaker.llm import ChatMessage, ChatModel, chat_json
from matchmaker.paths import PROMPTS_DIR
from matchmaker.profile import Profile

EXTRACT_PROMPT_PATH = PROMPTS_DIR / "intake_extract.md"
logger = logging.getLogger(__name__)
_SPEAKER = {"agent": "agent", "user": "用户"}


def _v(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _next_ids(prefix: str, existing: list[str], n: int = 3) -> str:
    numbers = [int(m.group(1)) for i in existing if (m := re.fullmatch(rf"{prefix}(\d+)", i))]
    start = max(numbers, default=0) + 1
    return "、".join(f"{prefix}{start + k}" for k in range(n))


def render_profile(profile: Profile, dictionary: FieldDictionary) -> str:
    """把当前档案写成给提取模型看的文字：字段键和原始取值，偏好、规则连同 id。"""
    lines = ["事实："]
    for key, fact in profile.facts.items():
        label = dictionary.fields[key].label if key in dictionary.fields else key
        if fact.status == "declined":
            state = "不愿透露"
        else:
            state = _v(fact.value) + ("" if fact.confirmed else "（推断，未确认）")
        lines.append(f"- {key}（{label}）：{state}，可见性 {fact.visibility.value}")
    if not profile.facts:
        lines.append("- （暂无）")
    lines.append("偏好：")
    for p in profile.preferences:
        strength = "硬条件" if p.strength == "hard" else f"软偏好，权重 {p.weight}"
        lines.append(f"- {p.id}：{p.field} {p.op.value} {_v(p.value)}，{strength}，"
                     f"{'已确认' if p.confirmed else '待确认'}，原话「{p.quote}」")
    if not profile.preferences:
        lines.append("- （暂无）")
    lines.append("规则：")
    for r in profile.rules:
        when = " 并且 ".join(f"{c.field} {c.op.value} {_v(c.value)}" for c in r.when)
        then = f"{r.then.target} {r.then.action}" + ("" if r.then.value is None else f" {_v(r.then.value)}")
        lines.append(f"- {r.id}：如果 {when}，则 {then}，{'已确认' if r.confirmed else '待确认'}，原话「{r.quote}」")
    if not profile.rules:
        lines.append("- （暂无）")
    if profile.custom_checks:
        lines.append("自定义确认项：")
        lines += [f"- {c.id}：{c.question}，{'已确认' if c.confirmed else '待确认'}" for c in profile.custom_checks]
    if profile.extra_facts:
        lines.append("补充事实：")
        lines += [f"- {e.topic}：{e.answer}，可见性 {e.visibility.value}，{'已确认' if e.confirmed else '待确认'}"
                  for e in profile.extra_facts]
    lines.append(f"新编号：本次新增的偏好依次编号为 {_next_ids('p', [p.id for p in profile.preferences])}……；"
                 f"新增的规则依次编号为 {_next_ids('r', [r.id for r in profile.rules])}……")
    return "\n".join(lines)


def render_turns(turns: list[Turn]) -> str:
    return "\n".join(f"{_SPEAKER[t.role]}：{t.content}" for t in turns)


class TurnExtractor:
    def __init__(self, model: ChatModel, dictionary: FieldDictionary, params: IntakeParams):
        self.model = model
        self.dictionary = dictionary
        self.params = params
        self._template = EXTRACT_PROMPT_PATH.read_text(encoding="utf-8")
        self.failures = 0          # 整次调用失败的次数
        self.dropped_entries = 0   # 被丢掉的无法解析的单条指令数

    def messages(self, state: IntakeState, as_of: date) -> list[ChatMessage]:
        # 延迟导入：matchmaker.bench.extraction 的包初始化会导入使用本模块的重放提取器
        from matchmaker.bench.extraction.extractors import describe_dictionary

        system = (self._template.replace("{dictionary}", describe_dictionary(self.dictionary))
                  .replace("{as_of_year}", str(as_of.year)).replace("{as_of}", as_of.isoformat()))
        window = state.transcript[-self.params.extraction_window_turns:]
        last_user = next((t.content for t in reversed(state.transcript) if t.role == "user"), "")
        aw = state.awaiting
        if aw is None:
            awaiting = "（没有特定的问题）"
        else:
            awaiting = f"类型：{aw.kind}"
            if aw.field:
                awaiting += f"；字段：{aw.field}"
            if aw.ids:
                awaiting += f"；涉及：{'、'.join(aw.ids)}"
            if aw.content:
                awaiting += f"\nagent 原样说给用户的内容：\n{aw.content}"
        user = (f"## 当前档案\n\n{render_profile(state.profile, self.dictionary)}\n\n"
                f"## 上一轮 agent 在问什么\n\n{awaiting}\n\n"
                f"## 最近的对话\n\n{render_turns(window)}\n\n"
                f"## 请处理\n\n只处理最后一条用户消息：\n「{last_user}」")
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def extract(self, state: IntakeState, as_of: date, *, keep_rejected: bool = False) -> list:
        """调用或外层形状失败返回 []；需要追踪编号或错误时保留单条失败指令。"""
        try:
            raw = chat_json(self.model, self.messages(state, as_of))
        except Exception as e:   # noqa: BLE001 — 提取失败按"没有提取到任何指令"处理
            self.failures += 1
            logger.info("提取失败：%s: %s", type(e).__name__, e)
            return []
        if not isinstance(raw.get("ops"), list):
            self.failures += 1
            logger.info("提取失败：模型输出必须是含 ops 列表的对象")
            return []
        ops, errors = parse_ops(clean_json(raw), keep_rejected=keep_rejected)
        self.dropped_entries += len(errors)
        for err in errors:
            logger.info("指令无法解析：%s", err)
        return ops
