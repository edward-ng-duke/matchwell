"""对话状态和"下一步要做什么"（Goal）。IntakeState 可以整体序列化成 JSON，阶段三直接存取。"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from matchmaker.dictionary import Visibility
from matchmaker.profile import Profile

Stage = Literal["basics", "needs", "confirm", "texts", "notice", "done", "blocked"]
GoalKind = Literal["greet", "ask_fact", "explain_decline", "ask_needs", "confirm_items", "probe_hard",
                   "clarify_rule", "tradeoff", "readback", "pool_small", "draft_texts", "confirm_texts",
                   "visibility_notice", "upload_photo", "done", "ongoing_ack", "underage", "ask_change",
                   "readback_which", "clarify_vague", "confirm_visibility", "ask_birthday", "clarify_birth_year"]


_SURROGATES = re.compile(r"[\ud800-\udfff]")


def clean_text(text: str) -> str:
    """去掉孤立的代理字符（JSON 里的 "\\ud800" 之类）：否则状态无法序列化成 UTF-8。"""
    return _SURROGATES.sub("", text)


def clean_json(value: Any) -> Any:
    """对模型输出的 JSON 递归做 clean_text。"""
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, list):
        return [clean_json(v) for v in value]
    if isinstance(value, dict):
        return {clean_text(k) if isinstance(k, str) else k: clean_json(v) for k, v in value.items()}
    return value


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Goal(_Model):
    kind: GoalKind
    # ask_fact、explain_decline 的字段；draft_texts 在模型起草失败、改为请用户自己写时，
    # 为正在收集的那一段（self_description 或 ideal_partner）
    field: str | None = None
    ids: list[str] = []                 # confirm_items、probe_hard、clarify_rule、tradeoff
    content: str = ""                   # 这一步必须原样传达给用户的确定性文字（可为空）
    review_index: int | None = None


class Turn(_Model):
    role: Literal["agent", "user"]
    content: str


class VagueNote(_Model):
    """待澄清的说不清的需求（负责人决定 三-3）。"""
    id: str                 # v1、v2……
    quote: str
    field: str | None = None
    preference_id: str | None = None


class IntakeState(_Model):
    profile: Profile
    stage: Stage = "basics"
    transcript: list[Turn] = []
    awaiting: Goal | None = None        # 上一轮 agent 问的是什么
    asked_facts: list[str] = []         # 已经问过的 ask_at_intake 和必填字段
    explained_declines: list[str] = []
    needs_turns: int = 0
    probed: list[str] = []              # 已经举例追问过的硬条件 id
    clarified_rules: list[str] = []
    rule_unsure: str | None = None      # 上一轮说不清的规则
    tradeoffs_done: list[list[str]] = []   # 已经问过的偏好 id 对
    readback_version: int | None = None    # 念总结时的 profile_version
    pool_warned_version: int | None = None
    readback_denied_version: int | None = None    # 念总结时用户只说"不对"：那时的 profile_version
    readback_reread_version: int | None = None    # 已经因为"不对"重念过一次的 profile_version
    texts_confirmed: bool = False
    notice_acked: bool = False
    photo_count: int = 0
    ready_for_pool: bool = False
    facts_need_readback: bool = False
    birth_month: int | None = None
    birth_day: int | None = None
    birth_year_conflict: bool = False
    single_item_confirmation: bool = False
    review_kind: GoalKind | None = None
    review_index: int = 0
    # 已确认的偏好、规则被改动、还没确认时，修改前的版本（偏好连同当时指向它的规则）；用户否认修改时据此恢复
    confirmed_backup: dict[str, dict] = {}
    # pending_visibility、extra_visibility_set：兼容已保存的状态。
    pending_visibility: dict[str, Visibility] = {}
    visibility_overrides: dict[str, Visibility] = {}
    pending_public: list[str] = []
    restored: list[str] = []            # 刚刚恢复了修改前版本的条目：下一步问用户想怎么改
    # 用户亲口说过可见性的补充事实话题：确认时不再默认改成"可以说"（负责人决定 B）
    extra_visibility_set: list[str] = []
    fact_quotes: dict[str, list[str]] = {}
    private_quotes: list[str] = []
    private_text_values: list[str] = []
    birthday_quotes: list[str] = []
    # 待澄清的需求：问一次；字段有了偏好、用户说没要求时清掉；问过仍没结果的写进「我想找什么样的人」的素材
    vague_notes: list[VagueNote] = []
    ideal_partner_material: list[str] = []
    vague_seq: int = 0                  # 已用过的最大待澄清编号
