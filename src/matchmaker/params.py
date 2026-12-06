"""可配置参数（PRD 14.5）。所有数值只从这里读取，代码里不写死。"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt

from matchmaker.paths import CONFIG_DIR

DEFAULT_PARAMS_PATH = CONFIG_DIR / "params.yaml"
UnitInterval = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)   # 引擎按参数缓存结果，参数不能原地修改

    max_active_matches: PositiveInt = 3
    decision_hours: PositiveInt = 48
    owner_answer_hours: PositiveInt = 24
    rematch_cooldown_days: NonNegativeInt = 30
    max_pairings_per_pair: PositiveInt = 2
    alpha: UnitInterval = 0.7
    min_mutual_score: UnitInterval = 0.6
    unknown_hard_penalty: UnitInterval = 0.1
    unknown_hard_penalty_floor: UnitInterval = 0.5
    wait_bonus_per_day: UnitInterval = 0.01
    wait_bonus_cap: UnitInterval = 0.1
    pool_small_threshold: NonNegativeInt = 10
    agent_turn_cap: PositiveInt = 12
    llm_rerank_enabled: bool = False
    llm_rerank_top_k: NonNegativeInt = 20
    llm_rerank_beta: UnitInterval = 0.5
    min_pool_per_gender: NonNegativeInt = 100
    reliability_initial: UnitInterval = 1.0
    reliability_min: UnitInterval = 0.5
    reliability_penalty: UnitInterval = 0.1
    reliability_reward: UnitInterval = 0.05
    declined_soft_satisfaction: UnitInterval = 0.25
    unknown_soft_satisfaction: UnitInterval = 0.5
    ordered_enum_near_satisfaction: UnitInterval = 0.5
    semantic_reference_max_samples: PositiveInt = 200_000
    schedule_availability_hours: PositiveInt = 48
    schedule_confirm_hours: PositiveInt = 24
    self_arranged_feedback_days: NonNegativeInt = 7
    feedback_answer_hours: PositiveInt = 72


def load_params(path: Path | None = None) -> Params:
    """读取参数文件。文件里没写的键用默认值；多出的键报错（pydantic ValidationError）。"""
    path = DEFAULT_PARAMS_PATH if path is None else Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"参数文件 {path} 的顶层必须是映射")
    return Params.model_validate(raw)
