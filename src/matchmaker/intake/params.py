"""个人 agent 的参数（与阶段一的 Params 分开，放在 config/intake.yaml）。"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from matchmaker.paths import CONFIG_DIR

DEFAULT_INTAKE_PARAMS_PATH = CONFIG_DIR / "intake.yaml"


class IntakeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_confirm_items_per_turn: int = Field(3, ge=1)
    max_needs_turns: int = Field(8, ge=1)
    max_tradeoff_questions: int = Field(4, ge=0)
    downgraded_weight: int = Field(4, ge=1, le=5)
    default_soft_weight: int = Field(3, ge=1, le=5)
    extraction_window_turns: int = Field(12, ge=1)
    max_message_chars: int = Field(2000, ge=1)


def load_intake_params(path: Path | None = None) -> IntakeParams:
    """读取 config/intake.yaml。没写的键用默认值；多出的键报错（pydantic ValidationError）。"""
    path = DEFAULT_INTAKE_PARAMS_PATH if path is None else Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"参数文件 {path} 的顶层必须是映射")
    return IntakeParams.model_validate(raw)
