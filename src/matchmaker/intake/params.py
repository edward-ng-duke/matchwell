"""个人 agent 的参数（与阶段一的 Params 分开，放在 config/intake.yaml）。"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from matchmaker.paths import CONFIG_DIR

DEFAULT_INTAKE_PARAMS_PATH = CONFIG_DIR / "intake.yaml"


class IntakeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_confirm_items_per_turn: int = 3
    max_needs_turns: int = 8
    max_tradeoff_questions: int = 4
    downgraded_weight: int = 4            # 用户说"可以商量"后，硬条件降为软偏好的权重
    default_soft_weight: int = 3
    extraction_window_turns: int = 12     # 交给提取模型的最近对话轮数（每条消息算一轮）
    max_message_chars: int = 2000         # 超出部分截断后再处理


def load_intake_params(path: Path | None = None) -> IntakeParams:
    """读取 config/intake.yaml。没写的键用默认值；多出的键报错（pydantic ValidationError）。"""
    path = DEFAULT_INTAKE_PARAMS_PATH if path is None else Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"参数文件 {path} 的顶层必须是映射")
    return IntakeParams.model_validate(raw)
