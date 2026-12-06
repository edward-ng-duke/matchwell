"""个人 agent：通过对话收集资料和择偶需求（PRD 第 8 节）。流程说明见同目录的 README.md。"""

from matchmaker.intake.controller import PoolCounter, absorb, next_goal
from matchmaker.intake.engine import IntakeEngine, StepResult
from matchmaker.intake.extractor import TurnExtractor
from matchmaker.intake.params import IntakeParams, load_intake_params
from matchmaker.intake.patch import PatchResult, Rejected, apply_patch, parse_ops
from matchmaker.intake.responder import Responder
from matchmaker.intake.state import Goal, GoalKind, IntakeState, Stage, Turn

__all__ = [
    "PoolCounter", "absorb", "next_goal", "IntakeEngine", "StepResult", "TurnExtractor", "IntakeParams",
    "load_intake_params", "PatchResult", "Rejected", "apply_patch", "parse_ops", "Responder", "Goal", "GoalKind",
    "IntakeState", "Stage", "Turn",
]
