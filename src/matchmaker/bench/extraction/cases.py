"""提取 benchmark 的用例格式和读取（PRD 13.1）。"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from matchmaker.dictionary import FieldDictionary
from matchmaker.profile import Profile, validate_profile

CATEGORIES = ("explicit", "fuzzy", "conditional", "soft_hard", "contradiction",
              "declined", "implicit", "colloquial", "out_of_dictionary")


class CaseError(ValueError):
    """用例文件不合法。"""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Turn(_Model):
    role: Literal["agent", "user"]
    content: str


class Trap(_Model):
    kind: Literal["fact", "preference", "rule"]
    field: str


class Case(_Model):
    id: str
    category: str
    description: str
    as_of: date
    transcript: list[Turn]
    gold: Profile                       # 只用 facts、preferences、rules
    must_not_extract: list[Trap] = []
    unscored_facts: list[str] = []      # 这些事实键不计分也不算编造（如 nickname、occupation）


def check_case(case: Case, dictionary: FieldDictionary) -> list[str]:
    errors: list[str] = []
    if case.category not in CATEGORIES:
        errors.append(f"未知的类别 {case.category!r}")
    errors.extend(f"标准答案：{e}" for e in validate_profile(case.gold, dictionary, case.as_of))
    for trap in case.must_not_extract:
        if trap.field not in dictionary.fields:
            errors.append(f"must_not_extract 里的字段 {trap.field} 不在字段字典里")
    for key in case.unscored_facts:
        if key not in dictionary.fields:
            errors.append(f"unscored_facts 里的字段 {key} 不在字段字典里")
    return errors


def load_cases(directory: Path, dictionary: FieldDictionary) -> list[Case]:
    """读取目录下所有 *.yaml 用例（按文件名排序）。gold 不合法或 category 未知时抛 CaseError。"""
    cases: list[Case] = []
    seen: dict[str, Path] = {}
    for path in sorted(Path(directory).glob("*.yaml")):
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            case = Case.model_validate(raw)
        except (yaml.YAMLError, ValidationError, OSError) as e:
            raise CaseError(f"{path.name}：读取失败：{e}") from e
        errors = check_case(case, dictionary)
        if errors:
            raise CaseError(f"{path.name}：" + "；".join(errors))
        if case.id in seen:
            raise CaseError(f"{path.name}：用例 id {case.id} 与 {seen[case.id].name} 重复")
        seen[case.id] = path
        cases.append(case)
    return cases
