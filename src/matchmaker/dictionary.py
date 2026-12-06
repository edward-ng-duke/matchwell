"""字段字典：读取 `config/field_dictionary.yaml` 并校验其结构（PRD 7.2）。"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from matchmaker.paths import CONFIG_DIR

DEFAULT_DICTIONARY_PATH = CONFIG_DIR / "field_dictionary.yaml"


class DictionaryError(ValueError):
    """字段字典的结构不合法。"""


class UnknownFieldError(KeyError):
    """查询了字典里不存在的字段。"""


class FieldType(str, Enum):
    NUMBER = "number"
    ORDERED_ENUM = "ordered_enum"
    ENUM = "enum"
    BOOL = "bool"
    TAGS = "tags"
    DISTRICT = "district"
    TEXT = "text"


class Visibility(str, Enum):
    SAYABLE = "sayable"
    MATCH_ONLY = "match_only"
    ASK_FIRST = "ask_first"


# 带选项的字段类型
OPTION_TYPES = frozenset({FieldType.ORDERED_ENUM, FieldType.ENUM, FieldType.TAGS, FieldType.DISTRICT})


class FieldDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    label: str
    type: FieldType
    options: list[str] | None = None
    option_labels: dict[str, str] | None = None   # 选项的中文名，用于展示
    min: float | None = None
    max: float | None = None
    tolerance: float | None = None          # 绝对容差
    tolerance_ratio: float | None = None    # 相对容差
    default_visibility: Visibility = Visibility.SAYABLE
    required_for_pool: bool = False
    ask_at_intake: bool = False             # 会问，可以不答
    derived_from: str | None = None


class FieldDictionary:
    def __init__(self, fields: dict[str, FieldDef], version: int = 1):
        self.fields = fields
        self.version = version
        self._ranks: dict[str, dict[str, int]] = {
            k: {opt: i for i, opt in enumerate(f.options or [])}
            for k, f in fields.items()
            if f.type is FieldType.ORDERED_ENUM
        }

    def get(self, key: str) -> FieldDef:
        try:
            return self.fields[key]
        except KeyError:
            raise UnknownFieldError(key) from None

    def option_rank(self, key: str, option: str) -> int:
        """有序选项的序号，从 0 开始，越大越"高"。"""
        field = self.get(key)
        if field.type is not FieldType.ORDERED_ENUM:
            raise DictionaryError(f"字段 {key} 不是有序选项（ordered_enum）")
        try:
            return self._ranks[key][option]
        except (KeyError, TypeError):
            raise DictionaryError(f"字段 {key} 没有选项 {option!r}") from None

    def option_label(self, key: str, option: str) -> str:
        """选项的中文名；没有中文名时原样返回选项。"""
        labels = self.get(key).option_labels or {}
        return labels.get(option, str(option))

    def display(self, key: str, value: object) -> str:
        """把某个字段的值写成给人看的中文。"""
        field = self.get(key)
        if isinstance(value, bool):
            return "是" if value else "否"
        if isinstance(value, list):
            return "、".join(self.display(key, v) for v in value)
        if field.options:
            return self.option_label(key, value)  # type: ignore[arg-type]
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)

    def __contains__(self, key: object) -> bool:
        return key in self.fields


def _check_field(f: FieldDef, all_fields: dict[str, FieldDef]) -> list[str]:
    errors: list[str] = []
    if f.type in OPTION_TYPES:
        if not f.options:
            errors.append(f"字段 {f.key}（{f.type.value}）必须给出 options")
        elif len(set(f.options)) != len(f.options):
            errors.append(f"字段 {f.key} 的 options 有重复")
        elif not all(isinstance(o, str) for o in f.options):
            errors.append(f"字段 {f.key} 的 options 必须都是字符串")
    elif f.options is not None:
        errors.append(f"字段 {f.key}（{f.type.value}）不应有 options")
    if f.option_labels is not None:
        unknown = set(f.option_labels) - set(f.options or [])
        if unknown:
            errors.append(f"字段 {f.key} 的 option_labels 里有不存在的选项：{sorted(unknown)}")
    if f.type is not FieldType.NUMBER and (f.min is not None or f.max is not None):
        errors.append(f"字段 {f.key} 不是数值，不应有 min/max")
    if f.min is not None and f.max is not None and f.min > f.max:
        errors.append(f"字段 {f.key} 的 min 大于 max")
    if f.tolerance is not None and f.tolerance_ratio is not None:
        errors.append(f"字段 {f.key} 不能同时给 tolerance 和 tolerance_ratio")
    for name in ("tolerance", "tolerance_ratio"):
        v = getattr(f, name)
        if v is not None and v <= 0:
            errors.append(f"字段 {f.key} 的 {name} 必须大于 0")
    if f.derived_from is not None:
        src = all_fields.get(f.derived_from)
        if src is None:
            errors.append(f"字段 {f.key} 的 derived_from 指向不存在的字段 {f.derived_from}")
        elif src.derived_from is not None:
            errors.append(f"字段 {f.key} 的来源字段 {f.derived_from} 本身也是派生字段")
        if f.required_for_pool or f.ask_at_intake:
            errors.append(f"派生字段 {f.key} 不能是入池必填或入池时询问的字段")
    return errors


def load_dictionary(path: Path = DEFAULT_DICTIONARY_PATH) -> FieldDictionary:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise DictionaryError(f"读取字段字典失败：{e}") from e
    if not isinstance(raw, dict) or not isinstance(raw.get("fields"), dict) or not raw["fields"]:
        raise DictionaryError("字段字典顶层必须有非空的 fields")
    fields: dict[str, FieldDef] = {}
    for key, body in raw["fields"].items():
        if not isinstance(body, dict):
            raise DictionaryError(f"字段 {key} 的定义必须是映射")
        try:
            fields[str(key)] = FieldDef(key=str(key), **body)
        except (ValidationError, TypeError) as e:
            raise DictionaryError(f"字段 {key} 的定义不合法：{e}") from e
    errors = [e for f in fields.values() for e in _check_field(f, fields)]
    if errors:
        raise DictionaryError("；".join(errors))
    return FieldDictionary(fields, version=int(raw.get("version", 1)))
