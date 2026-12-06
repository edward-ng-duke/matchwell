"""档案变化时重新校验进行中的配对（PRD 9.6）。本模块不调用任何模型。"""

from __future__ import annotations

from datetime import date
from typing import Literal

from matchmaker.dictionary import FieldDictionary
from matchmaker.evaluate import hard_filter
from matchmaker.profile import Profile, validate_profile

Stage = Literal["before_shown", "deciding", "after_mutual_yes"]
Action = Literal["keep", "end_silently", "end_not_matched"]

_ON_FAILURE: dict[str, Action] = {
    "before_shown": "end_silently",       # 已分配、agent 了解中、待展示：悄悄结束，双方都不知道
    "deciding": "end_not_matched",        # 决定中：结束，双方看到"这次没有匹配成功"
    "after_mutual_yes": "keep",           # 双方已同意：不自动结束，由本人决定
}


def revalidate(a: Profile, b: Profile, stage: Stage, dictionary: FieldDictionary, as_of: date) -> Action:
    """任一方档案格式不合法，或硬条件双向过滤不通过时，按配对所处阶段处理；否则保持。"""
    fails = bool(validate_profile(a, dictionary, as_of) or validate_profile(b, dictionary, as_of)) \
        or not hard_filter(a, b, dictionary, as_of).passed
    return _ON_FAILURE[stage] if fails else "keep"
