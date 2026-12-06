"""池子反馈（PRD 8.5）：当前池子里与用户双向满足硬条件的人数。本模块不调用任何模型。"""

from __future__ import annotations

from datetime import date
from typing import Sequence

from matchmaker.dictionary import FieldDictionary
from matchmaker.evaluate import hard_filter
from matchmaker.matching.context import gender_of
from matchmaker.params import Params
from matchmaker.profile import Profile, validate_profile


def compatible_count(user: Profile, pool: Sequence[Profile], dictionary: FieldDictionary, as_of: date) -> int:
    """池子里与 user 一男一女、状态为 in_pool、格式合法、且双向通过硬条件的人数。
    不看名额、历史和拉黑。user 本人不必在池子里，也不要求已入池（确认轮时用户还没入池）。"""
    mine = gender_of(user)
    if mine not in ("male", "female"):
        return 0
    count = 0
    for other in pool:
        if other.user_id == user.user_id or other.status != "in_pool":
            continue
        if {mine, gender_of(other)} != {"male", "female"}:
            continue
        if validate_profile(other, dictionary, as_of):
            continue
        count += hard_filter(user, other, dictionary, as_of).passed
    return count


def pool_is_small(count: int, params: Params) -> bool:
    return count < params.pool_small_threshold
