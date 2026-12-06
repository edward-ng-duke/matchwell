"""匹配分数和相似度共用的比较精度。"""


def quantize_score(value: float) -> float:
    return round(value, 9)
