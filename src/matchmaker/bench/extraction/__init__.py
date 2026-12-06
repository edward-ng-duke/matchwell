"""提取准确率 benchmark（PRD 13.1）。"""

from __future__ import annotations

import sys

from matchmaker.bench.extraction.cases import CATEGORIES, Case, CaseError, Trap, Turn, load_cases
from matchmaker.bench.extraction.extractors import (
    BaselineLLMExtractor,
    EmptyExtractor,
    Extractor,
    GoldEchoExtractor,
)
from matchmaker.bench.extraction.metered import MeteredChatModel
from matchmaker.bench.extraction.replay import IntakeReplayExtractor
from matchmaker.bench.extraction.scoring import METRICS, THRESHOLDS, TRAP_HITS_MAX, ExtractionReport, score
from matchmaker.dictionary import FieldDictionary
from matchmaker.profile import Profile


def run(cases: list[Case], extractor: Extractor, dictionary: FieldDictionary) -> ExtractionReport:
    """对每个用例调用提取器并评分。某个用例出错（模型输出不是合法 JSON、形状不对、调用失败）时记为提取失败，继续跑其余用例。"""
    extracted: dict[str, Profile | None] = {}
    partial: list[str] = []
    empty: list[str] = []
    for case in cases:
        try:
            profile = extractor.extract(case.transcript, dictionary, case.as_of)
            extracted[case.id] = profile
            if isinstance(extractor, IntakeReplayExtractor) and extractor.failed_turns:
                partial.append(case.id)
            elif not any((profile.facts, profile.preferences, profile.rules, profile.custom_checks,
                          profile.extra_facts, profile.texts.self_description, profile.texts.ideal_partner)):
                empty.append(case.id)
        except Exception as e:   # noqa: BLE001 — 一个用例失败不能中断整次评测
            print(f"[提取失败] {case.id}：{type(e).__name__}: {e}", file=sys.stderr)
            extracted[case.id] = None
    report = score(cases, extracted, dictionary, extractor=getattr(extractor, "name", type(extractor).__name__))
    report.partial_failed_cases = partial
    report.no_extractable_cases = empty
    return report


__all__ = [
    "CATEGORIES", "Case", "CaseError", "Trap", "Turn", "load_cases",
    "BaselineLLMExtractor", "EmptyExtractor", "Extractor", "GoldEchoExtractor",
    "METRICS", "THRESHOLDS", "TRAP_HITS_MAX", "ExtractionReport", "score", "run",
    "IntakeReplayExtractor", "MeteredChatModel",
]

# 放在最后：dynamic 依赖 intake 引擎。多模型对比在 matchmaker.bench.extraction.compare（命令行模块，不在这里导入，
# 以免 python -m 运行它时被重复导入）
from matchmaker.bench.extraction.dynamic import (  # noqa: E402
    STYLES,
    DynamicReport,
    DynamicResult,
    Persona,
    SimulatedUser,
    make_personas,
    persona_case,
    run_dynamic,
)

__all__ += ["STYLES", "DynamicReport", "DynamicResult", "Persona", "SimulatedUser", "make_personas",
            "persona_case", "run_dynamic"]
