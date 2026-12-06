"""命令行：python -m matchmaker.bench.extraction --extractor {baseline,intake,gold,empty} [--model <名字>]
--cases benchmarks/extraction/cases --out reports/extraction.json [--enforce]

--extractor intake 用个人 agent 的逐轮提取（matchmaker.intake）重放用例，需要 --model。"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from matchmaker.bench.extraction import (
    METRICS,
    THRESHOLDS,
    TRAP_HITS_MAX,
    BaselineLLMExtractor,
    EmptyExtractor,
    ExtractionReport,
    GoldEchoExtractor,
    IntakeReplayExtractor,
    MeteredChatModel,
    load_cases,
    run,
)
from matchmaker.dictionary import DEFAULT_DICTIONARY_PATH, load_dictionary
from matchmaker.intake.params import load_intake_params
from matchmaker.llm import DEFAULT_MODELS_PATH, get_chat_model

METRIC_NAMES = {
    "fact_accuracy": "事实字段准确率",
    "hard_recall": "硬条件召回率",
    "strength_accuracy": "硬软分类准确率",
    "rule_accuracy": "条件规则准确率",
    "no_fabrication": "无编造率",
    "trap_hits": "陷阱命中数",
}
CATEGORY_NAMES = {
    "explicit": "明确需求", "fuzzy": "模糊需求", "conditional": "条件需求", "soft_hard": "看似硬实际可商量",
    "contradiction": "前后矛盾", "declined": "拒绝回答", "implicit": "隐含信息", "colloquial": "口语表情错别字",
    "out_of_dictionary": "字典外需求",
}


def _pad(text: str, width: int) -> str:
    """按显示宽度补空格（中文字符算两格）。"""
    shown = sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)
    return text + " " * max(0, width - shown)


def format_report(report: ExtractionReport, n_cases: int) -> str:
    lines = [f"提取 benchmark：{report.extractor}（{n_cases} 个用例，提取失败 {len(report.failed_cases)} 个）", ""]
    lines.append(_pad("指标", 18) + _pad("得分", 8) + _pad("标准", 8) + "结果")
    for key in METRICS:
        verdict = "达标" if report.passed[key] else "未达标"
        lines.append(_pad(METRIC_NAMES[key], 18) + _pad(f"{report.metrics[key]:.2f}", 8)
                     + _pad(f"≥{THRESHOLDS[key]:.2f}", 8) + verdict)
    verdict = "达标" if report.passed["trap_hits"] else "未达标"
    lines.append(_pad(METRIC_NAMES["trap_hits"], 18) + _pad(str(report.metrics["trap_hits"]), 8)
                 + _pad(f"={TRAP_HITS_MAX}", 8) + verdict)
    lines.append(f"无依据内容数          {report.metrics['unsupported_content']}")
    lines += ["", "按类别：", _pad("类别", 20) + "".join(_pad(METRIC_NAMES[k][:4], 10) for k in METRICS)
              + _pad("陷阱命中", 10)]
    for cat, metrics in report.by_category.items():
        lines.append(_pad(CATEGORY_NAMES.get(cat, cat), 20) + "".join(_pad(f"{metrics[k]:.2f}", 10) for k in METRICS)
                     + _pad(str(metrics["trap_hits"]), 10))
    for label, cases in (("无可提取内容", report.no_extractable_cases), ("部分轮失败", report.partial_failed_cases),
                         ("整例失败", report.failed_cases)):
        lines += ["", f"{label}（{len(cases)} 例）" + ("：" + "、".join(cases) if cases else "")]
    return "\n".join(lines)


def format_usage(metered: MeteredChatModel, n_cases: int) -> str:
    per_case = metered.calls / n_cases if n_cases else 0.0
    per_call = metered.seconds / metered.calls if metered.calls else 0.0
    return (f"模型调用：{metered.calls} 次（其中失败 {metered.errors} 次，平均每用例 {per_case:.1f} 次），"
            f"输入 {metered.prompt_chars} 字，输出 {metered.completion_chars} 字，平均每次 {per_call:.2f} 秒")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m matchmaker.bench.extraction", description="提取准确率 benchmark")
    parser.add_argument("--extractor", choices=["baseline", "intake", "gold", "empty"], required=True)
    parser.add_argument("--model", help="config/models.yaml 里的聊天模型名字（baseline 和 intake 需要）")
    parser.add_argument("--models-config", type=Path, default=DEFAULT_MODELS_PATH)
    parser.add_argument("--cases", type=Path, required=True, help="用例目录")
    parser.add_argument("--out", type=Path, required=True, help="报告 JSON 的输出路径")
    parser.add_argument("--dictionary", type=Path, default=DEFAULT_DICTIONARY_PATH)
    parser.add_argument("--enforce", action="store_true", help="有指标未达标时退出码为 1")
    args = parser.parse_args(argv)
    if args.extractor in ("baseline", "intake") and not args.model:
        parser.error(f"--extractor {args.extractor} 需要 --model")

    dictionary = load_dictionary(args.dictionary)
    cases = load_cases(args.cases, dictionary)
    metered: MeteredChatModel | None = None
    if args.extractor == "gold":
        extractor = GoldEchoExtractor(cases)
    elif args.extractor == "empty":
        extractor = EmptyExtractor()
    elif args.extractor == "intake":
        metered = MeteredChatModel(get_chat_model(args.model, args.models_config))
        extractor = IntakeReplayExtractor(metered, load_intake_params())
    else:
        extractor = BaselineLLMExtractor(get_chat_model(args.model, args.models_config))

    report = run(cases, extractor, dictionary)
    data = asdict(report)
    if metered is not None:
        data["usage"] = metered.usage()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(format_report(report, len(cases)))
    if metered is not None:
        print("\n" + format_usage(metered, len(cases)))
    print(f"\n报告已写入 {args.out}")
    if args.enforce and not all(report.passed.values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
