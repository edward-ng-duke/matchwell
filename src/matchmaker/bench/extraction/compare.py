"""多模型对比：同一批用例（静态）和同一批人物、同一个模拟用户模型（动态），每个模型一行。

python -m matchmaker.bench.extraction.compare --models <名字,名字,…> --sim-model <名字>
    --cases benchmarks/extraction/cases --pool benchmarks/matching/pools/tight.json --personas 20
    --seed 20261206 --as-of 2026-12-06 --out reports/model-comparison.json [--static-only]
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any, Sequence

from matchmaker.bench.extraction import METRICS, run
from matchmaker.bench.extraction.__main__ import _pad
from matchmaker.bench.extraction.cases import Case, load_cases
from matchmaker.bench.extraction.dynamic import DYNAMIC_METRICS, Persona, make_personas, run_dynamic
from matchmaker.bench.extraction.metered import MeteredChatModel
from matchmaker.bench.extraction.replay import IntakeReplayExtractor
from matchmaker.dictionary import DEFAULT_DICTIONARY_PATH, FieldDictionary, load_dictionary
from matchmaker.intake.engine import IntakeEngine
from matchmaker.intake.extractor import TurnExtractor
from matchmaker.intake.params import IntakeParams, load_intake_params
from matchmaker.intake.responder import Responder
from matchmaker.llm import DEFAULT_MODELS_PATH, ChatModel, get_chat_model
from matchmaker.synth.generator import load_pool


def _clean(value: Any) -> Any:
    """NaN 写成 null，便于输出合法的 JSON。"""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def compare(models: Sequence[ChatModel], sim_model: ChatModel, cases: Sequence[Case], personas: Sequence[Persona],
            dictionary: FieldDictionary, as_of: date, params: IntakeParams, *, static_only: bool = False,
            max_user_turns: int = 60) -> list[dict[str, Any]]:
    """每个模型：静态（重放用例）和动态（与模拟用户对话）。所有模型用同一批用例、同一批人物、同一个模拟用户模型。"""
    rows: list[dict[str, Any]] = []
    for model in models:
        static_meter = MeteredChatModel(model)
        report = run(list(cases), IntakeReplayExtractor(static_meter, params), dictionary)
        row: dict[str, Any] = {
            "model": model.name,
            "static": {"metrics": report.metrics, "passed": report.passed, "all_passed": all(report.passed.values()),
                       "by_category": report.by_category, "failed_cases": report.failed_cases,
                       "partial_failed_cases": report.partial_failed_cases,
                       "no_extractable_cases": report.no_extractable_cases,
                       "usage": static_meter.usage(), "cases": len(cases)},
            "dynamic": None,
        }
        if not static_only:
            dyn_meter = MeteredChatModel(model)

            def engine_factory(m: ChatModel = dyn_meter) -> IntakeEngine:
                return IntakeEngine(TurnExtractor(m, dictionary, params), Responder(m, dictionary), dictionary, params)

            dyn = run_dynamic(personas, engine_factory, sim_model, dictionary, as_of, max_user_turns=max_user_turns)
            row["dynamic"] = {
                "metrics": dyn.metrics, "sim_model": dyn.sim_model, "usage": dyn_meter.usage(),
                "results": [{"persona_id": r.persona_id, "reached_pool": r.reached_pool, "user_turns": r.user_turns,
                             "rejected_ops": r.rejected_ops, "final": r.final.model_dump(mode="json"),
                             "transcript": [t.model_dump(mode="json") for t in r.transcript]}
                            for r in dyn.results],
            }
        rows.append(row)
    return rows


# ---------------------------------------------------------------- 表格

COLUMNS = [
    ("模型", 16),
    ("静态:事实", 11), ("硬召回", 8), ("硬软", 6), ("规则", 6), ("无编造", 8), ("陷阱", 6), ("达标", 6),
    ("动态:事实", 11), ("硬召回", 8), ("硬软", 6), ("规则", 6), ("无编造", 8), ("完成率", 8), ("轮数", 6),
    ("未确认", 8), ("泄露均值", 10), ("泄露最大", 10), ("无依据数", 10),
    ("调用/例", 9), ("总字数", 10), ("秒/次", 7),
]


def _f(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def format_table(rows: Sequence[dict[str, Any]]) -> str:
    lines = ["提取模型对比（静态：重放用例；动态：与模拟用户对话。\"—\" 表示没有跑或没有数据）", "",
             "".join(_pad(name, width) for name, width in COLUMNS)]
    for row in rows:
        st, dyn = row["static"], row["dynamic"]
        usage = st["usage"]
        cells = [row["model"]]
        cells += [_f(st["metrics"][k]) for k in METRICS]
        cells += [str(st["metrics"]["trap_hits"]), "是" if st["all_passed"] else "否"]
        dm = dyn["metrics"] if dyn else {}
        cells += [_f(dm.get(k)) for k in DYNAMIC_METRICS]
        cells += [_f(usage["calls"] / st["cases"] if st["cases"] else None),
                  str(usage["prompt_chars"] + usage["completion_chars"]),
                  _f(usage["seconds"] / usage["calls"] if usage["calls"] else None)]
        lines.append("".join(_pad(c, w) for c, (_, w) in zip(cells, COLUMNS)))
    lines += ["", "调用/例、总字数、秒/次都是静态阶段的数字。提取模型以静态 benchmark 为准。"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m matchmaker.bench.extraction.compare",
                                     description="个人 agent 的多模型对比（静态和动态提取 benchmark）")
    parser.add_argument("--models", required=True, help="逗号分隔的聊天模型名字（config/models.yaml）")
    parser.add_argument("--sim-model", required=True, help="扮演虚拟用户的模型名字；所有被比较的模型共用")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True, help="虚拟用户池（动态 benchmark 的人物从这里抽）")
    parser.add_argument("--personas", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--as-of", type=date.fromisoformat, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--max-user-turns", type=int, default=60)
    parser.add_argument("--models-config", type=Path, default=DEFAULT_MODELS_PATH)
    parser.add_argument("--dictionary", type=Path, default=DEFAULT_DICTIONARY_PATH)
    args = parser.parse_args(argv)

    names = [n.strip() for n in args.models.split(",") if n.strip()]
    if not names:
        parser.error("--models 至少给一个模型")
    dictionary = load_dictionary(args.dictionary)
    cases = load_cases(args.cases, dictionary)
    personas = [] if args.static_only else make_personas(load_pool(args.pool), args.personas, args.seed)
    sim_model = get_chat_model(args.sim_model, args.models_config)
    models = [get_chat_model(n, args.models_config) for n in names]
    rows = compare(models, sim_model, cases, personas, dictionary, args.as_of, load_intake_params(),
                   static_only=args.static_only, max_user_turns=args.max_user_turns)

    data = {"as_of": args.as_of.isoformat(), "seed": args.seed, "sim_model": args.sim_model,
            "cases": len(cases), "static_only": args.static_only,
            "personas": [{"id": p.id, "style": p.style, "declines": list(p.declines)} for p in personas],
            "models": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_clean(data), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(format_table(rows))
    print(f"\n报告已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
