"""命令行。

评测：python -m matchmaker.bench.matching --matcher baseline --pool benchmarks/matching/pools/tight.json
      [--labels benchmarks/matching/label_sheet.csv] --as-of 2026-12-06 --out reports/matching-tight.json
      （不给 --labels 时，两个标注指标显示"未标注"。标注表旁边的 label_sheet.meta.json 记录了导出时池子的哈希，
      与 --pool 不一致或没有 meta 时，两个标注指标不计算，显示"标注表与池子不匹配"，其余指标照常，退出码不变。）
导出标注表：python -m matchmaker.bench.matching --export-labels --pool <路径> [--label-dir <目录>]
      --as-of <日期> --seed <整数> [--n-focus 30] [--per-focus 20]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

from matchmaker.bench.matching import (
    HardFilterOnlyMatcher,
    MatchingReport,
    export_label_sheet,
    has_any_label,
    labels_match_pool,
    load_labels,
    run,
)
from matchmaker.dictionary import DEFAULT_DICTIONARY_PATH, load_dictionary
from matchmaker.params import DEFAULT_PARAMS_PATH, load_params
from matchmaker.synth import load_pool

METRIC_NAMES = {
    "hard_violations": "硬条件违反数",
    "precision_at_3": "前 3 名准确率",
    "ndcg_at_5": "排序一致性（NDCG@5）",
    "coverage": "覆盖率",
    "concentration": "集中度（基尼系数）",
    "scored_pairs": "通过硬条件的配对数",
    "assigned_pairs": "分配后的配对数",
    "invalid_profiles": "格式不合法、被排除的档案数",
    "candidates_min": "每人可配异性数：最小",
    "candidates_p10": "每人可配异性数：10 分位",
    "candidates_median": "每人可配异性数：中位数",
    "candidates_p90": "每人可配异性数：90 分位",
    "candidates_max": "每人可配异性数：最大",
    "unknown_hard_pair_share": "通过的配对中含未知硬条件的比例",
}
LABEL_METRICS = ("precision_at_3", "ndcg_at_5")
LABEL_STATUS_TEXT = {"none": "未标注", "matched": "未标注", "mismatched": "标注表与池子不匹配"}


def _pad(text: str, width: int) -> str:
    shown = sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)
    return text + " " * max(0, width - shown)


def format_report(report: MatchingReport, pool_size: int) -> str:
    lines = [f"匹配 benchmark：{report.matcher}（池子 {pool_size} 人，已标注 {report.labeled_pairs} 对）", ""]
    for key, value in report.metrics.items():
        if value is None:
            shown = LABEL_STATUS_TEXT[report.label_status] if key in LABEL_METRICS else "无"
        elif key == "hard_violations":
            shown = f"{value}" + ("（必须为 0）" if value else "")
        elif key.startswith("candidates_"):
            shown = f"{value:g}"
        elif isinstance(value, float):
            shown = f"{value:.4f}"
        else:
            shown = str(value)
        lines.append(_pad(METRIC_NAMES.get(key, key), 34) + shown)
    if report.invalid_profiles:
        lines.append("被排除的档案：" + "、".join(report.invalid_profiles))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m matchmaker.bench.matching", description="匹配质量 benchmark")
    parser.add_argument("--export-labels", action="store_true", help="导出标注表和标注卡片，而不是评测")
    parser.add_argument("--matcher", choices=["baseline"], help="被测的匹配算法")
    parser.add_argument("--pool", type=Path, required=True, help="虚拟用户池 JSON")
    parser.add_argument("--labels", type=Path, help="标注表 CSV（可选）")
    parser.add_argument("--label-dir", type=Path, help="导出标注表和卡片的目录，默认是池子文件所在目录")
    parser.add_argument("--as-of", type=date.fromisoformat, required=True, help="计算年龄所用的日期，YYYY-MM-DD")
    parser.add_argument("--out", type=Path, help="报告 JSON 的输出路径")
    parser.add_argument("--seed", type=int, help="导出标注表时的随机种子")
    parser.add_argument("--n-focus", type=int, default=30)
    parser.add_argument("--per-focus", type=int, default=20)
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_PATH)
    parser.add_argument("--dictionary", type=Path, default=DEFAULT_DICTIONARY_PATH)
    args = parser.parse_args(argv)

    dictionary = load_dictionary(args.dictionary)
    pool = load_pool(args.pool)

    if args.export_labels:
        if args.seed is None:
            parser.error("--export-labels 需要 --seed")
        label_dir = args.label_dir or args.pool.parent
        csv_path = label_dir / "label_sheet.csv"
        cards_path = label_dir / "label_cards.md"
        if has_any_label(csv_path):
            print(f"{csv_path} 里已经有人工标注，拒绝覆盖。如确需重新导出，请先备份并清空该文件。", file=sys.stderr)
            return 1
        export_label_sheet(pool, dictionary, args.as_of, n_focus=args.n_focus, per_focus=args.per_focus,
                           seed=args.seed, csv_path=csv_path, cards_path=cards_path, pool_file=args.pool.name)
        with open(csv_path, encoding="utf-8") as fh:
            rows = sum(1 for _ in fh) - 1
        print(f"已导出 {rows} 行待标注配对 → {csv_path}")
        print(f"标注卡片 → {cards_path}")
        return 0

    if not args.matcher or not args.out:
        parser.error("评测需要 --matcher 和 --out")
    status = "none"
    labels = {}
    if args.labels:
        if labels_match_pool(args.labels, pool):
            status, labels = "matched", load_labels(args.labels, pool)
        else:
            status = "mismatched"
            print(f"注意：{args.labels} 不是从 {args.pool} 导出的（meta 缺失或池子哈希不一致），两个标注指标不计算。",
                  file=sys.stderr)
    matcher = HardFilterOnlyMatcher(dictionary, load_params(args.params))
    report = run(pool, matcher, labels, dictionary, args.as_of)
    report.label_status = status
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(format_report(report, len(pool)))
    print(f"\n报告已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
