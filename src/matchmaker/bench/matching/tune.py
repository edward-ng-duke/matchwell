"""调参工具：在 α 和最低阈值的网格上，对每个池子各跑一次匹配 benchmark（PRD 13.2：参数要在三种池子上都表现稳定才采用）。

命令行：
python -m matchmaker.bench.matching.tune --pools-dir benchmarks/matching/pools --vectors {fake,traits,<目录>}
    [--labels benchmarks/matching/label_sheet.csv] --as-of 2026-12-06 --out reports/tuning.json
    [--alphas 0.5,0.6,...] [--thresholds 0.40,0.45,...] [--params config/params.yaml]

--vectors 为目录时，每个池子读 <目录>/<池名>.vectors.json。标注表只对与之匹配（池子哈希一致）的池子生效，
其余池子的两个标注指标为 None。结果写入 --out，同时在标准输出打印中文表格。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Mapping, Sequence

from matchmaker.bench.matching import run
from matchmaker.bench.matching.diagnostics import benchmark_vectors
from matchmaker.bench.matching.labels import labels_match_pool, load_labels
from matchmaker.bench.matching.metrics import Labels, candidate_stats
from matchmaker.dictionary import DEFAULT_DICTIONARY_PATH, FieldDictionary, load_dictionary
from matchmaker.matching.engine import MatchEngine
from matchmaker.matching.semantic import VectorStore
from matchmaker.params import DEFAULT_PARAMS_PATH, Params, load_params
from matchmaker.profile import Profile
from matchmaker.synth import load_pool, load_traits, traits_path_for

DEFAULT_ALPHAS = tuple(round(0.5 + 0.1 * i, 2) for i in range(6))           # 0.5, 0.6, …, 1.0
DEFAULT_THRESHOLDS = tuple(round(0.40 + 0.05 * i, 2) for i in range(9))     # 0.40, 0.45, …, 0.80


@dataclass(frozen=True)
class TuningRow:
    pool: str
    alpha: float
    min_mutual_score: float
    metrics: dict[str, float | None]


def grid(pools: Mapping[str, Sequence[Profile]], vectors: Mapping[str, VectorStore], labels: Mapping[str, Labels],
         dictionary: FieldDictionary, base: Params, as_of: date, *, alphas: Sequence[float],
         thresholds: Sequence[float], traits: Mapping[str, Mapping] | None = None) -> list[TuningRow]:
    """按 池子（pools 的顺序）× alpha × 阈值 的顺序，每一行用 base 换掉 alpha 和 min_mutual_score 后跑一次 run。

    vectors、labels、traits 都按池子名取；缺的池子分别为不用向量、没有标注、不算 trait_agreement。
    同一池子的各行共享硬条件、结构分和语义分的计算，以及只取决于池子的 candidate_stats；结果与逐行单独运行相同。
    """
    traits = traits or {}
    rows: list[TuningRow] = []
    for name, pool in pools.items():
        pool = list(pool)
        stats = candidate_stats(pool, dictionary, as_of)
        engine = MatchEngine(dictionary, base, vectors=vectors.get(name))
        for alpha in alphas:
            for threshold in thresholds:
                params = Params.model_validate({**base.model_dump(), "alpha": alpha, "min_mutual_score": threshold})
                report = run(pool, engine.with_params(params), labels.get(name, {}), dictionary, as_of,
                             traits=traits.get(name), pool_stats=stats)
                rows.append(TuningRow(name, alpha, threshold, report.metrics))
    return rows


# ---------------------------------------------------------------- 表格

COLUMNS = [  # (指标键, 表头, 宽度)
    ("coverage", "覆盖率", 8), ("concentration", "集中度", 8), ("assigned_pairs", "分配配对", 9),
    ("pairs_above_threshold", "达标配对", 9), ("mean_mutual", "平均双向分", 11),
    ("trait_agreement", "性格相关", 9), ("precision_at_3", "前3准确率", 10), ("ndcg_at_5", "NDCG@5", 9),
    ("hard_violations", "硬条件违反", 10),
]
LABEL_KEYS = ("precision_at_3", "ndcg_at_5")


def _width(text: str) -> int:
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)


def _cell(text: str, width: int) -> str:
    return text + " " * max(1, width - _width(text))


def _fmt(key: str, value) -> str:
    if value is None:
        return "未标注" if key in LABEL_KEYS else "无"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def format_table(rows: Sequence[TuningRow]) -> str:
    pool_w = max([_width("池子")] + [_width(r.pool) for r in rows]) + 2
    header = _cell("池子", pool_w) + _cell("α", 6) + _cell("阈值", 7) + "".join(_cell(h, w) for _, h, w in COLUMNS)
    lines = [header.rstrip()]
    for r in rows:
        line = _cell(r.pool, pool_w) + _cell(f"{r.alpha:.2f}", 6) + _cell(f"{r.min_mutual_score:.2f}", 7)
        line += "".join(_cell(_fmt(k, r.metrics.get(k)), w) for k, _, w in COLUMNS)
        lines.append(line.rstrip())
    return "\n".join(lines)


# ---------------------------------------------------------------- 命令行

def _floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def _pool_files(pools_dir: Path) -> list[Path]:
    return sorted(p for p in pools_dir.glob("*.json")
                  if not p.name.endswith((".traits.json", ".vectors.json", ".meta.json")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m matchmaker.bench.matching.tune", description="匹配参数网格")
    parser.add_argument("--pools-dir", type=Path, required=True, help="池子目录（读取其中所有 <池名>.json）")
    parser.add_argument("--vectors", required=True,
                        help="fake、traits，或向量目录（每个池子读 <目录>/<池名>.vectors.json）")
    parser.add_argument("--labels", type=Path, help="标注表 CSV（可选，只对与之匹配的池子生效）")
    parser.add_argument("--as-of", type=date.fromisoformat, required=True)
    parser.add_argument("--out", type=Path, required=True, help="结果 JSON 的输出路径")
    parser.add_argument("--alphas", type=_floats, default=list(DEFAULT_ALPHAS))
    parser.add_argument("--thresholds", type=_floats, default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_PATH, help="其余参数的取值")
    parser.add_argument("--dictionary", type=Path, default=DEFAULT_DICTIONARY_PATH)
    args = parser.parse_args(argv)

    dictionary = load_dictionary(args.dictionary)
    base = load_params(args.params)
    files = _pool_files(args.pools_dir)
    if not files:
        parser.error(f"{args.pools_dir} 里没有池子文件")
    pools, vectors, traits, labels = {}, {}, {}, {}
    for path in files:
        name = path.stem
        pool = load_pool(path)
        pools[name] = pool
        option = args.vectors
        if option not in ("fake", "traits"):
            option = str(Path(option) / f"{name}.vectors.json")
        try:
            vectors[name] = benchmark_vectors(option, pool, path)
        except (FileNotFoundError, ValueError) as e:
            parser.error(f"池子 {name}：{e}")
        tp = traits_path_for(path)
        if tp.exists():
            traits[name] = load_traits(tp)
        if args.labels and labels_match_pool(args.labels, pool):
            labels[name] = load_labels(args.labels, pool)
    if args.labels and not labels:
        print(f"注意：{args.labels} 与目录里的任何池子都不匹配，两个标注指标不计算。", file=sys.stderr)

    rows = grid(pools, vectors, labels, dictionary, base, args.as_of, alphas=args.alphas,
                thresholds=args.thresholds, traits=traits)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = {"as_of": args.as_of.isoformat(), "vectors": args.vectors, "labels_applied_to": sorted(labels),
            "rows": [asdict(r) for r in rows]}
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"调参网格：{len(pools)} 个池子 × {len(args.alphas)} 个 α × {len(args.thresholds)} 个阈值 = {len(rows)} 行"
          f"（向量：{args.vectors}）\n")
    print(format_table(rows))
    print(f"\n结果已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
