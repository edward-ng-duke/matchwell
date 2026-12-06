"""命令行：python -m matchmaker.synth --n 400 --seed 20261206 --as-of 2026-12-06 \
    --config config/synth/tight.yaml --out benchmarks/matching/pools/tight.json

同时在输出文件旁边写 <池名>.traits.json（隐藏特征，只供 benchmark 分析）。"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
from pathlib import Path

from matchmaker.dictionary import DEFAULT_DICTIONARY_PATH, load_dictionary
from matchmaker.synth.generator import (DEFAULT_SYNTH_PATH, generate_pool_with_traits, save_pool, save_traits,
                                        traits_path_for)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m matchmaker.synth", description="生成虚拟用户池")
    parser.add_argument("--n", type=int, required=True, help="人数")
    parser.add_argument("--seed", type=int, required=True, help="随机种子")
    parser.add_argument("--as-of", type=date.fromisoformat, required=True, help="计算年龄所用的日期，YYYY-MM-DD")
    parser.add_argument("--out", type=Path, required=True, help="输出的 JSON 文件")
    parser.add_argument("--config", type=Path, default=DEFAULT_SYNTH_PATH, help="分布配置")
    parser.add_argument("--dictionary", type=Path, default=DEFAULT_DICTIONARY_PATH, help="字段字典")
    args = parser.parse_args(argv)

    dictionary = load_dictionary(args.dictionary)
    pool, traits = generate_pool_with_traits(args.n, args.seed, dictionary, args.as_of, config_path=args.config)
    save_pool(pool, args.out)
    save_traits(traits, traits_path_for(args.out))
    genders = Counter(p.facts["gender"].value for p in pool)
    print(f"已生成 {len(pool)} 人（男 {genders['male']}，女 {genders['female']}）→ {args.out}")
    print(f"隐藏特征 → {traits_path_for(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
