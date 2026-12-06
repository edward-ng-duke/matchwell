"""给池子算文本向量并存文件（PRD 9.1：档案更新后重算向量；匹配时只读取文件）。

命令行：python -m matchmaker.matching.embed --pool <池子> --model <models.yaml 里的向量模型名> --out <路径>

向量文件是 JSON：{"model": 名字, "dim": 维度, "vectors": {用户 id: {"self": [...], "want": [...]}}}
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from matchmaker.llm import DEFAULT_MODELS_PATH, EmbeddingModel, get_embedding_model
from matchmaker.matching.semantic import UserVectors, VectorError
from matchmaker.profile import Profile

BATCH_SIZE = 64


def embed_pool(pool: Sequence[Profile], model: EmbeddingModel) -> dict[str, UserVectors]:
    """对每个用户把 self_description 和 ideal_partner 分别算向量。两段文字有任何一段为空的用户不出现在结果里。
    按用户 id 的顺序分批调用 model.embed，每批不超过 64 条。"""
    users = sorted((p for p in pool if p.texts.self_description.strip() and p.texts.ideal_partner.strip()),
                   key=lambda p: p.user_id)
    texts: list[str] = []
    for p in users:
        texts += [p.texts.self_description, p.texts.ideal_partner]
    vecs: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        out = model.embed(batch)
        if len(out) != len(batch):
            raise VectorError(f"向量模型 {model.name} 对 {len(batch)} 条文字返回了 {len(out)} 个向量")
        vecs += out
    result = {p.user_id: UserVectors(tuple(map(float, vecs[2 * i])), tuple(map(float, vecs[2 * i + 1])))
              for i, p in enumerate(users)}
    _check_dims(result)
    return result


def _check_dims(vectors: Mapping[str, UserVectors], dim: int | None = None) -> int | None:
    """所有向量的维度必须相同（且等于 dim，若给出）。返回维度；没有向量时返回 dim。"""
    for uid in sorted(vectors):
        v = vectors[uid]
        for part, vec in (("self", v.self_vec), ("want", v.want_vec)):
            if dim is None:
                dim = len(vec)
            if len(vec) != dim or dim == 0:
                raise VectorError(f"用户 {uid} 的 {part} 向量维度为 {len(vec)}，与其他向量的维度 {dim} 不一致")
    return dim


def save_vectors(vectors: Mapping[str, UserVectors], path: Path, *, model_name: str) -> None:
    dim = _check_dims(vectors)
    data = {
        "model": model_name,
        "dim": dim or 0,
        "vectors": {uid: {"self": list(vectors[uid].self_vec), "want": list(vectors[uid].want_vec)}
                    for uid in sorted(vectors)},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def _vector(raw: Any, uid: str, part: str) -> tuple[float, ...]:
    if not isinstance(raw, list) or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in raw):
        raise VectorError(f"用户 {uid} 的 {part} 向量必须是有限数字的列表")
    return tuple(float(x) for x in raw)


def load_vectors(path: Path) -> dict[str, UserVectors]:
    """读取向量文件。缺字段、不是数字、维度与 dim 或彼此不一致时抛 VectorError，并指出是哪个用户。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as e:
        raise VectorError(f"{path} 不是合法的 JSON：{e}") from None
    if not isinstance(data, dict) or not isinstance(data.get("vectors"), dict):
        raise VectorError(f"{path} 必须是包含 vectors 映射的 JSON 对象")
    result: dict[str, UserVectors] = {}
    for uid, entry in data["vectors"].items():
        if not isinstance(entry, dict) or "self" not in entry or "want" not in entry:
            raise VectorError(f"{path}：用户 {uid} 必须同时有 self 和 want 两个向量")
        result[uid] = UserVectors(_vector(entry["self"], uid, "self"), _vector(entry["want"], uid, "want"))
    dim = data.get("dim")
    try:
        _check_dims(result, dim if isinstance(dim, int) and dim > 0 else None)
    except VectorError as e:
        raise VectorError(f"{path}：{e}") from None
    return result


def main(argv: list[str] | None = None) -> int:
    from matchmaker.synth import load_pool

    parser = argparse.ArgumentParser(prog="python -m matchmaker.matching.embed", description="给池子算文本向量")
    parser.add_argument("--pool", type=Path, required=True, help="虚拟用户池 JSON")
    parser.add_argument("--model", required=True, help="config/models.yaml 里 embedding 下的模型名")
    parser.add_argument("--out", type=Path, required=True, help="向量文件的输出路径")
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS_PATH, help="模型配置文件")
    args = parser.parse_args(argv)

    pool = load_pool(args.pool)
    model = get_embedding_model(args.model, args.models)
    vectors = embed_pool(pool, model)
    save_vectors(vectors, args.out, model_name=args.model)
    print(f"已为 {len(vectors)}/{len(pool)} 个用户算出向量（模型 {args.model}）→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
