"""给池子算文本向量并存文件（PRD 9.1：档案更新后重算向量；匹配时只读取文件）。

命令行：python -m matchmaker.matching.embed --pool <池子> --model <models.yaml 里的向量模型名> --out <路径>

向量文件是 JSON，包含格式版本、模型名、维度和每个用户的两段向量及其源文本 SHA-256。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

from matchmaker.llm import DEFAULT_MODELS_PATH, EmbeddingModel, get_embedding_model
from matchmaker.matching.semantic import UserVectors, VectorError
from matchmaker.profile import Profile

BATCH_SIZE = 64
FORMAT_VERSION = 2


def _source_hashes(profile: Profile) -> tuple[str, str]:
    return (
        hashlib.sha256(profile.texts.self_description.encode("utf-8")).hexdigest(),
        hashlib.sha256(profile.texts.ideal_partner.encode("utf-8")).hexdigest(),
    )


def embed_pool(pool: Sequence[Profile], model: EmbeddingModel) -> dict[str, UserVectors]:
    """对每个用户把 self_description 和 ideal_partner 分别算向量。两段文字有任何一段为空的用户不出现在结果里。
    按用户 id 的顺序分批调用 model.embed，每批不超过 64 条。"""
    sources: list[tuple[str, tuple[str, str]]] = []
    texts: list[str] = []
    for p in sorted(pool, key=lambda p: p.user_id):
        if not p.texts.self_description.strip() or not p.texts.ideal_partner.strip():
            continue
        try:
            hashes = _source_hashes(p)
        except UnicodeEncodeError:
            continue
        sources.append((p.user_id, hashes))
        texts += [p.texts.self_description, p.texts.ideal_partner]
    vecs: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        out = model.embed(batch)
        if len(out) != len(batch):
            raise VectorError(f"向量模型 {model.name} 对 {len(batch)} 条文字返回了 {len(out)} 个向量")
        vecs += out
    result = {uid: UserVectors(tuple(vecs[2 * i]), tuple(vecs[2 * i + 1]), hashes)
              for i, (uid, hashes) in enumerate(sources)}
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
    entries = {}
    for uid, vectors_for_user in sorted(vectors.items()):
        if vectors_for_user.source_hashes is None:
            raise VectorError(f"用户 {uid} 的向量缺少源文本指纹，请重新生成")
        self_hash, want_hash = vectors_for_user.source_hashes
        entries[uid] = {"self": vectors_for_user.self_vec, "want": vectors_for_user.want_vec,
                        "self_sha256": self_hash, "want_sha256": want_hash}
    data = {"format_version": FORMAT_VERSION, "model": model_name, "dim": dim or 0, "vectors": entries}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def load_vectors(path: Path, pool: Sequence[Profile]) -> dict[str, UserVectors]:
    """校验向量文件和源文本指纹，返回与当前池中档案对应的向量。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as e:
        raise VectorError(f"{path} 不是合法的 JSON：{e}") from None
    if not isinstance(data, dict) or not isinstance(data.get("vectors"), dict):
        raise VectorError(f"{path} 必须是包含 vectors 映射的 JSON 对象")
    if data.get("format_version") != FORMAT_VERSION:
        raise VectorError(f"{path} 的向量文件格式不支持源文本指纹，请重新生成")
    if not isinstance(data.get("model"), str) or not data["model"].strip():
        raise VectorError(f"{path} 缺少向量模型标识")
    result: dict[str, UserVectors] = {}
    entries = data["vectors"]
    dim = data.get("dim")
    if type(dim) is not int or dim < 0 or (entries and dim == 0):
        raise VectorError(f"{path} 的向量维度 dim 不合法")
    for uid, entry in entries.items():
        if not isinstance(entry, dict) or not all(isinstance(entry.get(part), list) for part in ("self", "want")):
            raise VectorError(f"{path}：用户 {uid} 必须同时有 self 和 want 两个向量列表")
        hashes = (entry.get("self_sha256"), entry.get("want_sha256"))
        if not all(isinstance(h, str) and len(h) == 64 for h in hashes):
            raise VectorError(f"{path}：用户 {uid} 缺少有效的源文本指纹，请重新生成")
        try:
            result[uid] = UserVectors(tuple(entry["self"]), tuple(entry["want"]), hashes)
        except VectorError as err:
            raise VectorError(f"{path}：用户 {uid} 的{err}") from None
    _check_dims(result, dim)

    matching: dict[str, UserVectors] = {}
    for profile in pool:
        vectors_for_user = result.get(profile.user_id)
        if vectors_for_user is None:
            continue
        try:
            hashes = _source_hashes(profile)
        except UnicodeEncodeError:
            continue
        if hashes == vectors_for_user.source_hashes:
            matching[profile.user_id] = vectors_for_user
    mismatched = len(result) - len(matching)
    if mismatched * 2 > len(result):
        raise VectorError(f"{path}：超过一半用户的源文本指纹与当前池子不符（{mismatched}/{len(result)}），"
                          "请检查池子或重新生成向量")
    return matching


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
