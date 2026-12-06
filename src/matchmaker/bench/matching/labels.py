"""标注表的导出与读取（PRD 13.2：约 30 个重点用户，每人约 20 个候选人，由创始人团队人工标注）。"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from datetime import date
from pathlib import Path
from typing import Sequence

from matchmaker.bench.matching.matchers import eligible
from matchmaker.bench.matching.metrics import Labels
from matchmaker.describe import describe_preference, describe_rule
from matchmaker.dictionary import FieldDictionary
from matchmaker.evaluate import fact_state, hard_filter
from matchmaker.profile import Profile

CSV_COLUMNS = ["focus_id", "candidate_id", "label"]
VALID_LABELS = {"0": 0, "1": 1, "2": 2}

INSTRUCTIONS = """# 匹配 benchmark 标注卡片

**怎么标注**：打开同目录下的 `label_sheet.csv`，对每一行（一个重点用户和他/她的一个候选人）在 `label` 列填一个数字：

- 2 = 适合
- 1 = 一般
- 0 = 不适合

判断标准只有一个：**如果我是红娘，会不会介绍这两个人认识。** 拿不准的可以留空，留空的行不计入指标。

下面每个重点用户先列出本人的卡片，再依次列出候选人的卡片，顺序与 `label_sheet.csv` 一致。所有候选人都已经与重点用户双向通过了硬条件，所以请看整体是否般配，而不是逐条核对硬条件。卡片里的"要求"和"条件规则"在真实产品里只用于匹配，永远不会给对方看；这里列出是为了方便判断。
"""


class LabelError(ValueError):
    """标注表不合法。"""


# ---------------------------------------------------------------- 标注表与池子的对应关系

def pool_hash(pool: Sequence[Profile]) -> str:
    """池子内容的哈希：按档案内容计算（与 JSON 文件的排版无关），任何一个档案变了哈希就变。"""
    data = json.dumps([p.model_dump(mode="json") for p in pool], ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def label_meta_path(csv_path: Path) -> Path:
    """标注表旁边的 meta 文件：label_sheet.csv → label_sheet.meta.json。"""
    csv_path = Path(csv_path)
    return csv_path.with_name(f"{csv_path.stem}.meta.json")


def labels_match_pool(csv_path: Path, pool: Sequence[Profile]) -> bool:
    """标注表的 meta 记录的池子哈希与 pool 一致才算对应；没有 meta 或 meta 读不出时按不对应处理。"""
    try:
        meta = json.loads(label_meta_path(csv_path).read_text(encoding="utf-8"))
        return isinstance(meta, dict) and meta.get("pool_sha256") == pool_hash(pool)
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------- 卡片

def _age(profile: Profile, dictionary: FieldDictionary, as_of: date) -> str:
    state = fact_state(profile, "age", dictionary, as_of)
    return f"{state.value} 岁" if state.kind == "known" else "年龄未知"


def _headline(profile: Profile, dictionary: FieldDictionary, as_of: date) -> str:
    nickname = profile.facts.get("nickname")
    name = nickname.value if nickname is not None and nickname.value else "（无昵称）"
    gender = profile.facts.get("gender")
    g = dictionary.display("gender", gender.value) if gender is not None and gender.value else "性别未知"
    return f"{profile.user_id} · {name}（{g}，{_age(profile, dictionary, as_of)}）"


def render_card(profile: Profile, dictionary: FieldDictionary, as_of: date) -> list[str]:
    lines = ["**基本情况**", ""]
    for key, fd in dictionary.fields.items():
        if key in ("nickname", "gender") or fd.derived_from:
            continue
        fact = profile.facts.get(key)
        if fact is None:
            continue
        if fact.status == "declined":
            text = "不愿透露"
        else:
            text = dictionary.display(key, fact.value)
            if key == "birth_year":
                text += f"（{_age(profile, dictionary, as_of)}）"
        if not fact.confirmed:
            text += "（未确认）"
        lines.append(f"- {fd.label}：{text}")
    lines.append("")
    if profile.preferences:
        lines += ["**对另一半的要求**", ""]
        lines += [f"- {describe_preference(p, dictionary)}" for p in profile.preferences if p.confirmed]
        lines.append("")
    if profile.rules:
        prefs = {p.id: p for p in profile.preferences}
        lines += ["**条件规则**", ""]
        lines += [f"- {describe_rule(r, prefs.get(r.then.target), dictionary)}" for r in profile.rules if r.confirmed]
        lines.append("")
    lines += [f"**我是什么样的人**：{profile.texts.self_description}", "",
              f"**我想找什么样的人**：{profile.texts.ideal_partner}", ""]
    return lines


# ---------------------------------------------------------------- 导出

def _passing_candidates(pool: Sequence[Profile], dictionary: FieldDictionary, as_of: date) -> dict[str, list[str]]:
    people = sorted(pool, key=lambda p: p.user_id)
    cands: dict[str, list[str]] = {p.user_id: [] for p in people}
    for i, a in enumerate(people):
        for b in people[i + 1:]:
            if eligible(a, b) and hard_filter(a, b, dictionary, as_of).passed:
                cands[a.user_id].append(b.user_id)
                cands[b.user_id].append(a.user_id)
    return {k: sorted(v) for k, v in cands.items()}


def _pick_focus(rng: random.Random, ids: list[str], cands: dict[str, list[str]], need: int, per_focus: int) -> list[str]:
    """优先从候选人足够多（≥ per_focus）的人里抽；不够时再从至少有 1 个候选人的人里补。"""
    rich = [i for i in ids if len(cands[i]) >= per_focus]
    if len(rich) >= need:
        return rng.sample(rich, need)
    rest = [i for i in ids if 0 < len(cands[i]) < per_focus]
    return rich + rng.sample(rest, min(need - len(rich), len(rest)))


def export_label_sheet(pool: Sequence[Profile], dictionary: FieldDictionary, as_of: date, *, n_focus: int = 30,
                       per_focus: int = 20, seed: int, csv_path: Path, cards_path: Path,
                       pool_file: str | None = None) -> None:
    """按 seed 抽重点用户（男女各半），每人从与其双向通过硬条件的异性里按 seed 抽最多 per_focus 个候选人。
    同时在标注表旁边写 <标注表名>.meta.json，记录池子文件名（pool_file）和池子内容的哈希。"""
    rng = random.Random(seed)
    by_id = {p.user_id: p for p in pool}
    cands = _passing_candidates(pool, dictionary, as_of)

    def ids_of(gender: str) -> list[str]:
        return sorted(p.user_id for p in pool if p.status == "in_pool"
                      and p.facts.get("gender") is not None and p.facts["gender"].value == gender)

    n_male = n_focus // 2
    focus = (_pick_focus(rng, ids_of("male"), cands, n_male, per_focus)
             + _pick_focus(rng, ids_of("female"), cands, n_focus - n_male, per_focus))
    plan: list[tuple[str, list[str]]] = []
    for f in sorted(focus):
        options = cands[f]
        plan.append((f, rng.sample(options, min(per_focus, len(options)))))

    csv_path, cards_path = Path(csv_path), Path(cards_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for f, chosen in plan:
            for c in chosen:
                writer.writerow([f, c, ""])

    lines = [INSTRUCTIONS, f"共 {len(plan)} 个重点用户、{sum(len(c) for _, c in plan)} 个待标注的配对。"
             f"年龄按 {as_of.isoformat()} 计算。", ""]
    for f, chosen in plan:
        lines += ["---", "", f"## 重点用户 {_headline(by_id[f], dictionary, as_of)}", ""]
        lines += render_card(by_id[f], dictionary, as_of)
        for n, c in enumerate(chosen, start=1):
            lines += [f"### 候选人 {n}/{len(chosen)}：{_headline(by_id[c], dictionary, as_of)}", ""]
            lines += render_card(by_id[c], dictionary, as_of)
    cards_path.parent.mkdir(parents=True, exist_ok=True)
    cards_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    meta = {"pool_file": pool_file, "pool_sha256": pool_hash(pool), "seed": seed, "n_focus": n_focus,
            "per_focus": per_focus, "as_of": as_of.isoformat()}
    label_meta_path(csv_path).write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 读取

def load_labels(csv_path: Path, pool: Sequence[Profile]) -> Labels:
    """读取标注表。空的 label 列跳过；label 不是 0/1/2 或 id 不在池子里时抛 LabelError。"""
    ids = {p.user_id for p in pool}
    labels: Labels = {}
    with open(csv_path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or not set(CSV_COLUMNS) <= set(reader.fieldnames):
            raise LabelError(f"{csv_path} 的表头必须包含 {', '.join(CSV_COLUMNS)}")
        for line_no, row in enumerate(reader, start=2):
            raw = (row["label"] or "").strip()
            if not raw:
                continue
            if raw not in VALID_LABELS:
                raise LabelError(f"{csv_path} 第 {line_no} 行：label 必须是 0、1、2，收到 {raw!r}")
            focus, cand = (row["focus_id"] or "").strip(), (row["candidate_id"] or "").strip()
            for who in (focus, cand):
                if who not in ids:
                    raise LabelError(f"{csv_path} 第 {line_no} 行：用户 {who!r} 不在池子里")
            labels.setdefault(focus, {})[cand] = VALID_LABELS[raw]
    return labels


def has_any_label(csv_path: Path) -> bool:
    """标注表里是否已有非空的 label。"""
    path = Path(csv_path)
    if not path.exists():
        return False
    with open(path, encoding="utf-8", newline="") as fh:
        return any((row.get("label") or "").strip() for row in csv.DictReader(fh))
