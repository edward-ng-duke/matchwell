"""流程控制（PRD 8.2、8.3、8.6）：解释信号（absorb），决定下一步做什么（next_goal）。

两个函数都是纯函数：不修改传入的状态，不调用模型。规则见计划 Task 3 的两张表，
本文件里的注释"absorb 表"和"next_goal 第 N 行"与那两张表逐行对应。
"""

from __future__ import annotations

from datetime import date
from typing import Callable

from matchmaker.dictionary import FieldDictionary, Visibility
from matchmaker.intake.params import IntakeParams
from matchmaker.intake.patch import AddExtraFact, PatchResult, SetVisibility, is_underage_birth_year
from matchmaker.intake.state import Goal, IntakeState, VagueNote
from matchmaker.intake.texts import (
    ask_change_text,
    borderline_example,
    clarify_rule_text,
    clarify_vague_text,
    confirm_items_text,
    decline_consequence_text,
    pool_small_text,
    readback_text,
    readback_which_text,
    required_fact_text,
    texts_content,
    visibility_notice_text,
)
from matchmaker.intake.tradeoff import apply_tradeoff, next_tradeoff
from matchmaker.profile import ExtraFact, Preference, Profile, Rule, pool_entry_gaps

PoolCounter = Callable[[Profile], int]       # 当前池子里与这个档案双向可配的人数（阶段三接上 2a 的实现）

_AFTER_CONFIRM = ("texts", "notice")         # 偏好变化时要退回 confirm 的阶段（done 不退回，PRD 8.6）


def _content(profile: Profile) -> dict:
    return profile.model_dump(mode="json", exclude={"profile_version"})


def _same_fact(a, b) -> bool:
    return a is not None and b is not None and a.status == b.status and a.value == b.value


EXTRA = "extra:"        # 待确认列表里补充事实的 id 前缀（后面接话题）


def _old_extra(old: Profile, topic: str):
    return next((e for e in old.extra_facts if e.topic == topic), None)


def _untouched_checks_and_extras(p: Profile, old: Profile, ids: list[str]):
    """ids 里本轮没有被改动的自定义确认项和补充事实。"""
    old_checks = {c.id: c.question for c in old.custom_checks}
    checks = [c for c in p.custom_checks if c.id in ids and old_checks.get(c.id) == c.question]
    extras = [e for e in p.extra_facts if EXTRA + e.topic in ids
              and (o := _old_extra(old, e.topic)) is not None and o.answer == e.answer]
    return checks, extras


def _confirm(p: Profile, old: Profile, ids: list[str], changed: set[str], explicit: list[str]) -> None:
    """awaiting.ids 里仍然存在、本轮没有被改动的偏好、规则、事实、自定义确认项、补充事实设为已确认。
    补充事实确认后变成"可以说"，用户自己说过可见性的除外（负责人决定 B）。"""
    for x in [*p.preferences, *p.rules]:
        if x.id in ids and x.id not in changed:
            x.confirmed = True
    for key in ids:
        fact = p.facts.get(key)
        if fact is not None and fact.status == "known" and _same_fact(fact, old.facts.get(key)):
            fact.confirmed = True
    checks, extras = _untouched_checks_and_extras(p, old, ids)
    for c in checks:
        c.confirmed = True
    for e in extras:
        if not e.confirmed and e.topic not in explicit:
            e.visibility = Visibility.SAYABLE
        e.confirmed = True


def _deny(p: Profile, old: Profile, ids: list[str], changed: set[str], backup: dict[str, dict]) -> list[str]:
    """ids 里未确认、本轮没有被改动的偏好和规则：是对已确认条目的修改的，恢复修改前的版本（偏好连同当时指向它的规则）；
    全新的删除（连同指向被删偏好的规则）。未确认的事实删除。返回恢复了的 id。"""
    pending = [x for x in [*p.preferences, *p.rules] if x.id in ids and not x.confirmed and x.id not in changed]
    restored = [x.id for x in pending if x.id in backup]
    for i in restored:
        entry = backup[i]
        if isinstance(next(x for x in pending if x.id == i), Preference):
            p.preferences = [Preference.model_validate(entry["item"]) if x.id == i else x for x in p.preferences]
            present = {r.id for r in p.rules}
            p.rules += [Rule.model_validate(r) for r in entry.get("rules", []) if r["id"] not in present]
        else:
            p.rules = [Rule.model_validate(entry["item"]) if r.id == i else r for r in p.rules]
    drop_prefs = {x.id for x in pending if isinstance(x, Preference) and x.id not in restored}
    drop_rules = {x.id for x in pending if isinstance(x, Rule) and x.id not in restored}
    p.preferences = [x for x in p.preferences if x.id not in drop_prefs]
    p.rules = [r for r in p.rules if r.id not in drop_rules and r.then.target not in drop_prefs]
    for key in ids:
        fact = p.facts.get(key)
        if fact is not None and fact.status == "known" and not fact.confirmed and _same_fact(fact, old.facts.get(key)):
            del p.facts[key]
    checks, extras = _untouched_checks_and_extras(p, old, ids)
    drop_checks = {c.id for c in checks if not c.confirmed}
    p.custom_checks = [c for c in p.custom_checks if c.id not in drop_checks]
    for e in [e for e in extras if not e.confirmed]:
        key = EXTRA + e.topic
        if key in backup:
            p.extra_facts = [ExtraFact.model_validate(backup[key]["item"]) if x is e else x for x in p.extra_facts]
            restored.append(key)
        else:
            p.extra_facts = [x for x in p.extra_facts if x is not e]
    return restored


def absorb(state: IntakeState, result: PatchResult, dictionary: FieldDictionary, as_of: date,
           params: IntakeParams) -> IntakeState:
    """把 state.profile 换成 result.profile，再按上一轮问的是什么（state.awaiting）解释信号。没有列出的组合一律忽略。"""
    s = state.model_copy(deep=True)
    old = state.profile
    p = result.profile.model_copy(deep=True)
    patched = p.model_copy(deep=True)
    signals = list(result.signals)
    changed = set(result.changed_ids)
    aw = s.awaiting
    kind = aw.kind if aw is not None else None
    ids = list(aw.ids) if aw is not None else []

    # 已确认的条目这一轮被改成未确认：记下修改前的版本，用户否认修改时恢复（同一条只记最早的已确认版本）
    old_items = {x.id: x for x in [*old.preferences, *old.rules]}
    new_items = {x.id: x for x in [*p.preferences, *p.rules]}
    for i in changed:
        before = old_items.get(i)
        if before is not None and before.confirmed and i not in s.confirmed_backup and not new_items[i].confirmed:
            entry: dict = {"item": before.model_dump(mode="json")}
            if isinstance(before, Preference):
                entry["rules"] = [r.model_dump(mode="json") for r in old.rules if r.then.target == i]
            s.confirmed_backup[i] = entry
    for e in p.extra_facts:
        before = _old_extra(old, e.topic)
        if before is not None and before.confirmed and not e.confirmed and EXTRA + e.topic not in s.confirmed_backup:
            s.confirmed_backup[EXTRA + e.topic] = {"item": before.model_dump(mode="json")}
    s.extra_visibility_set += [t for t in _explicit_visibility(result) if t not in s.extra_visibility_set]

    # ---- absorb 表
    if kind == "confirm_items":
        if "affirm" in signals and "deny" not in signals:
            _confirm(p, old, ids, changed, s.extra_visibility_set)
        elif "deny" in signals and "affirm" not in signals:
            s.restored = _deny(p, old, ids, changed, s.confirmed_backup)
    elif kind == "probe_hard" and ids:
        if "flexible" in signals and "firm" not in signals:
            for x in p.preferences:
                if x.id == ids[0] and ids[0] in changed:
                    # 同一句话里还改了值：以改后的值为准；已经是软偏好就保留模型给的权重，不强行覆盖
                    if x.strength == "hard":
                        x.strength, x.weight = "soft", x.weight or params.downgraded_weight
                elif x.id == ids[0]:
                    x.strength, x.weight = "soft", params.downgraded_weight     # confirmed 保持不变
            s.probed.append(ids[0])
        elif "firm" in signals and "flexible" not in signals:
            s.probed.append(ids[0])
    elif kind == "clarify_rule" and ids:
        if "no_limit" in signals or ids[0] in changed:
            s.clarified_rules.append(ids[0])
    elif kind == "tradeoff" and len(ids) == 2:
        choices = {x for x in signals if x in ("choose_a", "choose_b", "unsure")}
        choice = choices.pop() if len(choices) == 1 else None      # 互相矛盾的回答都不采用，再问一次
        if choice is not None:
            p = apply_tradeoff(p, ids, {"choose_a": "a", "choose_b": "b", "unsure": "unsure"}[choice])
            s.tradeoffs_done.append(ids)
    elif kind == "ask_needs":
        if "needs_done" in signals and s.stage == "needs":
            s.stage = "confirm"
    elif kind in ("readback", "readback_which"):
        unchanged = s.stage == "confirm" and p.profile_version == s.readback_version
        if "affirm" in signals and "deny" not in signals and unchanged:
            s.stage = "texts"
        elif "deny" in signals and unchanged:
            s.readback_denied_version = p.profile_version      # 只说"不对"：下一步问哪一条（负责人决定 E）
        elif kind == "readback_which" and unchanged and s.readback_reread_version != p.profile_version:
            s.readback_denied_version = None                   # 还是没说哪一条：同一份总结重念一次
            s.readback_reread_version = p.profile_version
    elif kind == "clarify_vague" and ids:
        note = next((n for n in s.vague_notes if n.id == ids[0]), None)
        if note is not None:            # 只问一次：没要求的丢掉；有了偏好的下面自动清掉；其余写进文字素材
            s.vague_notes.remove(note)
            got_pref = any(x.id in changed and (note.field is None or x.field == note.field) for x in p.preferences)
            if "no_limit" not in signals and not got_pref and note.quote not in s.ideal_partner_material:
                s.ideal_partner_material.append(note.quote)
    elif kind == "confirm_texts":
        # 本轮文字被改动时不算确认：改过的文字要再确认一次
        if "affirm" in signals and s.stage == "texts" and p.texts == old.texts:
            s.texts_confirmed = True
            s.stage = "notice"
    elif kind == "visibility_notice":
        if "affirm" in signals:
            s.notice_acked = True

    # ---- 无论在等什么
    if kind == "ask_needs":
        s.needs_turns += 1
        if s.stage == "needs" and s.needs_turns >= params.max_needs_turns:
            s.stage = "confirm"
    if _content(p) != _content(patched) and patched.profile_version == old.profile_version:
        p.profile_version = old.profile_version + 1      # absorb 自己的改动也算一次修改（每轮最多加 1）
    if p.texts != old.texts and s.texts_confirmed and s.stage != "done":
        s.texts_confirmed = False
        s.stage = "texts"
    # 只改权重不算（不需要重新确认，也不重念总结）
    prefs_changed = ([x.model_dump(exclude={"weight"}) for x in patched.preferences]
                     != [x.model_dump(exclude={"weight"}) for x in old.preferences]
                     or [x.model_dump() for x in patched.rules] != [x.model_dump() for x in old.rules])
    if prefs_changed and s.stage in _AFTER_CONFIRM:
        s.stage = "confirm"                              # 总结要重念
    _apply_pending_visibility(s, result, p)
    _note_vague(s, result, p)
    topics = {e.topic for e in p.extra_facts}
    s.extra_visibility_set = [t for t in s.extra_visibility_set if t in topics]
    for e in p.extra_facts:            # 未确认的补充事实只用于匹配，用户自己说过可见性的除外
        if not e.confirmed and e.topic not in s.extra_visibility_set:
            e.visibility = Visibility.MATCH_ONLY
    _drop_stale_records(s, old, p)
    now = {x.id: x for x in [*p.preferences, *p.rules]}
    now.update({EXTRA + e.topic: e for e in p.extra_facts})
    s.confirmed_backup = {i: e for i, e in s.confirmed_backup.items() if i in now and not now[i].confirmed}
    s.profile = p
    return s


def _note_vague(s: IntakeState, result: PatchResult, p: Profile) -> None:
    """记下新的说不清的需求；对应字段已经有偏好的清掉（负责人决定 三-3）。"""
    known = {n.quote for n in s.vague_notes} | set(s.ideal_partner_material)
    for quote, field in result.vague:
        if quote not in known:
            known.add(quote)
            s.vague_seq += 1
            s.vague_notes.append(VagueNote(id=f"v{s.vague_seq}", quote=quote, field=field))
    fields = {x.field for x in p.preferences}
    s.vague_notes = [n for n in s.vague_notes if n.field is None or n.field not in fields]


def _vague_goal(s: IntakeState, dictionary: FieldDictionary) -> Goal | None:
    if not s.vague_notes:
        return None
    note = s.vague_notes[0]
    return Goal(kind="clarify_vague", ids=[note.id], content=clarify_vague_text(note.quote, note.field, dictionary))


def _explicit_visibility(result: PatchResult) -> set[str]:
    """这一轮用户明确说了可见性的字段或补充事实话题。"""
    explicit = {op.field.strip() for op in result.applied if isinstance(op, SetVisibility)}
    return explicit | {op.topic.strip() for op in result.applied if isinstance(op, AddExtraFact) and op.visibility is not None}


def _apply_pending_visibility(s: IntakeState, result: PatchResult, p: Profile) -> None:
    """跨消息的可见性要求（负责人决定 H）：指向还不存在的事实的 set_visibility 记下来，事实写入时应用；
    用户这一轮又明确设了这项的可见性时，以这一轮的为准。"""
    explicit = _explicit_visibility(result)
    for key in list(s.pending_visibility):
        if key in explicit:
            del s.pending_visibility[key]
        elif key in p.facts:
            p.facts[key].visibility = s.pending_visibility.pop(key)
        else:
            extra = next((e for e in p.extra_facts if e.topic == key), None)
            if extra is not None:
                extra.visibility = s.pending_visibility.pop(key)
                s.extra_visibility_set.append(key)
    for rej in result.rejected:
        op = rej.op
        if isinstance(op, SetVisibility) and op.field not in p.facts \
                and all(e.topic != op.field.strip() for e in p.extra_facts):
            s.pending_visibility[op.field.strip()] = op.visibility


def _drop_stale_records(s: IntakeState, old: Profile, new: Profile) -> None:
    """被删掉、或者换了字段/运算符的偏好和规则，清掉它们"追问过""澄清过""问过取舍题"的记录。
    编号会被重新使用（删掉最大号之后新增的条目拿到同一个号），不清的话新条目会继承旧条目的记录。"""
    now_prefs = {x.id: (x.field, x.op) for x in new.preferences}
    stale = {x.id for x in old.preferences if now_prefs.get(x.id) != (x.field, x.op)}
    now_rules = {r.id: (_when_key(r), r.then.target) for r in new.rules}
    stale_rules = {r.id for r in old.rules if now_rules.get(r.id) != (_when_key(r), r.then.target)}
    s.probed = [i for i in s.probed if i not in stale]
    s.tradeoffs_done = [pair for pair in s.tradeoffs_done if not stale.intersection(pair)]
    s.clarified_rules = [i for i in s.clarified_rules if i not in stale_rules]


def _when_key(r) -> list:
    return sorted(c.model_dump_json() for c in r.when)


# ---------------------------------------------------------------- next_goal

def _underage(profile: Profile, as_of: date) -> bool:
    """只看已确认的出生年份：推断出来的先走第 4 行确认（PRD 7.4：推断的事实在确认之前按未知处理）。"""
    by = profile.facts.get("birth_year")
    return by is not None and by.status == "known" and by.confirmed and is_underage_birth_year(by.value, as_of)


def _asked(s: IntakeState, field: str) -> None:
    if field not in s.asked_facts:
        s.asked_facts.append(field)


def _decide(s: IntakeState, dictionary: FieldDictionary, as_of: date, params: IntakeParams,
            pool_counter: PoolCounter | None, pool_small_threshold: int) -> Goal:
    p = s.profile
    # 第 1 行：未满 18 岁
    if s.stage == "blocked" or _underage(p, as_of):
        s.stage = "blocked"
        s.ready_for_pool = False                 # 入池后才发现未满 18 岁时，不能留着"可入池"的标记
        return Goal(kind="underage")
    # 第 2 行
    if not s.transcript:
        return Goal(kind="greet")
    if s.stage == "done":                      # 第 20 行的"每次都重算"，放在第 3、4 行之前，保证标记始终是最新的
        s.ready_for_pool = pool_entry_gaps(p, dictionary, s.photo_count) == []
    # 第 3 行：刚拒绝回答、还没解释过后果的字段
    for key in dictionary.fields:
        fact = p.facts.get(key)
        if fact is not None and fact.status == "declined" and key not in s.explained_declines:
            s.explained_declines.append(key)
            return Goal(kind="explain_decline", field=key, content=decline_consequence_text(key, dictionary))
    # 第 3 行之后（负责人决定 A）：用户刚否认了对已确认条目的修改，已恢复原来的版本，问他到底想怎么改
    if s.restored:
        ids, s.restored = list(s.restored), []
        return Goal(kind="ask_change", ids=ids, content=ask_change_text(p, ids, dictionary))
    # 第 4 行：未确认的偏好、规则、事实
    pending = [x.id for x in p.preferences if not x.confirmed] + [r.id for r in p.rules if not r.confirmed]
    pending += [k for k in dictionary.fields
                if k in p.facts and p.facts[k].status == "known" and not p.facts[k].confirmed]
    pending += [c.id for c in p.custom_checks if not c.confirmed]          # 负责人决定 B
    pending += [EXTRA + e.topic for e in p.extra_facts if not e.confirmed]
    if pending:
        ids = pending[:params.max_confirm_items_per_turn]
        return Goal(kind="confirm_items", ids=ids, content=confirm_items_text(p, ids, dictionary))

    if s.stage == "basics":
        # 第 5 行：未知的入池必填字段（nickname 最先，其余按字典顺序）
        for key in _required_order(dictionary):
            if key not in p.facts:
                _asked(s, key)
                return Goal(kind="ask_fact", field=key)
        # 第 6 行：没问过的"会问、可不答"字段
        for key, fd in dictionary.fields.items():
            if fd.ask_at_intake and key not in s.asked_facts and key not in p.facts:
                _asked(s, key)
                return Goal(kind="ask_fact", field=key)
        # 第 7 行
        s.stage = "needs"
    # 第 8 行
    if s.stage == "needs":
        return Goal(kind="ask_needs")

    if s.stage == "confirm":
        # 第 9 行：已确认、未追问过的硬条件
        for x in p.preferences:
            if x.strength == "hard" and x.confirmed and x.id not in s.probed:
                example = borderline_example(x, dictionary)
                if example is None:
                    s.probed.append(x.id)
                    continue
                return Goal(kind="probe_hard", ids=[x.id], content=example)
        # 第 10 行：waive、已确认、未澄清的规则
        for r in p.rules:
            if r.then.action == "waive" and r.confirmed and r.id not in s.clarified_rules:
                return Goal(kind="clarify_rule", ids=[r.id], content=clarify_rule_text(p, r.id, dictionary))
        # 第 10 行之后（负责人决定 三-3）：说不清的需求，问一次
        goal = _vague_goal(s, dictionary)
        if goal is not None:
            return goal
        # 第 11 行：取舍题
        q = next_tradeoff(p, s.tradeoffs_done, dictionary, params)
        if q is not None:
            return Goal(kind="tradeoff", ids=[q.first_id, q.second_id], content=q.text)
        # 第 12 行：池子太小
        if pool_counter is not None and s.pool_warned_version != p.profile_version:
            count = pool_counter(p)
            if count < pool_small_threshold:
                s.pool_warned_version = p.profile_version
                return Goal(kind="pool_small", content=pool_small_text(count))
        # 第 13 行：念总结。用户刚对这一份总结只说了"不对"：问哪一条，不原样重念（负责人决定 E）
        if s.readback_denied_version == p.profile_version and s.readback_version == p.profile_version:
            return Goal(kind="readback_which", content=readback_which_text())
        s.readback_version = p.profile_version
        return Goal(kind="readback", content=readback_text(p, dictionary))

    if s.stage in ("texts", "notice"):
        goal = _vague_goal(s, dictionary)      # 念完总结之后才说的说不清的需求：起草文字、入池之前问
        if goal is not None:
            return goal
    if s.stage == "texts":
        # 第 14、15 行
        if not p.texts.self_description.strip() or not p.texts.ideal_partner.strip():
            return Goal(kind="draft_texts")
        return Goal(kind="confirm_texts", content=texts_content(p))

    if s.stage == "notice":
        # 第 16、17 行
        if not s.notice_acked:
            return Goal(kind="visibility_notice", content=visibility_notice_text(p, dictionary))
        if s.photo_count == 0:
            return Goal(kind="upload_photo")
        # 第 18 行：入池必填的事实还缺（用户拒绝回答了必填项）
        gaps = pool_entry_gaps(p, dictionary, s.photo_count)
        missing = [g for g in gaps if g in dictionary.fields]
        if missing:
            return Goal(kind="ask_fact", field=missing[0], content=required_fact_text(missing[0], dictionary))
        if gaps:
            # 表里没有覆盖的情况（例如文字描述被清空）：退回文字描述环节，而不是错误地入池
            s.stage, s.texts_confirmed = "texts", False
            return _decide(s, dictionary, as_of, params, pool_counter, pool_small_threshold)
        # 第 19 行
        s.stage = "done"
        s.ready_for_pool = True
        return Goal(kind="done")

    # 第 20 行：入池之后。表里没有覆盖"入池后必填事实变成未知"（用户收回了说过的值）：
    # 按第 5 行的做法问到知道或明确拒绝为止（明确拒绝时第 3 行已经说明过后果，不再追问），而不是悄悄掉出池子
    for key in _required_order(dictionary):
        if key not in p.facts:
            return Goal(kind="ask_fact", field=key, content=required_fact_text(key, dictionary))
    # 入池后照片数变成 0（负责人决定）：请用户重新上传
    if s.photo_count == 0:
        return Goal(kind="upload_photo")
    goal = _vague_goal(s, dictionary)
    if goal is not None:
        return goal
    return Goal(kind="ongoing_ack")


def _required_order(dictionary: FieldDictionary) -> list[str]:
    """入池必填字段：nickname 最先，其余按字典顺序。"""
    required = [k for k, fd in dictionary.fields.items() if fd.required_for_pool]
    required.sort(key=lambda k: k != "nickname")
    return required


def next_goal(state: IntakeState, dictionary: FieldDictionary, as_of: date, params: IntakeParams,
              pool_counter: PoolCounter | None = None, pool_small_threshold: int = 10) -> tuple[IntakeState, Goal]:
    """返回下一步要做什么；会更新 asked_facts 等记录，并把 state.awaiting 设为返回的 Goal（不修改传入的 state）。"""
    s = state.model_copy(deep=True)
    goal = _decide(s, dictionary, as_of, params, pool_counter, pool_small_threshold)
    s.awaiting = goal
    return s, goal
