"""流程控制（PRD 8.2、8.3、8.6）：解释信号（absorb），决定下一步做什么（next_goal）。

两个函数都是纯函数：不修改传入的状态，不调用模型。规则见计划 Task 3 的两张表，
本文件里的注释"absorb 表"和"next_goal 第 N 行"与那两张表逐行对应。
"""

from __future__ import annotations

from datetime import date
from typing import Callable

from matchmaker.dictionary import FieldDictionary, FieldType, Visibility
from matchmaker.intake.params import IntakeParams
from matchmaker.intake.patch import (
    AddCustomCheck, AddExtraFact, NoteVague, PatchResult, RemoveCustomCheck, RemoveExtraFact, RemoveFact,
    RemovePreference, RemoveRule, SetFact, SetVisibility, UpsertPreference, UpsertRule, apply_visibility,
    is_underage_birth_year, normalized_text, profile_errors, visibility_item,
)
from matchmaker.intake.state import Goal, GoalKind, IntakeState, VagueNote
from matchmaker.intake.texts import (
    ask_change_text,
    borderline_example,
    clarify_rule_text,
    clarify_vague_text,
    confirm_items_text,
    confirm_visibility_text,
    decline_consequence_text,
    pool_small_text,
    readback_entries,
    readback_text,
    readback_which_text,
    required_fact_text,
    texts_content,
    visibility_notice_entries,
    visibility_notice_text,
)
from matchmaker.intake.tradeoff import apply_tradeoff, next_tradeoff
from matchmaker.profile import ExtraFact, Fact, Preference, Profile, Rule, is_number, pool_entry_gaps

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


def _confirm(p: Profile, old: Profile, ids: list[str], changed: set[str], explicit: set[str]) -> None:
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


def _deny(p: Profile, old: Profile, ids: list[str], changed: set[str], backup: dict[str, dict],
          deleted_prefs: set[str], deleted_rules: set[str], dictionary: FieldDictionary, as_of: date) -> list[str]:
    """ids 里未确认、本轮没有被改动的偏好和规则：是对已确认条目的修改的，恢复修改前的版本（偏好连同当时指向它的规则）；
    全新的删除（连同指向被删偏好的规则）。未确认的事实删除。返回恢复了的 id。"""
    pending = [x for x in [*p.preferences, *p.rules] if x.id in ids and not x.confirmed and x.id not in changed]
    restored: list[str] = []
    restore_rules: dict[str, Rule] = {}
    pending_ids = {x.id for x in pending}
    for x in pending:
        if x.id not in backup:
            continue
        entry = backup[x.id]
        if isinstance(x, Preference):
            p.preferences = [Preference.model_validate(entry["item"]) if y.id == x.id else y
                             for y in p.preferences]
            restored.append(x.id)
            restore_rules.update((r["id"], Rule.model_validate(r)) for r in entry.get("rules", []))
        else:
            restore_rules[x.id] = Rule.model_validate(entry["item"])
    p.preferences = [x for x in p.preferences if x.id not in pending_ids or x.id in restored]
    targets = {x.id: x for x in p.preferences}
    p.rules = [r for r in p.rules if r.id not in pending_ids and r.then.target in targets]
    errors = profile_errors(p, dictionary, as_of)
    present = {r.id for r in p.rules}
    for r in restore_rules.values():
        if r.id in present or r.id in deleted_rules or r.then.target not in targets or r.then.target in deleted_prefs:
            continue
        target = targets[r.then.target]
        expected = backup.get(r.id, {}).get("target")
        if expected is not None and [target.field, target.op.value] != expected:
            continue
        p.rules.append(r)
        if profile_errors(p, dictionary, as_of) - errors:
            p.rules.pop()
        elif r.id in pending_ids:
            restored.append(r.id)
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


def visibility_settings(s: IntakeState, dictionary: FieldDictionary) -> dict[str, Visibility]:
    """沿用旧状态里已经生效的非默认设置，再覆盖为独立保存的明确设置。"""
    legacy = {key: fact.visibility for key, fact in s.profile.facts.items()
              if key in dictionary and fact.visibility != dictionary.get(key).default_visibility}
    legacy.update({e.topic: e.visibility for e in s.profile.extra_facts
                   if e.topic in s.extra_visibility_set or (e.confirmed and e.visibility != Visibility.SAYABLE)})
    return {**legacy, **s.pending_visibility, **s.visibility_overrides}


def _sync_visibility(s: IntakeState, p: Profile, old: Profile, result: PatchResult, signals: list[str],
                     previous: dict[str, Visibility]) -> None:
    requests = dict(result.visibility_requests)
    restrictions = dict(result.visibility_updates)
    s.visibility_overrides = {**previous, **restrictions}
    apply_visibility(p, s.visibility_overrides)
    deleted = {op.field for op in result.applied if isinstance(op, RemoveFact)}
    deleted.update(op.topic.strip() for op in result.applied if isinstance(op, RemoveExtraFact))
    for key in deleted:
        if key not in requests and key in s.pending_public:
            s.pending_public.remove(key)
    for key, public in requests.items():
        if key in s.pending_public:
            s.pending_public.remove(key)
        item = visibility_item(p, key)
        if public and (item is None or item.visibility != Visibility.SAYABLE):
            s.pending_public.append(key)

    aw = s.awaiting
    if aw and aw.kind == "confirm_visibility" and aw.ids:
        key = aw.ids[0]
        before, after = visibility_item(old, key), visibility_item(p, key)
        if (key in s.pending_public and requests.get(key, True) and key not in restrictions
                and key not in deleted and before == after):
            if "affirm" in signals:
                s.visibility_overrides[key] = Visibility.SAYABLE
            if "affirm" in signals or "deny" in signals:
                s.pending_public.remove(key)
    apply_visibility(p, s.visibility_overrides)
    s.pending_visibility = {k: v for k, v in s.visibility_overrides.items() if visibility_item(p, k) is None}


def _text_value(key: str, item: Fact | ExtraFact, dictionary: FieldDictionary) -> str:
    if isinstance(item, ExtraFact):
        return item.answer
    if key in dictionary and dictionary.get(key).type is FieldType.TEXT and isinstance(item.value, str):
        return item.value
    return ""


def _record_material(s: IntakeState, old: Profile, p: Profile, result: PatchResult,
                     dictionary: FieldDictionary) -> bool:
    """记住需要从公开素材排除的原话，返回是否需要重新起草自我介绍。"""
    old_items = {**{e.topic: e for e in old.extra_facts}, **old.facts}
    new_items = {**{e.topic: e for e in p.extra_facts}, **p.facts}
    invalidated = any(key not in old_items and key in dictionary and level != dictionary.get(key).default_visibility
                      for key, level in result.visibility_updates)
    quotes = dict(s.fact_quotes)
    blocked_quotes = set(s.private_quotes)
    blocked_values = set(s.private_text_values)
    for key, before in old_items.items():
        after = new_items.get(key)
        old_value = before.value if isinstance(before, Fact) else before.answer
        new_value = after.value if isinstance(after, Fact) else after.answer if after else None
        changed = after is None or old_value != new_value
        restricted = (after is not None and before.visibility != after.visibility
                      and after.visibility != Visibility.SAYABLE)
        was_public = (before.visibility == Visibility.SAYABLE and before.confirmed
                      and (not isinstance(before, Fact) or before.status == "known"))
        invalidated |= restricted or (changed and was_public)
        if changed or restricted:
            blocked_quotes.update(quotes.pop(key, []) if changed else quotes.get(key, []))
            if isinstance(before, ExtraFact):
                blocked_quotes.add(before.quote)
            blocked_values.add(_text_value(key, before, dictionary))
    intro = normalized_text(p.texts.self_description)
    if intro:
        for key, item in new_items.items():
            if item.visibility != Visibility.SAYABLE or not item.confirmed:
                value = normalized_text(_text_value(key, item, dictionary))
                if value and value in intro:
                    invalidated = True
                    break
    latest_user = next((t.content for t in reversed(s.transcript) if t.role == "user"), "")
    for op in result.applied:
        if isinstance(op, SetFact):
            quotes[op.field] = list(dict.fromkeys([*quotes.get(op.field, []), op.quote]))
        elif isinstance(op, (UpsertPreference, UpsertRule, AddCustomCheck, NoteVague, AddExtraFact)):
            blocked_quotes.add(op.quote)
        if isinstance(op, SetVisibility) or isinstance(op, AddExtraFact) and op.visibility is not None:
            blocked_quotes.add(latest_user)
    blocked_quotes.update(item.quote for profile in (old, p)
                          for item in (*profile.preferences, *profile.rules, *profile.custom_checks))
    blocked_quotes.update(e.quote for profile in (old, p) for e in profile.extra_facts
                          if e.visibility != Visibility.SAYABLE or not e.confirmed)
    for key, choices in quotes.items():
        item = new_items.get(key)
        if item is None or item.visibility != Visibility.SAYABLE or not item.confirmed:
            blocked_quotes.update(choices)
    s.fact_quotes = quotes
    s.private_quotes = sorted(q for q in blocked_quotes if q)
    s.private_text_values = sorted(v for v in blocked_values if v)
    return invalidated


def _review_entries(kind: str, p: Profile, dictionary: FieldDictionary) -> list[str]:
    if kind == "confirm_texts":
        return [f"【我是什么样的人】\n{p.texts.self_description}",
                f"【我想找什么样的人】\n{p.texts.ideal_partner}"]
    if kind == "readback":
        return readback_entries(p, dictionary)
    return visibility_notice_entries(p, dictionary)


def _review_goal(s: IntakeState, kind: GoalKind, content: str, dictionary: FieldDictionary) -> Goal:
    if s.review_kind == kind:
        entries = _review_entries(kind, s.profile, dictionary)
        if s.review_index < len(entries):
            return Goal(kind=kind, content=f"{entries[s.review_index]}\n\n这一项对吗？", review_index=s.review_index)
    return Goal(kind=kind, content=content)


def _review_accepted(s: IntakeState, kind: str, aw: Goal, p: Profile, dictionary: FieldDictionary) -> bool:
    if aw.review_index is None:
        if s.review_kind == kind:
            s.review_kind, s.review_index = None, 0
        return True
    s.review_index = aw.review_index + 1
    if s.review_index < len(_review_entries(kind, p, dictionary)):
        return False
    s.review_kind, s.review_index = None, 0
    return True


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
    visibility_before = visibility_settings(state, dictionary)
    mixed = "affirm" in signals and "deny" in signals
    if mixed:
        signals = [signal for signal in signals if signal not in ("affirm", "deny")]
        if kind == "confirm_items":
            s.single_item_confirmation = True
        elif kind in ("readback", "readback_which", "confirm_texts", "visibility_notice"):
            s.review_kind = "readback" if kind == "readback_which" else kind
            s.review_index = aw.review_index or 0
            if s.review_kind == "readback":
                s.readback_denied_version = None

    # 已确认的条目这一轮被改成未确认：记下修改前的版本，用户否认修改时恢复（同一条只记最早的已确认版本）
    old_items = {x.id: x for x in [*old.preferences, *old.rules]}
    new_items = {x.id: x for x in [*p.preferences, *p.rules]}
    for i in changed:
        before = old_items.get(i)
        if before is not None and before.confirmed and i not in s.confirmed_backup and not new_items[i].confirmed:
            entry: dict = {"item": before.model_dump(mode="json")}
            if isinstance(before, Preference):
                entry["rules"] = [r.model_dump(mode="json") for r in old.rules if r.then.target == i]
            else:
                target = old_items.get(before.then.target)
                if isinstance(target, Preference):
                    entry["target"] = [target.field, target.op.value]
            s.confirmed_backup[i] = entry
    for e in p.extra_facts:
        before = _old_extra(old, e.topic)
        if before is not None and before.confirmed and not e.confirmed and EXTRA + e.topic not in s.confirmed_backup:
            s.confirmed_backup[EXTRA + e.topic] = {"item": before.model_dump(mode="json")}
    explicit = set(s.pending_public) | visibility_before.keys() | dict(result.visibility_requests).keys()
    deleted_prefs = {op.id for op in result.applied if isinstance(op, RemovePreference)}
    deleted_rules = {op.id for op in result.applied if isinstance(op, RemoveRule)}
    for key, entry in list(s.confirmed_backup.items()):
        if entry["item"].get("then", {}).get("target") in deleted_prefs:
            del s.confirmed_backup[key]
            continue
        if "rules" in entry:
            entry["rules"] = [r for r in entry["rules"]
                              if r["id"] not in deleted_rules and r["then"]["target"] not in deleted_prefs]
    deleted_ids = deleted_prefs | deleted_rules | {op.id for op in result.applied if isinstance(op, RemoveCustomCheck)}
    deleted_ids.update(EXTRA + op.topic.strip() for op in result.applied if isinstance(op, RemoveExtraFact))
    for key in deleted_ids:
        s.confirmed_backup.pop(key, None)
    ids = [key for key in ids if key not in deleted_ids]

    # ---- absorb 表
    if kind == "confirm_items":
        if "affirm" in signals:
            _confirm(p, old, ids, changed, explicit)
        elif "deny" in signals:
            s.restored = _deny(p, old, ids, changed, s.confirmed_backup, deleted_prefs, deleted_rules,
                               dictionary, as_of)
            if profile_errors(p, dictionary, as_of) - profile_errors(patched, dictionary, as_of):
                p, s.restored = patched.model_copy(deep=True), []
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
        rule_id = ids[0]
        if ("no_limit" in signals or rule_id in changed
                or ("unsure" in signals and s.rule_unsure == rule_id)):
            s.clarified_rules.append(rule_id)
            s.rule_unsure = None
        else:
            s.rule_unsure = rule_id if "unsure" in signals else None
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
        if "affirm" in signals and unchanged:
            if _review_accepted(s, "readback", aw, p, dictionary):
                s.stage = "notice" if s.facts_need_readback and s.texts_confirmed else "texts"
                s.facts_need_readback = False
        elif "deny" in signals and unchanged and aw.review_index is None:
            s.readback_denied_version = p.profile_version      # 只说"不对"：下一步问哪一条（负责人决定 E）
        elif (not mixed and kind == "readback_which" and unchanged
              and s.readback_reread_version != p.profile_version):
            s.readback_denied_version = None                   # 还是没说哪一条：同一份总结重念一次
            s.readback_reread_version = p.profile_version
    elif kind == "clarify_vague" and ids:
        note = next((n for n in s.vague_notes if n.id == ids[0]), None)
        if note is not None:
            got_pref = next((x for x in p.preferences if x.id in changed
                             and (note.field is None or x.field == note.field)), None)
            if "no_limit" in signals:
                s.vague_notes.remove(note)
            elif got_pref:
                note.preference_id = got_pref.id
            else:
                _save_vague_material(s, note)
    elif kind == "confirm_texts":
        # 本轮文字被改动时不算确认：改过的文字要再确认一次
        if ("affirm" in signals and s.stage == "texts" and p.texts == old.texts
                and _review_accepted(s, kind, aw, p, dictionary)):
            s.texts_confirmed = True
            s.stage = "notice"
    elif kind == "visibility_notice":
        unchanged = visibility_notice_text(old, dictionary) == visibility_notice_text(p, dictionary)
        if "affirm" in signals and unchanged and _review_accepted(s, kind, aw, p, dictionary):
            s.notice_acked = True

    # ---- 无论在等什么
    if kind != "clarify_rule":
        s.rule_unsure = None
    if kind == "ask_needs":
        s.needs_turns += 1
        if s.stage == "needs" and s.needs_turns >= params.max_needs_turns:
            s.stage = "confirm"
    _sync_visibility(s, p, old, result, signals, visibility_before)
    if any(isinstance(op, SetFact) and op.field == "birth_year" and not op.inferred for op in result.applied):
        s.birth_year_conflict = False
    if result.birth_year_conflict:
        s.birth_year_conflict = True
    if not _same_fact(p.facts.get("birth_year"), old.facts.get("birth_year")):
        s.birth_month = s.birth_day = None
    if result.birth_date is not None and not s.birth_year_conflict:
        s.birth_month, s.birth_day = result.birth_date.month, result.birth_date.day
        s.birthday_quotes = list(dict.fromkeys([*s.birthday_quotes, result.birth_date.quote]))
    if _record_material(s, old, p, result, dictionary):
        p.texts.self_description = ""
        s.texts_confirmed = False
        if s.stage in (*_AFTER_CONFIRM, "done"):
            s.stage = "texts"
    if p.texts != old.texts and s.texts_confirmed and s.stage != "done":
        s.texts_confirmed = False
        s.stage = "texts"
    # 只改权重不算（不需要重新确认，也不重念总结）
    prefs_changed = ([x.model_dump(exclude={"weight"}) for x in patched.preferences]
                     != [x.model_dump(exclude={"weight"}) for x in old.preferences]
                     or [x.model_dump() for x in patched.rules] != [x.model_dump() for x in old.rules])
    if prefs_changed and s.stage in _AFTER_CONFIRM:
        s.stage = "confirm"                              # 总结要重念
    _note_vague(s, result, p, changed, aw.ids if kind == "confirm_items" and "no_limit" in signals else [])
    for e in p.extra_facts:            # 未确认的补充事实只用于匹配，用户自己说过可见性的除外
        if not e.confirmed and e.topic not in s.visibility_overrides:
            e.visibility = Visibility.MATCH_ONLY
    if _fact_content(old) != _fact_content(p) and (state.readback_version is not None
                                                  or state.stage in (*_AFTER_CONFIRM, "done")):
        s.facts_need_readback = True
    if s.facts_need_readback:
        s.stage = "done" if state.stage == "done" and _missing_required(p, dictionary) else "confirm"
    if visibility_notice_text(p, dictionary) != visibility_notice_text(old, dictionary):
        s.notice_acked = False
        if s.stage == "done":
            s.stage = "notice" if not _missing_required(p, dictionary) else "done"
    if _content(p) != _content(old):
        p.profile_version = old.profile_version + 1
        s.review_index = 0
    if s.stage != "done" or s.facts_need_readback:
        s.ready_for_pool = False
    _drop_stale_records(s, old, p)
    now = {x.id: x for x in [*p.preferences, *p.rules]}
    now.update({EXTRA + e.topic: e for e in p.extra_facts})
    s.confirmed_backup = {i: e for i, e in s.confirmed_backup.items() if i in now and not now[i].confirmed}
    s.profile = p
    return s


def _save_vague_material(s: IntakeState, note: VagueNote) -> None:
    s.vague_notes.remove(note)
    if note.quote not in s.ideal_partner_material:
        s.ideal_partner_material.append(note.quote)


def _note_vague(s: IntakeState, result: PatchResult, p: Profile, changed: set[str], no_limit_ids: list[str]) -> None:
    """具体偏好确认后清掉对应模糊需求；具体偏好被否认删除时保留原话。"""
    known = {n.quote for n in s.vague_notes} | set(s.ideal_partner_material)
    for quote, field in result.vague:
        if quote not in known:
            known.add(quote)
            s.vague_seq += 1
            s.vague_notes.append(VagueNote(id=f"v{s.vague_seq}", quote=quote, field=field))
    prefs = {x.id: x for x in p.preferences}
    for note in s.vague_notes[:]:
        if note.preference_id is None and note.field is not None:
            choice = next((x for x in p.preferences if x.id in changed and x.field == note.field), None)
            if choice:
                note.preference_id = choice.id
        if note.preference_id is None:
            continue
        linked = prefs.get(note.preference_id)
        if note.preference_id in no_limit_ids:
            s.vague_notes.remove(note)
        elif linked is None:
            _save_vague_material(s, note)
        elif linked.confirmed:
            s.vague_notes.remove(note)


def _vague_goal(s: IntakeState, dictionary: FieldDictionary) -> Goal | None:
    note = next((n for n in s.vague_notes if n.preference_id is None), None)
    if note is None:
        return None
    return Goal(kind="clarify_vague", ids=[note.id], content=clarify_vague_text(note.quote, note.field, dictionary))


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


def _fact_content(p: Profile) -> tuple[dict, dict]:
    return ({key: (fact.status, fact.value, fact.confirmed) for key, fact in p.facts.items()},
            {e.topic: (e.answer, e.confirmed) for e in p.extra_facts})


def _missing_required(p: Profile, dictionary: FieldDictionary) -> bool:
    return any(fd.required_for_pool and (key not in p.facts or p.facts[key].status != "known")
               for key, fd in dictionary.fields.items())


# ---------------------------------------------------------------- next_goal

def _adult(s: IntakeState, as_of: date) -> bool | None:
    """成年资格只用已确认的出生信息，未知返回 None。"""
    by = s.profile.facts.get("birth_year")
    if by is None or by.status != "known" or not by.confirmed or not is_number(by.value):
        return None
    if is_underage_birth_year(by.value, as_of):
        return False
    age = as_of.year - by.value
    if age >= 19:
        return True
    if age != 18 or s.birth_month is None or s.birth_day is None:
        return None
    try:
        date(int(by.value), s.birth_month, s.birth_day)
    except ValueError:
        return None
    # 用月日比较，非闰年 2 月 29 日之后的第一天是 3 月 1 日。
    return (as_of.month, as_of.day) >= (s.birth_month, s.birth_day)


def _asked(s: IntakeState, field: str) -> None:
    if field not in s.asked_facts:
        s.asked_facts.append(field)


def _decide(s: IntakeState, dictionary: FieldDictionary, as_of: date, params: IntakeParams,
            pool_counter: PoolCounter | None, pool_small_threshold: int) -> Goal:
    p = s.profile
    adult = _adult(s, as_of)
    # 第 1 行：未满 18 岁
    if s.stage == "blocked" or adult is False:
        s.stage = "blocked"
        s.ready_for_pool = False                 # 入池后才发现未满 18 岁时，不能留着"可入池"的标记
        return Goal(kind="underage")
    # 第 2 行
    if not s.transcript:
        return Goal(kind="greet")
    if s.birth_year_conflict:
        s.ready_for_pool = False
        return Goal(kind="clarify_birth_year", field="birth_year",
                    content="刚才有不止一个出生年份。你本人是哪一年出生的？")
    if s.stage == "done":                      # 第 20 行的"每次都重算"，放在第 3、4 行之前，保证标记始终是最新的
        s.ready_for_pool = adult is True and not s.facts_need_readback and not pool_entry_gaps(p, dictionary, s.photo_count)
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
        s.ready_for_pool = False
        ids = pending[:1 if s.single_item_confirmation else params.max_confirm_items_per_turn]
        return Goal(kind="confirm_items", ids=ids, content=confirm_items_text(p, ids, dictionary))
    s.single_item_confirmation = False
    by = p.facts.get("birth_year")
    if adult is None and by is not None and by.status == "known" and by.confirmed:
        return Goal(kind="ask_birthday", field="birth_year",
                    content="为了确认你是否已经满 18 周岁，你的生日是几月几日？月日只用于判断年龄资格。")
    for key in s.pending_public:
        item = visibility_item(p, key)
        if item is not None and item.confirmed and (not isinstance(item, Fact) or item.status == "known"):
            return Goal(kind="confirm_visibility", ids=[key], content=confirm_visibility_text(p, key, dictionary))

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
        return _review_goal(s, "readback", readback_text(p, dictionary), dictionary)

    if s.stage in ("texts", "notice"):
        goal = _vague_goal(s, dictionary)      # 念完总结之后才说的说不清的需求：起草文字、入池之前问
        if goal is not None:
            return goal
    if s.stage == "texts":
        # 第 14、15 行
        if not p.texts.self_description.strip() or not p.texts.ideal_partner.strip():
            return Goal(kind="draft_texts")
        return _review_goal(s, "confirm_texts", texts_content(p), dictionary)

    if s.stage == "notice":
        # 第 16、17 行
        if not s.notice_acked:
            return _review_goal(s, "visibility_notice", visibility_notice_text(p, dictionary), dictionary)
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
        s.ready_for_pool = adult is True and not s.facts_need_readback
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
